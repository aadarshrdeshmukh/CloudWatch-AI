# CloudWatch AI Copilot

Cloud infrastructure monitoring with ML anomaly detection, paired with a Groq-powered LLM + RAG + LangGraph agent layer that explains incidents, retrieves runbook fixes, enforces safety guardrails, and decides on remediation actions.

**Live Dashboard:** https://cloudwatch-ai.streamlit.app/

---

## Architecture & Pipeline

1. **Telemetry & Feature Engineering (`data/`, `detection/features.py`)** — Generates 5-minute server telemetry across 6 metrics (`cpu_util`, `memory_util`, `network_mbps`, `storage_util`, `response_time_ms`, `disk_io_mbps`) and computes **12 features** per reading (6 per-server, per-hour residual z-scores + 6 rolling-mean z-scores over a 3-step window).
2. **Anomaly Detection (`detection/`)** — Trains and evaluates 3 detectors on a time-ordered **56% fit / 14% validation / 30% test** split.
3. **LLM Summarization (`llm/`)** — Explains detected anomalies via Groq (`llama-3.3-70b-versatile` by default) or deterministic offline `mock` mode.
4. **Runbook RAG (`rag/`)** — Indexes **13** Markdown runbooks into **65** heading-based chunks (**1,365**-term TF-IDF index) with cosine similarity retrieval and optional Groq LLM reranking.
5. **Agentic Remediation (`agent/`)** — LangGraph workflow (`triage` → `gather_context` → `decide` → `approval` → `act` → `report`) with **5** tools, **5** incident scenarios, and human-in-the-loop approval for scaling.
6. **Guardrails & Observability (`safety/`)** — Input sanitization, prompt-injection detection, shell/secret output blocking, PII masking, alert rate limiting, and JSONL call/episode logging.
7. **UI & API (`app/`, `api/`)** — 6-tab Streamlit Operations Center and a 6-endpoint FastAPI service.

---

## Folder Structure

```text
cloudwatch-ai-copilot/
├── app/
│   └── streamlit_app.py          # 6-tab Streamlit Operations Center (deployed to cloudwatch-ai.streamlit.app)
├── api/
│   └── main.py                   # FastAPI service (6 endpoints: /health, /detect, /summarize, /ask, /agent/run, /metrics-summary)
├── data/
│   ├── generate_data.py          # Synthetic fleet generator (50 servers, 5 customers, 30 days -> 432,000 rows)
│   ├── metrics.csv.gz            # Generated telemetry dataset (432,000 rows, 7,059 anomalies)
│   ├── eval_questions.json       # 15 RAG benchmark questions with expected runbook sources
│   └── runbooks/                 # 13 operational Markdown runbooks (CPU, OOM, disk, DDoS, DNS, TLS, etc.)
├── detection/
│   ├── features.py               # Time splits (56/14/30) & 12-feature residual z-score builder
│   ├── threshold_model.py        # Statistical z-score threshold detector
│   ├── isolation_forest_model.py # Scikit-learn Isolation Forest detector
│   ├── autoencoder_model.py      # Scikit-learn MLPRegressor autoencoder (12-16-6-16-12)
│   └── evaluate.py               # Trains all 3 models, exports metrics, confusion matrices, and charts
├── llm/
│   ├── client.py                 # Groq SDK wrapper + offline mock fallback
│   ├── prompts.py                # System/user prompts (PROMPT_VERSION = "v1")
│   ├── summarizer.py             # Structured incident summarization
│   └── robustness_study.py       # Temperature / top-p variability study (8 configurations)
├── rag/
│   ├── ingest.py                 # Chunks 13 runbooks -> 65 chunks, 1,365-term TF-IDF index
│   ├── retriever.py              # Cosine-similarity top-k retrieval + optional Groq reranker
│   ├── assistant.py              # Grounded runbook Q&A with source citations
│   └── evaluate_rag.py           # Evaluates RAG vs LLM-only across 15 benchmark questions (Hit@3)
├── agent/
│   ├── tools.py                  # 5 agent tools (get_server_metrics, search_runbook, send_alert, scale_servers, create_ticket)
│   ├── graph.py                  # LangGraph state machine, 4 actions (ignore/alert/ticket/scale_up), 5-event server memory
│   └── scenarios.py              # 5 playable incident scenarios (CPU spike, Memory leak, Disk filling, Network surge, False positive)
├── safety/
│   ├── guardrails.py             # 2,000-char sanitization, 10 injection regexes, PII masking, scale cap (±2), rate limiter (3/600s)
│   └── observability.py          # Logs LLM latency, tokens, cost, and guardrail flags to outputs/llm_calls.jsonl
├── outputs/                      # Trained models, RAG index, evaluation CSVs/JSONs, charts, and runtime logs
├── docs/                         # Architecture diagram, fleet volume calculations, demo script, proposal, tool schemas
├── tests/                        # 7 phase test suites (28 unit/integration tests)
├── config.py                     # Central settings, fleet constants, and volume calculations
├── Makefile                      # Shortcuts: make data, make train, make test, make app, make api
├── Dockerfile & docker-compose.yml
└── requirements.txt
```

---

## Key Numbers & Benchmarks

### 1. Fleet Scale & Dataset
- **Production planning target** (`config.py`, `docs/calculations.md`): **5,000 servers**, **200 customers** (25 servers/customer), **6 metrics/server** every **5 minutes** (288 cycles/day) = **30,000 metrics/cycle**, **8,640,000 readings/day**, and **3,153,600,000 readings/year**.
- **Synthetic demo dataset** (`data/metrics.csv.gz`): **50 servers**, **5 customers**, **30 days** = **432,000 rows** with **7,059 labelled anomalies** across **6** fault types:
  - `disk_filling`: 2,893 rows
  - `memory_leak`: 2,206 rows
  - `latency_degradation`: 801 rows
  - `network_surge`: 444 rows
  - `multi_metric_failure`: 385 rows
  - `cpu_spike`: 330 rows
- **Train / Val / Test split**: **56%** fit / **14%** validation / **30%** held-out test (**129,600** test rows containing **2,500** anomalies).

### 2. Anomaly Detection Results (129,600 Held-Out Test Rows)
From `outputs/detection_comparison.md` and `outputs/confusion_matrices.json`:

| Model | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Statistical Thresholds** | **0.9542** | 0.7672 | **0.8506** | 1,918 | 92 | 582 | 127,008 |
| **Autoencoder** (`12-16-6-16-12`) | 0.9294 | **0.7840** | 0.8505 | 1,960 | 149 | 540 | 126,951 |
| **Isolation Forest** | 0.7506 | 0.3636 | 0.4899 | 909 | 302 | 1,591 | 126,798 |

### 3. RAG & Agentic Operations
- **Runbook corpus**: **13** Markdown runbooks → **65** heading chunks, **1,365**-term TF-IDF vocabulary (1–2 n-grams).
- **RAG evaluation** (`outputs/rag_evaluation.csv`): **100% Hit@3 (15/15)** across the 15 benchmark questions in `data/eval_questions.json`.
- **Agent actions & safety**: **4** decision actions (`ignore`, `alert`, `ticket`, `scale_up`); `scale_up` requires human approval and is bounded to **±2** servers (`MAX_SCALE_DELTA = 2`); alert rate limiter allows **3** alerts per **600s** per server; input text capped at **2,000** chars and checked against **10** prompt-injection patterns.
- **Test suite**: **28** tests passing across 7 phase test files (`tests/test_phase1_data.py` – `tests/test_phase7_api.py`).

---

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # optional: add GROQ_API_KEY for live Groq mode
make data && make train && make test
LLM_MODE=mock make app          # Streamlit dashboard offline (remove LLM_MODE=mock to use Groq)
make api                        # FastAPI on :8000 (Swagger docs at /docs)
```

Get a free Groq API key at [console.groq.com](https://console.groq.com) and add it to `.env` (never commit keys). If the default model (`llama-3.3-70b-versatile`) is retired, set `GROQ_MODEL` in `.env`.

### LLM Modes & Design Notes
- **mock** (default when `GROQ_API_KEY` is unset or `LLM_MODE=mock`): deterministic canned responses so detection, retrieval, guardrails, agent flows, and logging run completely offline.
- **live**: calls Groq via the official `groq` SDK.
- **No embedding model download**: Groq has no embeddings endpoint, so retrieval uses TF-IDF cosine similarity with optional Groq LLM reranking.
- **Lightweight Autoencoder**: implemented with scikit-learn `MLPRegressor` (no PyTorch dependency).

### Limitations
- Telemetry data is synthetic; results reflect synthetic holdout performance rather than production workloads.
- Single-reading `POST /detect` has no rolling history, so rolling features equal the instant reading.
- Server scaling (`scale_servers`) is simulated in `outputs/fleet_state.json`.
