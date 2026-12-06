# CloudWatch AI Copilot

Cloud monitoring with ML anomaly detection, plus a Groq-powered LLM + RAG + agent layer that explains anomalies, finds the runbook fix and decides an action.

## Quick start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # optional: add GROQ_API_KEY for live mode
make data && make train && make test
LLM_MODE=mock make app          # dashboard (offline). Remove LLM_MODE=mock to use Groq if a key is set.
make api                        # FastAPI on :8000 (docs at /docs)
```
Get a free Groq key at console.groq.com and put it in `.env` (never in code or chat). If the default model name is retired, set `GROQ_MODEL` to a current one from the Groq console.

## LLM modes
- **mock** (default without a key): deterministic canned responses; everything works offline.
- **live**: calls Groq via the official `groq` SDK. Not exercised against the real service in development: verify with your own key before the demo.

## What is real vs mock
Detection, retrieval, guardrails, agent flow, tools and logging are real code. In mock mode the *LLM text* is canned (rule-based summaries, extractive answers).

## Design notes
- No embedding model: Groq has no embeddings endpoint, so retrieval uses TF-IDF cosine similarity; the Groq LLM reranks and writes grounded answers.
- Autoencoder is scikit-learn `MLPRegressor` (no PyTorch).
- Data is synthetic. Results are not production performance.

## Results (synthetic holdout) and RAG manual rating
See `outputs/detection_comparison.md`. Fill `manual_correctness` and `manual_faithfulness` (1-5) in `outputs/rag_evaluation.csv`, then run `python -m rag.evaluate_rag --charts`.

## Limitations
Synthetic data; single-reading `/detect` has no history; scaling is simulated; Docker image not built in the development sandbox.
