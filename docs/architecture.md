# Architecture

```mermaid
flowchart TD
    A[Server metrics: 6 per server, every 5 min] --> B[Feature builder: per-server hourly baseline, residual z-scores]
    B --> C1[Statistical thresholds]
    B --> C2[Isolation Forest]
    B --> C3[Autoencoder]
    C3 --> D[Anomaly event JSON]
    D --> G1{Guardrails: sanitize and injection check}
    G1 --> E[Groq LLM incident summarizer]
    E --> F[RAG runbook retrieval: TF-IDF vectors + optional Groq rerank]
    F --> H[LangGraph agent: decide]
    H -->|ignore| Z[Log episode]
    H -->|alert / ticket| I[Tools: send_alert, create_ticket]
    H -->|scale_up| J{Human approval}
    J -->|approved| K[scale_servers - simulated]
    I --> Z
    K --> Z
    Z --> L[Observability: latency, tokens, cost, guardrail flags]
    L --> M[Streamlit dashboard and FastAPI]
```

## Design decisions
- **LLM provider:** Groq (OpenAI-style chat API). Mock mode runs everything offline.
- **Retrieval:** Groq has no embeddings endpoint, so retrieval uses **TF-IDF vectors with cosine similarity** (no model download).
  Semantic matching comes from the optional **Groq LLM reranker** and the Groq-written answer. A hosted embeddings API could replace TF-IDF behind `rag/retriever.py`.
- **Autoencoder:** scikit-learn `MLPRegressor` (12-16-6-16-12) trained on normal data, avoiding a heavy PyTorch install.
- **Scaling is simulated** and never executes without human approval.

## Module map
| Module | Role | Course unit |
|---|---|---|
| `detection/` | Time-series anomaly detection (3 models) | Case task: model evaluation |
| `llm/` | Groq client, prompts, summarizer, temperature/top-p study | Unit II: Prompting and API integration (CO2) |
| `rag/` | Chunking, vector index, retrieval, reranking, grounded answers, evaluation | Unit III: RAG (CO3) |
| `agent/` | Tools with JSON schemas, LangGraph agent, memory, scenarios | Unit IV: Agentic AI (CO4) |
| `safety/` | Guardrails, observability | Unit V: Responsible AI and deployment (CO5, CO6) |
| `api/`, `app/`, `Dockerfile` | FastAPI, Streamlit, container | Unit V: Deployment (CO5) |
