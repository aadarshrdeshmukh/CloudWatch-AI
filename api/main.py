"""FastAPI service: /detect /summarize /ask /agent/run /health /metrics-summary."""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import config
from agent.graph import run_agent
from llm.summarizer import summarize_event
from rag.assistant import RunbookAssistant
from safety import observability

app = FastAPI(title="CloudWatch AI Copilot", version="1.0")


class Reading(BaseModel):
    server_id: str
    customer_id: str = "cust-01"
    timestamp: str
    metrics: dict[str, float]


class AskBody(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    rerank: bool = False


@lru_cache(maxsize=1)
def _models() -> dict:
    p = config.OUT_DIR / "models.joblib"
    if not p.exists():
        raise HTTPException(503, "models not trained: run `make train`")
    return joblib.load(p)


@lru_cache(maxsize=1)
def _assistant() -> RunbookAssistant:
    return RunbookAssistant()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm_mode": config.llm_mode(), "model": config.GROQ_MODEL if config.llm_mode() == "live" else "mock"}


@app.post("/detect")
def detect(r: Reading) -> dict:
    """Score ONE reading with the autoencoder (no history, so rolling features equal the instant values)."""
    missing = [m for m in config.METRICS if m not in r.metrics]
    if missing:
        raise HTTPException(422, f"missing metrics: {missing}")
    mdl = _models()
    row = pd.DataFrame([{"timestamp": pd.Timestamp(r.timestamp), "server_id": r.server_id, **{m: r.metrics[m] for m in config.METRICS}}])
    if r.server_id not in mdl["fb"].scale.index:
        raise HTTPException(404, f"unknown server {r.server_id}")
    z = mdl["fb"].residual_z(row)
    X = np.hstack([z.to_numpy(), z.to_numpy()])
    score = float(mdl["ae"].score(X)[0])
    dev = {m: round(float(z[m].iloc[0]), 2) for m in config.METRICS}
    return {"anomaly": bool(score > mdl["ae"].threshold), "score": score, "threshold": float(mdl["ae"].threshold), "deviations": dev,
            "event": {"event_id": "api-evt", "server_id": r.server_id, "customer_id": r.customer_id, "timestamp": r.timestamp,
                      "anomaly_score": score, "model": "Autoencoder", "metrics": r.metrics, "deviations": dev, "recent_window": []}}


@app.post("/summarize")
def summarize(event: dict) -> dict:
    for k in ("server_id", "metrics", "deviations", "model", "event_id", "customer_id", "timestamp", "anomaly_score"):
        if k not in event:
            raise HTTPException(422, f"event missing '{k}'")
    return summarize_event(event).model_dump()


@app.post("/ask")
def ask(b: AskBody) -> dict:
    a = _assistant().ask(b.question, rerank=b.rerank)
    return {"answer": a.text, "sources": a.sources, "flags": a.flags, "mode": a.mode}


@app.post("/agent/run")
def agent_run(event: dict, approved: bool = False) -> dict:
    if "server_id" not in event or "deviations" not in event:
        raise HTTPException(422, "event needs server_id and deviations")
    st = run_agent(event, approved=approved)
    return {"status": st.get("status"), "decision": st.get("decision"), "trace": st["trace"], "result": st.get("result")}


@app.get("/metrics-summary")
def metrics_summary() -> dict:
    return {"llm": observability.summarize(), "volume": config.volume_calculations()}
