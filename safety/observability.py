"""JSON-lines logging of every LLM call, plus aggregate stats for the dashboard."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import config

LOG_PATH = config.OUT_DIR / "llm_calls.jsonl"
FIELDS = ["timestamp", "component", "prompt_version", "model", "mode", "latency_ms",
          "input_tokens", "output_tokens", "est_cost_usd", "success", "guardrail_flags"]


def estimate_cost(in_tok: int, out_tok: int) -> float:
    return round(in_tok / 1e6 * config.PRICE_IN_PER_M + out_tok / 1e6 * config.PRICE_OUT_PER_M, 6)


def log_call(component: str, model: str, mode: str, latency_ms: float, in_tok: int, out_tok: int,
             success: bool, guardrail_flags: list[str] | None = None, path: Path | None = None) -> dict:
    rec = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "component": component,
           "prompt_version": config.PROMPT_VERSION, "model": model, "mode": mode,
           "latency_ms": round(latency_ms, 1), "input_tokens": in_tok, "output_tokens": out_tok,
           "est_cost_usd": estimate_cost(in_tok, out_tok), "success": success,
           "guardrail_flags": guardrail_flags or []}
    with open(path or LOG_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def read_calls(path: Path | None = None) -> list[dict]:
    p = path or LOG_PATH
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def summarize(path: Path | None = None) -> dict:
    calls = read_calls(path)
    if not calls:
        return {"calls": 0, "p50_ms": 0, "p95_ms": 0, "error_rate": 0.0, "tokens": 0, "cost_usd": 0.0}
    lat = np.array([c["latency_ms"] for c in calls])
    return {"calls": len(calls), "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
            "error_rate": 1 - sum(c["success"] for c in calls) / len(calls),
            "tokens": sum(c["input_tokens"] + c["output_tokens"] for c in calls),
            "cost_usd": round(sum(c["est_cost_usd"] for c in calls), 6),
            "mock_calls": sum(c["mode"] == "mock" for c in calls)}
