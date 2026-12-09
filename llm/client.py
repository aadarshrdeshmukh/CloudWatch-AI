"""Groq chat client with retry/backoff, timeout, usage capture, and an offline mock mode."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import config
from safety import observability

log = logging.getLogger(__name__)
_NOTICE_SHOWN = False


@dataclass
class LLMResult:
    text: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    mode: str
    model: str
    meta: dict = field(default_factory=dict)


def mock_handler(task: str, context: dict | None) -> str:
    """Deterministic offline responses keyed by task."""
    c = context or {}
    if task == "summarize":
        return json.dumps(rule_based_summary(c["event"]))
    if task == "rag_answer":
        return c.get("extractive", "not found in runbooks")
    if task == "llm_only":
        return "[mock] General guidance: check recent changes, inspect resource usage, review logs, and escalate if the issue persists."
    if task == "rerank":
        return json.dumps({"ranking": c.get("ids", [])})
    if task == "decide":
        return json.dumps(c["fallback"])
    return "[mock] ok"


def rule_based_summary(event: dict) -> dict:
    """Deterministic summary from deviations; also the fallback when the LLM output is invalid."""
    dev = event["deviations"]
    top = sorted(dev, key=lambda m: abs(dev[m]), reverse=True)
    impacted = [m for m in top if abs(dev[m]) >= 3][:3] or top[:1]
    mx = max(abs(dev[m]) for m in dev)
    sev = "critical" if mx >= 12 else "high" if mx >= 6 else "medium" if mx >= 4 else "low"
    t = impacted[0]
    causes = {"cpu_util": ("Runaway process or traffic burst", "Find the top CPU process; scale out if load is traffic-driven."),
              "memory_util": ("Memory leak or growing cache", "Capture a heap profile and plan a restart or fix."),
              "network_mbps": ("Traffic surge or possible DDoS", "Check traffic sources and rate-limit; scale out if legitimate."),
              "storage_util": ("Log or temp-file growth", "Rotate or clean logs and open a ticket for the growth source."),
              "response_time_ms": ("Slow dependency or resource contention", "Inspect slow queries and upstream latency."),
              "disk_io_mbps": ("Heavy disk activity from a batch job or logging", "Identify the I/O-heavy process.")}
    cause, action = causes[t]
    return {"severity": sev,
            "summary": f"{event['server_id']} shows abnormal {', '.join(impacted)} (largest deviation {mx:.1f} sigma). Detector: {event['model']}.",
            "likely_cause": cause, "impacted_metrics": impacted, "recommended_action": action,
            "confidence": round(min(0.95, 0.5 + mx / 30), 2)}


class GroqClient:
    """Thin wrapper over the Groq SDK. Mode 'mock' needs no key or network."""

    def __init__(self, mode: str | None = None, max_retries: int = 3, timeout: float = 30.0,
                 sdk_client: Any = None, sleep: Callable[[float], None] = time.sleep) -> None:
        global _NOTICE_SHOWN
        self.mode = mode or config.llm_mode()
        self.model = config.GROQ_MODEL
        self.max_retries, self.timeout, self._sleep = max_retries, timeout, sleep
        self._sdk = sdk_client
        if self.mode == "mock" and not _NOTICE_SHOWN:
            log.warning("LLM mode: MOCK (offline canned responses). Set GROQ_API_KEY in .env for live Groq.")
            _NOTICE_SHOWN = True

    def _sdk_client(self):
        if self._sdk is None:
            from groq import Groq
            self._sdk = Groq(api_key=config.GROQ_API_KEY, timeout=self.timeout, max_retries=0)
        return self._sdk

    def generate(self, system: str, user: str, *, temperature: float = 0.2, top_p: float = 0.95,
                 max_tokens: int = 600, json_mode: bool = False, component: str = "llm",
                 task: str = "generic", context: dict | None = None, flags: list[str] | None = None) -> LLMResult:
        start = time.perf_counter()
        if self.mode == "mock":
            text = mock_handler(task, context)
            res = LLMResult(text, (time.perf_counter() - start) * 1000, len(system + user) // 4, len(text) // 4, "mock", "mock")
            observability.log_call(component, "mock", "mock", res.latency_ms, res.input_tokens, res.output_tokens, True, flags)
            return res
        effective_max_tokens = max(max_tokens, 2048) if any(m in self.model.lower() for m in ("gpt-oss", "qwen3")) else max_tokens
        kwargs: dict[str, Any] = dict(model=self.model, temperature=temperature, top_p=top_p, max_tokens=effective_max_tokens,
                                      messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                r = self._sdk_client().chat.completions.create(**kwargs)
                usage = getattr(r, "usage", None)
                res = LLMResult(r.choices[0].message.content or "", (time.perf_counter() - start) * 1000,
                                getattr(usage, "prompt_tokens", 0) or 0, getattr(usage, "completion_tokens", 0) or 0,
                                "live", self.model)
                observability.log_call(component, self.model, "live", res.latency_ms, res.input_tokens, res.output_tokens, True, flags)
                return res
            except Exception as exc:  # network, rate limit, 5xx, or json_validate_failed
                last_exc = exc
                if "response_format" in kwargs and "json_validate_failed" in str(exc):
                    log.warning("Groq json_validate_failed; retrying without response_format")
                    kwargs.pop("response_format", None)
                    continue
                if not _retryable(exc) or attempt == self.max_retries - 1:
                    break
                delay = 2 ** attempt
                log.warning("Groq call failed (%s); retry in %ss", type(exc).__name__, delay)
                self._sleep(delay)
        observability.log_call(component, self.model, "live", (time.perf_counter() - start) * 1000, 0, 0, False, flags)
        raise RuntimeError(f"Groq request failed: {type(last_exc).__name__}") from last_exc


def _retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status is not None:
        return status == 429 or status >= 500
    return type(exc).__name__ in {"APIConnectionError", "APITimeoutError", "TimeoutError", "ConnectionError"}


_default: GroqClient | None = None


def get_client() -> GroqClient:
    global _default
    if _default is None:
        _default = GroqClient()
    return _default
