import json

import pytest

from llm.client import GroqClient
from llm.summarizer import summarize_event
from safety import observability

EVENT = {"event_id": "e1", "server_id": "srv-001", "customer_id": "cust-01", "timestamp": "2026-01-25 10:00:00",
         "anomaly_score": 3.2, "model": "Autoencoder", "metrics": {"cpu_util": 97}, "deviations": {"cpu_util": 9.0, "memory_util": 0.3}}


def test_mock_summary_valid():
    r = summarize_event(EVENT)
    assert r.severity in {"low", "medium", "high", "critical"} and 0 <= r.confidence <= 1 and r.source == "mock"


class BadClient:
    mode = "live"
    def generate(self, *a, **k):
        from llm.client import LLMResult
        return LLMResult("this is not json", 1, 1, 1, "live", "x")


def test_invalid_json_falls_back_to_rules():
    r = summarize_event(EVENT, client=BadClient())
    assert r.source == "fallback" and r.severity == "high"


class _Msg:  # fake Groq SDK
    def __init__(self, fails):
        self.fails, self.calls = fails, 0
        self.chat = type("c", (), {"completions": self})()

    def create(self, **kw):
        self.calls += 1
        if self.calls <= self.fails:
            e = RuntimeError("rate limit"); e.status_code = 429; raise e
        usage = type("u", (), {"prompt_tokens": 10, "completion_tokens": 5})()
        msg = type("m", (), {"content": "hello"})()
        return type("r", (), {"choices": [type("ch", (), {"message": msg})()], "usage": usage})()


def test_retry_then_success_and_logging():
    sdk, slept = _Msg(fails=2), []
    c = GroqClient(mode="live", sdk_client=sdk, sleep=slept.append)
    res = c.generate("s", "u")
    assert res.text == "hello" and sdk.calls == 3 and slept == [1, 2]
    rec = observability.read_calls()[-1]
    for f in observability.FIELDS:
        assert f in rec
    assert rec["input_tokens"] == 10 and rec["success"] is True


def test_gives_up_after_retries():
    c = GroqClient(mode="live", sdk_client=_Msg(fails=99), sleep=lambda s: None)
    with pytest.raises(RuntimeError):
        c.generate("s", "u")
    assert observability.read_calls()[-1]["success"] is False
