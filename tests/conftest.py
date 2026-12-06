import pytest

import config


@pytest.fixture(autouse=True)
def isolate_side_effects(tmp_path, monkeypatch):
    """Keep test side effects (alerts, tickets, logs) out of the real outputs folder."""
    from agent import graph, tools
    from safety import observability
    monkeypatch.setattr(tools, "ALERT_LOG", tmp_path / "alerts.log")
    monkeypatch.setattr(tools, "TICKETS", tmp_path / "tickets.json")
    monkeypatch.setattr(tools, "FLEET", tmp_path / "fleet.json")
    monkeypatch.setattr(graph, "EPISODES", tmp_path / "episodes.jsonl")
    monkeypatch.setattr(observability, "LOG_PATH", tmp_path / "llm_calls.jsonl")
    graph.reset_memory()
    monkeypatch.setenv("LLM_MODE", "mock")
    import llm.client as c
    monkeypatch.setattr(c, "_default", c.GroqClient(mode="mock"))
    yield
