from fastapi.testclient import TestClient

from agent.scenarios import pick_event
from api.main import app

c = TestClient(app)


def test_health_and_summary():
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/metrics-summary").json()["volume"]["readings_per_day"] == 8_640_000


def test_ask_and_validation():
    r = c.post("/ask", json={"question": "certificate expired handshake errors"})
    assert r.status_code == 200 and r.json()["sources"]
    assert c.post("/ask", json={"question": "x"}).status_code == 422


def test_summarize_and_agent():
    ev = pick_event("Network surge")
    assert c.post("/summarize", json=ev).json()["severity"] in {"low", "medium", "high", "critical"}
    assert c.post("/agent/run", json=ev).json()["status"] == "awaiting_approval"
    assert c.post("/summarize", json={"x": 1}).status_code == 422


def test_detect():
    ev = pick_event("CPU spike")
    body = {"server_id": ev["server_id"], "timestamp": ev["timestamp"], "metrics": ev["metrics"]}
    r = c.post("/detect", json=body)
    assert r.status_code == 200 and r.json()["anomaly"] is True
    body["server_id"] = "srv-999"
    assert c.post("/detect", json=body).status_code == 404
