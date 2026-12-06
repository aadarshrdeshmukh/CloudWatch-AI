"""Agent tools with pydantic schemas. Side effects are local files / simulated state only."""
from __future__ import annotations

import json
import sys
import time
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

import config
from safety.guardrails import AlertRateLimiter, check_scale_policy, mask_pii, sanitize_text

ALERT_LOG = config.OUT_DIR / "alerts.log"
TICKETS = config.OUT_DIR / "tickets.json"
FLEET = config.OUT_DIR / "fleet_state.json"
_limiter = AlertRateLimiter()


class GetServerMetricsArgs(BaseModel):
    server_id: str = Field(description="Server id such as srv-001")
    window: int = Field(default=12, ge=1, le=288, description="Number of most recent 5-minute readings")


class SearchRunbookArgs(BaseModel):
    query: str = Field(min_length=3, max_length=300, description="Plain-language description of the problem")


class SendAlertArgs(BaseModel):
    channel: Literal["oncall", "email", "slack"] = "oncall"
    severity: Literal["low", "medium", "high", "critical"]
    message: str = Field(min_length=1, max_length=500)


class ScaleServersArgs(BaseModel):
    customer_id: str = Field(description="Customer id such as cust-01")
    delta: int = Field(ge=-2, le=2, description="Servers to add (positive) or remove (negative); max 2")
    reason: str = Field(max_length=300)
    approved: bool = Field(default=False, description="Must be true: set only by a human approval")


class CreateTicketArgs(BaseModel):
    title: str = Field(max_length=120)
    description: str = Field(max_length=1000)
    priority: Literal["P1", "P2", "P3", "P4"] = "P3"


def get_server_metrics(server_id: str, window: int = 12, df: pd.DataFrame | None = None) -> list[dict]:
    if df is None:
        det = config.OUT_DIR / "test_detections.csv.gz"
        df = pd.read_csv(det, parse_dates=["timestamp"])
    rows = df[df["server_id"] == server_id].tail(window)
    return rows[["timestamp", *config.METRICS]].round(2).astype({"timestamp": str}).to_dict("records")


def search_runbook(query: str) -> list[dict]:
    from rag.retriever import Retriever
    return [{"source": h.chunk.source, "section": h.chunk.section, "score": round(h.score, 3), "text": h.chunk.text[:300]}
            for h in Retriever().search(query, k=3)]


def send_alert(channel: str, severity: str, message: str, server_id: str = "") -> dict:
    a = SendAlertArgs(channel=channel, severity=severity, message=message)
    if not _limiter.allow(server_id or "global"):
        return {"sent": False, "reason": "rate limited"}
    with open(ALERT_LOG, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} [{a.severity.upper()}] -> {a.channel}: {mask_pii(sanitize_text(a.message))}\n")
    return {"sent": True, "channel": a.channel}


def _fleet_state() -> dict:
    if FLEET.exists():
        return json.loads(FLEET.read_text())
    per = config.DEMO_SERVERS // config.DEMO_CUSTOMERS
    return {f"cust-{i + 1:02d}": per for i in range(config.DEMO_CUSTOMERS)}


def scale_servers(customer_id: str, delta: int, reason: str, approved: bool = False) -> dict:
    """SIMULATED scaling: updates a local JSON state. Refuses without approval."""
    ok, why = check_scale_policy(delta, approved)
    if not ok:
        return {"scaled": False, "reason": why}
    state = _fleet_state()
    state[customer_id] = max(1, state.get(customer_id, 0) + delta)
    FLEET.write_text(json.dumps(state, indent=2))
    return {"scaled": True, "customer_id": customer_id, "new_server_count": state[customer_id], "simulated": True}


def create_ticket(title: str, description: str, priority: str = "P3") -> dict:
    t = CreateTicketArgs(title=title, description=description, priority=priority)
    tickets = json.loads(TICKETS.read_text()) if TICKETS.exists() else []
    tid = f"TKT-{len(tickets) + 1:04d}"
    tickets.append({"id": tid, **t.model_dump(), "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
    TICKETS.write_text(json.dumps(tickets, indent=2))
    return {"ticket_id": tid}


EXAMPLES = {
    "get_server_metrics": [("Show me the last hour of metrics for srv-004", {"server_id": "srv-004", "window": 12}),
                           ("What has srv-020 looked like over the last 30 minutes?", {"server_id": "srv-020", "window": 6}),
                           ("Pull yesterday's readings for srv-011", {"server_id": "srv-011", "window": 288})],
    "search_runbook": [("How do I fix a server with a memory leak?", {"query": "memory leak steadily growing heap"}),
                       ("What do we do when disk is nearly full?", {"query": "disk almost full log growth"}),
                       ("Traffic is spiking from unknown IPs", {"query": "network traffic surge DDoS"})],
    "send_alert": [("Page on-call: srv-001 CPU is critical", {"channel": "oncall", "severity": "critical", "message": "srv-001 CPU at 97%"}),
                   ("Email a low-severity note about srv-008", {"channel": "email", "severity": "low", "message": "srv-008 minor latency drift"}),
                   ("Slack the team about srv-012 memory", {"channel": "slack", "severity": "high", "message": "srv-012 memory leak suspected"})],
    "scale_servers": [("Add one server for cust-01, I approve", {"customer_id": "cust-01", "delta": 1, "reason": "CPU saturation", "approved": True}),
                      ("Propose adding two servers for cust-03", {"customer_id": "cust-03", "delta": 2, "reason": "traffic surge", "approved": False}),
                      ("Remove one idle server from cust-02, approved", {"customer_id": "cust-02", "delta": -1, "reason": "over-provisioned", "approved": True})],
    "create_ticket": [("Open a ticket for the leak on srv-012", {"title": "Memory leak on srv-012", "description": "Heap grows steadily", "priority": "P2"}),
                      ("Ticket the disk growth on srv-030", {"title": "Disk filling on srv-030", "description": "Logs growing fast", "priority": "P3"}),
                      ("Low priority ticket for latency drift", {"title": "Latency drift srv-008", "description": "Slight upward trend", "priority": "P4"})],
}
MODELS = {"get_server_metrics": GetServerMetricsArgs, "search_runbook": SearchRunbookArgs, "send_alert": SendAlertArgs,
          "scale_servers": ScaleServersArgs, "create_ticket": CreateTicketArgs}


def export_schemas() -> dict:
    out = {}
    for name, model in MODELS.items():
        out[name] = {"description": (globals()[name].__doc__ or "").strip() or name.replace("_", " "),
                     "parameters": model.model_json_schema(),
                     "examples": [{"prompt": p, "expected_tool_call": {"name": name, "arguments": a}} for p, a in EXAMPLES[name]]}
    (config.ROOT / "docs" / "tool_schemas.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    if "--export-schemas" in sys.argv:
        print(list(export_schemas()))
