"""LangGraph monitoring agent: triage -> gather_context -> decide -> approval -> act -> report."""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

import config
from agent import tools
from llm import prompts
from llm.client import get_client
from llm.summarizer import summarize_event
from safety.guardrails import check_untrusted

log = logging.getLogger(__name__)
ACTIONS = {"ignore", "alert", "ticket", "scale_up"}
EPISODES = config.OUT_DIR / "episodes.jsonl"
MEMORY_N = 5
_short_term: dict[str, list[dict]] = {}  # recent incidents per server


class AgentState(TypedDict, total=False):
    event: dict
    approved: bool
    report: dict
    runbook: list
    metrics: list
    decision: dict
    status: str
    trace: list
    result: dict
    flags: list


def _t(state: AgentState, step: str, detail: Any) -> None:
    state.setdefault("trace", []).append({"step": step, "detail": detail})


def rule_decision(event: dict, report: dict) -> dict:
    dev = event["deviations"]
    top = max(dev, key=lambda m: abs(dev[m]))
    mx = abs(dev[top])
    if report["severity"] == "low" or mx < 4:
        return {"action": "ignore", "reason": f"low severity / max deviation {mx:.1f} sigma looks like noise"}
    if top in ("cpu_util", "network_mbps"):
        return {"action": "scale_up", "reason": f"{top} saturation ({mx:.1f} sigma) needs capacity"}
    if top in ("memory_util", "storage_util"):
        return {"action": "ticket", "reason": f"{top} problem needs a root-cause fix, not capacity"}
    return {"action": "alert", "reason": f"{top} anomaly ({mx:.1f} sigma): notify on-call"}


def triage(state: AgentState) -> AgentState:
    ev = state["event"]
    free_text = str(ev.get("log_line", ""))
    clean, flags = check_untrusted(free_text) if free_text else ("", [])
    if flags:
        state["flags"], state["status"] = flags, "blocked"
        _t(state, "triage", f"BLOCKED: prompt-injection patterns in log text: {flags}")
        return state
    rep = summarize_event(ev)
    state["report"] = rep.model_dump()
    _t(state, "triage", f"{ev['server_id']} severity={rep.severity} cause='{rep.likely_cause}' (source={rep.source})")
    return state


def gather_context(state: AgentState) -> AgentState:
    ev, rep = state["event"], state["report"]
    state["metrics"] = tools.get_server_metrics(ev["server_id"], 6)
    _t(state, "tool:get_server_metrics", f"{len(state['metrics'])} recent readings")
    query = f"{rep['likely_cause']} {' '.join(rep['impacted_metrics'])}"
    state["runbook"] = tools.search_runbook(query)
    _t(state, "tool:search_runbook", [f"{r['source']} ({r['score']})" for r in state["runbook"]])
    return state


def decide(state: AgentState) -> AgentState:
    ev, rep = state["event"], state["report"]
    fallback = rule_decision(ev, rep)
    user = json.dumps({"report": rep, "runbook_top": state["runbook"][:1], "deviations": ev["deviations"]})
    try:
        res = get_client().generate(prompts.DECIDE_SYSTEM, user, temperature=0.0, max_tokens=300, json_mode=True,
                                    component="agent_decide", task="decide", context={"fallback": fallback})
        d = json.loads(re.search(r"\{.*\}", res.text, re.S).group(0))
        assert d["action"] in ACTIONS
    except Exception:  # noqa: BLE001
        d = fallback
        _t(state, "decide", "LLM output invalid; using rule-based policy")
    seen = [e for e in _short_term.get(ev["server_id"], [])]
    if len(seen) >= 2 and d["action"] in ("ignore", "alert"):
        d = {"action": "ticket", "reason": f"repeat incident ({len(seen)} recent on this server): escalating to ticket"}
    state["decision"] = d
    _t(state, "decide", f"{d['action']}: {d['reason']}")
    return state


def approval(state: AgentState) -> AgentState:
    if state["decision"]["action"] == "scale_up" and not state.get("approved"):
        state["status"] = "awaiting_approval"
        _t(state, "approval", "scaling requires human approval: waiting")
    else:
        state["status"] = "approved" if state["decision"]["action"] == "scale_up" else "no_approval_needed"
        _t(state, "approval", state["status"])
    return state


def act(state: AgentState) -> AgentState:
    ev, rep, d = state["event"], state["report"], state["decision"]
    a, out = d["action"], {}
    if a == "alert":
        out = tools.send_alert("oncall", rep["severity"], f"{ev['server_id']}: {rep['summary']}", ev["server_id"])
    elif a == "ticket":
        out = tools.create_ticket(f"{rep['likely_cause']} on {ev['server_id']}", f"{rep['summary']} Action: {rep['recommended_action']}",
                                  "P2" if rep["severity"] in ("high", "critical") else "P3")
        tools.send_alert("slack", rep["severity"], f"Ticket {out['ticket_id']} opened for {ev['server_id']}", ev["server_id"])
    elif a == "scale_up":
        out = tools.scale_servers(ev["customer_id"], 1, d["reason"], approved=True)
    state["result"], state["status"] = out, "done"
    _t(state, f"tool:{a}" if a != "ignore" else "ignore", out or "no action taken")
    return state


def report(state: AgentState) -> AgentState:
    ev = state["event"]
    entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "server_id": ev["server_id"], "event_id": ev["event_id"],
             "status": state.get("status"), "action": state.get("decision", {}).get("action")}
    _short_term.setdefault(ev["server_id"], []).append(entry)
    _short_term[ev["server_id"]] = _short_term[ev["server_id"]][-MEMORY_N:]
    with open(EPISODES, "a") as f:
        f.write(json.dumps(entry) + "\n")
    _t(state, "report", f"status={state.get('status')} action={entry['action']}")
    return state


def build_graph():
    g = StateGraph(AgentState)
    for name, fn in [("triage", triage), ("gather_context", gather_context), ("decide", decide),
                     ("approval", approval), ("act", act), ("report", report)]:
        g.add_node(name, fn)
    g.set_entry_point("triage")
    g.add_conditional_edges("triage", lambda s: "report" if s.get("status") == "blocked" else "gather_context",
                            {"report": "report", "gather_context": "gather_context"})
    g.add_edge("gather_context", "decide")
    g.add_edge("decide", "approval")
    g.add_conditional_edges("approval", lambda s: "report" if s["status"] == "awaiting_approval" else "act",
                            {"report": "report", "act": "act"})
    g.add_edge("act", "report")
    g.add_edge("report", END)
    return g.compile()


_graph = None


def run_agent(event: dict, approved: bool = False) -> AgentState:
    global _graph
    _graph = _graph or build_graph()
    return _graph.invoke({"event": event, "approved": approved, "trace": []})


def approve_pending(state: AgentState) -> AgentState:
    """Human approves a pending scale-up: re-run with approval so the action executes."""
    if state.get("status") != "awaiting_approval":
        return state
    return run_agent(state["event"], approved=True)


def reset_memory() -> None:
    _short_term.clear()
