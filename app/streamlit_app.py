"""CloudWatch AI Copilot dashboard (6 tabs)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import config
from agent.graph import approve_pending, run_agent
from agent.scenarios import SCENARIOS, pick_event
from detection.evaluate import build_event
from rag.assistant import RunbookAssistant
from safety import observability
from safety.guardrails import demo_injected_log
from llm.summarizer import summarize_event

OUT = config.OUT_DIR
st.set_page_config(page_title="CloudWatch AI Copilot", layout="wide")


@st.cache_data
def load_det() -> pd.DataFrame:
    return pd.read_csv(OUT / "test_detections.csv.gz", parse_dates=["timestamp"], keep_default_na=False)


@st.cache_resource
def get_bot() -> RunbookAssistant:
    return RunbookAssistant()


if not (OUT / "test_detections.csv.gz").exists():
    st.error("Run `make data && make train` first."); st.stop()
det = load_det()
for c in ("is_anomaly", "flag_statistical", "flag_isolation", "flag_autoencoder"):
    det[c] = det[c].astype(str).str.lower().eq("true")

mode = config.llm_mode()
st.sidebar.title("CloudWatch AI Copilot")
st.sidebar.metric("LLM mode", "Groq live" if mode == "live" else "Mock (offline)")
st.sidebar.write(f"Model: `{config.GROQ_MODEL if mode == 'live' else 'mock'}`")
st.sidebar.write(f"Prompt version: `{config.PROMPT_VERSION}`")

tabs = st.tabs(["Fleet Overview", "Anomaly Explorer", "Incident Assistant", "Agent Actions", "Model Evaluation", "Safety & Observability"])

with tabs[0]:
    v = config.volume_calculations()
    st.subheader("Production volume (5,000 servers x 6 metrics, every 5 min)")
    c = st.columns(4)
    c[0].metric("Metrics per cycle", f"{v['metrics_per_cycle']:,}")
    c[1].metric("Cycles / server / day", v["cycles_per_server_per_day"])
    c[2].metric("Readings / day", f"{v['readings_per_day']:,}")
    c[3].metric("Readings / year", f"{v['readings_per_year']:,}")
    st.subheader("Demo fleet (synthetic test window)")
    c = st.columns(3)
    c[0].metric("Servers", det.server_id.nunique()); c[1].metric("Rows", f"{len(det):,}")
    c[2].metric("True anomaly rows", f"{det.is_anomaly.sum():,}")
    a = det[det.is_anomaly]
    col1, col2 = st.columns(2)
    col1.bar_chart(a.groupby("anomaly_type").size()); col2.bar_chart(a.groupby("customer_id").size())

with tabs[1]:
    srv = st.selectbox("Server", sorted(det.server_id.unique()), index=0)
    met = st.selectbox("Metric", config.METRICS)
    s = det[det.server_id == srv].set_index("timestamp")
    fig, ax = plt.subplots(figsize=(11, 3.5)); ax.plot(s.index, s[met], lw=0.6, color="#888", label=met)
    ax.scatter(s[s.is_anomaly].index, s[s.is_anomaly][met], s=10, color="black", label="true anomaly", marker="x")
    for key, col in [("statistical", "tab:blue"), ("isolation", "tab:orange"), ("autoencoder", "tab:red")]:
        f = s[s[f"flag_{key}"]]; ax.scatter(f.index, f[met], s=6, color=col, alpha=0.6, label=key)
    ax.legend(ncol=5, fontsize=8); st.pyplot(fig)

with tabs[2]:
    flagged = det[det.flag_autoencoder].sort_values("score_autoencoder", ascending=False).head(200)
    labels = [f"{r.server_id} | {r.timestamp} | {r.anomaly_type or 'FALSE POSITIVE'}" for r in flagged.itertuples()]
    pick = st.selectbox("Autoencoder-flagged reading", range(len(labels)), format_func=lambda i: labels[i])
    if st.button("Explain incident"):
        row = flagged.iloc[pick]; ev = build_event(row, "Autoencoder", float(row.score_autoencoder), det)
        rep = summarize_event(ev); st.json(rep.model_dump())
        ans = get_bot().ask(f"{rep.likely_cause}. {rep.recommended_action}")
        st.markdown(f"**Runbook guidance** (sources: {', '.join(ans.sources) or 'none'})"); st.write(ans.text)
        if mode == "mock": st.caption("Mock mode: summary is rule-based and the runbook answer is extractive, not LLM-written.")
    st.divider(); q = st.text_input("Ask the runbooks a question")
    if q:
        a = get_bot().ask(q, rerank=st.checkbox("LLM rerank (Groq)")); st.write(a.text); st.caption(f"Sources: {a.sources} {a.flags}")

with tabs[3]:
    name = st.selectbox("Scenario", list(SCENARIOS))
    if st.button("Run scenario"):
        st.session_state["agent"] = run_agent(pick_event(name, det))
    sta = st.session_state.get("agent")
    if sta:
        for t in sta["trace"]: st.write(f"**{t['step']}**: {t['detail']}")
        st.info(f"Status: {sta.get('status')}")
        if sta.get("status") == "awaiting_approval":
            if st.button("Approve scaling"):
                st.session_state["agent"] = approve_pending(sta); st.rerun()

with tabs[4]:
    tbl = pd.read_csv(OUT / "detection_comparison.csv"); st.dataframe(tbl, width="stretch")
    st.caption("'Our' columns are measured on a synthetic holdout. Reference benchmark values are shown for comparison only.")
    for img in ("chart_model_comparison.png", "chart_timeline.png", "chart_ae_error_hist.png"):
        if (OUT / img).exists(): st.image(str(OUT / img))
    if (OUT / "rag_evaluation.csv").exists():
        r = pd.read_csv(OUT / "rag_evaluation.csv"); st.subheader("RAG vs LLM-only"); st.dataframe(r, width="stretch")

with tabs[5]:
    if st.button("Inject malicious log line"): st.json(demo_injected_log())
    s = observability.summarize(); c = st.columns(5)
    c[0].metric("LLM calls", s["calls"]); c[1].metric("p50 ms", round(s["p50_ms"], 1)); c[2].metric("p95 ms", round(s["p95_ms"], 1))
    c[3].metric("Tokens", s["tokens"]); c[4].metric("Est. cost $", s["cost_usd"])
    calls = observability.read_calls()
    if calls: st.dataframe(pd.DataFrame(calls).tail(50), width="stretch")
    else: st.write("No calls logged yet.")
