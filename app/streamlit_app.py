"""CloudWatch AI Copilot — Bold Black & Cream Operations Center."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from agent.graph import approve_pending, run_agent
from agent.scenarios import SCENARIOS, pick_event
from detection.evaluate import build_event
from llm.summarizer import summarize_event
from rag.assistant import RunbookAssistant
from safety import observability
from safety.guardrails import demo_injected_log

OUT = config.OUT_DIR
st.set_page_config(page_title="CloudWatch NOC | Operations Center", layout="wide", initial_sidebar_state="collapsed")

# --- Bold Black & Cream Editorial / Command-Center CSS ---
st.markdown(
    """
    <style>
    .stApp {
        background-color: #f5efe6;
        color: #0a0a0a;
    }
    header[data-testid="stHeader"] {
        background-color: #f5efe6;
    }
    .noc-topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 16px 22px;
        background: #ebe3d5;
        border: 1px solid #d4cab8;
        border-left: 5px solid #0a0a0a;
        border-radius: 4px;
        margin-bottom: 16px;
    }
    .noc-title {
        font-size: 1.2rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        color: #0a0a0a;
        margin: 0;
    }
    .noc-sub {
        font-size: 0.82rem;
        color: #575047;
        margin: 3px 0 0 0;
    }
    .pill {
        display: inline-block;
        padding: 4px 11px;
        border-radius: 3px;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .pill-live { background: #0a0a0a; color: #f5efe6; border: 1px solid #0a0a0a; }
    .pill-demo { background: rgba(180, 118, 22, 0.14); color: #8a5600; border: 1px solid #b47616; }
    .pill-crit { background: rgba(196, 48, 48, 0.14); color: #a61e1e; border: 1px solid #c43030; }
    .pill-ok   { background: #0a0a0a; color: #f5efe6; border: 1px solid #0a0a0a; }
    .noc-card {
        background: #ebe3d5;
        border: 1px solid #d4cab8;
        border-top: 3px solid #0a0a0a;
        border-radius: 4px;
        padding: 15px 17px;
        margin-bottom: 12px;
    }
    .noc-card-teal { border-top-color: #0a0a0a; }
    .noc-card-amber { border-top-color: #b47616; }
    .noc-card-crimson { border-top-color: #c43030; }
    .noc-card-slate { border-top-color: #575047; }
    .noc-card-title {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #575047;
        margin-bottom: 6px;
    }
    .noc-card-val {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0a0a0a;
        font-variant-numeric: tabular-nums;
    }
    .noc-card-sub {
        font-size: 0.78rem;
        color: #6b6358;
        margin-top: 3px;
    }
    div[data-testid="stTabs"] button {
        font-weight: 700;
        font-size: 0.88rem;
        letter-spacing: 0.03em;
        color: #575047;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: #0a0a0a;
    }
    button[kind="primary"] {
        background-color: #0a0a0a !important;
        color: #f5efe6 !important;
        border: 1px solid #0a0a0a !important;
        font-weight: 700 !important;
    }
    button[kind="primary"]:hover {
        background-color: #262320 !important;
        border-color: #262320 !important;
        color: #f5efe6 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_det() -> pd.DataFrame:
    return pd.read_csv(OUT / "test_detections.csv.gz", parse_dates=["timestamp"], keep_default_na=False)


@st.cache_resource
def get_bot() -> RunbookAssistant:
    return RunbookAssistant()


if not (OUT / "test_detections.csv.gz").exists():
    st.error("Demo data is not ready yet. Run `make data && make train` first.")
    st.stop()

det = load_det()
for c in ("is_anomaly", "flag_statistical", "flag_isolation", "flag_autoencoder"):
    det[c] = det[c].astype(str).str.lower().eq("true")

mode = config.llm_mode()
mode_pill = '<span class="pill pill-live">LIVE AI</span>' if mode == "live" else '<span class="pill pill-demo">OFFLINE DEMO</span>'

# --- Persistent Top Header & KPI Bar ---
st.markdown(
    f"""
    <div class="noc-topbar">
        <div>
            <p class="noc-title">CLOUDWATCH OPERATIONS CENTER</p>
            <p class="noc-sub">Real-time fleet health, anomaly triage, and guided incident response</p>
        </div>
        <div>{mode_pill}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

total_rows = len(det)
confirmed_issues = int(det.is_anomaly.sum())
ai_alerts = int(det.flag_autoencoder.sum())
servers_count = int(det.server_id.nunique())
healthy_pct = max(0.0, 100.0 * (1.0 - confirmed_issues / max(1, total_rows)))

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f'<div class="noc-card noc-card-teal"><div class="noc-card-title">Fleet Health</div>'
        f'<div class="noc-card-val">{healthy_pct:.2f}%</div>'
        f'<div class="noc-card-sub">Normal readings across window</div></div>',
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f'<div class="noc-card noc-card-amber"><div class="noc-card-title">Active AI Alerts</div>'
        f'<div class="noc-card-val">{ai_alerts:,}</div>'
        f'<div class="noc-card-sub">Flagged for triage</div></div>',
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f'<div class="noc-card noc-card-crimson"><div class="noc-card-title">Confirmed Incidents</div>'
        f'<div class="noc-card-val">{confirmed_issues:,}</div>'
        f'<div class="noc-card-sub">Verified anomalies</div></div>',
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f'<div class="noc-card noc-card-slate"><div class="noc-card-title">Servers Monitored</div>'
        f'<div class="noc-card-val">{servers_count}</div>'
        f'<div class="noc-card-sub">{total_rows:,} total readings</div></div>',
        unsafe_allow_html=True,
    )

tabs = st.tabs([
    "Operations Overview",
    "Server Telemetry",
    "Incident Triage",
    "Automated Fixer",
    "Accuracy & Benchmarks",
    "Security & Usage",
])

# --- TAB 0: Operations Overview ---
with tabs[0]:
    a = det[det.is_anomaly]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Incidents by Problem Type**")
        by_type = a.groupby("anomaly_type").size().reset_index(name="count").sort_values("count", ascending=True)
        fig_type = px.bar(
            by_type, x="count", y="anomaly_type", orientation="h",
            template="plotly_white", color_discrete_sequence=["#0a0a0a"],
        )
        fig_type.update_layout(
            height=300, margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#0a0a0a"),
            xaxis=dict(title="Incidents", gridcolor="#dfd6c7"),
            yaxis=dict(title="", gridcolor="#dfd6c7"),
        )
        st.plotly_chart(fig_type, use_container_width=True)

    with c2:
        st.markdown("**Incidents by Customer**")
        by_cust = a.groupby("customer_id").size().reset_index(name="count").sort_values("count", ascending=True)
        fig_cust = px.bar(
            by_cust, x="count", y="customer_id", orientation="h",
            template="plotly_white", color_discrete_sequence=["#575047"],
        )
        fig_cust.update_layout(
            height=300, margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#0a0a0a"),
            xaxis=dict(title="Incidents", gridcolor="#dfd6c7"),
            yaxis=dict(title="", gridcolor="#dfd6c7"),
        )
        st.plotly_chart(fig_cust, use_container_width=True)

    v = config.volume_calculations()
    st.markdown("**Production Scale Capacity (5,000 servers × 6 metrics every 5 min)**")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Checks / 5 min", f"{v['metrics_per_cycle']:,}")
    s2.metric("Cycles / server / day", v["cycles_per_server_per_day"])
    s3.metric("Readings / day", f"{v['readings_per_day']:,}")
    s4.metric("Readings / year", f"{v['readings_per_year']:,}")

# --- TAB 1: Server Telemetry ---
with tabs[1]:
    c_sel1, c_sel2 = st.columns(2)
    srv = c_sel1.selectbox("Server", sorted(det.server_id.unique()), index=0)
    met = c_sel2.selectbox("Health Metric", config.METRICS)

    s = det[det.server_id == srv].sort_values("timestamp")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=s["timestamp"], y=s[met], mode="lines",
        name="Normal reading", line=dict(color="#7a7165", width=1.3),
    ))
    anom = s[s["is_anomaly"]]
    fig.add_trace(go.Scatter(
        x=anom["timestamp"], y=anom[met], mode="markers",
        name="Confirmed problem", marker=dict(color="#0a0a0a", size=8, symbol="x"),
    ))
    for key, label, col in [
        ("statistical", "Threshold alert", "#575047"),
        ("isolation", "Pattern alert", "#b47616"),
        ("autoencoder", "Smart AI alert", "#c43030"),
    ]:
        f = s[s[f"flag_{key}"]]
        fig.add_trace(go.Scatter(
            x=f["timestamp"], y=f[met], mode="markers",
            name=label, marker=dict(color=col, size=5, opacity=0.8),
        ))
    fig.update_layout(
        template="plotly_white", height=380,
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0a0a0a"),
        xaxis=dict(gridcolor="#dfd6c7"),
        yaxis=dict(gridcolor="#dfd6c7"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

def _humanize_issue(raw: str) -> str:
    if not raw:
        return "False alarm (no real issue)"
    return raw.replace("_", " ").strip().title()


# --- TAB 2: Incident Triage ---
with tabs[2]:
    left, right = st.columns([1, 1.4])
    with left:
        st.markdown("**1. Select an Alert**")
        flagged = det[det.flag_autoencoder].sort_values("score_autoencoder", ascending=False).head(200)
        labels = [
            f"{r.server_id.replace('_', ' ').title()} — {_humanize_issue(r.anomaly_type)} ({pd.Timestamp(r.timestamp).strftime('%b %d, %H:%M')})"
            for r in flagged.itertuples()
        ]
        pick = st.selectbox("AI-flagged alerts", range(len(labels)), format_func=lambda i: labels[i], label_visibility="collapsed")
        explain_clicked = st.button("Analyze Incident", type="primary", use_container_width=True)

        st.divider()
        st.markdown("**Ask Troubleshooting Guides**")
        q = st.text_input("Question", placeholder="e.g., What should I do if CPU is at 100%?")
        rerank = st.checkbox("Use AI reranking (Live AI mode)")
        if q:
            try:
                a = get_bot().ask(q, rerank=rerank)
                st.write(a.text)
                if a.sources:
                    st.caption(f"Sources: {', '.join(a.sources)}")
            except RuntimeError as exc:
                st.warning(f"Live AI unavailable ({exc}). Check your Groq model/API key in `.env` or switch to offline demo mode.")

    with right:
        st.markdown("**2. Incident Brief & Recommended Fix**")
        if explain_clicked:
            row = flagged.iloc[pick]
            ev = build_event(row, "Smart AI Detector", float(row.score_autoencoder), det)
            try:
                rep = summarize_event(ev)
                srv_label = str(row.server_id).replace("_", " ").title()
                when_label = pd.Timestamp(row.timestamp).strftime("%b %d, %Y at %H:%M")
                issue_label = _humanize_issue(row.anomaly_type)
                pill_html = '<span class="pill pill-crit">Action Needed</span>' if row.anomaly_type else '<span class="pill pill-ok">False Alarm</span>'
                st.markdown(
                    f"""
                    <div class="noc-card">
                        <div class="noc-card-title">Incident Brief — {srv_label} {pill_html}</div>
                        <p style="margin:6px 0 4px 0; color:#575047; font-size:0.82rem;">
                            <strong>Detected:</strong> {when_label} &nbsp;|&nbsp; <strong>Category:</strong> {issue_label} &nbsp;|&nbsp; <strong>AI Score:</strong> {float(row.score_autoencoder):.2f}
                        </p>
                        <p style="margin:8px 0 0 0; color:#0a0a0a; line-height:1.55;">
                            {rep.summary}
                        </p>
                        <p style="margin:8px 0 0 0; color:#575047; font-size:0.84rem; line-height:1.5;">
                            <strong>Impact &amp; Context:</strong> {rep.likely_cause} Recommended immediate focus: {rep.recommended_action}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"""
                    <div style="display:grid; grid-template-columns:1fr 1fr; gap:14px; align-items:stretch; margin-bottom:12px;">
                        <div class="noc-card noc-card-slate" style="margin-bottom:0; height:100%;">
                            <div class="noc-card-title">Why This Likely Happened</div>
                            <p style="margin:6px 0 0 0; color:#0a0a0a; line-height:1.55;">
                                {rep.likely_cause}
                            </p>
                        </div>
                        <div class="noc-card noc-card-amber" style="margin-bottom:0; height:100%;">
                            <div class="noc-card-title">What You Should Do Next</div>
                            <p style="margin:6px 0 0 0; color:#0a0a0a; line-height:1.55;">
                                {rep.recommended_action}
                            </p>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                ans = get_bot().ask(f"{rep.likely_cause}. {rep.recommended_action}")
                st.markdown("**Step-by-Step Runbook Guidance**")
                st.write(ans.text)
                if ans.sources:
                    st.caption(f"Reference guides: {', '.join(ans.sources)}")
            except RuntimeError as exc:
                st.warning(f"Live AI request failed ({exc}). Check `GROQ_MODEL` / `GROQ_API_KEY` in `.env`.")
        else:
            st.markdown(
                """
                <div class="noc-card noc-card-slate">
                    <div class="noc-card-title">Ready for Triage</div>
                    <p style="margin:6px 0 0 0; color:#575047; line-height:1.55;">
                        Select an alert on the left and click <strong>Analyze Incident</strong> to view the plain-English brief and runbook steps.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

# --- TAB 3: Automated Fixer ---
with tabs[3]:
    c_left, c_right = st.columns([1, 1.5])
    with c_left:
        st.markdown("**Test Automated Response**")
        name = st.selectbox("Choose a scenario", list(SCENARIOS))
        if st.button("Run Scenario", type="primary", use_container_width=True):
            st.session_state["agent"] = run_agent(pick_event(name, det))
    with c_right:
        sta = st.session_state.get("agent")
        if sta:
            st.markdown("**Execution Trace**")
            for i, t in enumerate(sta["trace"], 1):
                st.write(f"{i}. **{t['step'].replace('_', ' ').title()}**: {t['detail']}")
            status = sta.get("status", "")
            if status == "awaiting_approval":
                st.warning("Waiting for operator approval to scale resources.")
                if st.button("Approve & Apply Fix", type="primary"):
                    st.session_state["agent"] = approve_pending(sta)
                    st.rerun()
            elif status == "completed":
                st.success("Remediation completed.")
            else:
                st.info(f"Status: {status}")
        else:
            st.markdown(
                """
                <div class="noc-card noc-card-slate">
                    <div class="noc-card-title">Ready for Simulation</div>
                    <p style="margin:6px 0 0 0; color:#575047; line-height:1.55;">
                        Pick a scenario on the left and click <strong>Run Scenario</strong> to watch the automated fixer step through diagnosis and approval.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

# --- TAB 4: Accuracy & Benchmarks ---
with tabs[4]:
    st.markdown("**Detector Comparison**")
    tbl = pd.read_csv(OUT / "detection_comparison.csv")
    st.dataframe(tbl, use_container_width=True)
    for img in ("chart_model_comparison.png", "chart_timeline.png", "chart_ae_error_hist.png"):
        if (OUT / img).exists():
            st.image(str(OUT / img))
    if (OUT / "rag_evaluation.csv").exists():
        st.markdown("**Runbook-Grounded vs. AI-Only Answers**")
        st.dataframe(pd.read_csv(OUT / "rag_evaluation.csv"), use_container_width=True)

# --- TAB 5: Security & Usage ---
with tabs[5]:
    s = observability.summarize()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("AI Requests", s["calls"])
    m2.metric("Typical Response (ms)", round(s["p50_ms"], 1))
    m3.metric("Slowest 5% (ms)", round(s["p95_ms"], 1))
    m4.metric("Tokens Used", s["tokens"])
    m5.metric("Est. Cost ($)", s["cost_usd"])

    if st.button("Test Security Filter (simulate malicious log)"):
        res = demo_injected_log()
        if res.get("blocked"):
            st.success("Security filter blocked the suspicious input before it reached the AI.")
        else:
            st.info("Security check completed.")
        with st.expander("Technical details"):
            flags = res.get("flags") or []
            flags_html = "".join(f"<li><code>{f}</code></li>" for f in flags) or "<li>None</li>"
            status_label = "Blocked" if res.get("blocked") else "Allowed"
            st.markdown(
                f"""
                <div class="noc-card" style="margin-bottom:0;">
                    <div class="noc-card-title">Security Filter Inspection — {status_label}</div>
                    <p style="margin:6px 0 4px 0; color:#575047; font-size:0.84rem;">
                        <strong>Input:</strong> {res.get("input", "")}
                    </p>
                    <p style="margin:4px 0 6px 0; color:#575047; font-size:0.84rem;">
                        <strong>Sanitized Output:</strong> <code>{res.get("sanitized", "")}</code>
                    </p>
                    <div style="color:#0a0a0a; font-size:0.84rem;">
                        <strong>Matched Rules ({len(flags)}):</strong>
                        <ul style="margin:4px 0 0 18px; padding:0;">{flags_html}</ul>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    calls = observability.read_calls()
    if calls:
        st.markdown("**Recent AI Activity**")
        st.dataframe(pd.DataFrame(calls).tail(50), use_container_width=True)
    else:
        st.caption("No AI requests recorded yet.")
