"""Five reproducible demo scenarios built from real detector output on the held-out test window."""
from __future__ import annotations

import pandas as pd

import config
from agent.graph import approve_pending, run_agent
from detection.evaluate import build_event

DET = config.OUT_DIR / "test_detections.csv.gz"
SCENARIOS = {
    "CPU spike": ("cpu_spike", True), "Memory leak": ("memory_leak", True), "Disk filling": ("disk_filling", True),
    "Network surge": ("network_surge", True), "False positive": (None, False),
}


def load_detections() -> pd.DataFrame:
    return pd.read_csv(DET, parse_dates=["timestamp"], keep_default_na=False)


def pick_event(name: str, det: pd.DataFrame | None = None, model: str = "Autoencoder") -> dict:
    det = load_detections() if det is None else det
    kind, is_true = SCENARIOS[name]
    flag = det["flag_autoencoder"].astype(str).str.lower().eq("true")
    truth = det["is_anomaly"].astype(str).str.lower().eq("true")
    if is_true:
        pool = det[flag & truth & (det["anomaly_type"] == kind)]
        # take the most severe flagged reading of the first matching incident
        row = pool.loc[pool["score_autoencoder"].astype(float).idxmax()]
    else:
        pool = det[flag & ~truth]
        row = pool.loc[pool["score_autoencoder"].astype(float).idxmin()]
    return build_event(row, model, float(row["score_autoencoder"]), det)


def run_scenario(name: str, approve: bool = False) -> dict:
    ev = pick_event(name)
    st = run_agent(ev, approved=False)
    if approve and st.get("status") == "awaiting_approval":
        st = approve_pending(st)
    return st


def print_trace(name: str, st: dict) -> None:
    print(f"\n=== {name}: {st['event']['server_id']} @ {st['event']['timestamp']} ===")
    for s in st["trace"]:
        print(f"  - {s['step']}: {s['detail']}")
    print(f"  => status={st.get('status')}")


if __name__ == "__main__":
    config.setup_logging()
    for n in SCENARIOS:
        print_trace(n, run_scenario(n))
