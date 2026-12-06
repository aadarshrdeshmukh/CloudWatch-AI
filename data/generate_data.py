"""Synthetic fleet telemetry with labelled anomalies."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)
FREQ = "5min"


def _baseline(n: int, t_hour: np.ndarray, dow: np.ndarray, rng: np.random.Generator) -> dict:
    """Per-server baseline parameters."""
    return {
        "cpu": rng.uniform(25, 45), "mem": rng.uniform(40, 60), "net": rng.uniform(80, 200),
        "sto": rng.uniform(40, 60), "rt": rng.uniform(120, 220), "dio": rng.uniform(30, 80),
        "phase": rng.uniform(-1.0, 1.0),
    }


def _server_series(steps: int, rng: np.random.Generator, start: pd.Timestamp) -> pd.DataFrame:
    ts = pd.date_range(start, periods=steps, freq=FREQ)
    hour = ts.hour.values + ts.minute.values / 60
    dow = ts.dayofweek.values
    b = _baseline(steps, hour, dow, rng)
    daily = np.sin(2 * np.pi * (hour - 14 + b["phase"]) / 24)  # peak mid-afternoon
    weekend = np.where(dow >= 5, 0.7, 1.0)
    load = (0.5 + 0.5 * daily) * weekend
    n = lambda s: rng.normal(0, s, steps)
    df = pd.DataFrame({
        "timestamp": ts,
        "cpu_util": b["cpu"] + 25 * load + n(2.5),
        "memory_util": b["mem"] + 8 * load + n(1.5),
        "network_mbps": b["net"] + 120 * load + n(12),
        "storage_util": b["sto"] + 1.5 * load + n(0.4),
        "response_time_ms": b["rt"] + 60 * load + n(10),
        "disk_io_mbps": b["dio"] + 30 * load + n(5),
    })
    df["is_anomaly"] = False
    df["anomaly_type"] = ""
    return df


def _ramp(length: int) -> np.ndarray:
    return np.linspace(0, 1, length)


def _inject(df: pd.DataFrame, rng: np.random.Generator, n_events: int) -> None:
    """Inject labelled anomaly events in place."""
    steps = len(df)
    kinds = ["cpu_spike", "memory_leak", "disk_filling", "network_surge", "latency_degradation", "multi_metric_failure"]
    for _ in range(n_events):
        kind = kinds[rng.integers(len(kinds))]
        dur = {"cpu_spike": rng.integers(8, 16), "memory_leak": rng.integers(40, 80),
               "disk_filling": rng.integers(50, 90), "network_surge": rng.integers(8, 20),
               "latency_degradation": rng.integers(15, 40), "multi_metric_failure": rng.integers(8, 16)}[kind]
        s = int(rng.integers(300, steps - dur - 5))
        sl = slice(s, s + dur)
        sev = rng.uniform(0.3, 1.0)  # fault severity: many incidents are subtle
        if df.iloc[sl]["is_anomaly"].any():
            continue
        if kind == "cpu_spike":
            df.loc[df.index[sl], "cpu_util"] += sev * rng.uniform(35, 55)
        elif kind == "memory_leak":
            df.loc[df.index[sl], "memory_util"] += _ramp(dur) * sev * rng.uniform(25, 38)
        elif kind == "disk_filling":
            df.loc[df.index[sl], "storage_util"] += _ramp(dur) * sev * rng.uniform(25, 35)
            df.loc[df.index[sl], "disk_io_mbps"] += _ramp(dur) * sev * rng.uniform(15, 30)
        elif kind == "network_surge":
            df.loc[df.index[sl], "network_mbps"] += sev * rng.uniform(250, 450)
        elif kind == "latency_degradation":
            df.loc[df.index[sl], "response_time_ms"] *= 1 + sev * rng.uniform(1.5, 3.0)
            df.loc[df.index[sl], "cpu_util"] += sev * rng.uniform(5, 12)
        else:
            df.loc[df.index[sl], "cpu_util"] += sev * rng.uniform(30, 45)
            df.loc[df.index[sl], "memory_util"] += sev * rng.uniform(20, 30)
            df.loc[df.index[sl], "response_time_ms"] *= 1 + sev * rng.uniform(1.0, 2.5)
        df.loc[df.index[sl], "is_anomaly"] = True
        df.loc[df.index[sl], "anomaly_type"] = kind


def generate(n_servers: int = config.DEMO_SERVERS, days: int = config.DEMO_DAYS,
             n_customers: int = config.DEMO_CUSTOMERS, seed: int = config.SEED,
             events_per_server: int = 4) -> pd.DataFrame:
    """Generate the fleet dataset (rows = server x 5-minute timestamp)."""
    rng = np.random.default_rng(seed)
    steps = days * 24 * 60 // 5
    start = pd.Timestamp("2026-01-01 00:00:00")
    frames = []
    for i in range(n_servers):
        df = _server_series(steps, rng, start)
        _inject(df, rng, events_per_server)
        df["server_id"] = f"srv-{i + 1:03d}"
        df["customer_id"] = f"cust-{i % n_customers + 1:02d}"
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out[config.METRICS] = out[config.METRICS].clip(lower=0)
    for m in ("cpu_util", "memory_util", "storage_util"):
        out[m] = out[m].clip(upper=100)
    out = out.sort_values(["timestamp", "server_id"]).reset_index(drop=True)
    return out[["timestamp", "server_id", "customer_id", *config.METRICS, "is_anomaly", "anomaly_type"]]


def load_or_generate() -> pd.DataFrame:
    if config.METRICS_CSV.exists():
        return pd.read_csv(config.METRICS_CSV, parse_dates=["timestamp"], keep_default_na=False,
                           dtype={"anomaly_type": str})
    df = generate()
    save(df)
    return df


def save(df: pd.DataFrame) -> None:
    df.to_csv(config.METRICS_CSV, index=False)


def main() -> None:
    config.setup_logging()
    df = generate()
    save(df)
    log.info("rows=%d servers=%d anomaly_rate=%.3f%%", len(df), df.server_id.nunique(), 100 * df.is_anomaly.mean())
    print(df.groupby("anomaly_type").size())
    print(df[config.METRICS].describe().round(2))


if __name__ == "__main__":
    main()
