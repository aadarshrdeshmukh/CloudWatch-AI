"""Train all three detectors, evaluate on the held-out test window, save artifacts."""
from __future__ import annotations

import json
import logging
import uuid

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

import config
from data.generate_data import load_or_generate
from detection.autoencoder_model import AutoencoderModel
from detection.features import FeatureBuilder, make_splits
from detection.isolation_forest_model import IsolationForestModel
from detection.threshold_model import ThresholdModel

log = logging.getLogger(__name__)
OUT = config.OUT_DIR
BENCH = {"Statistical Thresholds": (0.75, 0.68), "Isolation Forest": (0.87, 0.84), "Autoencoder": (0.93, 0.91)}


def run() -> dict:
    df = load_or_generate().sort_values(["timestamp", "server_id"]).reset_index(drop=True)
    sp = make_splits(df)
    m_fit, m_val, m_test = sp.masks(df)
    fb = FeatureBuilder().fit(df[m_fit])
    X = fb.transform(df).to_numpy()
    y = df["is_anomaly"].to_numpy()
    normal_fit = m_fit & ~df["is_anomaly"]

    thr = ThresholdModel().fit(df[m_fit])
    iso = IsolationForestModel().fit(X[m_fit], X[m_val], y[m_val])
    ae = AutoencoderModel().fit(X[normal_fit], X[m_val], y[m_val])

    test = df[m_test].copy()
    Xt, yt = X[m_test], y[m_test]
    scores = {thr.name: thr.score(test), iso.name: iso.score(Xt), ae.name: ae.score(Xt)}
    preds = {thr.name: thr.predict(test), iso.name: iso.predict(Xt), ae.name: ae.predict(Xt)}
    thresholds = {thr.name: thr.k, iso.name: float(iso.threshold), ae.name: float(ae.threshold)}

    rows, cms = [], {}
    for name, p in preds.items():
        pr, rc, f1, _ = precision_recall_fscore_support(yt, p, average="binary", zero_division=0)
        tn, fp, fn, tp = confusion_matrix(yt, p, labels=[False, True]).ravel()
        cms[name] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
        rows.append({"Model": name, "Precision": round(pr, 4), "Recall": round(rc, 4), "F1": round(f1, 4),
                     "Reference benchmark P": BENCH[name][0], "Reference benchmark R": BENCH[name][1]})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "detection_comparison.csv", index=False)
    (OUT / "detection_comparison.md").write_text(table.to_markdown(index=False) if _has_tabulate() else table.to_string(index=False))
    (OUT / "confusion_matrices.json").write_text(json.dumps(cms, indent=2))

    det = test[["timestamp", "server_id", "customer_id", *config.METRICS, "is_anomaly", "anomaly_type"]].copy()
    for name in preds:
        key = name.split()[0].lower()
        det[f"score_{key}"], det[f"flag_{key}"] = scores[name], preds[name]
    det["dev_idx"] = det.index
    zt = fb.residual_z(test)
    for c in config.METRICS:
        det[f"z_{c}"] = zt[c].to_numpy()
    det.to_csv(OUT / "test_detections.csv.gz", index=False)

    joblib.dump({"fb": fb, "thr": thr, "iso": iso, "ae": ae, "splits": sp, "thresholds": thresholds}, OUT / "models.joblib")
    _charts(det, table, ae, scores[ae.name], yt)
    log.info("\n%s", table.to_string(index=False))
    return {"table": table, "cms": cms}


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def _charts(det: pd.DataFrame, table: pd.DataFrame, ae: AutoencoderModel, ae_scores: np.ndarray, yt: np.ndarray) -> None:
    ax = table.set_index("Model")[["Precision", "Recall", "F1"]].plot.bar(figsize=(7, 4), rot=0)
    ax.set_ylim(0, 1.05); ax.set_title("Detection quality on held-out test window"); plt.tight_layout()
    plt.savefig(OUT / "chart_model_comparison.png", dpi=130); plt.close()

    srv = det[det.is_anomaly].server_id.value_counts().index[0]
    s = det[det.server_id == srv].set_index("timestamp")
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for ax, key in zip(axes, ["statistical", "isolation", "autoencoder"]):
        ax.plot(s.index, s["cpu_util"], lw=0.7, color="#555")
        f = s[s[f"flag_{key}"]]
        ax.scatter(f.index, f["cpu_util"], s=8, color="red", label="flagged")
        ax.set_ylabel(key); ax.legend(loc="upper left")
    fig.suptitle(f"{srv}: CPU with detections (test window)"); plt.tight_layout()
    plt.savefig(OUT / "chart_timeline.png", dpi=130); plt.close()

    plt.figure(figsize=(7, 4))
    plt.hist(np.log10(ae_scores[~yt] + 1e-9), bins=60, alpha=0.7, label="normal")
    plt.hist(np.log10(ae_scores[yt] + 1e-9), bins=60, alpha=0.7, label="anomaly")
    plt.axvline(np.log10(ae.threshold), color="k", ls="--", label="threshold")
    plt.xlabel("log10 reconstruction error"); plt.legend(); plt.tight_layout()
    plt.savefig(OUT / "chart_ae_error_hist.png", dpi=130); plt.close()


def build_event(row: pd.Series, model: str, score: float, history: pd.DataFrame) -> dict:
    """Standard anomaly event consumed by LLM summarizer and agent."""
    key = model.split()[0].lower()
    hist = history[history["server_id"] == row["server_id"]]
    hist = hist[hist["timestamp"] <= row["timestamp"]].tail(12)
    return {
        "event_id": f"evt-{uuid.uuid5(uuid.NAMESPACE_DNS, str(row['server_id']) + str(row['timestamp'])).hex[:10]}",
        "server_id": row["server_id"], "customer_id": row["customer_id"],
        "timestamp": str(row["timestamp"]), "anomaly_score": float(score), "model": model,
        "metrics": {m: round(float(row[m]), 2) for m in config.METRICS},
        "deviations": {m: round(float(row[f"z_{m}"]), 2) for m in config.METRICS},
        "recent_window": [{"timestamp": str(r.timestamp), **{m: round(float(getattr(r, m)), 2) for m in config.METRICS}}
                          for r in hist.itertuples()],
    }


if __name__ == "__main__":
    config.setup_logging()
    run()
