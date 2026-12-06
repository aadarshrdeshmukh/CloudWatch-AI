import pandas as pd
import pytest

import config
from detection.evaluate import run

CSV = config.OUT_DIR / "detection_comparison.csv"


@pytest.fixture(scope="module")
def table():
    if not CSV.exists():
        run()
    return pd.read_csv(CSV).set_index("Model")


def test_metrics_in_range(table):
    for c in ("Precision", "Recall", "F1"):
        assert table[c].between(0, 1).all()


def test_autoencoder_quality(table):
    assert table.loc["Autoencoder", "F1"] > table.loc["Isolation Forest", "F1"]
    assert table.loc["Autoencoder", "F1"] > 0.6
    # honest check: autoencoder should at least be competitive with the simple threshold baseline
    assert table.loc["Autoencoder", "F1"] > table.loc["Statistical Thresholds", "F1"] - 0.03


def test_event_schema():
    from agent.scenarios import pick_event
    ev = pick_event("CPU spike")
    for k in ("event_id", "server_id", "customer_id", "timestamp", "anomaly_score", "model", "metrics", "deviations", "recent_window"):
        assert k in ev
    assert len(ev["recent_window"]) <= 12
