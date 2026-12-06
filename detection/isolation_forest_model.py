"""Isolation Forest on residual features; contamination tuned on validation."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score

import config


class IsolationForestModel:
    name = "Isolation Forest"

    def __init__(self) -> None:
        self.model: IsolationForest | None = None
        self.threshold = 0.0

    def fit(self, X_fit: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> "IsolationForestModel":
        self.model = IsolationForest(n_estimators=200, random_state=config.SEED, n_jobs=-1).fit(X_fit)
        s = -self.model.score_samples(X_val)  # higher = more anomalous
        best = (-1.0, 0.0, 0.0)
        for contamination in (0.005, 0.01, 0.015, 0.02, 0.03, 0.05):
            thr = np.quantile(s, 1 - contamination)
            f1 = f1_score(y_val, s > thr, zero_division=0)
            if f1 > best[0]:
                best = (f1, thr, contamination)
        self.threshold, self.contamination = best[1], best[2]
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) > self.threshold
