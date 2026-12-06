"""Baseline: flag a reading if any raw metric is > k std from its server mean."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


class ThresholdModel:
    name = "Statistical Thresholds"

    def __init__(self, k: float = 3.0) -> None:
        self.k = k

    def fit(self, fit_df: pd.DataFrame) -> "ThresholdModel":
        normal = fit_df[~fit_df["is_anomaly"]]
        g = normal.groupby("server_id")[config.METRICS]
        self.mean, self.std = g.mean(), g.std().clip(lower=1e-6)
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        mu = self.mean.reindex(df["server_id"]).to_numpy()
        sd = self.std.reindex(df["server_id"]).to_numpy()
        return np.abs((df[config.METRICS].to_numpy() - mu) / sd).max(axis=1)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.score(df) > self.k
