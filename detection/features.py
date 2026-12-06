"""Feature engineering. All statistics are fit on the training window only."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config

M = config.METRICS


@dataclass
class Splits:
    """Time-ordered split: fit (56%) / validation (14%) / test (30%)."""
    fit_end: pd.Timestamp
    val_end: pd.Timestamp

    def masks(self, df: pd.DataFrame):
        ts = df["timestamp"]
        return ts < self.fit_end, (ts >= self.fit_end) & (ts < self.val_end), ts >= self.val_end


def make_splits(df: pd.DataFrame, train_frac: float = 0.7, fit_frac_of_train: float = 0.8) -> Splits:
    uniq = np.sort(df["timestamp"].unique())
    t_train = uniq[int(len(uniq) * train_frac)]
    t_fit = uniq[int(len(uniq) * train_frac * fit_frac_of_train)]
    return Splits(pd.Timestamp(t_fit), pd.Timestamp(t_train))


@dataclass
class FeatureBuilder:
    """Per-server, per-hour baselines; residual z-scores; short rolling mean."""
    base: pd.DataFrame = field(default=None, repr=False)
    scale: pd.DataFrame = field(default=None, repr=False)
    windows: tuple = (3,)

    def fit(self, fit_df: pd.DataFrame) -> "FeatureBuilder":
        normal = fit_df[~fit_df["is_anomaly"]].copy()
        normal["hour"] = normal["timestamp"].dt.hour
        self.base = normal.groupby(["server_id", "hour"])[M].mean()
        resid = normal.set_index(["server_id", "hour"])[M] - self.base
        self.scale = resid.groupby(level=0).std().clip(lower=1e-6)
        return self

    def residual_z(self, df: pd.DataFrame) -> pd.DataFrame:
        hour = df["timestamp"].dt.hour
        idx = pd.MultiIndex.from_arrays([df["server_id"], hour])
        base = self.base.reindex(idx).to_numpy()
        sc = self.scale.reindex(df["server_id"]).to_numpy()
        z = (df[M].to_numpy() - base) / sc
        return pd.DataFrame(z, index=df.index, columns=M)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Residual z (6) + rolling means of residual z per window. df must be sorted by time."""
        z = self.residual_z(df)
        parts = [z]
        for w in self.windows:
            roll = z.groupby(df["server_id"]).rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
            roll = roll.reindex(z.index)
            roll.columns = [f"{c}_r{w}" for c in M]
            parts.append(roll)
        return pd.concat(parts, axis=1).fillna(0.0)
