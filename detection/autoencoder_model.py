"""MLP autoencoder (12-16-6-16-12) trained on normal rows; score = reconstruction MSE."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPRegressor

import config


class AutoencoderModel:
    name = "Autoencoder"

    def __init__(self) -> None:
        self.net: MLPRegressor | None = None
        self.threshold = 0.0

    def fit(self, X_normal: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> "AutoencoderModel":
        self.net = MLPRegressor(hidden_layer_sizes=(16, 6, 16), activation="tanh", solver="adam",
                                learning_rate_init=0.003, max_iter=60, batch_size=512,
                                early_stopping=True, random_state=config.SEED)
        self.net.fit(X_normal, X_normal)
        err = self.score(X_val)
        best = (-1.0, 0.0)
        for q in np.arange(0.90, 0.9991, 0.002):
            thr = np.quantile(err, q)
            f1 = f1_score(y_val, err > thr, zero_division=0)
            if f1 > best[0]:
                best = (f1, thr)
        self.threshold = best[1]
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return ((self.net.predict(X) - X) ** 2).mean(axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) > self.threshold
