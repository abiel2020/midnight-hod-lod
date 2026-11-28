"""Model 5 - calibrated probability models.

p(x) = 1 / (1 + exp(-x'w)), fitted by minimizing log loss, then recalibrated with
isotonic regression on the calibration year so a 70% reading happens ~70% of the time.
Scored with Brier = mean((p - y)^2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


class CalibratedLogit:
    def __init__(self, C: float = 0.5):
        self.C = C

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.cols = list(X.columns)
        self.scaler = StandardScaler().fit(X.to_numpy(float))
        self.base_rate = float(np.mean(y))
        self.const = len(np.unique(y)) < 2
        if not self.const:
            self.model = LogisticRegression(C=self.C, max_iter=2000).fit(
                self.scaler.transform(X.to_numpy(float)), y)
        self.iso = None
        return self

    def _raw(self, X: pd.DataFrame) -> np.ndarray:
        if self.const:
            return np.full(len(X), self.base_rate)
        return self.model.predict_proba(self.scaler.transform(X[self.cols].to_numpy(float)))[:, 1]

    def calibrate(self, X: pd.DataFrame, y: np.ndarray):
        if len(np.unique(y)) > 1:
            self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(self._raw(X), y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self._raw(X)
        return self.iso.predict(p) if self.iso is not None else p

    def to_dict(self) -> dict:
        d = {"cols": self.cols, "mean": self.scaler.mean_.tolist(), "std": self.scaler.scale_.tolist()}
        if not self.const:
            d.update(intercept=float(self.model.intercept_[0]), coef=self.model.coef_[0].tolist())
        if self.iso is not None:
            d.update(iso_x=self.iso.X_thresholds_.tolist(), iso_y=self.iso.y_thresholds_.tolist())
        return d
