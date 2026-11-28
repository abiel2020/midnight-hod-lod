"""Models 0, 2 and 3 - quantile forecasts of the remaining extension (in scale units).

All three expose fit(X, y) / predict(X) -> array (n, 3) for (q_lo, q_mid, q_hi),
sorted per row so quantiles never cross and clipped at 0 (extension can't be negative).

0. EmpiricalQuantiles  - the current indicator: percentiles inside weekday x regime buckets
2. LinearQuantile      - min sum rho_tau(y - x'b) + alpha*|b|_1   (pinball loss, L1)
3. LGBMQuantile        - gradient-boosted trees on the same pinball loss
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> float:
    r = y - q
    return float(np.mean(np.maximum(tau * r, (tau - 1) * r)))


def _finish(P: np.ndarray) -> np.ndarray:
    P = np.sort(P, axis=1)
    return np.clip(P, 0.0, None)


class EmpiricalQuantiles:
    """Bucket = weekday x regime (ATR5/ATR50 < 0.85, 0.85-1.15, > 1.15), with fallbacks."""

    def __init__(self, taus, min_n: int = 60):
        self.taus = taus
        self.min_n = min_n

    @staticmethod
    def _keys(X: pd.DataFrame):
        wd = np.argmax(X[["wd_mon", "wd_tue", "wd_wed", "wd_thu", "wd_fri"]].to_numpy(), axis=1)
        r = X["atr_ratio"].to_numpy()
        reg = np.where(r < 0.85, 0, np.where(r > 1.15, 2, 1))
        return wd, reg

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        wd, reg = self._keys(X)
        self.table = {}
        for w in range(5):
            for g in range(3):
                m = (wd == w) & (reg == g)
                if m.sum() < self.min_n:
                    m = reg == g
                if m.sum() < self.min_n:
                    m = np.ones_like(m, bool)
                self.table[(w, g)] = np.quantile(y[m], self.taus)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        wd, reg = self._keys(X)
        return _finish(np.array([self.table[(w, g)] for w, g in zip(wd, reg)]))


class LinearQuantile:
    def __init__(self, taus, alpha: float = 0.001):
        self.taus = taus
        self.alpha = alpha

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.cols = list(X.columns)
        self.scaler = StandardScaler().fit(X.to_numpy(float))
        Z = self.scaler.transform(X.to_numpy(float))
        self.models = [QuantileRegressor(quantile=t, alpha=self.alpha, solver="highs").fit(Z, y)
                       for t in self.taus]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Z = self.scaler.transform(X[self.cols].to_numpy(float))
        return _finish(np.column_stack([m.predict(Z) for m in self.models]))

    def to_dict(self) -> dict:
        return {
            "cols": self.cols, "mean": self.scaler.mean_.tolist(), "std": self.scaler.scale_.tolist(),
            "taus": list(self.taus),
            "intercept": [float(m.intercept_) for m in self.models],
            "coef": [m.coef_.tolist() for m in self.models],
        }


class LGBMQuantile:
    def __init__(self, taus, params: dict, seed: int = 7):
        self.taus = taus
        self.params = params
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        import lightgbm as lgb

        self.cols = list(X.columns)
        self.models = [lgb.LGBMRegressor(objective="quantile", alpha=t, random_state=self.seed,
                                         **self.params).fit(X, y) for t in self.taus]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return _finish(np.column_stack([m.predict(X[self.cols]) for m in self.models]))
