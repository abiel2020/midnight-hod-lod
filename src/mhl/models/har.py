"""Model 1 - HAR range model (volatility scale).

log R_d = b0 + b_d*logR_{d-1} + b_w*mean(logR, 5) + b_m*mean(logR, 22) + g'z_d + e

R_d is the midnight-window range (HOD - LOD). z_d adds things known at midnight
(log overnight range, event flag, VXN). Fitted by OLS; the forecast is converted back
to points with a smearing correction exp(sigma^2 / 2) so it is unbiased in levels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HAR_BASE = ["har_d", "har_w", "har_m"]
HAR_EXOG = ["log_on_range", "ev_any", "vxn"]


class HARRange:
    def __init__(self, exog: list[str] | None = None):
        self.exog = exog if exog is not None else HAR_EXOG
        self.cols: list[str] = []
        self.coef_: np.ndarray | None = None
        self.sigma2_: float = 0.0

    def _X(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.cols].to_numpy(float)
        return np.column_stack([np.ones(len(X)), X])

    def fit(self, df: pd.DataFrame, window_range: pd.Series) -> "HARRange":
        self.cols = HAR_BASE + [c for c in self.exog if c in df.columns and df[c].notna().any()]
        y = np.log(window_range.clip(lower=1.0)).to_numpy(float)
        X = self._X(df)
        ok = np.isfinite(X).all(1) & np.isfinite(y)
        self.coef_, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
        resid = y[ok] - X[ok] @ self.coef_
        self.sigma2_ = float(np.var(resid))
        return self

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        return self._X(df) @ self.coef_

    def predict_points(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(df) + 0.5 * self.sigma2_)

    def to_dict(self) -> dict:
        return {"cols": ["const"] + self.cols, "coef": self.coef_.tolist(), "sigma2": self.sigma2_}
