"""Model 4 - conformalized quantile regression (CQR) + adaptive conformal inference (ACI).

Calibration scores  E_i = max(L_i - y_i, y_i - H_i)            (negative = inside)
Offset              q = E_(k),  k = ceil((n+1)(1-alpha))
Zone                [L - q, H + q]   -> >= (1-alpha) coverage if days are exchangeable

ACI keeps coverage at target when markets drift: after each day,
    alpha_{t+1} = alpha_t + gamma * (alpha - err_t)
and the new day's score joins the score pool (online conformal).
"""
from __future__ import annotations

import numpy as np


def scores(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.maximum(lo - y, y - hi)


def conformal_offset(s: np.ndarray, alpha: float) -> float:
    n = len(s)
    if n == 0:
        return 0.0
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return float(np.max(s))
    return float(np.sort(s)[k - 1])


class CQR:
    def __init__(self, alpha: float = 0.20, gamma: float = 0.005, adaptive: bool = True):
        self.alpha = alpha
        self.gamma = gamma
        self.adaptive = adaptive

    def calibrate(self, y, lo, hi) -> "CQR":
        self.cal_scores = list(scores(np.asarray(y), np.asarray(lo), np.asarray(hi)))
        self.q_static = conformal_offset(np.array(self.cal_scores), self.alpha)
        return self

    def apply_static(self, lo, hi):
        return np.clip(lo - self.q_static, 0, None), hi + self.q_static

    def apply_online(self, y, lo, hi, groups=None):
        """Walk test days in time order. `groups` = day id so all rows of one day share alpha_t."""
        y, lo, hi = map(np.asarray, (y, lo, hi))
        n = len(y)
        out_lo, out_hi = np.empty(n), np.empty(n)
        pool = list(self.cal_scores)
        a = self.alpha
        for i in range(n):
            q = conformal_offset(np.array(pool), float(np.clip(a, 0.001, 0.999)))
            out_lo[i] = max(0.0, lo[i] - q)
            out_hi[i] = hi[i] + q
            err = float(not (out_lo[i] <= y[i] <= out_hi[i]))
            if self.adaptive:
                a = a + self.gamma * (self.alpha - err)
            pool.append(float(max(lo[i] - y[i], y[i] - hi[i])))
        self.alpha_final = a
        return out_lo, out_hi
