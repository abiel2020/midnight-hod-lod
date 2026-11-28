"""Model 6 - Gaussian hidden Markov regime model (calm / normal / volatile).

Fitted with Baum-Welch on training sessions only. Probabilities are produced with the
FORWARD filter (past data only) - hmmlearn's predict_proba uses forward-backward
smoothing, which would leak future sessions into today's features.

    alpha_t(j) ∝ [sum_i alpha_{t-1}(i) A_ij] * N(o_t; mu_j, Sigma_j)

For day d we use the one-step-ahead state probability  alpha_{d-1} @ A.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal


def _obs(sess_series: pd.DataFrame) -> pd.DataFrame:
    return sess_series[["log_range", "abs_ret"]].assign(abs_ret=lambda d: np.log(d["abs_ret"] + 1e-5))


class RegimeHMM:
    def __init__(self, n_states: int = 3, seed: int = 7):
        self.n = n_states
        self.seed = seed

    def fit(self, sess_series: pd.DataFrame) -> "RegimeHMM":
        from hmmlearn.hmm import GaussianHMM

        O = _obs(sess_series).dropna()
        self.mu_, self.sd_ = O.mean(), O.std()
        Z = ((O - self.mu_) / self.sd_).to_numpy()
        m = GaussianHMM(n_components=self.n, covariance_type="full", n_iter=200,
                        random_state=self.seed).fit(Z)
        order = np.argsort(m.means_[:, 0])  # calm -> volatile by mean log range
        self.means = m.means_[order]
        self.covs = m.covars_[order]
        self.A = m.transmat_[np.ix_(order, order)]
        self.pi = m.startprob_[order]
        return self

    def filter_next(self, sess_series: pd.DataFrame) -> pd.DataFrame:
        """Row for session s = P(state at the NEXT session | obs up to s)."""
        O = _obs(sess_series)
        Z = ((O - self.mu_) / self.sd_).to_numpy()
        logB = np.column_stack([multivariate_normal(self.means[j], self.covs[j], allow_singular=True).logpdf(
            np.nan_to_num(Z)) for j in range(self.n)])
        alpha = self.pi.copy()
        out = np.zeros((len(Z), self.n))
        for t in range(len(Z)):
            if np.isfinite(Z[t]).all():
                b = np.exp(logB[t] - logB[t].max())
                alpha = alpha * b
                alpha = alpha / alpha.sum()
            out[t] = alpha @ self.A
            alpha = out[t]
        return pd.DataFrame(out, index=sess_series.index, columns=[f"hmm_p{j}" for j in range(self.n)])
