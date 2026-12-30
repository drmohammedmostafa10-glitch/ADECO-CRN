"""Energy detector on noise-normalised samples (noise power = 1 under H0).

Test statistic T = (1/L) * sum |x_t|^2.  Under H0, L*T ~ Gamma(L, 1)  ->  T ~ Gamma(L, 1/L).
Under H1 with a Gaussian-like PU signal at SNR g: T ~ (1+g) * Gamma(L, 1/L).
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def statistic(x: np.ndarray) -> np.ndarray:
    """x: (n, L, 2) float -> (n,) mean power."""
    return np.mean(x[..., 0].astype(np.float64) ** 2 + x[..., 1].astype(np.float64) ** 2, axis=1)


def threshold(pfa: float, L: int) -> float:
    return float(stats.gamma.ppf(1 - pfa, a=L, scale=1.0 / L))


def pd_analytic(snr_db, pfa: float, L: int):
    g = 10 ** (np.asarray(snr_db, float) / 10)
    lam = threshold(pfa, L)
    return stats.gamma.sf(lam / (1 + g), a=L, scale=1.0 / L)
