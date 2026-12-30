"""Covariance-absolute-value (CAV) detector, a blind classical baseline (Zeng and Liang, IEEE Trans. Veh.
Technol. 58(4), 2009). T = T1 / T2 with T1 the sum of |entries| of the K x K sample covariance matrix and
T2 the sum of its diagonal; computed from the sample autocorrelations:
    T = 1 + 2 * sum_{k=1..K-1} (1 - k/K) |r(k)| / r(0).
It is scale invariant, so it needs no knowledge of the noise power, and it exploits the correlation of an
oversampled PU signal, which the energy detector ignores."""
from __future__ import annotations

import numpy as np


def cav_statistic(x: np.ndarray, K: int = 8) -> np.ndarray:
    """x: (n, L, 2) I/Q -> (n,) statistic."""
    z = x[..., 0].astype(np.float64) + 1j * x[..., 1].astype(np.float64)
    L = z.shape[1]
    r0 = np.mean(np.abs(z) ** 2, axis=1)
    t = np.ones(len(z))
    for k in range(1, K):
        rk = np.abs(np.sum(z[:, k:] * np.conj(z[:, :-k]), axis=1)) / L
        t += 2 * (1 - k / K) * rk / np.maximum(r0, 1e-12)
    return t
