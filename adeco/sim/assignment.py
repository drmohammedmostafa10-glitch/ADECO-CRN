"""Sensing-group formation and channel-to-SU sensing assignment (ADECO-CRN phases 1-2).

Each SU i has, for channel c, a sensing information value
    K_ic = KL( Bern(Pd_ic) || Bern(Pfa) ),
the Kullback-Leibler divergence between its decision distributions under H1 and H0 (the error
exponent that its report adds to optimal Chair-Varshney fusion). Pd_ic is averaged over fading
for the SU's mean SNR on channel c.

Groups: the N SUs are split into G groups (beta = 1/G of the SUs sense in each slot, groups take
turns), balanced by a snake draft on each SU's mean information value.

Assignment inside a group: every SU senses k = max(1, round(alpha * M)) channels. The optimiser
searches a continuous priority matrix P (n x M) in [0, 1]; decoding keeps each SU's k highest-
priority channels. Objective (maximised)
    sum_c min(J_c, J_star) + 0.01 * sum_c J_c ,   J_c = sum_{i senses c} K_ic,
i.e. bring every channel to a target information level before adding redundancy.
"""
from __future__ import annotations

import numpy as np

from ..optim.algorithms import OPTIMIZERS


def kl_bern(pd, pfa):
    pd = np.clip(pd, 1e-6, 1 - 1e-6)
    return pd * np.log(pd / pfa) + (1 - pd) * np.log((1 - pd) / (1 - pfa))


def form_groups(quality: np.ndarray, G: int):
    order = np.argsort(-quality)
    groups = [[] for _ in range(G)]
    for r, i in enumerate(order):
        g = r % (2 * G)
        groups[g if g < G else 2 * G - 1 - g].append(i)
    return [np.array(sorted(g), int) for g in groups]


def _decode(P, k):
    """P (pop, n, M) -> boolean assignments with each SU's top-k channels."""
    idx = np.argsort(-P, axis=-1)[..., :k]
    A = np.zeros(P.shape, bool)
    np.put_along_axis(A, idx, True, axis=-1)
    return A


def coverage(A, K, J_star):
    J = (A * K).sum(-2)
    return np.minimum(J, J_star).sum(-1) + 0.01 * J.sum(-1)


def round_robin(n, M, k, offset=0):
    A = np.zeros((n, M), bool)
    for j in range(n):
        for r in range(k):
            A[j, (offset + j * k + r) % M] = True
    return A


def optimise_assignment(K: np.ndarray, k: int, method="HAP", J_star=4.0, max_fe=1500, pop=20, rng=None):
    n, M = K.shape
    if method == "round_robin" or n == 0:
        return round_robin(n, M, k)
    if method == "greedy":
        A = np.zeros((n, M), bool)
        for _ in range(k):
            for i in np.argsort(-K.max(1)):
                J = (A * K).sum(0)
                gain = np.minimum(J + K[i], J_star) - np.minimum(J, J_star) + 0.01 * K[i]
                gain[A[i]] = -np.inf
                A[i, np.argmax(gain)] = True
        return A
    rng = rng or np.random.default_rng()

    def obj(X):
        P = X.reshape(len(X), n, M)
        return -coverage(_decode(P, k), K[None], J_star)

    res = OPTIMIZERS[method](obj, n * M, 0.0, 1.0, max_fe, pop=pop, rng=rng)
    return _decode(res.x.reshape(1, n, M), k)[0]
