"""Wrapper feature selection for ADTL with the multi-objective fitness of the paper (Eq. 11).

    Fitness = w1 * (1 - k/K) + w2 * Accuracy + w3 * (1 - Pfa)        (maximised)
    default weights w = (0.05, 0.75, 0.2): detection accuracy is the primary objective and the
    feature count acts as a tie-breaker (with w1 = 0.2 one feature outweighed 3 % accuracy).

k/K is the fraction of the K = 11 per-time-step features kept (a proxy for the computation, and
hence the energy, spent on feature extraction and on the LSTM input layer). Accuracy and Pfa
come from a fast proxy classifier (standardised logistic regression on per-feature summary
statistics), trained on a training subset and scored on a validation subset in the SNR range where
the choice matters (-16 to -2 dB by default).

Because K = 11, all 2^11 - 1 = 2047 subsets can be evaluated exhaustively, which gives the true
optimum against which every metaheuristic is measured.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..detectors.models import FEATURES, feature_bank

N_FEAT = len(FEATURES)
STATS = ["mean", "std", "skew", "kurt", "max", "min"]


@torch.no_grad()
def summary_stats(x: np.ndarray, device="cpu", batch: int = 8192) -> np.ndarray:
    """(n, L, 2) -> (n, 11, 6) summary statistics of every feature sequence."""
    out = []
    for k in range(0, len(x), batch):
        f = feature_bank(torch.as_tensor(x[k:k + batch], device=device).float())  # B, L, F
        mu = f.mean(1)
        sd = f.std(1) + 1e-9
        z = (f - mu[:, None]) / sd[:, None]
        out.append(torch.stack([mu, sd, (z ** 3).mean(1), (z ** 4).mean(1), f.amax(1), f.amin(1)],
                               dim=-1).cpu().numpy())
    return np.concatenate(out)


class FSProblem:
    def __init__(self, S_tr, y_tr, S_va, y_va, weights=(0.05, 0.75, 0.2)):
        self.S_tr, self.y_tr, self.S_va, self.y_va = S_tr, y_tr, S_va, y_va
        self.w = weights
        self.cache: dict[int, dict] = {}
        self.n_calls = 0

    @staticmethod
    def code(mask) -> int:
        return int(sum(1 << i for i, m in enumerate(mask) if m))

    @staticmethod
    def decode(code: int) -> np.ndarray:
        return np.array([(code >> i) & 1 for i in range(N_FEAT)], bool)

    def _eval(self, code: int) -> dict:
        m = self.decode(code)
        Xtr = self.S_tr[:, m, :].reshape(len(self.S_tr), -1)
        Xva = self.S_va[:, m, :].reshape(len(self.S_va), -1)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
        clf.fit(Xtr, self.y_tr)
        pred = clf.predict(Xva)
        acc = float(np.mean(pred == self.y_va))
        pfa = float(np.mean(pred[self.y_va == 0] == 1))
        k = int(m.sum())
        fit = self.w[0] * (1 - k / N_FEAT) + self.w[1] * acc + self.w[2] * (1 - pfa)
        return {"code": code, "k": k, "acc": acc, "pfa": pfa, "fitness": fit}

    def evaluate(self, code: int) -> dict:
        self.n_calls += 1
        if code not in self.cache:
            self.cache[code] = self._eval(code)
        return self.cache[code]

    def exhaustive(self):
        # sequential on purpose: each fit takes ~0.1 s, and process pools combined with a CUDA
        # context and multi-threaded BLAS hung on Windows
        for c in range(1, 2 ** N_FEAT):
            if c not in self.cache:
                self.cache[c] = self._eval(c)
        return sorted(self.cache.values(), key=lambda r: -r["fitness"])

    # continuous objective for the optimisers: x in [-4, 4]^11, feature kept if x > 0
    def objective(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        out = np.empty(len(X))
        for i, x in enumerate(X):
            m = x > 0
            out[i] = 1.0 if not m.any() else -self.evaluate(self.code(m))["fitness"]
        return out
