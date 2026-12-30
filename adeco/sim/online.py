"""Torch-free online inference used inside simulation worker processes.

Importing torch costs ~0.9 GB of committed memory per process on Windows (CUDA DLLs), which limits how
many simulations can run in parallel. The networks used at run time are tiny (LSTM 2->32->1 and an MLP
13->64->64->9), so they are evaluated here in numpy from weights exported by `export_weights`.
Numerical equivalence with the torch modules is checked in `tests/test_online.py`.

Predictors (one probability per channel that the PU is busy in the next slot)
    OnlineLSTM    trained LSTM, stateful, one step per slot
    OnlineMarkov  two-state Markov chain estimated online from the observed transitions
    OnlineDuty    running duty-cycle estimate (no temporal model)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def load_weights(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].astype(np.float64) for k in z.files}


def export_weights(pt_path: Path, npz_path: Path | None = None) -> Path:
    """Write the tensors of a torch state_dict (.pt) to .npz. Imports torch, so call it in the parent."""
    import torch

    npz_path = npz_path or pt_path.with_suffix(".npz")
    sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    np.savez(npz_path, **{k: v.detach().cpu().numpy() for k, v in sd.items()})
    return npz_path


def ensure_exported(models_dir: Path, names=("pu_predictor", "dqn")):
    """Export every <name>.pt in models_dir whose .npz is missing or older than the .pt."""
    for n in names:
        pt, npz = Path(models_dir) / f"{n}.pt", Path(models_dir) / f"{n}.npz"
        if pt.exists() and (not npz.exists() or npz.stat().st_mtime < pt.stat().st_mtime):
            export_weights(pt, npz)


def state_dict_to_numpy(sd) -> dict:
    return {k: v.detach().cpu().numpy().astype(np.float64) for k, v in sd.items()}


class MLP:
    """nn.Sequential of Linear layers with ReLU in between (Dropout layers are inactive at inference).
    The Linear layers are found from the state-dict keys `net.<i>.weight`."""

    def __init__(self, w: dict, prefix: str = "net"):
        idx = sorted(int(k.split(".")[1]) for k in w if k.startswith(prefix + ".") and k.endswith(".weight"))
        self.layers = [(w[f"{prefix}.{i}.weight"], w[f"{prefix}.{i}.bias"]) for i in idx]

    def __call__(self, x):
        h = np.asarray(x, np.float64)
        for j, (W, b) in enumerate(self.layers):
            h = h @ W.T + b
            if j < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return h


class MLPPolicy(MLP):
    """Greedy (epsilon-greedy) policy of a QNet: Linear-ReLU-Linear-ReLU-Linear."""

    def q(self, s):
        return self(s)

    def act(self, s, eps=0.0, rng=None):
        if eps > 0 and rng is not None and rng.random() < eps:
            return int(rng.integers(self.layers[-1][1].shape[0]))
        return int(np.argmax(self.q(s)))


class OnlineLSTM:
    """Stateful per-channel inference of LSTMPredictor (torch gate order i, f, g, o)."""

    def __init__(self, weights, n_ch):
        if hasattr(weights, "state_dict"):  # a torch module was passed (training/evaluation scripts)
            weights = state_dict_to_numpy(weights.state_dict())
        self.Wi, self.Wh = weights["lstm.weight_ih_l0"], weights["lstm.weight_hh_l0"]
        self.b = weights["lstm.bias_ih_l0"] + weights["lstm.bias_hh_l0"]
        self.Wo, self.bo = weights["out.weight"][0], weights["out.bias"][0]
        H = self.Wh.shape[1]
        self.h = np.zeros((n_ch, H))
        self.c = np.zeros((n_ch, H))
        self.p = np.full(n_ch, 0.5)

    def step(self, obs, seen):
        x = np.stack([np.where(seen, obs, 0.5), seen.astype(np.float64)], -1)
        z = x @ self.Wi.T + self.h @ self.Wh.T + self.b
        H = self.h.shape[1]
        i, f = _sigmoid(z[:, :H]), _sigmoid(z[:, H:2 * H])
        g, o = np.tanh(z[:, 2 * H:3 * H]), _sigmoid(z[:, 3 * H:])
        self.c = f * self.c + i * g
        self.h = o * np.tanh(self.c)
        self.p = _sigmoid(self.h @ self.Wo + self.bo)
        return self.p


class OnlineMarkov:
    """Counts transitions between consecutive observed states (Laplace-smoothed)."""

    def __init__(self, n_ch):
        self.c = np.ones((n_ch, 2, 2))
        self.last = np.full(n_ch, -1)
        self.p = np.full(n_ch, 0.5)

    def step(self, obs, seen):
        o = obs.astype(int)
        ok = seen & (self.last >= 0)
        idx = np.flatnonzero(ok)
        self.c[idx, self.last[idx], o[idx]] += 1
        self.last = np.where(seen, o, self.last)
        pb = self.c[:, :, 1] / self.c.sum(-1)
        self.p = np.where(self.last >= 0, pb[np.arange(len(o)), np.maximum(self.last, 0)], 0.5)
        return self.p


class OnlineDuty:
    def __init__(self, n_ch):
        self.n = np.ones(n_ch)
        self.b = np.full(n_ch, 0.5)
        self.p = np.full(n_ch, 0.5)

    def step(self, obs, seen):
        self.n += seen
        self.b += obs * seen
        self.p = self.b / self.n
        return self.p
