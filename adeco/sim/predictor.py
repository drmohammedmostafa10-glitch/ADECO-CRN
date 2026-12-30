"""PU-activity prediction from noisy, partially observed fused decisions.

LSTM predictor (ADECO-CRN): input per slot [observation in {0, 1} or 0.5 if unobserved, observed
flag]; LSTM(32) -> Linear -> sigmoid gives P(busy in the next slot). It is trained on simulated
occupancy sequences of all patterns and activity levels, with observation errors of 0-15 % and
0-50 % missing observations, so it learns to filter as well as to predict.

Baselines
    duty     running estimate of the channel duty cycle (no temporal model)
    markov   online two-state Markov chain estimate: P(busy_t+1 | last observation)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .online import OnlineDuty, OnlineLSTM, OnlineMarkov  # noqa: F401  (torch-free, re-exported)
from .pu import simulate_sequences


class LSTMPredictor(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(2, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, state=None):
        h, state = self.lstm(x, state)
        return self.out(h).squeeze(-1), state


def make_training_data(n_seq, length, rng):
    truth = simulate_sequences(n_seq, length + 1, rng)
    err = rng.uniform(0, 0.15, (n_seq, 1))
    miss = rng.uniform(0, 0.5, (n_seq, 1))
    obs = truth[:, :-1] ^ (rng.random((n_seq, length)) < err)
    seen = rng.random((n_seq, length)) >= miss
    x = np.stack([np.where(seen, obs.astype(float), 0.5), seen.astype(float)], -1).astype(np.float32)
    y = truth[:, 1:].astype(np.float32)
    return x, y


def train_predictor(seed=0, n_seq=6000, length=400, epochs=15, device="cpu", verbose=True):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x, y = make_training_data(n_seq, length, rng)
    xv, yv = make_training_data(800, length, np.random.default_rng(seed + 1))
    model = LSTMPredictor().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    lossf = nn.BCEWithLogitsLoss()
    X, Y = torch.tensor(x, device=device), torch.tensor(y, device=device)
    XV, YV = torch.tensor(xv, device=device), torch.tensor(yv, device=device)
    hist, best, best_state = [], np.inf, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), device=device)
        for k in range(0, len(X), 128):
            idx = perm[k:k + 128]
            loss = lossf(model(X[idx])[0][:, 20:], Y[idx][:, 20:])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            lv = model(XV)[0][:, 20:]
            vloss = lossf(lv, YV[:, 20:]).item()
            acc = ((lv > 0).float() == YV[:, 20:]).float().mean().item()
        hist.append({"epoch": ep + 1, "val_loss": vloss, "val_acc": acc})
        if vloss < best:
            best, best_state = vloss, {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"  predictor ep {ep + 1} val loss {vloss:.4f} acc {acc:.4f}", flush=True)
    model.load_state_dict(best_state)
    return model.cpu(), hist
