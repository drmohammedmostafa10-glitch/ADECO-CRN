"""Deep Q-network used by ADECO-CRN to choose the sensing configuration (alpha, beta).

Double DQN with a target network, experience replay and epsilon-greedy exploration.
Q-network: state -> 64 ReLU -> 64 ReLU -> |A|.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn


class QNet(nn.Module):
    def __init__(self, n_state, n_action, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_state, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_action))

    def forward(self, x):
        return self.net(x)


class Replay:
    def __init__(self, cap, n_state):
        self.s = np.zeros((cap, n_state), np.float32)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.s2 = np.zeros((cap, n_state), np.float32)
        self.cap, self.n, self.i = cap, 0, 0

    def add(self, s, a, r, s2):
        self.s[self.i], self.a[self.i], self.r[self.i], self.s2[self.i] = s, a, r, s2
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, b, rng):
        j = rng.integers(0, self.n, b)
        return self.s[j], self.a[j], self.r[j], self.s2[j]


class DQNAgent:
    def __init__(self, n_state, n_action, gamma=0.9, lr=1e-3, buffer=100_000, batch=128,
                 target_every=250, seed=0):
        torch.manual_seed(seed)
        self.q = QNet(n_state, n_action)
        self.tq = copy.deepcopy(self.q)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buf = Replay(buffer, n_state)
        self.gamma, self.batch, self.target_every = gamma, batch, target_every
        self.n_action, self.steps = n_action, 0
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def act(self, s, eps=0.0, rng=None):
        rng = rng or self.rng
        if rng.random() < eps:
            return int(rng.integers(self.n_action))
        return int(self.q(torch.as_tensor(s, dtype=torch.float32)[None]).argmax(1).item())

    def learn(self, n_updates=1):
        if self.buf.n < self.batch:
            return None
        losses = []
        for _ in range(n_updates):
            s, a, r, s2 = (torch.as_tensor(v) for v in self.buf.sample(self.batch, self.rng))
            with torch.no_grad():
                a2 = self.q(s2).argmax(1, keepdim=True)
                y = r + self.gamma * self.tq(s2).gather(1, a2).squeeze(1)
            qsa = self.q(s).gather(1, a[:, None]).squeeze(1)
            loss = nn.functional.smooth_l1_loss(qsa, y)
            self.opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
            self.opt.step()
            self.steps += 1
            if self.steps % self.target_every == 0:
                self.tq.load_state_dict(self.q.state_dict())
            losses.append(loss.item())
        return float(np.mean(losses))
