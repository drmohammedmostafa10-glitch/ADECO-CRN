"""Primary-user activity models (per channel, slot-synchronous).

Patterns
    markov    two-state ON/OFF Markov chain, mean cycle 40 slots
    bursty    two-state Markov chain with long sojourns, mean cycle 400 slots
    fast      two-state Markov chain with short sojourns, mean cycle 4 slots (close to memoryless)
    periodic  deterministic ON/OFF period of 100-300 slots with timing jitter (+-2 slots/cycle)
    mixed     every channel draws one of the four patterns
Activity level sets the duty cycle (fraction of slots ON): low 0.2, medium 0.5, high 0.8, with a
per-channel spread of +-0.1.
"""
from __future__ import annotations

import numpy as np

DUTY = {"low": 0.2, "medium": 0.5, "high": 0.8}
CYCLE = {"markov": 40.0, "bursty": 400.0, "fast": 4.0}
PATTERNS = ["markov", "bursty", "fast", "periodic"]


class PUProcess:
    def __init__(self, n_ch, pattern="mixed", activity="medium", rng=None):
        self.rng = rng or np.random.default_rng()
        r = self.rng
        self.M = n_ch
        self.duty = np.clip(DUTY[activity] + r.uniform(-0.1, 0.1, n_ch), 0.05, 0.95)
        self.pattern = np.array([r.choice(PATTERNS) if pattern == "mixed" else pattern for _ in range(n_ch)])
        self.p_on_off = np.zeros(n_ch)
        self.p_off_on = np.zeros(n_ch)
        for c in range(n_ch):
            if self.pattern[c] in CYCLE:
                cyc = CYCLE[self.pattern[c]] * r.uniform(0.7, 1.3)
                t_on, t_off = max(cyc * self.duty[c], 1.0), max(cyc * (1 - self.duty[c]), 1.0)
                self.p_on_off[c], self.p_off_on[c] = 1 / t_on, 1 / t_off
        self.period = r.integers(100, 301, n_ch)
        self.phase = r.uniform(0, 1, n_ch) * self.period
        self.state = r.random(n_ch) < self.duty
        self.t = 0

    def step(self):
        r = self.rng
        u = r.random(self.M)
        mk = self.pattern != "periodic"
        nxt = np.where(self.state, u >= self.p_on_off, u < self.p_off_on)
        self.phase = self.phase + 1 + np.where(~mk, r.integers(-2, 3, self.M) * (r.random(self.M) < 1 / 100), 0)
        per = (np.mod(self.phase, self.period) / self.period) < self.duty
        self.state = np.where(mk, nxt, per)
        self.t += 1
        return self.state.copy()


def simulate_sequences(n_seq, length, rng, pattern="mixed", activity=None):
    """Ground-truth occupancy sequences (n_seq, length) for predictor training."""
    out = np.zeros((n_seq, length), bool)
    acts = list(DUTY)
    for k in range(n_seq):
        p = PUProcess(1, pattern, activity or rng.choice(acts), rng)
        for t in range(length):
            out[k, t] = p.step()[0]
    return out
