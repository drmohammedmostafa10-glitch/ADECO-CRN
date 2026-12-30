"""Experience collection for DQN training, run in torch-free worker processes.

Each worker simulates one randomised episode with the current (epsilon-greedy) policy, evaluated in
numpy from the exported Q-network weights, and returns its transitions to the learner process.
"""
from __future__ import annotations

import numpy as np

from ..sim.detector_model import load_detectors
from ..sim.online import MLPPolicy
from ..sim.pu import PATTERNS
from ..sim.simulator import ACTIONS, ADECO, SimConfig, Simulator


class Collector(MLPPolicy):
    """Policy plus a local transition store (exposes the `buf.add` interface the scheme uses)."""

    def __init__(self, q_weights):
        super().__init__(q_weights)
        self.buf = self
        self.data = []

    def add(self, s, a, r, s2):
        self.data.append((s, a, r, s2))


def random_conditions(rng, duration):
    return SimConfig(duration_s=duration, load_pps=float(rng.uniform(100, 1500)),
                     n_su=int(rng.choice([10, 20, 30, 40, 50])),
                     pu_activity=str(rng.choice(["low", "medium", "high"])),
                     pu_pattern=str(rng.choice(PATTERNS + ["mixed"])))


class _EvalPolicy(Collector):
    """Greedy DQN ('DRL'), 'random', or a constant (alpha, G) action; records the rewards."""

    def __init__(self, q_weights, policy, seed):
        super().__init__(q_weights)
        self.policy, self.rng = policy, np.random.default_rng(seed)

    def act(self, s, eps=0.0, rng=None):
        if self.policy == "DRL":
            return super().act(s)
        return int(self.rng.integers(len(ACTIONS))) if self.policy == "random" else ACTIONS.index(self.policy)


def evaluate(seed, policy, q_weights, pred_weights, det_dir, duration):
    """One held-out condition (seeds and topologies disjoint from training) under a given policy."""
    cfg = random_conditions(np.random.default_rng(seed), duration)
    pol = _EvalPolicy(q_weights, policy, seed)
    dets = load_detectors(det_dir, cfg.local_pfa)
    m = Simulator(cfg, ADECO(drl=True, train=True, eps=0.0), seed=20_000_000 + seed, dets=dets,
                  ctx={"predictor": pred_weights, "dqn": pol}).run()
    name = policy if isinstance(policy, str) else f"alpha={policy[0]}, beta={1 / policy[1]:.2f}"
    return {"seed": seed, "policy": name, "reward": float(np.mean([d[2] for d in pol.data])),
            **{k: m[k] for k in ("power_net_mw", "pdr", "pu_interference", "energy_eff_bits_per_mj")}}


def episode(seed, q_weights, eps, pred_weights, det_dir, duration):
    rng = np.random.default_rng(seed)
    cfg = random_conditions(rng, duration)
    col = Collector(q_weights)
    sch = ADECO(drl=True, train=True, eps=eps)
    dets = load_detectors(det_dir, cfg.local_pfa)
    sim = Simulator(cfg, sch, seed=10_000_000 + seed, dets=dets, ctx={"predictor": pred_weights, "dqn": col})
    m = sim.run()
    rewards = [d[2] for d in col.data]
    return col.data, {"seed": seed, "load": cfg.load_pps, "n_su": cfg.n_su, "activity": cfg.pu_activity,
                      "pattern": cfg.pu_pattern,
                      "mean_reward": float(np.mean(rewards)) if rewards else np.nan,
                      "power_net_mw": m["power_net_mw"], "pdr": m["pdr"], "interference": m["pu_interference"]}
