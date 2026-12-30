"""Single-channel cooperative-sensing episode with Byzantine SUs (used by experiments/04).

Torch-free so that many episodes can run in parallel; the DNN fusion rule is evaluated in numpy from
the exported weights of FusionDNN (experiments/04_fusion_byzantine.py).
"""
from __future__ import annotations

import numpy as np

from ..sim.online import MLP
from ..sim.pu import PUProcess
from ..sim.simulator import Network, SimConfig
from .rules import (Trust, apply_attack, fuse_and, fuse_cv, fuse_majority, fuse_or, leave_one_out_reference,
                    llr_terms)

ATTACKS = ["random", "always_busy", "always_idle", "opposite", "on_off"]
FRACS = [0.0, 0.1, 0.2, 0.3, 0.4]
PROPOSED = "Trust-weighted (proposed)"
AGREE_ONLY = "Trust-weighted (agreement only)"
RULES = ["OR", "AND", "Majority", "Chair-Varshney", AGREE_ONLY, PROPOSED, "DNN fusion"]
PFA = 0.1


def features(rep, pd_est, tau):
    lb, _ = llr_terms(pd_est, PFA)
    return np.stack([2.0 * rep - 1.0, lb / 3.0, tau], axis=-1).reshape(-1)


def episode(seed, det, n_su, T, attack, frac, dnn_weights=None, collect=False, band=(700.0, 10.0)):
    """band = (carrier MHz, bandwidth MHz) of the single channel; it sets the SNR range of the SUs."""
    cfg = SimConfig(n_su=n_su, n_ch=1, speed_max=0.0, fc_mhz=(band[0],), bw_mhz=(band[1],))
    rng = np.random.default_rng(seed)
    net = Network(cfg, np.random.default_rng(seed + 11))
    pu = PUProcess(1, "markov", "medium", np.random.default_rng(seed + 12))
    mal = np.zeros(n_su, bool)
    mal[rng.permutation(n_su)[:int(round(frac * n_su))]] = True
    pd_est = det.mean_over_fading(net.snr_db, "rayleigh")  # (N, 1)
    trusts = {PROPOSED: Trust(n_su), AGREE_ONLY: Trust(n_su, consistency=False)}
    trust = trusts[PROPOSED]
    dnn = None
    if dnn_weights is not None:
        dnn = MLP(dnn_weights)
    stats = {r: np.zeros(4) for r in RULES}  # hit, busy, fa, idle
    X, Y = [], []
    for t in range(T):
        busy = pu.step()
        g = net.fading()
        p1 = np.where(busy[None, :], det(net.snr_db + 10 * np.log10(g)), PFA)
        local = (rng.random((n_su, 1)) < p1).astype(int)
        rep = apply_attack(local, busy, mal, attack, rng, slot=t)
        tau = trust.tau
        dec = {"OR": fuse_or(rep), "AND": fuse_and(rep), "Majority": fuse_majority(rep),
               "Chair-Varshney": fuse_cv(rep, pd_est, PFA)}
        fused = {}
        for name, tr in trusts.items():
            fused[name] = fuse_cv(rep, pd_est, PFA, tau=tr.tau, return_llr=True)
            dec[name] = fused[name][0]
        f = features(rep[:, 0], pd_est[:, 0], tau)
        if dnn is not None:
            dec["DNN fusion"] = np.array([dnn(f)[0] > 0])
        if collect and t >= 100:
            X.append(f); Y.append(busy[0])
        # trust update (each trust rule in its own loop): the ACK reveals the state when that rule
        # judged the channel idle and an SU used it; otherwise the other SUs' reports are the reference
        for name, tr in trusts.items():
            d, _, contrib = fused[name]
            ref, valid = leave_one_out_reference(contrib)
            if not d[0]:
                ref[:, 0] = busy[0]
                valid[:, 0] = True
            tr.observe_rates(rep, pd_est, PFA)
            tr.update(rep, ref, valid)
        if t >= 300:
            for r, d in dec.items():
                s = stats[r]
                s[0] += d[0] & busy[0]; s[1] += busy[0]; s[2] += d[0] & ~busy[0]; s[3] += ~busy[0]
    if collect:
        return np.array(X, np.float32), np.array(Y, np.float32)
    out = []
    for r, s in stats.items():
        if s[1] + s[3] == 0:
            continue
        tr = trusts.get(r, trust)
        out.append({"seed": seed, "attack": attack, "frac": frac, "rule": r,
                    "pd": s[0] / max(s[1], 1), "pfa": s[2] / max(s[3], 1),
                    "accuracy": (s[0] + s[3] - s[2]) / (s[1] + s[3]),
                    "trust_mal": float(tr.tau[mal].mean()) if mal.any() else np.nan,
                    "trust_honest": float(tr.tau[~mal].mean())})
    return out
