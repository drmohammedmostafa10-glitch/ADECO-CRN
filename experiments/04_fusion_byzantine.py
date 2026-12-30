"""Fusion rules under Byzantine attacks.

Setting: one licensed channel, N = 20 mobile-free SUs at random positions (mean SNR from path loss
and shadowing, Rayleigh fading per slot), Markov PU activity, local detector = CNN operating curve
(or the energy detector) at Pfa = 0.1. Every slot all SUs sense and report one bit.
Attacks: random flipping (p = 0.5), always-busy, always-idle, intelligent opposite (knows the PU
state), on-off (honest 500 slots, then opposite 500 slots, ...). Malicious fraction 0-40 %.
Fusion rules: OR, AND, majority, Chair-Varshney with known reliabilities (no trust), trust-weighted
Chair-Varshney (proposed), DNN fusion (input: report, reliability and trust of each SU; 256-128
hidden ReLU, dropout 0.3; trained on separate topologies with random attacks).
When the fused decision is 'idle' an SU transmits and the ACK/NACK reveals the true state, which
feeds the trust model. Metrics after a 300-slot warm-up: accuracy, Pd, Pfa. 30 runs per point.
"""
import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from joblib import Parallel, delayed, parallel_config

from adeco import plotting
from adeco.fusion.episode import ATTACKS, FRACS, PFA, RULES, episode
from adeco.sim.detector_model import load_detectors
from adeco.sim.online import state_dict_to_numpy
from adeco.stats import mean_ci
from adeco.utils import RESULTS_DIR, ensure_dirs, n_workers, save_json


class FusionDNN(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * n, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 128),
                                 nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_dnn(det, n_su, band, n_topo=160, T=2000, seed=0):
    rng = np.random.default_rng(seed)
    jobs = [(900_000 + k, str(rng.choice(["none"] + ATTACKS)), float(rng.choice(FRACS))) for k in range(n_topo)]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        res = Parallel(n_jobs=n_workers(-2, 200, len(jobs)))(
            delayed(episode)(s, det, n_su, T, a if f > 0 else "none", f, None, True, band) for s, a, f in jobs)
    # validation = whole held-out topologies (10 %), so early stopping is not driven by slots of
    # topologies that are also in the training set
    X = np.concatenate([r[0] for r in res]); Y = np.concatenate([r[1] for r in res])
    topo = np.concatenate([np.full(len(r[1]), k) for k, r in enumerate(res)])
    va_topo = rng.permutation(len(res))[:max(1, len(res) // 10)]
    is_va = np.isin(topo, va_topo)
    torch.manual_seed(seed)
    model = FusionDNN(n_su)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    Xt, Yt = torch.tensor(X), torch.tensor(Y)
    va, tr = torch.as_tensor(np.flatnonzero(is_va)), torch.as_tensor(np.flatnonzero(~is_va))
    best, best_state = np.inf, None
    for ep in range(50):
        model.train()
        p = tr[torch.randperm(len(tr))]
        for k in range(0, len(p), 32):
            idx = p[k:k + 32]
            loss = lossf(model(Xt[idx]), Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xt[va]), Yt[va]).item()
            acc = ((model(Xt[va]) > 0).float() == Yt[va]).float().mean().item()
        print(f"  DNN fusion ep {ep + 1} val loss {vl:.4f} acc {acc:.4f}", flush=True)
        if vl < best - 1e-4:
            best, best_state, bad = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 5:
                break
    model.load_state_dict(best_state)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="RML2016.10a")
    ap.add_argument("--detector", default="CNN", choices=["CNN", "DL", "ED"])
    ap.add_argument("--n-su", type=int, default=20)
    ap.add_argument("--slots", type=int, default=3000)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--bands", default="700/10,2400/20,3500/40",
                    help="carrier/bandwidth in MHz; low to high means easy to hard (median SU SNR +4/-10/-16 dB)")
    a = ap.parse_args()
    out = RESULTS_DIR / "fusion" / f"{a.dataset}_{a.detector}"
    ensure_dirs(out)
    dets = load_detectors(RESULTS_DIR / "detectors" / a.dataset, PFA)
    det = dets.get(a.detector, dets["ED"])
    print(f"local detector: {det.name}")
    bands = [tuple(float(v) for v in b.split("/")) for b in a.bands.split(",")]

    rows = []
    for band in bands:
        name = f"{band[0]:g} MHz / {band[1]:g} MHz"
        t0 = time.time()
        print(f"\n== band {name}", flush=True)
        model = train_dnn(det, a.n_su, band)
        torch.save(model.state_dict(), out / f"fusion_dnn_{band[0]:g}.pt")
        st = state_dict_to_numpy(model.state_dict())
        print(f"DNN trained ({time.time() - t0:.0f} s)", flush=True)
        jobs = [(r, att, f) for att in ATTACKS for f in FRACS for r in range(a.runs)]
        with parallel_config(backend="loky", inner_max_num_threads=1):
            res = Parallel(n_jobs=n_workers(-2, 200, len(jobs)), verbose=2)(
                delayed(episode)(r, det, a.n_su, a.slots, att, f, st, False, band) for r, att, f in jobs)
        rows += [{"band": name, **row} for rr in res for row in rr]
    raw = pd.DataFrame(rows)
    raw.to_csv(out / "raw.csv", index=False)
    summ = []
    for (band, att, f, rule), g in raw.groupby(["band", "attack", "frac", "rule"], sort=False):
        row = {"band": band, "attack": att, "frac": f, "rule": rule}
        for m in ["accuracy", "pd", "pfa", "trust_mal", "trust_honest"]:
            row[m], row[m + "_ci95"] = mean_ci(g[m])
        row["accuracy_min_run"] = g.accuracy.min()
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "summary.csv", index=False)
    print(summ.pivot_table(index=["band", "attack", "frac"], columns="rule", values="accuracy").round(3).to_string())
    save_json(vars(a), out / "config.json")

    make_figure(summ, f"fusion/{a.dataset}_{a.detector}")


def make_figure(summ, sub):
    """Fusion accuracy vs malicious fraction: rows = bands, columns = attacks (page wide), from summary.csv."""
    plotting.setup()
    names = list(summ.band.unique())
    attacks = [t for t in ATTACKS if t in set(summ.attack)]
    fig, axes = plotting.subplots(len(names), len(attacks), height=1.45 * len(names) + 0.75,
                                  sharey=True, sharex=True, squeeze=False)
    for i, bn in enumerate(names):
        for j, (ax, att) in enumerate(zip(axes[i], attacks)):
            for rule in RULES:
                g = summ[(summ.band == bn) & (summ.attack == att) & (summ.rule == rule)].sort_values("frac")
                ax.errorbar(g.frac * 100, g.accuracy, yerr=g.accuracy_ci95, label=rule, markersize=3.4,
                            **plotting.style(rule))
            if i == 0:
                ax.set_title(f"({chr(97 + j)}) {att.replace('_', '-')}", loc="left")
            if i == len(names) - 1:
                ax.set_xlabel("Malicious SUs (%)")
            ax.set_xticks([0, 20, 40])
        fc, bw = bn.split(" / ")
        axes[i, 0].set_ylabel(f"{fc}, {bw}\nfusion accuracy")
    h, lb = axes[0, 0].get_legend_handles_labels()
    plotting.top_legend(fig, h, lb, ncol=4)
    plotting.save(fig, "byzantine_accuracy", subdir=sub)


if __name__ == "__main__":
    main()
