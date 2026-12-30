"""Robustness of the local detectors to noise-power uncertainty, with a blind classical baseline (CAV).

Every test vector is scaled by u dB, u ~ U(-rho, rho), under both hypotheses: the receiver normalises
with an estimated noise power that is wrong by up to rho dB. Two questions are answered:
  nominal    threshold calibrated without uncertainty (Pfa = 0.1) -> how far does the actual Pfa drift?
  matched    threshold calibrated on validation H0 data with the same uncertainty -> which Pd is left at
             an average Pfa of 0.1?
Detectors (`--seeds` seeds each): CNN and ADTL as trained in step 02; CNN and raw-I/Q LSTM trained here with
random +-2 dB gains (same augmentation, so the comparison isolates the architecture); energy detector; CAV.
rho = 3 dB lies outside the augmentation range and tests extrapolation.
--reuse loads the augmented models already in models/ instead of training them again, so that the score pool
used by the network simulations does not change.
Outputs: results/detectors/<ds>/robustness.csv, robustness_pfa.csv, robustness.png/.pdf, scores_CNN_aug.npz,
scores_CAV.npz, models/CNN_aug_s*.pt, models/LSTM_aug_s*.pt
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from adeco import plotting
from adeco.detectors import energy
from adeco.detectors.classical import cav_statistic
from adeco.detectors.models import FEATURES, ADTLNet, CNNNet, GainAug
from adeco.detectors.train import fit, predict, threshold_for_pfa, to_tensor
from adeco.utils import PROC_DIR, RESULTS_DIR, save_json, set_seed, torch_device

RHOS = [0.0, 0.5, 1.0, 2.0, 3.0]
PFA = 0.1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="RML2016.10a")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    dev = torch_device()
    out = RESULTS_DIR / "detectors" / a.dataset
    D = {k: v for k, v in np.load(PROC_DIR / f"{a.dataset}.npz").items()}
    tr, va, te = D["train"], D["val"], D["test"]
    y, snr, L = D["y"], D["snr"], D["x"].shape[1]
    xtr, ytr = to_tensor(D["x"][tr], dev), to_tensor(y[tr], dev)
    xva, yva = to_tensor(D["x"][va], dev), to_tensor(y[va], dev)

    mask = np.array(json.loads((out / "config.json").read_text())["mask"])
    iq = np.array([f in ("I", "Q") for f in FEATURES])

    def saved(make, tag):
        ms = []
        for q in range(a.seeds):
            f = out / "models" / f"{tag}_s{q}.pt"
            if not f.exists():
                raise SystemExit(f"{f} is missing: run step 02 with --seeds {a.seeds}")
            m = make().to(dev)
            m.load_state_dict(torch.load(f, map_location=dev, weights_only=True))
            ms.append(m)
        return ms

    def augmented(make, tag):
        ms = []
        for q in range(a.seeds):
            f = out / "models" / f"{tag}_s{q}.pt"
            set_seed(q)
            net = make().to(dev)
            if a.reuse and f.exists():
                net.load_state_dict(torch.load(f, map_location=dev, weights_only=True))
                print(f"{tag} seed {q}: reused", flush=True)
            else:
                if hasattr(net, "features"):
                    net.features.fit(xtr)
                h, be, secs = fit(GainAug(net), xtr, ytr, xva, yva, epochs=a.epochs, seed=q, verbose=False)
                torch.save(net.state_dict(), f)
                print(f"{tag} seed {q}: best epoch {be}, {sum(e['rollback'] for e in h)} rollbacks, {secs:.0f} s", flush=True)
            ms.append(net)
        return ms

    nets = {"CNN": saved(CNNNet, "CNN"), "CNN + gain aug.": augmented(CNNNet, "CNN_aug"),
            "ADTL (LSTM)": saved(lambda: ADTLNet(mask), "ADTL_LSTM"),
            "LSTM raw IQ + gain aug.": augmented(lambda: ADTLNet(iq), "LSTM_aug")}

    def dl(net):
        return lambda x: predict(net, to_tensor(x.astype(np.float32), dev))
    dets = {**{n: [dl(m) for m in ms] for n, ms in nets.items()},
            "Energy detector": [energy.statistic], "CAV": [cav_statistic]}

    h0v, xte, yte, ste = D["x"][va][y[va] == 0], D["x"][te], y[te], snr[te]
    rows, pf = [], []
    for rho in RHOS:
        rng = np.random.default_rng(int(1000 * rho) + 7)
        gv = 10 ** (rng.uniform(-rho, rho, len(h0v)) / 20)[:, None, None]
        gt = 10 ** (rng.uniform(-rho, rho, len(xte)) / 20)[:, None, None]
        for name, fs in dets.items():
            for s, f in enumerate(fs):
                st = f(xte * gt)
                thr_n, thr_m = threshold_for_pfa(f(h0v), PFA), threshold_for_pfa(f(h0v * gv), PFA)
                pf.append({"rho_db": rho, "detector": name, "seed": s, "pfa_nominal_threshold": np.mean(st[yte == 0] > thr_n),
                           "pfa_matched_threshold": np.mean(st[yte == 0] > thr_m)})
                for v in np.unique(ste[yte == 1]):
                    k = (yte == 1) & (ste == v)
                    rows.append({"rho_db": rho, "detector": name, "seed": s, "snr": v, "pd_matched": np.mean(st[k] > thr_m)})
    R, P = pd.DataFrame(rows), pd.DataFrame(pf)
    R.to_csv(out / "robustness.csv", index=False)
    P.to_csv(out / "robustness_pfa.csv", index=False)
    print("\nPd at average Pfa = 0.1 (threshold matched to the uncertainty)")
    print(R[R.snr.isin([-14, -10, -6, -2])].pivot_table(index=["rho_db", "detector"], columns="snr", values="pd_matched").round(3).to_string())
    print("\nactual Pfa with the nominal threshold")
    print(P.pivot_table(index="detector", columns="rho_db", values="pfa_nominal_threshold").round(3).to_string())

    def save_scores(fn, f):
        sv, s_te = f(D["x"][va]), f(xte)
        np.savez(out / f"scores_{fn}.npz", h0_val=sv[y[va] == 0], h0_test=s_te[yte == 0], h1_test=s_te[yte == 1],
                 snr_h1=ste[yte == 1], mod_h1=D["mod"][te][yte == 1], L=L)
    save_scores("CAV", cav_statistic)
    save_scores("CNN_aug", dl(nets["CNN + gain aug."][0]))
    save_json(vars(a), out / "robustness_config.json")

    make_figure(R, a.dataset)


def make_figure(R, ds):
    """Pd vs SNR at 0, +-1 and +-2 dB noise uncertainty (page wide), from robustness.csv."""
    plotting.setup()
    show = [r for r in RHOS if r in (0.0, 1.0, 2.0)]
    fig, axes = plotting.subplots(1, len(show), height=2.45, sharey=True)
    for k, (ax, rho) in enumerate(zip(axes, show)):
        for name in R.detector.unique():
            g = R[(R.rho_db == rho) & (R.detector == name)].groupby("snr").pd_matched.mean()
            ax.plot(g.index, g.values, label=name, markevery=2, **plotting.style(name))
        ax.set_title(f"({chr(97 + k)}) " + (f"noise uncertainty ±{rho:g} dB" if rho else "no noise uncertainty"), loc="left")
        ax.set_xlabel("SNR (dB)")
    axes[0].set_ylabel("Pd at average Pfa = 0.1"); axes[0].set_ylim(0, 1.02)
    h, lb = axes[0].get_legend_handles_labels()
    plotting.top_legend(fig, h, lb, ncol=3)
    plotting.save(fig, "robustness", subdir=f"detectors/{ds}")


if __name__ == "__main__":
    main()
