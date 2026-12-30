"""Transfer-learning evaluation of the deep detector.

Protocols (source and target never overlap)
    snr_up        source SNR -20..8 dB  -> target 10..18 dB  (no SNR overlap)
    snr_down      source SNR  0..18 dB  -> target -20..-2 dB (harder, more useful direction)
    modulation    source = seen modulations -> target = held-out modulations (analog and FSK)
For each target, only a fraction (1 %, 10 %) of the target training data is labelled.
Methods
    source only   source model applied to the target without adaptation
    scratch       same network trained on the labelled target data only
    fine-tune all source weights, all layers trained on target data (lr 1e-4)
    frozen        source weights, backbone (convolutions or LSTM) frozen, dense head trained
Backbone: the gain-augmented CNN of ADECO-CRN (default) or the original ADTL LSTM (--backbone lstm).
Adaptation criterion: MMD^2 (Gaussian kernel, median bandwidth) between source and target
embeddings, compared with the MMD^2 between two disjoint source samples.
Outputs: results/transfer/<dataset>/
"""
import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from adeco import plotting
from adeco.detectors.models import ADTLNet, CNNNet, GainAug
from adeco.detectors.train import fit, predict, to_tensor
from adeco.utils import PROC_DIR, RESULTS_DIR, ensure_dirs, save_json, set_seed, torch_device

HELD_OUT = {"AM-DSB", "AM-SSB", "WBFM", "GFSK", "CPFSK"}


def domains(D, protocol, rng):
    y, snr, mod = D["y"], D["snr"], D["mod"]
    names = [str(m) for m in D["mod_names"]]
    if protocol == "snr_up":
        src, tgt = snr <= 8, snr >= 10
    elif protocol == "snr_down":
        src, tgt = snr >= 0, snr <= -2
    else:
        held = np.array([names[m] in HELD_OUT if m >= 0 else False for m in mod])
        h0 = mod < 0
        coin = rng.random(len(mod)) < 0.5
        tgt = held | (h0 & coin)
        src = (~held & ~h0) | (h0 & ~coin)
    return src, tgt


def subset(idx, frac, y, rng):
    """Stratified (by class) random fraction of an index array."""
    out = []
    for c in (0, 1):
        z = idx[y[idx] == c]
        out.append(rng.choice(z, max(16, int(round(frac * len(z)))), replace=False))
    return np.sort(np.concatenate(out))


def mmd2(a, b, n=1500, rng=None):
    rng = rng or np.random.default_rng(0)
    a = a[rng.choice(len(a), min(n, len(a)), replace=False)]
    b = b[rng.choice(len(b), min(n, len(b)), replace=False)]
    z = torch.as_tensor(np.concatenate([a, b]), dtype=torch.float64)
    d2 = torch.cdist(z, z) ** 2
    bw = torch.median(d2[d2 > 0])
    K = torch.exp(-d2 / bw)
    na = len(a)
    return float(K[:na, :na].mean() + K[na:, na:].mean() - 2 * K[:na, na:].mean())


@torch.no_grad()
def embed(model, x, batch=4096):
    model.eval()
    return torch.cat([model.embed(x[k:k + batch]).float().cpu() for k in range(0, len(x), batch)]).numpy()


def evaluate(model, x_te, y_te, x_va_h0):
    s = predict(model, x_te)
    thr = np.quantile(predict(model, x_va_h0), 0.9, method="higher")
    return {"auc": float(roc_auc_score(y_te, s)), "acc": float(np.mean((s > 0) == (y_te > 0.5))),
            "pd@pfa0.1": float(np.mean(s[y_te == 1] > thr)), "pfa_actual": float(np.mean(s[y_te == 0] > thr))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="RML2016.10a")
    ap.add_argument("--protocols", default="snr_up,snr_down,modulation")
    ap.add_argument("--fracs", default="0.01,0.1")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--backbone", default="cnn", choices=["cnn", "lstm"])
    a = ap.parse_args()
    dev = torch_device()
    sub = f"transfer/{a.dataset}" + ("" if a.backbone == "cnn" else "_lstm")
    out = RESULTS_DIR / sub
    ensure_dirs(out)
    D = {k: v for k, v in np.load(PROC_DIR / f"{a.dataset}.npz").items()}
    cfgp = RESULTS_DIR / "detectors" / a.dataset / "config.json"
    mask = np.array(json.loads(cfgp.read_text())["mask"]) if cfgp.exists() else np.ones(11, bool)
    make = (lambda: GainAug(CNNNet())) if a.backbone == "cnn" else (lambda: ADTLNet(mask))
    print(f"backbone: {a.backbone}")
    X = to_tensor(D["x"], dev)
    y = D["y"]
    tr_all, va_all, te_all = D["train"], D["val"], D["test"]
    rows, mmd_rows = [], []
    for proto in a.protocols.split(","):
        rng = np.random.default_rng(123)
        src, tgt = domains(D, proto, rng)
        s_tr, s_va = tr_all[src[tr_all]], va_all[src[va_all]]
        t_tr, t_va, t_te = tr_all[tgt[tr_all]], va_all[tgt[va_all]], te_all[tgt[te_all]]
        print(f"\n### {proto}: source train {len(s_tr)}, target train {len(t_tr)}, target test {len(t_te)}")
        yt = torch.as_tensor(y, device=dev)
        for seed in range(a.seeds):
            set_seed(seed)
            src_model = make().to(dev)
            if hasattr(src_model, "features"):
                src_model.features.fit(X[s_tr])
            t0 = time.time()
            hist, best_ep, secs = fit(src_model, X[s_tr], yt[s_tr], X[s_va], yt[s_va], epochs=a.epochs,
                                      seed=seed, verbose=False)
            print(f"  source model seed {seed}: {len(hist)} epochs, {secs:.0f} s")
            state = {k: v.clone() for k, v in src_model.state_dict().items()}
            # MMD between source / target embeddings and between two source halves
            # (random draws: the split indices are sorted by class and modulation)
            rd = np.random.default_rng(seed)
            es = embed(src_model, X[rd.choice(s_va, min(12000, len(s_va)), replace=False)])
            et = embed(src_model, X[rd.choice(t_va, min(6000, len(t_va)), replace=False)])
            half = len(es) // 2
            mmd_rows.append({"protocol": proto, "seed": seed, "mmd2_source_target": mmd2(es[:half], et),
                             "mmd2_source_source": mmd2(es[:half], es[half:])})
            x_te, y_te = X[t_te], y[t_te]
            x_va_h0 = X[t_va[y[t_va] == 0]]
            r0 = evaluate(src_model, x_te, y_te, x_va_h0)
            rows.append({"protocol": proto, "frac": 0.0, "method": "source only", "seed": seed,
                         "epochs": 0, "best_epoch": 0, "train_s": 0.0, **r0})
            for frac in [float(f) for f in a.fracs.split(",")]:
                rr = np.random.default_rng(1000 * seed + int(frac * 1000))
                ltr, lva = subset(t_tr, frac, y, rr), subset(t_va, frac, y, rr)
                for method in ["scratch", "fine-tune all", "frozen backbone"]:
                    set_seed(seed)
                    m = make().to(dev)
                    lr = 1e-3
                    if method == "scratch":
                        if hasattr(m, "features"):
                            m.features.fit(X[ltr])
                    else:
                        m.load_state_dict(state)
                        if method == "frozen backbone":
                            m.freeze_backbone(True)
                        else:
                            lr = 1e-4
                    h, be, secs = fit(m, X[ltr], yt[ltr], X[lva], yt[lva], epochs=a.epochs, lr=lr,
                                      batch=min(256, max(32, len(ltr) // 20)), seed=seed, verbose=False)
                    r = evaluate(m, x_te, y_te, x_va_h0)
                    rows.append({"protocol": proto, "frac": frac, "method": method, "seed": seed,
                                 "epochs": len(h), "best_epoch": be, "train_s": secs, **r})
                    print(f"    frac {frac:<5} {method:14s} auc {r['auc']:.4f} pd {r['pd@pfa0.1']:.3f} "
                          f"best epoch {be:2d} ({secs:.0f}s)", flush=True)
                    del m
            del src_model
            torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(out / "raw.csv", index=False)
        pd.DataFrame(mmd_rows).to_csv(out / "mmd.csv", index=False)

    R = pd.DataFrame(rows)
    summ = R.groupby(["protocol", "frac", "method"]).agg(
        auc=("auc", "mean"), auc_std=("auc", "std"), pd=("pd@pfa0.1", "mean"), pd_std=("pd@pfa0.1", "std"),
        acc=("acc", "mean"), best_epoch=("best_epoch", "mean"), train_s=("train_s", "mean")).reset_index()
    summ.to_csv(out / "summary.csv", index=False)
    print(summ.round(4).to_string())
    save_json(vars(a), out / "config.json")

    make_figure(summ, a.protocols.split(","), sub)


def make_figure(summ, protos, sub):
    """Target Pd per protocol and labelled fraction (page wide), from summary.csv."""
    plotting.setup()
    fig, axes = plotting.subplots(1, len(protos), height=2.4, sharey=True, squeeze=False)
    axes = axes[0]
    methods = ["scratch", "fine-tune all", "frozen backbone"]
    sty = {"scratch": "Energy detector", "fine-tune all": "ADTL (LSTM)", "frozen backbone": "CNN"}
    hatch = {"scratch": "", "fine-tune all": "///", "frozen backbone": "..."}
    for k, (ax, proto) in enumerate(zip(axes, protos)):
        s = summ[summ.protocol == proto]
        fr = sorted(s[s.frac > 0].frac.unique())
        x = np.arange(len(fr))
        for j, mth in enumerate(methods):
            g = s[s.method == mth].set_index("frac").loc[fr]
            ax.bar(x + (j - 1) * 0.26, g["pd"], 0.24, yerr=g["pd_std"], color=plotting.style(sty[mth])["color"],
                   hatch=hatch[mth], edgecolor="white", linewidth=0.5, ecolor=plotting.TEXT2, label=mth,
                   error_kw={"elinewidth": 0.6})
        so = s[s.method == "source only"]["pd"].mean()
        ax.axhline(so, color=plotting.TEXT2, linestyle=(0, (6, 4)), linewidth=0.9,
                   label="no adaptation (source model)")
        ax.set_xticks(x, [f"{f:.0%}" for f in fr]); ax.set_xlabel("Labelled target data")
        ax.set_title(f"({chr(97 + k)}) {proto.replace('_', ' ')}; no adaptation: {so:.2f}", loc="left")
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False); ax.set_axisbelow(True)
    axes[0].set_ylabel("Target Pd at Pfa = 0.1")
    h, lb = axes[0].get_legend_handles_labels()
    plotting.top_legend(fig, h, lb, ncol=4)
    plotting.save(fig, "transfer_pd", subdir=sub)


if __name__ == "__main__":
    main()
