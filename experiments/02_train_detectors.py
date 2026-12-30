"""AVOA-PSO feature selection + training/evaluation of ADTL, CNN and energy detectors.

Steps
  1. Feature selection (paper Eq. 11): exhaustive evaluation of all 2047 subsets (ground truth),
     then 30 runs of each optimiser (HAP, HAP-A, AVOA, PSO, GWO) with the same FE budget.
     The subset found by HAP (seed 0) is used for ADTL, as the pipeline prescribes.
  2. Train ADTL (selected features), ADTL with all 11 features (ablation) and the CNN baseline,
     several seeds each; energy detector needs no training.
  3. Test-set evaluation with thresholds calibrated on validation H0 scores: Pd at Pfa 1/5/10 %,
     AUC and accuracy per SNR; parameter count and inference time.
  4. Save score pools used by the fusion and network experiments.
Outputs: results/detectors/<dataset>/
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

from adeco import plotting
from adeco.detectors import energy
from adeco.detectors.models import FEATURES, ADTLNet, CNNNet, n_params
from adeco.detectors.train import collapsed, fit, label_entropy, per_snr_metrics, predict, roc_at_snr, to_tensor
from adeco.optim.algorithms import OPTIMIZERS
from adeco.optim.feature_selection import FSProblem, summary_stats
from adeco.utils import PROC_DIR, RESULTS_DIR, ensure_dirs, save_json, set_seed, torch_device

PFAS = (0.01, 0.05, 0.1)


def load(name):
    d = np.load(PROC_DIR / f"{name}.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


def feature_selection(D, out, dev, seed=0, n_tr=20000, n_va=10000, runs=30, fe=200):
    rng = np.random.default_rng(seed)
    lo, hi = -16, -2
    tr = D["train"][(D["snr"][D["train"]] >= lo) & (D["snr"][D["train"]] <= hi)]
    va = D["val"][(D["snr"][D["val"]] >= lo) & (D["snr"][D["val"]] <= hi)]
    tr = rng.choice(tr, min(n_tr, len(tr)), replace=False)
    va = rng.choice(va, min(n_va, len(va)), replace=False)
    S_tr = summary_stats(D["x"][tr], device=dev)
    S_va = summary_stats(D["x"][va], device=dev)
    prob = FSProblem(S_tr, D["y"][tr], S_va, D["y"][va])
    t0 = time.time()
    table = prob.exhaustive()
    print(f"exhaustive evaluation of {len(table)} subsets: {time.time() - t0:.0f} s")
    best = table[0]
    pd.DataFrame([{**r, "features": "+".join(np.array(FEATURES)[FSProblem.decode(r["code"])])}
                  for r in table]).to_csv(out / "feature_subsets_all.csv", index=False)

    rows = []
    for name in ["HAP", "HAP-A", "AVOA", "PSO", "GWO"]:
        for r in range(runs):
            prob.n_calls = 0
            res = OPTIMIZERS[name](prob.objective, len(FEATURES), -4.0, 4.0, fe, pop=10,
                                   rng=np.random.default_rng(1000 + r))
            code = FSProblem.code(res.x > 0)
            ev = prob.cache[code]
            rows.append({"algo": name, "run": r, "fitness": ev["fitness"], "k": ev["k"],
                         "acc": ev["acc"], "pfa": ev["pfa"], "gap_to_opt": best["fitness"] - ev["fitness"],
                         "found_optimum": code == best["code"], "code": code})
    fs = pd.DataFrame(rows)
    fs.to_csv(out / "feature_selection_optimizers.csv", index=False)
    summ = fs.groupby("algo").agg(mean_fitness=("fitness", "mean"), std_fitness=("fitness", "std"),
                                  mean_gap=("gap_to_opt", "mean"), success_rate=("found_optimum", "mean"),
                                  mean_k=("k", "mean"))
    summ.to_csv(out / "feature_selection_summary.csv")
    print(summ.round(4))
    chosen = int(fs[(fs.algo == "HAP") & (fs.run == 0)].code.iloc[0])
    info = {"global_optimum": {**best, "features": list(np.array(FEATURES)[FSProblem.decode(best["code"])])},
            "chosen_by_HAP_seed0": {**prob.cache[chosen],
                                    "features": list(np.array(FEATURES)[FSProblem.decode(chosen)])},
            "all_features": prob.cache[2 ** len(FEATURES) - 1]}
    save_json(info, out / "feature_selection.json")
    print("chosen:", info["chosen_by_HAP_seed0"]["features"], "| optimum:", info["global_optimum"]["features"])
    return FSProblem.decode(chosen)


@torch.no_grad()
def timing(model, x, dev):
    model.eval()
    xb = x[:1024]
    for _ in range(3):
        predict(model, xb)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        predict(model, xb)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (10 * len(xb)) * 1e6  # microseconds per vector (batched)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="RML2016.10a")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--ablation-seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--skip-fs", action="store_true", help="use all features (no selection)")
    ap.add_argument("--reuse-fs", action="store_true", help="take the subset from feature_selection.json")
    ap.add_argument("--reuse-models", action="store_true",
                    help="load saved models instead of training; only runs that collapsed to chance level without the "
                         "divergence guard are trained again (listed in collapsed_runs.csv)")
    a = ap.parse_args()
    dev = torch_device()
    out = RESULTS_DIR / "detectors" / a.dataset
    ensure_dirs(out / "models")
    D = load(a.dataset)
    L = D["x"].shape[1]
    print(f"{a.dataset}: x {D['x'].shape}, device {dev}")

    if a.skip_fs:
        mask = np.ones(len(FEATURES), bool)
    elif a.reuse_fs:
        chosen = json.loads((out / "feature_selection.json").read_text())["chosen_by_HAP_seed0"]["features"]
        mask = np.array([f in chosen for f in FEATURES])
        print("feature subset reused:", chosen)
    else:
        mask = feature_selection(D, out, dev)

    xtr, ytr = to_tensor(D["x"][D["train"]], dev), to_tensor(D["y"][D["train"]], dev)
    xva, yva = to_tensor(D["x"][D["val"]], dev), to_tensor(D["y"][D["val"]], dev)
    xte = to_tensor(D["x"][D["test"]], dev)
    yte, ste, mte = D["y"][D["test"]], D["snr"][D["test"]], D["mod"][D["test"]]
    yva_np = D["y"][D["val"]]

    iq = np.array([f in ("I", "Q") for f in FEATURES])
    det_specs = [("ADTL (LSTM)", lambda: ADTLNet(mask), a.seeds),
                 ("ADTL all features", lambda: ADTLNet(np.ones(len(FEATURES), bool)), a.ablation_seeds),
                 ("ADTL raw IQ", lambda: ADTLNet(iq), a.ablation_seeds),
                 ("CNN", lambda: CNNNet(), a.seeds)]
    metrics, hist_rows, cost, lost_runs = [], [], [], []
    old_h = pd.read_csv(out / "training_history.csv") if a.reuse_models else None
    old_c = pd.read_csv(out / "cost.csv") if a.reuse_models else None
    old_m = pd.read_csv(out / "metrics_per_snr_all_seeds.csv") if a.reuse_models else None
    base = label_entropy(yva_np)
    for name, make, nseeds in det_specs:
        if (name == "ADTL all features" and mask.all()) or (name == "ADTL raw IQ" and (mask == iq).all()):
            continue
        for seed in range(nseeds):
            set_seed(seed)
            model = make().to(dev)
            tag = name.replace(" ", "_").replace("(", "").replace(")", "")
            saved = out / "models" / f"{tag}_s{seed}.pt"
            reuse = False
            if a.reuse_models:
                h = old_h[(old_h.detector == name) & (old_h.seed == seed)]
                guarded = "rollback" in h and h.rollback.notna().all()
                ep = None if guarded else collapsed(h.val_loss.tolist(), base)
                reuse = saved.exists() and len(h) > 0 and ep is None
                if ep is not None:
                    g = old_m[(old_m.detector == name) & (old_m.seed == seed)].set_index("snr")["pd@pfa=0.1"]
                    lost_runs.append({"detector": name, "seed": seed, "epoch_of_collapse": ep + 1,
                                      "best_val_loss_before": h.val_loss.iloc[:ep].min(),
                                      "pd_-14dB_without_guard": g.loc[-14], "pd_-10dB_without_guard": g.loc[-10]})
            if not reuse and hasattr(model, "features"):
                model.features.fit(xtr)  # all training vectors: the split is sorted, a prefix is H1 only
            print(f"== {name} seed {seed} ({n_params(model):,} params)" + (" reused" if reuse else ""), flush=True)
            if reuse:
                model.load_state_dict(torch.load(saved, map_location=dev, weights_only=True))
                hist_rows += h.to_dict("records")
                cost += old_c[(old_c.detector == name) & (old_c.seed == seed)].to_dict("records")
            else:
                hist, best_ep, secs = fit(model, xtr, ytr, xva, yva, epochs=a.epochs, lr=a.lr,
                                          batch=a.batch, patience=a.patience, seed=seed)
                hist_rows += [{"detector": name, "seed": seed, **q} for q in hist]
                cost.append({"detector": name, "seed": seed, "params": n_params(model), "best_epoch": best_ep,
                             "epochs_run": len(hist), "train_time_s": secs, "rollbacks": sum(q["rollback"] for q in hist),
                             "us_per_vector_batched": timing(model, xte, dev)})
                torch.save(model.state_dict(), saved)
            s_va = predict(model, xva)
            s_te = predict(model, xte)
            rows, thr = per_snr_metrics(s_te, yte, ste, PFAS, h0_cal=s_va[yva_np == 0])
            for r in rows:
                metrics.append({"detector": name, "seed": seed, **r})
            if seed == 0 and not (reuse and (out / f"scores_{tag}.npz").exists()):
                np.savez(out / f"scores_{tag}.npz",
                         h0_val=s_va[yva_np == 0], h0_test=s_te[yte == 0], h1_test=s_te[yte == 1],
                         snr_h1=ste[yte == 1], mod_h1=mte[yte == 1], L=L)
            del model
            torch.cuda.empty_cache()

    # energy detector (empirical on the same test set; thresholds from validation H0)
    e_va = energy.statistic(D["x"][D["val"]])
    e_te = energy.statistic(D["x"][D["test"]])
    rows, _ = per_snr_metrics(e_te, yte, ste, PFAS, h0_cal=e_va[yva_np == 0])
    for r in rows:
        metrics.append({"detector": "Energy detector", "seed": 0, **r})
        for p in PFAS:
            metrics[-1][f"pd_analytic@pfa={p}"] = float(energy.pd_analytic(r["snr"], p, L))
    np.savez(out / "scores_Energy_detector.npz", h0_val=e_va[yva_np == 0], h0_test=e_te[yte == 0],
             h1_test=e_te[yte == 1], snr_h1=ste[yte == 1], mod_h1=mte[yte == 1], L=L)

    M = pd.DataFrame(metrics)
    M.to_csv(out / "metrics_per_snr_all_seeds.csv", index=False)
    agg = M.groupby(["detector", "snr"]).agg(["mean", "std"]).drop(columns="seed", level=0)
    agg.columns = ["_".join(c) for c in agg.columns]
    agg.reset_index().to_csv(out / "metrics_per_snr.csv", index=False)
    pd.DataFrame(hist_rows).to_csv(out / "training_history.csv", index=False)
    pd.DataFrame(cost).to_csv(out / "cost.csv", index=False)
    if lost_runs:
        f = out / "collapsed_runs.csv"
        old = [pd.read_csv(f)] if f.exists() else []
        pd.concat(old + [pd.DataFrame(lost_runs)]).drop_duplicates(["detector", "seed"], keep="first").to_csv(f, index=False)
        print(pd.DataFrame(lost_runs).to_string(index=False))
    save_json({"args": vars(a), "mask": mask.tolist(),
               "features": list(np.array(FEATURES)[mask])}, out / "config.json")
    piv = M.groupby(["detector", "snr"])["pd@pfa=0.1"].mean().unstack(0)
    print(piv.round(3).to_string())

    make_figures(a.dataset, M, L)


def make_figures(ds, M, L):
    """Pd vs SNR (one column wide) and ROC at three SNRs (page wide), from the saved metrics and scores."""
    out = RESULTS_DIR / "detectors" / ds
    plotting.setup()
    names = ["ADTL (LSTM)", "CNN", "Energy detector"]
    for p in PFAS:
        fig, ax = plotting.subplots(width=plotting.HALF, height=2.5)
        for n in names:
            g = M[M.detector == n].groupby("snr")[f"pd@pfa={p}"]
            m, s = g.mean(), g.std().fillna(0)
            st = plotting.style(n)
            ax.plot(m.index, m.values, label=n, **st)
            ax.fill_between(m.index, m - s, m + s, color=st["color"], alpha=0.12, linewidth=0)
        snrs = np.arange(-20, 20, 2)
        ax.plot(snrs, energy.pd_analytic(snrs, p, L), color=plotting.TEXT2, linestyle=(0, (6, 4)),
                linewidth=0.9, label="Energy detector (theory)")
        ax.set_xlabel("SNR (dB)"); ax.set_ylabel(f"Probability of detection (Pfa = {p:g})")
        ax.set_ylim(0, 1.02); ax.legend(loc="lower right", fontsize=plotting.FS_SMALL)
        plotting.save(fig, f"pd_vs_snr_pfa{p:g}", subdir=f"detectors/{ds}")

    fig, axes = plotting.subplots(1, 3, height=2.35, sharey=True)
    for k, (ax, s) in enumerate(zip(axes, (-14, -10, -6))):
        for n, fn in [("ADTL (LSTM)", "ADTL_LSTM"), ("CNN", "CNN"), ("Energy detector", "Energy_detector")]:
            z = np.load(out / f"scores_{fn}.npz")
            sc = np.r_[z["h0_test"], z["h1_test"]]
            yy = np.r_[np.zeros(len(z["h0_test"])), np.ones(len(z["h1_test"]))]
            ss = np.r_[np.full(len(z["h0_test"]), s), z["snr_h1"]]
            fpr, tpr = roc_at_snr(sc, yy, ss, s)
            st = plotting.style(n)
            ax.plot(fpr, tpr, label=n, color=st["color"], linestyle=st["linestyle"])
        ax.plot([0, 1], [0, 1], color=plotting.GRID, linewidth=0.8)
        ax.set_title(f"({chr(97 + k)}) SNR = {s} dB", loc="left"); ax.set_xlabel("Probability of false alarm")
        ax.set_aspect("equal")
    axes[0].set_ylabel("Probability of detection"); axes[0].legend(loc="lower right", fontsize=plotting.FS_SMALL)
    plotting.save(fig, "roc_by_snr", subdir=f"detectors/{ds}")


if __name__ == "__main__":
    main()
