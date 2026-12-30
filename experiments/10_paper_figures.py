"""Additional paper figures built from the saved results of steps 00-07 (no new experiments).

    python -I experiments/10_paper_figures.py --dataset RML2016.10a

Figures (results/figures/<dataset>/, PNG 300 dpi + PDF):
    h0_leak_check          classifier on scale/shape/repeat statistics vs energy alone, per H0 construction
    radioml_noise          RadioML noise repeats (lag-1 difference CDF) and per-modulation spectral flatness
    pd_per_modulation      Pd at Pfa = 0.1 per detector and modulation
    roc_miss               miss-detection vs false-alarm probability (log axes), several SNRs
    detector_cost          Pd at -10 dB vs model size and inference time
    feature_selection      optimisers on the feature-selection problem vs the exhaustive optimum
    dqn_training           DQN learning curves over 5 training seeds
    dqn_vs_fixed           DQN vs every fixed (alpha, beta) action on the test conditions
    dqn_adaptation         (alpha, beta) chosen by the DQN vs traffic load and PU activity
    predictor              PU-activity predictor (LSTM vs Markov): accuracy and Brier score
    improvement_vs_noncoop energy reduction and throughput gain vs non-cooperative sensing, 95 % CI
    trust_values           mean trust of honest and malicious SUs (agreement-only vs proposed trust)
Each figure is skipped with a message when its inputs do not exist.
"""
import argparse
import json
import pathlib
import sys
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy import stats as sst

from adeco import plotting
from adeco.plotting import GRID, SLOTS, TEXT, TEXT2, style
from adeco.utils import PROC_DIR, RESULTS_DIR

R = RESULTS_DIR
GREY = "#9e9e9e"
DET_NAMES = {"CNN": "CNN", "CNN_aug": "CNN + gain aug.", "ADTL_raw_IQ": "ADTL raw IQ", "ADTL_all_features": "ADTL all features",
             "ADTL_LSTM": "ADTL (LSTM)", "Energy_detector": "Energy detector", "CAV": "CAV"}
SCHEMES = ["ADECO-CRN", "ECOM", "Q-learning", "Cooperative CV"]


def ci95(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan
    return float(sst.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


FULL, HALF, FS, FS_SMALL = plotting.FULL, plotting.HALF, plotting.FS, plotting.FS_SMALL


def label_bars(ax, bars, fmt="{:.3f}", dy=0.005, fs=FS_SMALL, err=None):
    """Value labels above the bars (above the error-bar cap when `err` is given)."""
    err = np.zeros(len(bars)) if err is None else np.nan_to_num(np.asarray(err, float))
    for b, e in zip(bars, err):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + e + dy, fmt.format(h), ha="center", va="bottom", fontsize=fs, color=TEXT)


def scores(ds, tag):
    f = R / "detectors" / ds / f"scores_{tag}.npz"
    return dict(np.load(f)) if f.exists() else None


# --------------------------------------------------------------------------------------------- data checks
def fig_h0_leak(ds, sub):
    info = json.loads((PROC_DIR / f"{ds}_info.json").read_text())["build_info"]
    lc = info.get("leak_check")
    if not lc:
        return "no leak check in the info file"
    used = [c for c in lc if "variant" not in c]
    alt = [c for c in lc if "variant" in c]
    s0 = min(c["snr"] for c in used)
    groups = [(c["variant"].replace(" (not used)", "").replace("white Gaussian H0, no L1 processing", "White Gaussian H0")
               .replace("white Gaussian H0 with L1 processing", "White Gaussian H0\n+ L1 processing"), c) for c in alt]
    groups.append(("Donor-surrogate H0\n(used)", next(c for c in used if c["snr"] == s0)))
    fig, axs = plotting.subplots(1, 2, height=2.6, sharey=True,
                                 gridspec_kw={"width_ratios": [len(groups), len(used)]})
    for ax, items, title in ((axs[0], groups, f"(a) H0 constructions at {s0} dB"),
                             (axs[1], [(f"{c['snr']} dB", c) for c in used], "(b) donor-surrogate H0 by SNR")):
        x = np.arange(len(items))
        w = 0.38
        b1 = ax.bar(x - w / 2, [c["auc_nuisance_features"] for _, c in items], w, color=SLOTS[0], edgecolor="white",
                    linewidth=0.8, label="scale / shape / repeat statistics only")
        b2 = ax.bar(x + w / 2, [c["auc_energy"] for _, c in items], w, color=SLOTS[1], edgecolor="white", linewidth=0.8,
                    hatch="///", label="energy statistic only")
        label_bars(ax, b1, "{:.2f}"); label_bars(ax, b2, "{:.2f}")
        ax.axhline(0.5, color=TEXT2, lw=0.8, ls=":", label="chance (AUC = 0.5)")
        ax.set_xticks(x, [g for g, _ in items], fontsize=FS_SMALL)
        ax.set_ylim(0.45, 1.07)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    axs[0].set_ylabel("AUC, H0 vs H1 (test split)")
    h, l = axs[0].get_legend_handles_labels()
    plotting.top_legend(fig, h, l, ncol=3)
    plotting.save(fig, "h0_leak_check", sub)


def fig_radioml_noise(ds, sub):
    from adeco.data import radioml
    info = json.loads((PROC_DIR / f"{ds}_info.json").read_text())["build_info"]
    if info.get("h0_model") != "donor":
        return "not a RadioML data set with donor H0"
    D = np.load(PROC_DIR / f"{ds}.npz")
    x, y, snr, mod, te = D["x"], D["y"], D["snr"], D["mod"], D["test"]
    names = [str(n) for n in D["mod_names"]]
    s0, smax = int(snr.min()), int(snr.max())

    def cplx(v):
        v = v[..., 0].astype(np.float64) + 1j * v[..., 1]
        return v / np.sqrt(np.mean(np.abs(v) ** 2, 1, keepdims=True))

    h1 = cplx(x[te[(y[te] == 1) & (snr[te] == s0)]])
    h0 = cplx(x[te[y[te] == 0]][: len(h1)])
    rng = np.random.default_rng(0)
    g = (rng.standard_normal(h1.shape) + 1j * rng.standard_normal(h1.shape)) / np.sqrt(2)
    t = np.logspace(-7, 0.5, 120)
    fig, axs = plotting.subplots(1, 2, height=2.6)
    ax = axs[0]
    for v, lab, c, ls in ((h1, f"H1, RadioML at {s0} dB", SLOTS[0], "-"), (h0, "H0, donor surrogates", SLOTS[1], "--"),
                          (g, "white Gaussian noise", GREY, ":")):
        d = np.sort((np.abs(v[:, 1:] - v[:, :-1]) ** 2).ravel())
        ax.loglog(t, np.searchsorted(d, t) / d.size, color=c, ls=ls, lw=1.4, label=lab)
    ax.axvline(radioml.REPEAT_EPS, color=TEXT2, lw=0.6, ls="-.")
    ax.text(radioml.REPEAT_EPS * 1.3, 2e-6, "repeat\nthreshold", color=TEXT2, fontsize=FS_SMALL)
    ax.set_xlabel(r"$t$ (unit-power vectors)")
    ax.set_ylabel(r"$P(|y_k - y_{k-1}|^2 < t)$")
    ax.set_ylim(1e-6, 1.2)
    ax.set_title("(a) consecutive-sample differences", loc="left")
    ax.legend(loc="upper left", fontsize=FS_SMALL)
    ax = axs[1]
    fl = []
    for i in range(len(names)):
        v = cplx(x[(y == 1) & (snr == smax) & (mod == i)][:500])
        P = np.mean(np.abs(np.fft.fft(v, axis=1)) ** 2, 0)
        fl.append(np.exp(np.mean(np.log(P))) / np.mean(P))
    P = np.mean(np.abs(np.fft.fft(h0, axis=1)) ** 2, 0)
    fl0 = np.exp(np.mean(np.log(P))) / np.mean(P)
    cols = [SLOTS[1] if f > 0.95 else SLOTS[0] for f in fl]
    xb = np.arange(len(names))
    ax.bar(xb, fl, 0.7, color=cols, edgecolor="white", linewidth=0.8)
    ax.axhline(fl0, color=TEXT2, lw=0.8, ls="--")
    ax.text(len(names) - 0.5, fl0 + 0.02, "H0 noise", color=TEXT2, fontsize=FS_SMALL, ha="right", va="bottom")
    for xi, f, n in zip(xb, fl, names):
        if f > 0.95:
            ax.text(xi, f + 0.08, "no waveform", ha="center", fontsize=FS_SMALL, color=TEXT)
    ax.set_xticks(xb, names, rotation=45, ha="right", fontsize=FS_SMALL)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("spectral flatness")
    ax.set_ylim(0, 1.2)
    ax.set_title(f"(b) signal structure at {smax} dB", loc="left")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    plotting.save(fig, "radioml_noise", sub)


# --------------------------------------------------------------------------------------------- detectors
def fig_pd_per_mod(ds, sub):
    D = np.load(PROC_DIR / f"{ds}.npz")
    names = [str(n) for n in D["mod_names"]]
    tags = [t for t in ("CNN", "CNN_aug", "ADTL_raw_IQ", "ADTL_LSTM", "Energy_detector", "CAV") if scores(ds, t) is not None]
    snrs = (-10, -2)
    fig, axs = plotting.subplots(len(snrs), 1, height=(0.2 * len(tags) + 0.35) * len(snrs) + 0.55, sharex=True)
    for k, (ax, s) in enumerate(zip(axs, snrs)):
        M = np.zeros((len(tags), len(names)))
        for r, t in enumerate(tags):
            z = scores(ds, t)
            thr = np.quantile(z["h0_val"], 0.9)
            for c in range(len(names)):
                kk = (z["snr_h1"] == s) & (z["mod_h1"] == c)
                M[r, c] = np.mean(z["h1_test"][kk] > thr) if kk.any() else np.nan
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for r in range(M.shape[0]):
            for c in range(M.shape[1]):
                ax.text(c, r, f"{M[r, c]:.2f}", ha="center", va="center", fontsize=FS_SMALL,
                        color="white" if M[r, c] > 0.6 else TEXT)
        ax.set_xticks(range(len(names)), names, fontsize=FS_SMALL)
        ax.set_yticks(range(len(tags)), [DET_NAMES[t] for t in tags], fontsize=FS_SMALL)
        ax.tick_params(length=0)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"({chr(97 + k)}) SNR {s} dB", loc="left")
    cb = fig.colorbar(im, ax=axs, shrink=0.9, aspect=25, pad=0.01)
    cb.set_label("Pd at Pfa = 0.1")
    cb.outline.set_linewidth(0.5)
    plotting.save(fig, "pd_per_modulation", sub)


def fig_roc_miss(ds, sub):
    tags = [t for t in ("CNN", "CNN_aug", "ADTL_raw_IQ", "ADTL_LSTM", "Energy_detector", "CAV") if scores(ds, t) is not None]
    snrs = (-14, -10, -6)
    fig, axs = plotting.subplots(1, len(snrs), height=2.5, sharey=True)
    pf = np.logspace(-3, np.log10(0.5), 60)
    for k, (ax, s) in enumerate(zip(axs, snrs)):
        for i, t in enumerate(tags):
            z = scores(ds, t)
            h0 = np.sort(z["h0_test"])
            h1 = z["h1_test"][z["snr_h1"] == s]
            thr = np.quantile(h0, 1 - pf)
            pm = np.array([np.mean(h1 <= q) for q in thr])
            st = style(DET_NAMES[t])
            ax.loglog(pf, np.maximum(pm, 1e-4), color=st["color"], ls=st["linestyle"], marker=st["marker"],
                      markevery=(i * 2, 12), label=DET_NAMES[t])
        ax.set_title(f"({chr(97 + k)}) SNR {s} dB", loc="left")
        ax.set_xlabel("False-alarm probability")
        ax.set_ylim(5e-3, 1.1)
    axs[0].set_ylabel("Miss-detection probability")
    h, l = axs[0].get_legend_handles_labels()
    plotting.top_legend(fig, h, l, ncol=3)
    plotting.save(fig, "roc_miss", sub)


def fig_detector_cost(ds, sub):
    m = pd.read_csv(R / "detectors" / ds / "metrics_per_snr.csv")
    c = pd.read_csv(R / "detectors" / ds / "cost.csv").groupby("detector").agg(
        params=("params", "first"), us=("us_per_vector_batched", "mean")).reset_index()
    p = m[m.snr == -10].set_index("detector")
    fig, axs = plotting.subplots(1, 2, height=2.7, sharey=True)
    for ax, col, xl in ((axs[0], "params", "Trainable parameters"), (axs[1], "us", "Inference time per vector (µs, batched GPU)")):
        ys = {d: p.loc[d, "pd@pfa=0.1_mean"] for d in c.detector}
        for _, r in c.iterrows():
            st = style(r.detector)
            yv, ye = p.loc[r.detector, "pd@pfa=0.1_mean"], p.loc[r.detector].get("pd@pfa=0.1_std", np.nan)
            near = [d for d, row in c.set_index("detector").iterrows() if d != r.detector
                    and abs(ys[d] - yv) < 0.02 and abs(np.log10(row[col] / r[col])) < 0.3]
            off = 0 if not near else (6 if yv >= max(ys[d] for d in near) else -6)
            ax.errorbar(r[col], yv, yerr=ye, color=st["color"], marker=st["marker"], ms=6, capsize=2, ls="none",
                        mec=st["color"], zorder=3)
            ax.annotate(r.detector, (r[col], yv), xytext=(7, off), textcoords="offset points", fontsize=FS_SMALL,
                        color=TEXT, va="center")
        if "Energy detector" in p.index:
            ax.axhline(p.loc["Energy detector", "pd@pfa=0.1_mean"], color=style("Energy detector")["color"], ls="--", lw=0.9)
            ax.text(c[col].min() / 2.2, p.loc["Energy detector", "pd@pfa=0.1_mean"] + 0.005, "energy detector",
                    fontsize=FS_SMALL, color=TEXT2, va="bottom")
        ax.set_xscale("log")
        from matplotlib.ticker import LogLocator, NullFormatter
        ax.xaxis.set_major_locator(LogLocator(base=10))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
        ax.xaxis.set_minor_formatter(NullFormatter())
        lo, hi = c[col].min(), c[col].max()
        ax.set_xlim(lo / 2.5, hi * 4)
        ax.set_xlabel(xl)
    axs[0].set_ylabel("Pd at -10 dB (Pfa = 0.1)")
    axs[0].set_title("(a) accuracy vs size", loc="left")
    axs[1].set_title("(b) accuracy vs inference time", loc="left")
    plotting.save(fig, "detector_cost", sub)


def fig_feature_selection(ds, sub):
    d = pd.read_csv(R / "detectors" / ds / "feature_selection_optimizers.csv")
    fs = json.loads((R / "detectors" / ds / "feature_selection.json").read_text())
    algos = [a for a in ("HAP", "HAP-A", "AVOA", "PSO", "GWO") if a in set(d.algo)]
    fig, axs = plotting.subplots(1, 2, height=2.6)
    ax = axs[0]
    rng = np.random.default_rng(0)
    for i, a in enumerate(algos):
        v = d[d.algo == a].fitness.values
        st = style(a)
        ax.boxplot(v, positions=[i], widths=0.5, showfliers=False, medianprops={"color": st["color"], "lw": 1.5},
                   boxprops={"color": TEXT2, "lw": 0.6}, whiskerprops={"color": TEXT2, "lw": 0.6},
                   capprops={"color": TEXT2, "lw": 0.6})
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=8, color=st["color"], marker=st["marker"], alpha=0.7, lw=0)
    ax.axhline(fs["global_optimum"]["fitness"], color=TEXT, ls="--", lw=0.8)
    ax.text(-0.45, fs["global_optimum"]["fitness"], "exhaustive optimum", fontsize=FS_SMALL, va="bottom", ha="left")
    ax.axhline(fs["all_features"]["fitness"], color=TEXT2, ls=":", lw=0.8)
    ax.text(len(algos) - 0.5, fs["all_features"]["fitness"], " all 11 features", fontsize=FS_SMALL, va="bottom",
            ha="right", color=TEXT2)
    ax.set_xticks(range(len(algos)), algos)
    ax.set_ylabel("fitness (higher is better)")
    ax.set_title(f"(a) best fitness per run ({d.run.nunique()} runs)", loc="left")
    ax = axs[1]
    k = [d[d.algo == a].found_optimum.mean() for a in algos]
    n = [len(d[d.algo == a]) for a in algos]
    lo, hi = zip(*[wilson(p_, n_) for p_, n_ in zip(k, n)])
    bars = ax.bar(range(len(algos)), k, 0.6, color=[style(a)["color"] for a in algos], edgecolor="white", linewidth=0.8,
                  yerr=[np.array(k) - lo, np.array(hi) - k], capsize=2, ecolor=TEXT2, error_kw={"elinewidth": 0.6})
    label_bars(ax, bars, "{:.2f}", dy=0.015, err=np.array(hi) - k)
    ax.set_xticks(range(len(algos)), algos)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Runs that found the optimum")
    ax.set_title("(b) success rate (95 % Wilson CI)", loc="left")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    axs[0].set_ylabel("Fitness (higher is better)")
    plotting.save(fig, "feature_selection", sub)


def wilson(p, n, z=1.96):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


# --------------------------------------------------------------------------------------------- DRL and predictor
def fig_dqn_training(ds, sub):
    files = sorted((R / "models" / ds).glob("dqn_training_log_s*.csv"))
    if not files:
        return "no DQN training logs"
    cols = (("mean_reward", "reward"), ("power_net_mw", "net power per SU (mW)"), ("interference", "PU interference"))
    per = {c: [] for c, _ in cols}
    for f in files:
        g = pd.read_csv(f).groupby("round")
        for c, _ in cols:
            per[c].append(g[c].mean().rolling(5, min_periods=1).mean().values)
    fig, axs = plotting.subplots(1, 3, height=2.2)
    for ax, (c, lab) in zip(axs, cols):
        A = np.array(per[c])
        r = np.arange(A.shape[1])
        ax.fill_between(r, A.min(0), A.max(0), color=SLOTS[0], alpha=0.18, lw=0, label="range over seeds")
        ax.plot(r, A.mean(0), color=SLOTS[0], lw=1.3, label=f"mean of {len(files)} seeds")
        ax.set_xlabel("Training round (16 episodes each)")
        ax.set_ylabel(lab[0].upper() + lab[1:])
    axs[0].legend(loc="lower right", fontsize=FS_SMALL)
    plotting.panel_titles(axs)
    plotting.save(fig, "dqn_training", sub)


def fig_dqn_vs_fixed(ds, sub):
    raw = pd.read_csv(R / "models" / ds / "dqn_eval_raw.csv")
    ev = pd.read_csv(R / "models" / ds / "dqn_eval.csv")
    chosen = set(ev.loc[ev.chosen_on_validation == True, "policy"])  # noqa: E712
    t = raw[raw.split == "test"]
    t = t.groupby(["policy", "seed"], as_index=False).mean(numeric_only=True)  # DRL: average over training seeds
    metrics = (("reward", "Reward (higher is better)"), ("energy_eff_bits_per_mj", "Energy efficiency (bit/mJ)"),
               ("pu_interference", "PU interference (lower is better)"))
    order = t.groupby("policy").reward.mean().sort_values().index.tolist()
    fig, axs = plotting.subplots(1, 3, height=0.19 * len(order) + 0.8, sharey=True)
    for k, (ax, (c, lab)) in enumerate(zip(axs, metrics)):
        mu = [t[t.policy == p][c].mean() for p in order]
        ci = [ci95(t[t.policy == p][c]) for p in order]
        col = [SLOTS[0] if p == "DRL" else (SLOTS[1] if p in chosen else GREY) for p in order]
        ax.barh(range(len(order)), mu, xerr=ci, color=col, edgecolor="white", linewidth=0.6, capsize=1.5, ecolor=TEXT2,
                height=0.7, error_kw={"elinewidth": 0.6})
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
        lo = min(0.0, min(m - e for m, e in zip(mu, ci)))
        hi = max(0.0, max(m + e for m, e in zip(mu, ci)))
        pad = 0.06 * (hi - lo)
        ax.set_xlim(lo - (pad if lo < 0 else 0), hi + (pad if hi > 0 else 0))
        ax.axvline(0, color=TEXT2, lw=0.6)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"({chr(97 + k)})", loc="left")

    def lab(p):
        if p == "DRL":
            return "DQN (mean of 5 training seeds)"
        return (p.replace("alpha=", "α = ").replace(", beta=", ", β = ")
                + (" (chosen on validation)" if p in chosen else ""))
    axs[0].set_yticks(range(len(order)), [lab(p) for p in order], fontsize=FS_SMALL)
    plotting.save(fig, "dqn_vs_fixed", sub)


def fig_dqn_adaptation(ds, sub):
    L = pd.read_csv(R / "network" / ds / "load_raw.csv")
    L = L[L.label == "ADECO-CRN"]
    A = pd.read_csv(R / "network" / ds / "activity_raw.csv")
    A = A[A.label == "ADECO-CRN"]
    fig, axs = plotting.subplots(1, 2, height=2.5)
    ax = axs[0]
    for c, lab, k in (("mean_alpha", r"$\alpha$ (fraction of channels sensed per SU)", 0),
                      ("mean_beta", r"$\beta$ (fraction of SUs sensing per slot)", 1)):
        g = L.groupby("x")[c]
        st = {"color": SLOTS[k], "marker": "os"[k], "linestyle": ["-", "--"][k]}
        ax.errorbar(g.mean().index, g.mean().values, yerr=g.apply(ci95).values, label=lab, **st)
    ax.set_xlabel("Offered load (packets/s)")
    ax.set_ylabel("Mean value chosen by the DQN")
    ax.set_ylim(0, 1)
    ax.set_title("(a) vs traffic load", loc="left")
    ax.legend(loc="lower right", fontsize=FS_SMALL)
    ax = axs[1]
    lv = [v for v in ("low", "medium", "high") if v in set(A.activity)]
    xb = np.arange(len(lv))
    w = 0.36
    for k, (c, lab) in enumerate((("mean_alpha", r"$\alpha$"), ("mean_beta", r"$\beta$"))):
        mu = [A[A.activity == v][c].mean() for v in lv]
        ci = [ci95(A[A.activity == v][c]) for v in lv]
        b = ax.bar(xb + (k - 0.5) * w, mu, w, yerr=ci, capsize=2, color=SLOTS[k], edgecolor="white", linewidth=0.8,
                   hatch=["", "///"][k], ecolor=TEXT2, label=lab, error_kw={"elinewidth": 0.6})
        label_bars(ax, b, "{:.2f}", dy=0.015, err=ci)
    ax.set_xticks(xb, [f"{v} PU activity" for v in lv])
    ax.set_ylim(0, 1)
    ax.set_title("(b) vs PU activity (all patterns)", loc="left")
    ax.legend(loc="upper left", fontsize=FS_SMALL, ncol=2)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    plotting.save(fig, "dqn_adaptation", sub)


def fig_predictor(ds, sub):
    d = pd.read_csv(R / "models" / ds / "predictor_eval.csv")
    act = {"low": 0, "medium": 1, "high": 2}
    d = d.assign(o=d.activity.map(act)).sort_values(["pattern", "o"])
    cases = d[d.predictor == "LSTM"][["pattern", "activity"]].values.tolist()
    fig, axs = plotting.subplots(2, 1, height=3.4, sharex=True)
    xb = np.arange(len(cases))
    for ax, c, lab in ((axs[0], "accuracy", "Next-slot accuracy"), (axs[1], "brier", "Brier score\n(lower is better)")):
        v = {p: d[d.predictor == p].set_index(["pattern", "activity"]).loc[[tuple(k) for k in cases], c].values
             for p in ("LSTM", "Markov")}
        ax.vlines(xb, np.minimum(v["LSTM"], v["Markov"]), np.maximum(v["LSTM"], v["Markov"]), color=GRID, lw=2.5, zorder=1)
        for k, (p, lb) in enumerate((("LSTM", "LSTM predictor"), ("Markov", "Markov (transition-count) predictor"))):
            ax.plot(xb, v[p], ls="none", marker="os"[k], ms=5 if k == 0 else 7, color=SLOTS[k],
                    mec="white" if k == 0 else SLOTS[k], mfc=SLOTS[k] if k == 0 else "none", mew=1.0, label=lb,
                    zorder=3 if k == 0 else 2)
        ax.set_ylabel(lab)
    for i in range(1, 4):
        for ax in axs:
            ax.axvline(3 * i - 0.5, color=TEXT2, lw=0.5, ls=":")
    axs[1].set_xticks(xb, [f"{p}\n{a}" for p, a in cases], fontsize=FS_SMALL)
    axs[1].tick_params(axis="x", length=0)
    plotting.panel_titles(axs)
    h, l = axs[0].get_legend_handles_labels()
    plotting.top_legend(fig, h, l, ncol=2)
    plotting.save(fig, "predictor", sub)


# --------------------------------------------------------------------------------------------- network
def fig_improvement(ds, sub):
    L = pd.read_csv(R / "network" / ds / "load_raw.csv")
    base = L[L.label == "Non-cooperative"].set_index(["x", "seed"])
    loads = [v for v in (200, 500, 1000, 1500) if v in set(L.x)]
    fig, axs = plotting.subplots(1, 2, height=2.6, sharex=True)
    w = 0.8 / len(SCHEMES)
    for ax, (fn, lab) in zip(axs, (
            (lambda s, b: 100 * (1 - s.power_net_mw / b.power_net_mw), "Energy reduction vs non-cooperative (%)"),
            (lambda s, b: 100 * (s.throughput_bps / b.throughput_bps - 1), "Throughput gain vs non-cooperative (%)"))):
        for k, sch in enumerate(SCHEMES):
            s = L[L.label == sch].set_index(["x", "seed"])
            if s.empty:
                continue
            j = s.index.intersection(base.index)
            v = fn(s.loc[j], base.loc[j]).groupby(level=0)
            mu = [v.get_group(x).mean() for x in loads]
            ci = [ci95(v.get_group(x)) for x in loads]
            st = style(sch)
            ax.bar(np.arange(len(loads)) + (k - (len(SCHEMES) - 1) / 2) * w, mu, w, yerr=ci, capsize=1.5, color=st["color"],
                   edgecolor="white", linewidth=0.5, hatch=["", "///", "...", "xx"][k], ecolor=TEXT2, label=sch,
                   error_kw={"elinewidth": 0.6})
        ax.axhline(0, color=TEXT2, lw=0.6)
        ax.set_xticks(range(len(loads)), [str(x) for x in loads])
        ax.set_xlabel("Offered load (packet requests/s)")
        ax.set_ylabel(lab)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    axs[0].set_title("(a) energy", loc="left")
    axs[1].set_title("(b) throughput", loc="left")
    h, l = axs[0].get_legend_handles_labels()
    plotting.top_legend(fig, h, l, ncol=len(l))
    plotting.save(fig, "improvement_vs_noncoop", sub)


def fig_trust(ds, sub):
    d = pd.read_csv(R / "fusion" / f"{ds}_CNN" / "raw.csv")
    rules = ["Trust-weighted (agreement only)", "Trust-weighted (proposed)"]
    attacks = [a for a in ("random", "always_busy", "always_idle", "opposite", "on_off") if a in set(d.attack)]
    d = d[d.rule.isin(rules) & (d.frac > 0)]
    fig, axs = plotting.subplots(1, len(attacks), height=2.2, sharey=True)
    for j, (ax, a) in enumerate(zip(axs, attacks)):
        g = d[d.attack == a]
        for r in rules:
            st = style(r)
            for col, ls in (("trust_honest", "-"), ("trust_mal", "--")):
                s = g[g.rule == r].groupby("frac")[col]
                ax.errorbar(100 * s.mean().index, s.mean().values, yerr=s.apply(ci95).values, color=st["color"], ls=ls,
                            marker=st["marker"], mec=st["color"], mew=0.9,
                            mfc="white" if col == "trust_mal" else st["color"])
        ax.set_title(f"({chr(97 + j)}) " + a.replace("always_", "always-").replace("on_off", "on-off"), loc="left")
        ax.set_xlabel("Malicious SUs (%)")
        ax.set_xticks([10, 20, 30, 40])
        ax.set_ylim(-0.03, 1.03)
    axs[0].set_ylabel("Mean trust value")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=style(r)["color"], marker=style(r)["marker"], label=r) for r in rules]
    hs += [Line2D([], [], color=TEXT2, ls="-", marker="o", mec=TEXT2, label="honest SUs (filled)"),
           Line2D([], [], color=TEXT2, ls="--", marker="o", mfc="white", mec=TEXT2, label="malicious SUs (hollow)")]
    fig.legend(handles=hs, loc="outside upper center", ncol=2)
    plotting.save(fig, "trust_values", sub)


FIGS = [("h0_leak_check", fig_h0_leak), ("radioml_noise", fig_radioml_noise), ("pd_per_modulation", fig_pd_per_mod),
        ("roc_miss", fig_roc_miss), ("detector_cost", fig_detector_cost), ("feature_selection", fig_feature_selection),
        ("dqn_training", fig_dqn_training), ("dqn_vs_fixed", fig_dqn_vs_fixed), ("dqn_adaptation", fig_dqn_adaptation),
        ("predictor", fig_predictor), ("improvement_vs_noncoop", fig_improvement), ("trust_values", fig_trust)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="RML2016.10a")
    ap.add_argument("--only", default=None, help="comma-separated figure names")
    a = ap.parse_args()
    plotting.setup()
    sub = f"figures/{a.dataset}"
    want = set(a.only.split(",")) if a.only else None
    for name, fn in FIGS:
        if want and name not in want:
            continue
        try:
            msg = fn(a.dataset, sub)
            print(f"{name}: {'skipped, ' + msg if msg else 'written'}")
        except FileNotFoundError as e:
            print(f"{name}: skipped, missing {pathlib.Path(str(e).split(': ')[-1]).name}")
        except Exception:
            print(f"{name}: FAILED")
            traceback.print_exc()


if __name__ == "__main__":
    main()
