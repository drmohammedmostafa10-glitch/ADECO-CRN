"""Ablation study, sensitivity of alpha/beta to traffic, and network-level Byzantine attacks.

ablation     full ADECO-CRN vs. one component removed/replaced at a time:
             -DRL (fixed alpha=0.5, beta=0.5), other local detectors, Markov / no predictor,
             AVOA / PSO / greedy / round-robin assignment, majority fusion, -scheduling (beta=1),
             agreement-only trust; at light (200), moderate (500) and heavy (1000) load
sensitivity  fixed (alpha, beta) grid x light/moderate/heavy load, with the DRL
             policy for reference
tradeoff     power vs PU interference of Cooperative CV on the same (alpha, beta) grid, against the fixed actions and
             the DRL policy of ADECO-CRN (needs the sensitivity results)
same_det     every scheme with the same local detector (CNN), so that the gain of the cooperation and
             control mechanisms is separated from the gain of the detector
byzantine    ECOM, Cooperative CV, ADECO-CRN with majority fusion, ADECO-CRN (trust fusion) under the opposite,
             random and always-busy attacks, 0-40 % malicious SUs
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from adeco import plotting
from adeco.sim.runner import paired_tests, run_jobs, summarise
from adeco.sim.simulator import ALPHAS, SCHEMES
from adeco.utils import RESULTS_DIR, ensure_dirs, save_json

METRICS = ["power_net_mw", "throughput_bps", "energy_eff_bits_per_mj", "pdr", "delay_ms", "pd", "pfa",
           "pu_interference", "mean_alpha", "mean_beta", "harvest_fraction", "p_proc_mw", "p_sense_mw"]

ABLATIONS = {
    "ADECO-CRN (full)": {},
    "- DRL (fixed alpha=0.5, beta=0.5)": {"drl": False},
    "CNN -> energy detector": {"detector": "ED"},
    "CNN -> LSTM detector (original ADTL)": {"detector": "DL"},
    "LSTM -> Markov predictor": {"predictor": "markov"},
    "- predictor": {"predictor": "none"},
    "HAP -> AVOA assignment": {"optimizer": "AVOA"},
    "HAP -> PSO assignment": {"optimizer": "PSO"},
    "HAP -> greedy assignment": {"optimizer": "greedy"},
    "HAP -> round-robin assignment": {"optimizer": "round_robin"},
    "trust fusion -> majority": {"fusion": "majority"},
    "trust: agreement only": {"trust_consistency": False},
    "- scheduling (beta = 1)": {"scheduling": False},
}
DRL_BEST = "DRL -> best fixed action"  # chosen on validation conditions by step 05, added in main()
# '- harvesting' is not an ablation: RF harvesting yields ~1e-8 mW in this geometry (see step 06, harvest budget)

BYZ_LABELS = [("ECOM", "ECOM", {}, "ECOM"),
              ("Cooperative CV (no trust)", "Cooperative CV", {}, "Cooperative CV"),
              ("ADECO-CRN, majority fusion", "ADECO-CRN", {"fusion": "majority"}, "Majority"),
              ("ADECO-CRN, agreement-only trust", "ADECO-CRN", {"trust_consistency": False},
               "Trust-weighted (agreement only)"),
              ("ADECO-CRN", "ADECO-CRN", {}, "ADECO-CRN")]
BYZ_ATTACKS = ["opposite", "random", "always_busy"]


def jobs_for(kind, runs, duration):
    J = []
    base = {"duration_s": duration}
    if kind == "ablation":
        for load in [200, 500, 1000]:
            for name, kw in ABLATIONS.items():
                for r in range(runs):
                    J.append({"cfg": {**base, "load_pps": load}, "scheme": "ADECO-CRN", "kwargs": kw,
                              "label": name, "x": load, "seed": r})
    elif kind == "same_det":
        for load in [200, 500, 1000]:
            for sch in SCHEMES:
                for r in range(runs):
                    J.append({"cfg": {**base, "load_pps": load}, "scheme": sch, "label": sch, "x": load, "seed": r,
                              "local_detector": "CNN"})
    elif kind == "sensitivity":
        for load in [200, 500, 1000]:
            for a in ALPHAS:
                for G in [1, 2, 3, 4]:
                    for r in range(runs):
                        J.append({"cfg": {**base, "load_pps": load}, "scheme": "ADECO-CRN",
                                  "kwargs": {"drl": False, "fixed_action": (a, G)},
                                  "label": f"alpha={a}, beta={1 / G:.2f}", "x": load, "seed": r})
            for r in range(runs):
                J.append({"cfg": {**base, "load_pps": load}, "scheme": "ADECO-CRN", "kwargs": {},
                          "label": "DRL policy", "x": load, "seed": r})
    elif kind == "tradeoff":
        for load in [200, 500, 1000]:
            for a in ALPHAS:
                for G in [1, 2, 3, 4]:
                    for r in range(runs):
                        J.append({"cfg": {**base, "load_pps": load}, "scheme": "Cooperative CV",
                                  "kwargs": {"scheduling": True, "fixed_action": (a, G)},
                                  "label": f"CV alpha={a}, beta={1 / G:.2f}", "x": load, "seed": r})
    elif kind == "byzantine":
        for att in BYZ_ATTACKS:
            for f in [0.0, 0.1, 0.2, 0.3, 0.4]:
                for lab, sch, kw, _ in BYZ_LABELS:
                    for r in range(runs):
                        J.append({"cfg": {**base, "load_pps": 500, "byz_frac": f, "byz_attack": att if f > 0 else "none"},
                                  "scheme": sch, "kwargs": kw, "label": lab, "x": f, "attack": att, "seed": r})
    return J


def plot_tradeoff(summ, sub):
    """One panel per load: each point is one (alpha, beta) setting; lower left is better."""
    from matplotlib.ticker import LogLocator, NullFormatter
    plotting.setup()
    loads = sorted(summ.x.unique())
    fig, axes = plotting.subplots(1, len(loads), height=2.5, squeeze=False)
    for j, (ax, load) in enumerate(zip(axes[0], loads)):
        s = summ[summ.x == load]
        blue, pink = plotting.style("ADECO-CRN")["color"], plotting.style("Cooperative CV")["color"]
        sets = [("Cooperative CV, fixed settings", s[s.label.str.startswith("CV ")], "v", pink, pink, 4.5),
                ("ADECO-CRN, fixed settings", s[s.label.str.startswith("alpha=")], "s", "white", blue, 4.0),
                ("ADECO-CRN, DQN policy", s[s.label == "DRL policy"], "o", blue, "white", 7.0)]
        for k, (lab, g, mk, face, edge, ms) in enumerate(sets):
            xlo = np.minimum(g.pu_interference_ci95, 0.95 * g.pu_interference)  # log axis: keep the bar above zero
            ax.errorbar(g.pu_interference, g.power_net_mw, xerr=[xlo, g.pu_interference_ci95], yerr=g.power_net_mw_ci95,
                        fmt=mk, color=edge if face == "white" else face, markerfacecolor=face, markeredgecolor=edge,
                        markeredgewidth=1.0, markersize=ms, elinewidth=0.5, ecolor=edge if face == "white" else face,
                        capsize=0, label=lab, zorder=2 + k)
        ax.set_xscale("log"); ax.xaxis.set_major_locator(LogLocator(base=10, numticks=10))
        ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xlabel("PU interference probability")
        ax.set_title(f"({chr(97 + j)}) {int(load)} packet requests/s", loc="left")
    axes[0, 0].set_ylabel("Net power per SU (mW)")
    h, lb = axes[0, 0].get_legend_handles_labels()
    plotting.top_legend(fig, h, lb, ncol=3)
    plotting.save(fig, "tradeoff", subdir=sub)


def plot_ablation(summ, sub):
    plotting.setup()
    for load in sorted(summ.x.unique()):
        s = summ[summ.x == load].set_index("label").loc[[k for k in ABLATIONS if k in set(summ.label)]]
        fig, axes = plotting.subplots(1, 3, height=0.17 * len(s) + 0.75, sharey=True)
        for k, (ax, m, lab) in enumerate(zip(axes, ["power_net_mw", "energy_eff_bits_per_mj", "pu_interference"],
                                             ["Net power per SU (mW)", "Energy efficiency (kbit/J)",
                                              "PU interference probability"])):
            yv = np.arange(len(s))
            cols = [plotting.SLOTS[0] if i == 0 else "#9c9c9c" for i in range(len(s))]
            ax.barh(yv, s[m], xerr=s[m + "_ci95"], color=cols, height=0.62, ecolor=plotting.TEXT,
                    error_kw={"elinewidth": 0.6})
            ax.axvline(s[m].iloc[0], color=plotting.SLOTS[0], lw=0.6, ls=":", zorder=0)
            ax.set_xlabel(lab); ax.set_axisbelow(True); ax.grid(axis="y", visible=False)
            ax.set_title(f"({chr(97 + k)})", loc="left")
            ax.tick_params(axis="y", length=0)
        nice = [t.replace(" -> ", " → ").replace("alpha=", "α = ").replace("beta=", "β = ").replace("beta =", "β =")
                .replace("- ", "− ", 1) if t.startswith("- ") else t.replace(" -> ", " → ") for t in s.index]
        nice = [t.replace("DRL", "DQN") for t in nice]  # the controller is a double DQN
        axes[0].set_yticks(np.arange(len(s)), nice)
        axes[0].invert_yaxis()
        plotting.save(fig, f"ablation_load{int(load)}", subdir=sub)


def plot_byzantine(summ, sub):
    plotting.setup()
    fig, axes = plotting.subplots(2, len(BYZ_ATTACKS), height=4.1, sharex=True, squeeze=False)
    for j, att in enumerate(BYZ_ATTACKS):
        for k, (m, lab) in enumerate([("pu_interference", "PU interference probability"),
                                      ("throughput_bps", "Throughput (kbit/s)")]):
            ax = axes[k, j]
            for lb, _, _, st in BYZ_LABELS:
                g = summ[(summ.attack == att) & (summ.label == lb)].sort_values("x")
                sc = 1e-3 if m == "throughput_bps" else 1
                ax.errorbar(g.x * 100, g[m] * sc, yerr=g[m + "_ci95"] * sc, label=lb, **plotting.style(st))
            if k == 0:
                ax.set_title(f"({chr(97 + j)}) {att.replace('_', '-')} attack", loc="left")
            else:
                ax.set_xlabel("Malicious SUs (%)")
            if j == 0:
                ax.set_ylabel(lab)
    h, lb = axes[0, 0].get_legend_handles_labels()
    plotting.top_legend(fig, h, lb, ncol=3)
    plotting.save(fig, "byzantine_network", subdir=sub)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="RML2016.10a")
    ap.add_argument("--kinds", default="ablation,same_det,sensitivity,tradeoff,byzantine")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--duration", type=float, default=100.0, help="simulated seconds per run")
    ap.add_argument("--jobs", type=int, default=-2)
    a = ap.parse_args()
    det_dir = RESULTS_DIR / "detectors" / a.dataset
    models = RESULTS_DIR / "models" / a.dataset
    sub = f"ablation/{a.dataset}"
    out = RESULTS_DIR / sub
    ensure_dirs(out)
    best = json.loads((models / "dqn_primary.json").read_text())["fixed_action"]
    ABLATIONS[DRL_BEST] = {"drl": False, "fixed_action": (best[0], int(best[1]))}
    save_json({**vars(a), "best_fixed_action": best}, out / "config.json")
    import matplotlib.pyplot as plt
    plotting.setup()
    for kind in a.kinds.split(","):
        print(f"\n######## {kind}", flush=True)
        df = run_jobs(jobs_for(kind, a.runs, a.duration), det_dir, models, n_jobs=a.jobs)
        if kind == "tradeoff":  # paired with the ADECO-CRN runs of the sensitivity study (same seeds and conditions)
            df = pd.concat([df, pd.read_csv(out / "sensitivity_raw.csv")], ignore_index=True)
        df.to_csv(out / f"{kind}_raw.csv", index=False)
        by = ["x", "label"] + (["attack"] if kind == "byzantine" else [])
        mets = [m for m in METRICS if m in df.columns]
        summ = summarise(df, by, mets)
        summ.to_csv(out / f"{kind}_summary.csv", index=False)
        ref = {"ablation": "ADECO-CRN (full)", "sensitivity": "DRL policy", "tradeoff": "DRL policy", "byzantine": "ADECO-CRN", "same_det": "ADECO-CRN"}[kind]
        paired_tests(df, [c for c in by if c != "label"], "label", ref,
                     ["power_net_mw", "throughput_bps", "energy_eff_bits_per_mj", "pu_interference"]
                     ).to_csv(out / f"{kind}_tests.csv", index=False)
        print(summ.pivot_table(index="label", columns="x", values="energy_eff_bits_per_mj").round(1).to_string())

        if kind == "ablation":
            plot_ablation(summ, sub)
        elif kind == "tradeoff":
            plot_tradeoff(summ, sub)
        elif kind == "byzantine":
            plot_byzantine(summ, sub)


if __name__ == "__main__":
    main()
