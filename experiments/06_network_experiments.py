"""Network-level comparison of Non-cooperative sensing, ECOM, Q-learning, Cooperative CV and ADECO-CRN.

Sweeps (each point: `--runs` independent seeds, mean and 95 % CI, paired Wilcoxon tests)
    load      offered load 100-1500 packet requests/s
    nsu       number of SUs 5-50                                 (scalability)
    activity  PU activity level x pattern
    channel   AWGN vs Rayleigh, and PU transmit power (mean SNR)
    harvest   linear (eta = 0.6) vs non-linear harvester
Outputs: results/network/<dataset>/<sweep>_raw.csv, _summary.csv, _tests.csv, figures
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from adeco import plotting
from adeco.sim.runner import paired_tests, run_jobs, summarise
from adeco.utils import RESULTS_DIR, ensure_dirs, save_json

SCHEMES = ["Non-cooperative", "ECOM", "Q-learning", "Cooperative CV", "ADECO-CRN"]
METRICS = ["power_net_mw", "power_consumed_mw", "power_harvested_mw", "harvest_fraction", "throughput_bps",
           "energy_eff_bits_per_mj", "pdr", "delay_ms", "pd", "pfa", "pmd", "pu_interference",
           "collision_per_tx", "spectrum_utilisation", "channels_sensed_per_su_slot",
           "p_sense_mw", "p_proc_mw", "p_tx_mw", "p_ctrl_mw", "p_idle_mw"]
LABEL = {"power_net_mw": "Average net power per SU (mW)", "throughput_bps": "Network throughput (kbit/s)",
         "energy_eff_bits_per_mj": "Energy efficiency (kbit/J)", "pu_interference": "PU interference probability",
         "pdr": "Packet delivery ratio", "delay_ms": "Mean queueing delay (ms)", "pd": "Probability of detection",
         "pfa": "Probability of false alarm"}
SCALE = {"throughput_bps": 1e-3, "energy_eff_bits_per_mj": 1.0}  # bits/mJ == kbit/J


def jobs_for(sweep, runs, duration):
    base = {"duration_s": duration}
    J = []

    def add(cfg, tags):
        for s in SCHEMES:
            for r in range(runs):
                J.append({"cfg": {**base, **cfg}, "scheme": s, "label": s, "seed": r, **tags})

    if sweep == "load":
        for L in [100, 200, 300, 400, 500, 600, 800, 1000, 1250, 1500]:
            add({"load_pps": L}, {"x": L})
    elif sweep == "nsu":
        for n in [5, 10, 15, 20, 25, 30, 40, 50]:
            add({"n_su": n, "load_pps": 500}, {"x": n})
    elif sweep == "activity":
        for act in ["low", "medium", "high"]:
            for pat in ["markov", "bursty", "fast", "periodic"]:
                add({"pu_activity": act, "pu_pattern": pat, "load_pps": 500}, {"x": f"{act}/{pat}", "activity": act,
                                                                                 "pattern": pat})
    elif sweep == "channel":
        for fad in ["awgn", "rayleigh"]:
            for p in [20, 25, 30, 35, 40]:
                add({"fading": fad, "pu_tx_dbm": p, "load_pps": 500}, {"x": p, "fading": fad})
    return J


def plot_activity(summ, sub):
    """Small multiples: one column per PU pattern, activity level (ordinal) on x; rows = metrics."""
    plotting.setup()
    pats = ["markov", "bursty", "fast", "periodic"]
    acts = ["low", "medium", "high"]
    rows = [("energy_eff_bits_per_mj", "Energy efficiency\n(kbit/J)"), ("pu_interference", "PU interference\nprobability")]
    fig, axes = plotting.subplots(len(rows), len(pats), height=3.6, sharey="row", sharex=True, squeeze=False)
    for j, pat in enumerate(pats):
        for i, (m, lab) in enumerate(rows):
            ax = axes[i, j]
            for sch in SCHEMES:
                g = summ[(summ.pattern == pat) & (summ.label == sch)].set_index("activity").reindex(acts)
                k = SCALE.get(m, 1.0)
                ax.errorbar(range(len(acts)), g[m] * k, yerr=g[m + "_ci95"] * k, label=sch, **plotting.style(sch))
            ax.set_xticks(range(len(acts)), acts)
            ax.set_xlim(-0.3, len(acts) - 0.7)
            if i == 0:
                ax.set_title(f"({chr(97 + j)}) {pat} pattern", loc="left")
            if j == 0:
                ax.set_ylabel(lab)
            if i == len(rows) - 1:
                ax.set_xlabel("PU activity")
    h, lb = axes[0, 0].get_legend_handles_labels()
    plotting.top_legend(fig, h, lb, ncol=len(SCHEMES))
    plotting.save(fig, "activity", subdir=sub)


def harvest_budget(sub, ref_power_mw):
    """Analytic RF energy budget (replaces a simulation sweep: at the simulated SU-PU distances the
    harvested power is ~1e-8 mW for both harvester models, so a sweep would only show zeros).
    Harvested DC power vs distance from a transmitter, for the PU transmit powers of the study and a
    dedicated 1 W power beacon, free-space (n = 2) and the simulated exponent (n = 3.5)."""
    from adeco.sim.simulator import harvested_mw

    d = np.logspace(0, 3, 121)
    rows = []
    for f in (700e6, 2400e6):
        for ptx in (30.0, 40.0):
            for n in (2.0, 3.5):
                pl = 20 * np.log10(4 * np.pi * f / 3e8) + 10 * n * np.log10(d)
                p_in = 10 ** ((ptx - pl - 30) / 10)
                for model in ("linear", "nonlinear"):
                    h = harvested_mw(p_in, model)
                    rows += [{"fc_mhz": f / 1e6, "ptx_dbm": ptx, "pl_exp": n, "model": model, "d_m": float(dd),
                              "p_in_dbm": float(10 * np.log10(pi) + 30), "harvest_mw": float(hh),
                              "fraction_of_ref_%": float(100 * hh / ref_power_mw)}
                             for dd, pi, hh in zip(d, p_in, h)]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / sub / "harvest_budget.csv", index=False)
    # distance below which harvesting would cover 15 % of the reference consumption
    need = []
    for key, g in df.groupby(["fc_mhz", "ptx_dbm", "pl_exp", "model"]):
        ok = g[g.harvest_mw >= 0.15 * ref_power_mw]
        need.append(dict(zip(["fc_mhz", "ptx_dbm", "pl_exp", "model"], key),
                         max_distance_for_15pct_m=float(ok.d_m.max()) if len(ok) else 0.0))
    pd.DataFrame(need).to_csv(RESULTS_DIR / sub / "harvest_distance_for_15pct.csv", index=False)

    plot_harvest(df, sub, ref_power_mw)
    return df


def plot_harvest(df, sub, ref_power_mw):
    plotting.setup()
    fig, ax = plotting.subplots(width=plotting.HALF, height=2.6)
    g0 = df[(df.fc_mhz == 2400) & (df.ptx_dbm == 30)]
    for (n, model), st in zip([(2.0, "linear"), (2.0, "nonlinear"), (3.5, "linear"), (3.5, "nonlinear")],
                              [(plotting.SLOTS[0], "-"), (plotting.SLOTS[1], "--"), (plotting.SLOTS[2], "-."),
                               (plotting.SLOTS[3], ":")]):
        g = g0[(g0.pl_exp == n) & (g0.model == model)]
        y = np.where(g.harvest_mw > 0, g.harvest_mw, np.nan)
        ax.plot(g.d_m, y, color=st[0], linestyle=st[1], label=f"{model}, n = {n:g}")
    ax.axhline(0.15 * ref_power_mw, color=plotting.TEXT2, lw=0.8)
    ax.text(1.2, 0.15 * ref_power_mw * 1.8, f"15 % of SU consumption ({0.15 * ref_power_mw:.1f} mW)",
            color=plotting.TEXT2, fontsize=plotting.FS_SMALL)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(1e-9, 1e2)
    ax.set_xlabel("Distance from a 30 dBm, 2.4 GHz transmitter (m)")
    ax.set_ylabel("Harvested DC power (mW)")
    ax.legend(loc="lower left", fontsize=plotting.FS_SMALL)
    plotting.save(fig, "harvest_budget", subdir=sub)


def plot_breakdown(summ, sub, loads=(200, 500, 1000)):
    """Where the energy goes: consumed power per SU split into components, one panel per load."""
    plotting.setup()
    parts = [("sensing and inference", ["p_sense_mw", "p_proc_mw"], plotting.SLOTS[6], ""),
             ("idle and sleep", ["p_idle_mw"], plotting.SLOTS[5], "///"),
             ("control and contention", ["p_ctrl_mw"], "#5c5c5c", ""), ("transmission and reporting", ["p_tx_mw"], "#c4c4c4", "")]
    fig, axes = plotting.subplots(1, len(loads), height=2.1, sharey=True, sharex=True)
    yv = np.arange(len(SCHEMES))
    for k, (ax, load) in enumerate(zip(axes, loads)):
        s = summ[summ.x == load].set_index("label").loc[SCHEMES[::-1]]
        left = np.zeros(len(s))
        for name, cols, col, hatch in parts:
            w = s[cols].sum(axis=1).to_numpy()
            ax.barh(yv, w, left=left, color=col, hatch=hatch, edgecolor="white", linewidth=0.6, height=0.62, label=name)
            left += w
        for y, v in zip(yv, left):
            ax.text(v + 1.0, y, f"{v:.1f}", va="center", fontsize=plotting.FS_SMALL, color=plotting.TEXT)
        ax.set_title(f"({chr(97 + k)}) {load} packet requests/s", loc="left")
        ax.set_xlabel("Consumed power per SU (mW)"); ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True); ax.set_yticks(yv, s.index); ax.set_xlim(0, 1.2 * summ[summ.x.isin(loads)].power_consumed_mw.max())
        ax.tick_params(axis="y", length=0)
    h, lb = axes[0].get_legend_handles_labels()
    plotting.top_legend(fig, h, lb, ncol=len(parts))
    plotting.save(fig, "load_breakdown", subdir=sub)


def plot_lines(summ, sweep, out, metrics, xlabel, group=None):
    """2 x 2 panels (one per metric) at page width, one shared legend above."""
    plotting.setup()
    groups = [None] if group is None else sorted(summ[group].unique())
    for gval in groups:
        s = summ if gval is None else summ[summ[group] == gval]
        nr = int(np.ceil(len(metrics) / 2))
        fig, axes = plotting.subplots(nr, 2, height=2.05 * nr + 0.35, sharex=True, squeeze=False)
        for k, (ax, m) in enumerate(zip(axes.ravel(), metrics)):
            sc = SCALE.get(m, 1.0)
            for sch in SCHEMES:
                g = s[s.label == sch].sort_values("x")
                ax.errorbar(g.x, g[m] * sc, yerr=g[m + "_ci95"] * sc, label=sch, **plotting.style(sch))
            ax.set_ylabel(LABEL.get(m, m))
            ax.set_title(f"({chr(97 + k)})", loc="left")
        for ax in axes[-1]:
            ax.set_xlabel(xlabel)
        for ax in axes.ravel()[len(metrics):]:
            ax.axis("off")
        h, lb = axes[0, 0].get_legend_handles_labels()
        plotting.top_legend(fig, h, lb, ncol=len(SCHEMES))
        plotting.save(fig, f"{sweep}{'' if gval is None else '_' + str(gval)}", subdir=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="RML2016.10a")
    ap.add_argument("--sweeps", default="load,nsu,activity,channel,harvest",
                    help="'harvest' is an analytic energy budget, not a simulation sweep")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--duration", type=float, default=100.0, help="simulated seconds per run")
    ap.add_argument("--jobs", type=int, default=-2)
    a = ap.parse_args()
    det_dir = RESULTS_DIR / "detectors" / a.dataset
    models = RESULTS_DIR / "models" / a.dataset
    sub = f"network/{a.dataset}"
    out = RESULTS_DIR / sub
    ensure_dirs(out)
    save_json(vars(a), out / "config.json")
    for sweep in a.sweeps.split(","):
        print(f"\n######## sweep {sweep}", flush=True)
        if sweep == "harvest":
            ref = 50.0
            f = out / "load_summary.csv"
            if f.exists():
                ls = pd.read_csv(f)
                ref = float(ls[(ls.label == "ADECO-CRN") & (ls.x == 500)].power_consumed_mw.iloc[0])
            hb = harvest_budget(sub, ref)
            print(pd.read_csv(out / "harvest_distance_for_15pct.csv").to_string(index=False))
            print(f"(reference consumption {ref:.1f} mW; at the simulated distances the harvested power is "
                  f"{hb[(hb.d_m > 100) & (hb.fc_mhz == 2400) & (hb.ptx_dbm == 30) & (hb.pl_exp == 3.5) & (hb.model == 'linear')].harvest_mw.max():.1e} mW or less)")
            continue
        df = run_jobs(jobs_for(sweep, a.runs, a.duration), det_dir, models, n_jobs=a.jobs)
        df.to_csv(out / f"{sweep}_raw.csv", index=False)
        by = ["x", "label"] + [c for c in ("fading", "activity", "pattern") if c in df.columns]
        summ = summarise(df, by, METRICS)
        summ.to_csv(out / f"{sweep}_summary.csv", index=False)
        tests = paired_tests(df, [c for c in by if c != "label"], "label", "ADECO-CRN",
                             ["power_net_mw", "throughput_bps", "energy_eff_bits_per_mj", "pu_interference",
                              "pd", "pfa", "delay_ms"])
        tests.to_csv(out / f"{sweep}_tests.csv", index=False)
        show = ["power_net_mw", "throughput_bps", "energy_eff_bits_per_mj", "pu_interference"]
        piv = summ.pivot_table(index="x", columns="label", values=show[:2]).round(1)
        print(piv.to_string())
        if sweep == "load":
            plot_lines(summ, sweep, sub, show, "Offered load (packet requests/s)")
            plot_lines(summ, sweep + "_detection", sub, ["pd", "pfa", "pdr", "delay_ms"], "Offered load (packet requests/s)")
            plot_breakdown(summ, sub)
            # percentage change relative to non-cooperative sensing
            base = summ[summ.label == "Non-cooperative"].set_index("x")
            rel = []
            for sch in SCHEMES[1:]:
                g = summ[summ.label == sch].set_index("x")
                rel.append(pd.DataFrame({"x": g.index, "label": sch,
                                         "energy_reduction_%": 100 * (1 - g.power_net_mw / base.power_net_mw),
                                         "throughput_gain_%": 100 * (g.throughput_bps / base.throughput_bps - 1)}))
            pd.concat(rel).to_csv(out / "load_relative_to_noncoop.csv", index=False)
        elif sweep == "nsu":
            plot_lines(summ, sweep, sub, show, "Number of SUs")
        elif sweep == "activity":
            plot_activity(summ, sub)
        elif sweep == "channel":
            plot_lines(summ, sweep, sub, show, "PU transmit power (dBm)", group="fading")


if __name__ == "__main__":
    main()
