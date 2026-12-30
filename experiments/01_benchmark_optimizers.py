"""Controlled comparison of PSO, AVOA, GWO and the hybrid AVOA-PSO variants.

Protocol
  * 13 classical functions F1-F13, D = 30, plain and shifted variants (the shifted variant removes
    the origin bias of AVOA/GWO operators)
  * identical initial population for every optimiser in a given run
  * identical budget of function evaluations (default 30 000 = 30 agents x 1000 iterations)
  * 30 independent runs; mean, std, median; Wilcoxon rank-sum vs every competitor (alpha 0.05);
    Friedman mean ranks; wall-clock time per run
Outputs in results/optimizers/: raw.csv, summary.csv, wilcoxon.csv, ranks.csv, curves.npz, figures
"""
import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from adeco import plotting
from adeco.optim.algorithms import DISPLAY, OPTIMIZERS
from adeco.optim.benchmarks import MULTIMODAL, UNIMODAL, get_problem
from adeco.stats import friedman_ranks, ranksum, sign_vs
from adeco.utils import RESULTS_DIR, ensure_dirs, n_workers, save_json

FIDS = UNIMODAL + MULTIMODAL
GRID_PTS = 200


def one_task(fid, shifted, run, dim, max_fe, pop, algos):
    prob = get_problem(fid, dim, shifted=shifted)
    rng0 = np.random.default_rng(10_000 * run + 7)
    X0 = rng0.uniform(prob.lb, prob.ub, (pop, dim))
    grid = np.linspace(pop, max_fe, GRID_PTS)
    rows, curves = [], {}
    for name in algos:
        t0 = time.perf_counter()
        r = OPTIMIZERS[name](prob, dim, prob.lb, prob.ub, max_fe, pop=pop,
                             rng=np.random.default_rng(run * 101 + 13), X0=X0)
        dt = time.perf_counter() - t0
        err = max(r.f - prob.f_opt, 0.0)
        # best-so-far error on a common FE grid (step interpolation)
        idx = np.searchsorted(r.fe_curve, grid, side="right") - 1
        curves[name] = np.maximum(r.f_curve[np.clip(idx, 0, None)] - prob.f_opt, 0.0)
        rows.append({"fid": fid, "function": prob.name, "shifted": shifted, "run": run,
                     "algo": name, "error": err, "time_s": dt, "fe": r.n_fe, **r.extra})
    return rows, (fid, shifted, run, curves)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--dim", type=int, default=30)
    ap.add_argument("--pop", type=int, default=30)
    ap.add_argument("--max-fe", type=int, default=30000)
    ap.add_argument("--algos", default="HAP,HAP-A,AVOA,PSO,GWO,HAP-seq")
    ap.add_argument("--jobs", type=int, default=-2)
    a = ap.parse_args()
    algos = a.algos.split(",")
    out = RESULTS_DIR / "optimizers"
    ensure_dirs(out)

    tasks = [(f, s, r) for f in FIDS for s in (False, True) for r in range(a.runs)]
    t0 = time.time()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        res = Parallel(n_jobs=n_workers(a.jobs, 250, len(tasks)), verbose=5)(
            delayed(one_task)(f, s, r, a.dim, a.max_fe, a.pop, algos) for f, s, r in tasks)
    print(f"done {len(tasks)} tasks in {time.time() - t0:.0f} s")

    raw = pd.DataFrame([row for rows, _ in res for row in rows])
    raw.to_csv(out / "raw.csv", index=False)

    # mean convergence curves
    grid = np.linspace(a.pop, a.max_fe, GRID_PTS)
    curves = {}
    for _, (fid, sh, run, cv) in res:
        for name, c in cv.items():
            curves.setdefault((fid, sh, name), []).append(c)
    np.savez(out / "curves.npz", grid=grid,
             **{f"{fid}|{int(sh)}|{n}": np.array(v) for (fid, sh, n), v in curves.items()})

    # summary + Wilcoxon rank-sum of the hybrid(s) vs every other algorithm
    summ, wil = [], []
    for (fid, sh), g in raw.groupby(["fid", "shifted"]):
        for name in algos:
            e = g.loc[g.algo == name, "error"].to_numpy()
            tm = g.loc[g.algo == name, "time_s"].to_numpy()
            summ.append({"fid": fid, "function": g.function.iloc[0], "shifted": sh, "algo": name,
                         "mean": e.mean(), "std": e.std(ddof=1), "median": np.median(e),
                         "best": e.min(), "worst": e.max(), "time_mean_s": tm.mean()})
        for h in [x for x in ("HAP", "HAP-A") if x in algos]:
            eh = g.loc[g.algo == h, "error"].to_numpy()
            for other in algos:
                if other == h:
                    continue
                eo = g.loc[g.algo == other, "error"].to_numpy()
                wil.append({"fid": fid, "shifted": sh, "hybrid": h, "vs": other,
                            "p_value": ranksum(eh, eo), "sign": sign_vs(eh, eo)})
    summ = pd.DataFrame(summ)
    wil = pd.DataFrame(wil)
    summ.to_csv(out / "summary.csv", index=False)
    wil.to_csv(out / "wilcoxon.csv", index=False)

    ranks = []
    for sh in (False, True):
        s = summ[summ.shifted == sh]
        mr, p = friedman_ranks({n: s[s.algo == n].sort_values("fid")["mean"].to_numpy() for n in algos})
        for n, r in mr.items():
            ranks.append({"shifted": sh, "algo": n, "friedman_mean_rank": r, "friedman_p": p})
    ranks = pd.DataFrame(ranks)
    ranks.to_csv(out / "ranks.csv", index=False)
    wl = wil.groupby(["shifted", "hybrid", "vs"])["sign"].value_counts().unstack(fill_value=0)
    wl.to_csv(out / "wilcoxon_win_tie_loss.csv")
    print(ranks.pivot(index="algo", columns="shifted", values="friedman_mean_rank").round(2))
    print(wl)

    save_json(vars(a), out / "config.json")
    make_figures(algos)


def make_figures(algos):
    """Convergence curves (2 x 2) and final-error box plots (3 x 5), page wide, from curves.npz and raw.csv."""
    out = RESULTS_DIR / "optimizers"
    z = np.load(out / "curves.npz")
    grid = z["grid"]
    raw = pd.read_csv(out / "raw.csv")
    plotting.setup()
    show = ["F1", "F5", "F9", "F10"]
    for sh in (False, True):
        fig, axes = plotting.subplots(2, 2, height=4.3, sharex=True)
        for k, (ax, fid) in enumerate(zip(axes.ravel(), show)):
            for n in algos:
                c = z[f"{fid}|{int(sh)}|{n}"]
                m = np.maximum(c.mean(axis=0), 1e-300)
                st = plotting.style(n)
                ax.semilogy(grid, m, label=DISPLAY[n], color=st["color"], linestyle=st["linestyle"],
                            marker=st["marker"], markevery=(k * 3 % 25, len(grid) // 7))
            ax.set_title(f"({chr(97 + k)}) {fid}, {get_problem(fid).name}" + (", shifted" if sh else ""), loc="left")
            if k >= 2:
                ax.set_xlabel("Function evaluations")
            if k % 2 == 0:
                ax.set_ylabel("Mean best error (30 runs)")
        h, lb = axes[0, 0].get_legend_handles_labels()
        plotting.top_legend(fig, h, lb, ncol=3)
        plotting.save(fig, f"fig14_convergence_{'shifted' if sh else 'plain'}", subdir="optimizers")

    short = {"HAP": "HAP", "HAP-A": "HAP-A", "AVOA": "AVOA", "PSO": "PSO", "GWO": "GWO", "HAP-seq": "seq."}
    for sh in (False, True):
        fig, axes = plotting.subplots(3, 5, height=5.0)
        for k, (ax, fid) in enumerate(zip(axes.ravel(), FIDS)):
            g = raw[(raw.fid == fid) & (raw.shifted == sh)]
            data = [np.log10(np.maximum(g.loc[g.algo == n, "error"], 1e-300)) for n in algos]
            bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=False,
                            whiskerprops={"linewidth": 0.6}, capprops={"linewidth": 0.6}, boxprops={"linewidth": 0.6})
            for patch, n in zip(bp["boxes"], algos):
                patch.set_facecolor(plotting.style(n)["color"]); patch.set_alpha(0.6)
            for med in bp["medians"]:
                med.set_color(plotting.TEXT); med.set_linewidth(1.0)
            ax.set_xticks(range(1, len(algos) + 1), [short.get(n, n) for n in algos], rotation=90,
                          fontsize=plotting.FS_SMALL)
            ax.set_title(fid, loc="left")
            ax.grid(axis="x", visible=False)
            if k % 5 == 0:
                ax.set_ylabel("log10 final error")
        for ax in axes.ravel()[len(FIDS):]:
            ax.axis("off")
        names = "; ".join(f"{short.get(n, n)} = {DISPLAY[n]}" for n in algos if short.get(n, n) != DISPLAY[n])
        note = axes.ravel()[len(FIDS)]  # first empty panel; the text may run into the next empty one
        note.text(0.05, 0.5, names.replace("; ", "\n"), transform=note.transAxes,
                  fontsize=plotting.FS_SMALL, color=plotting.TEXT2, va="center", ha="left").set_in_layout(False)
        plotting.save(fig, f"boxplots_{'shifted' if sh else 'plain'}", subdir="optimizers")


if __name__ == "__main__":
    main()
