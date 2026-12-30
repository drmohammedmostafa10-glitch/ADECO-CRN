"""Computational overhead of every ADECO-CRN component, measured inside real simulation runs.

    python -I experiments/12_overhead.py --dataset RML2016.10a
    python -I experiments/12_overhead.py --dataset synth_rayleigh --quick      # smoke test

ADECO-CRN (CNN detector of step 02b, LSTM predictor and DQN of step 05) runs in the slot-level simulator with a
timer around each component. Each component is compared with the time it has in the protocol:

    component                                   runs                          budget
    fusion (trust-weighted Chair-Varshney)      every slot, at the FC         control interval tau_ctrl (0.2 ms)
    sensing schedule + skip mask                every slot, at the FC         one slot (10 ms)
    trust update + LSTM predictor step          every slot, at the FC         one slot (10 ms)
    DQN action selection                        every epoch (50 slots)        one epoch (500 ms)
    link-quality update (Pd over fading, KL)    every mobility update (1 s)   1 s
    HAP assignment, one (alpha, G)              when the action changes       one epoch (500 ms)
    HAP assignment, all 9 actions               once per assignment period    assignment period (20 s)

The times are wall-clock times of this Python/NumPy implementation on one CPU thread (BLAS threads limited to 1).
They are an upper bound for an optimised implementation, not a measurement on radio hardware: for the per-slot
components the arrays are tiny and the time is mostly Python/NumPy call overhead. Run this step on an otherwise
idle machine: other processes inflate the times.

Each component also gets an approximate count of arithmetic operations per call (a multiply-accumulate counts as
one), which does not depend on the language or the machine:

    fusion              6 N M                       (2 logs, select, weight, sum, compare per report)
    sensing schedule    2 N M
    trust update        N M (36 + log2 N)           (report-rate consistency incl. per-channel median, EMA, LOO)
    LSTM predictor      M (4H (H + 2) + 5H)         (H = hidden size of the trained predictor)
    DQN                 sum of layer sizes          (MACs of the trained Q-network)
    link-quality update N M (5 Q + 10)              (Pd averaged over Q = 64 fading quantiles, then KL)
    HAP, one action     FE N M (log2 M + 12)        (FE = 1500 evaluations per group: decode by sorting,
                                                     coverage objective, AVOA/PSO update)
    HAP, all 9 actions  9 x the line above

Writes results/overhead/<ds>/{overhead_raw.csv, overhead_summary.csv, overhead.png/.pdf}.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
from time import perf_counter  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

from adeco import plotting  # noqa: E402
from adeco.plotting import SLOTS  # noqa: E402
from adeco.sim.assignment import form_groups, optimise_assignment  # noqa: E402
from adeco.sim.online import ensure_exported  # noqa: E402
from adeco.sim.runner import _context  # noqa: E402
from adeco.sim.simulator import ACTIONS, ADECO, SimConfig, Simulator  # noqa: E402
from adeco.utils import RESULTS_DIR  # noqa: E402

COMPONENTS = {  # key -> (label, budget in ms, runs every)
    "fusion": ("Fusion (trust-weighted CV)", None, "slot"),
    "plan": ("Sensing schedule + skip mask", None, "slot"),
    "trust": ("Trust update", None, "slot"),
    "predictor": ("LSTM predictor step", None, "slot"),
    "dqn": ("DQN action selection", None, "epoch"),
    "pd_update": ("Link-quality update", None, "mobility update"),
    "hap": ("HAP assignment, one action", None, "action change"),
    "hap_all": ("HAP assignment, all 9 actions", None, "assignment period"),
}
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]
LINES = ["-", "--", "-.", ":", (0, (5, 2, 1, 2)), (0, (3, 1, 1, 1)), (0, (4, 1, 1, 1)), (0, (1, 1))]


def budgets(cfg: SimConfig):
    epoch_ms = cfg.epoch_slots * cfg.slot_ms
    return {"fusion": cfg.tau_ctrl_ms, "plan": cfg.slot_ms, "trust": cfg.slot_ms, "predictor": cfg.slot_ms,
            "dqn": epoch_ms, "pd_update": cfg.mobility_update_s * 1000, "hap": epoch_ms,
            "hap_all": cfg.assign_period_s * 1000}


class TimedADECO(ADECO):
    """ADECO-CRN with a timer around each component (behaviour unchanged)."""

    def setup(self, sim):
        super().setup(sim)
        self.tm = {k: [] for k in COMPONENTS if k != "hap_all"}
        if self.pred is not None:
            step = self.pred.step

            def timed_step(obs, seen):
                t0 = perf_counter()
                r = step(obs, seen)
                self.tm["predictor"].append(perf_counter() - t0)
                return r
            self.pred.step = timed_step

    def update_pd(self):
        t0 = perf_counter()
        super().update_pd()
        if hasattr(self, "tm"):
            self.tm["pd_update"].append(perf_counter() - t0)

    def assignment(self, t):
        miss = t // self.assign_slots != self.cache_epoch or self.current() not in self.cache
        t0 = perf_counter()
        out = super().assignment(t)
        if miss:
            self.tm["hap"].append(perf_counter() - t0)
        return out

    def plan(self, t, queue):
        n0 = len(self.tm["hap"])
        t0 = perf_counter()
        out = super().plan(t, queue)
        if len(self.tm["hap"]) == n0:  # slots without an HAP run
            self.tm["plan"].append(perf_counter() - t0)
        return out

    def decide(self, rep, t):
        t0 = perf_counter()
        out = super().decide(rep, t)
        self.tm["fusion"].append(perf_counter() - t0)
        return out

    def feedback(self, t, fb):
        n0 = len(self.tm["predictor"])
        t0 = perf_counter()
        super().feedback(t, fb)
        self.tm["trust"].append(perf_counter() - t0 - sum(self.tm["predictor"][n0:]))

    def epoch(self, t, st):
        t0 = perf_counter()
        super().epoch(t, st)
        if self.drl and self.agent is not None:
            self.tm["dqn"].append(perf_counter() - t0)


def op_counts(N, M, H, dqn_macs, fe=1500, Q=64):
    """Approximate arithmetic operations per call of every component (see the module docstring)."""
    hap = fe * N * M * (np.log2(M) + 12)
    return {"fusion": 6 * N * M, "plan": 2 * N * M, "trust": N * M * (36 + np.log2(N)),
            "predictor": M * (4 * H * (H + 2) + 5 * H), "dqn": dqn_macs, "pd_update": N * M * (5 * Q + 10),
            "hap": hap, "hap_all": 9 * hap}


def hap_all_actions(sch, seed):
    """Time to precompute the assignment of all 9 (alpha, G) actions, as the FC would once per period."""
    rng = np.random.default_rng(seed)
    t0 = perf_counter()
    for alpha, G in ACTIONS:
        k = max(1, round(alpha * sch.M))
        for idx in form_groups(sch.K.mean(1), G):
            optimise_assignment(sch.K[idx], k, sch.optimizer, rng=np.random.default_rng(rng.integers(1 << 31)))
    return perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n-su", default="10,20,40,80")
    ap.add_argument("--duration", type=float, default=40.0, help="simulated seconds per run")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.n_su, a.duration, a.seeds = "10,20", 4.0, 1
    det_dir = RESULTS_DIR / "detectors" / a.dataset
    models = RESULTS_DIR / "models" / a.dataset
    out = RESULTS_DIR / "overhead" / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    ensure_exported(models)

    rows, H, dqn_macs = [], None, None
    for n in [int(v) for v in a.n_su.split(",")]:
        for seed in range(a.seeds):
            cfg = SimConfig(n_su=n, duration_s=a.duration)
            dets, ctx = _context(det_dir, models, cfg.local_pfa)
            if "dqn" not in ctx or "predictor" not in ctx:
                raise FileNotFoundError(f"trained predictor/DQN missing in {models}; run step 05 first")
            H = ctx["predictor"]["lstm.weight_hh_l0"].shape[1]
            dqn_macs = int(sum(W.size for W, _ in ctx["dqn"].layers))
            sch = TimedADECO()
            t0 = perf_counter()
            Simulator(cfg, sch, 1000 + seed, dets, ctx).run()
            wall = perf_counter() - t0
            sch.tm["hap_all"] = [hap_all_actions(sch, seed)]
            for k, v in sch.tm.items():
                v = np.asarray(v) * 1e3
                rows.append({"n_su": n, "n_ch": cfg.n_ch, "seed": seed, "component": k, "calls": len(v),
                             "mean_ms": v.mean() if len(v) else np.nan,
                             "p99_ms": np.percentile(v, 99) if len(v) else np.nan,
                             "max_ms": v.max() if len(v) else np.nan, "sim_wall_s": wall})
            print(f"N = {n:3d} seed {seed}: simulated {a.duration:g} s in {wall:.1f} s; "
                  + ", ".join(f"{k} {1e3 * np.mean(v):.3f} ms" for k, v in sch.tm.items() if len(v)), flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(out / "overhead_raw.csv", index=False)

    cfg = SimConfig()
    bud = budgets(cfg)
    summ = (raw.groupby(["n_su", "component"])
            .agg(calls=("calls", "sum"), mean_ms=("mean_ms", "mean"), p99_ms=("p99_ms", "max"),
                 max_ms=("max_ms", "max")).reset_index())
    summ["label"] = summ.component.map(lambda k: COMPONENTS[k][0])
    summ["runs_every"] = summ.component.map(lambda k: COMPONENTS[k][2])
    summ["budget_ms"] = summ.component.map(bud)
    summ["ops_per_call"] = [op_counts(n, cfg.n_ch, H, dqn_macs)[k] for n, k in zip(summ.n_su, summ.component)]
    summ["mean_share_%"] = 100 * summ.mean_ms / summ.budget_ms
    summ["p99_share_%"] = 100 * summ.p99_ms / summ.budget_ms
    order = {k: i for i, k in enumerate(COMPONENTS)}
    summ = summ.sort_values(["n_su", "component"], key=lambda s: s.map(order) if s.name == "component" else s)
    summ.to_csv(out / "overhead_summary.csv", index=False)
    (out / "overhead_info.json").write_text(json.dumps({
        "machine": platform.processor() or platform.machine(), "python": platform.python_version(),
        "cpu_count": os.cpu_count(), "blas_threads": os.environ.get("OMP_NUM_THREADS"),
        "duration_s": a.duration, "seeds": a.seeds, "n_ch": cfg.n_ch,
        "hap": {"max_fe": 1500, "pop": 20}, "lstm_hidden": int(H), "dqn_macs": dqn_macs, "budgets_ms": bud},
        indent=2))

    make_figure(summ, bud, cfg.n_ch, a.dataset)
    print(summ[["n_su", "label", "calls", "ops_per_call", "mean_ms", "p99_ms", "budget_ms", "p99_share_%"]]
          .to_string(index=False))


def make_figure(summ, bud, n_ch, ds):
    """p99 time / budget vs N, legend at the right (page wide), from overhead_summary.csv."""
    plotting.setup()
    fig, ax = plotting.subplots(height=3.3)
    for i, k in enumerate(COMPONENTS):
        g = summ[summ.component == k]
        if g.empty:
            continue
        ax.plot(g.n_su, g["p99_share_%"], color=SLOTS[i], marker=MARKERS[i], ls=LINES[i],
                label=f"{COMPONENTS[k][0]} (budget {bud[k]:g} ms)")
    ns = sorted(summ.n_su.unique())
    ax.axhline(100, color="#666666", lw=0.8, ls=":")
    ax.text(ns[-1], 85, "budget", fontsize=plotting.FS_SMALL, color="#666666", ha="right", va="top")
    ax.set_yscale("log")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [str(v) for v in ns])
    ax.minorticks_off()
    ax.set_xlabel("Number of secondary users N (M = %d channels)" % n_ch)
    ax.set_ylabel("99th-percentile time / budget (%)")
    fig.legend(loc="outside lower center", ncol=2)
    plotting.save(fig, "overhead", f"overhead/{ds}")


if __name__ == "__main__":
    main()
