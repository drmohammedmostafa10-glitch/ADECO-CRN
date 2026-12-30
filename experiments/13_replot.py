"""Redraw every result figure from the saved results, with no training and no simulation.

    python -I experiments/13_replot.py --dataset RML2016.10a
    python -I experiments/13_replot.py --dataset RML2016.10a --only 06,10

Each figure is drawn at its printed size (page width 7.0 in, one column 3.4 in; text 8 pt, smallest 7 pt;
see adeco/plotting.py), so it can be placed in the manuscript without scaling. The plotting code is the
same code the experiment steps call; this script only reads their saved CSV/NPZ/JSON files.
"""
import argparse
import importlib
import json
import pathlib
import sys
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from adeco.utils import RESULTS_DIR as R  # noqa: E402

NET_SHOW = ["power_net_mw", "throughput_bps", "energy_eff_bits_per_mj", "pu_interference"]


def mod(name):
    return importlib.import_module(name)


def f01(ds):
    m = mod("01_benchmark_optimizers")
    cfg = json.loads((R / "optimizers" / "config.json").read_text())
    m.make_figures(cfg["algos"].split(","))


def f02(ds):
    m = mod("02_train_detectors")
    M = pd.read_csv(R / "detectors" / ds / "metrics_per_snr_all_seeds.csv")
    L = int(np.load(R / "detectors" / ds / "scores_Energy_detector.npz")["L"])
    m.make_figures(ds, M, L)


def f02b(ds):
    mod("02b_robustness").make_figure(pd.read_csv(R / "detectors" / ds / "robustness.csv"), ds)


def f03(ds):
    sub = f"transfer/{ds}"
    cfg = json.loads((R / sub / "config.json").read_text())
    mod("03_transfer_learning").make_figure(pd.read_csv(R / sub / "summary.csv"), cfg["protocols"].split(","), sub)


def f04(ds):
    m = mod("04_fusion_byzantine")
    dirs = sorted((R / "fusion").glob(f"{ds}_*"))
    if not dirs:
        raise FileNotFoundError(R / "fusion" / f"{ds}_*")
    for d in dirs:
        m.make_figure(pd.read_csv(d / "summary.csv"), f"fusion/{d.name}")


def f06(ds):
    m = mod("06_network_experiments")
    sub = f"network/{ds}"
    out = R / sub
    load = pd.read_csv(out / "load_summary.csv")
    xl = "Offered load (packet requests/s)"
    m.plot_lines(load, "load", sub, NET_SHOW, xl)
    m.plot_lines(load, "load_detection", sub, ["pd", "pfa", "pdr", "delay_ms"], xl)
    m.plot_breakdown(load, sub)
    for sweep, fn in (("nsu", lambda s: m.plot_lines(s, "nsu", sub, NET_SHOW, "Number of SUs")),
                      ("activity", lambda s: m.plot_activity(s, sub)),
                      ("channel", lambda s: m.plot_lines(s, "channel", sub, NET_SHOW, "PU transmit power (dBm)",
                                                         group="fading"))):
        f = out / f"{sweep}_summary.csv"
        if f.exists():
            fn(pd.read_csv(f))
    f = out / "harvest_budget.csv"
    if f.exists():
        ref = float(load[(load.label == "ADECO-CRN") & (load.x == 500)].power_consumed_mw.iloc[0])
        m.plot_harvest(pd.read_csv(f), sub, ref)


def f07(ds):
    m = mod("07_ablation_sensitivity")
    sub = f"ablation/{ds}"
    m.ABLATIONS.setdefault(m.DRL_BEST, {})  # added in main() of step 07; keeps its place in the bar order
    for kind, fn in (("ablation", m.plot_ablation), ("tradeoff", m.plot_tradeoff), ("byzantine", m.plot_byzantine)):
        f = R / sub / f"{kind}_summary.csv"
        if f.exists():
            fn(pd.read_csv(f), sub)


def f10(ds):
    m = mod("10_paper_figures")
    sub = f"figures/{ds}"
    for name, fn in m.FIGS:
        try:
            msg = fn(ds, sub)
            if msg:
                print(f"  {name}: skipped, {msg}")
        except FileNotFoundError as e:
            print(f"  {name}: skipped, missing {pathlib.Path(str(e).split(': ')[-1]).name}")


def f12(ds):
    out = R / "overhead" / ds
    info = json.loads((out / "overhead_info.json").read_text())
    mod("12_overhead").make_figure(pd.read_csv(out / "overhead_summary.csv"), info["budgets_ms"], info["n_ch"], ds)


STEPS = {"01": f01, "02": f02, "02b": f02b, "03": f03, "04": f04, "06": f06, "07": f07, "10": f10, "12": f12}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="RML2016.10a")
    ap.add_argument("--only", default=None, help="comma-separated steps, e.g. 06,10")
    a = ap.parse_args()
    want = a.only.split(",") if a.only else list(STEPS)
    failed = 0
    for k in want:
        try:
            STEPS[k](a.dataset)
            print(f"step {k}: figures redrawn", flush=True)
        except FileNotFoundError as e:
            print(f"step {k}: skipped, missing {getattr(e, 'filename', None) or e}", flush=True)
        except Exception:
            failed += 1
            print(f"step {k}: FAILED", flush=True)
            traceback.print_exc()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
