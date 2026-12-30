"""Run the complete ADECO-CRN pipeline for one dataset.

    python -I run_all.py --dataset RML2016.10a --raw data/raw/RML2016.10a.tar.bz2
    python -I run_all.py --dataset synth_rayleigh            # synthetic data, no download needed
    python -I run_all.py --dataset RML2016.10a --steps 06,07 # only some steps
    python -I run_all.py --dataset synth_rayleigh --quick    # small run counts, for a smoke test

Each step writes its log to results/logs/<step>_<dataset>.log.
"""
import argparse
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent


def keep_awake():
    """Windows: ask the system not to go to sleep while this process runs (the request ends with the
    process; power settings are not changed and the screen may still turn off)."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # CONTINUOUS | SYSTEM_REQUIRED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--raw", default=None, help="RadioML archive for step 00")
    ap.add_argument("--steps", default="00,01,02,02b,05,03,04,06,07,12,08,10,11")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="keep trained networks and the feature subset that exist")
    a = ap.parse_args()
    q, u = a.quick, a.reuse
    ds = ["--dataset", a.dataset]
    steps = {
        "00": (["experiments/00_prepare_data.py"] +
               (["--source", "radioml", "--path", a.raw] if a.raw else
                ["--source", "synthetic", "--channel", a.dataset.replace("synth_", ""), "--name", a.dataset])),
        "01": ["experiments/01_benchmark_optimizers.py"] + (["--runs", "5", "--max-fe", "6000"] if q else []),
        "02": ["experiments/02_train_detectors.py", *ds] + (["--reuse-fs"] if u else []) + (["--seeds", "1", "--epochs", "3"] if q else []),
        "02b": ["experiments/02b_robustness.py", *ds] + (["--reuse"] if u else []) + (["--seeds", "1", "--epochs", "3"] if q else []),
        "05": ["experiments/05_train_predictor_drl.py", *ds] + (["--skip-predictor", "--reuse-dqn"] if u else []) +
              (["--rounds", "3", "--dqn-seeds", "2", "--eval-conditions", "8"] if q else []),
        "03": ["experiments/03_transfer_learning.py", *ds] + (["--seeds", "1", "--epochs", "3"] if q else []),
        "04": ["experiments/04_fusion_byzantine.py", *ds] + (["--runs", "3", "--slots", "1000"] if q else []),
        "06": ["experiments/06_network_experiments.py", *ds] + (["--runs", "3", "--duration", "20"] if q else []),
        "07": ["experiments/07_ablation_sensitivity.py", *ds] + (["--runs", "3", "--duration", "20"] if q else []),
        "08": ["experiments/08_make_report.py", *ds],
        "09": ["experiments/09_claims_table.py", *ds],
        "10": ["experiments/10_paper_figures.py", *ds],
        "11": ["experiments/11_architecture_diagrams.py"],  # dataset-independent diagrams
        "12": ["experiments/12_overhead.py", *ds],
    }
    keep_awake()
    logs = ROOT / "results" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for s in a.steps.split(","):
        cmd = [sys.executable, "-I", "-u", *steps[s]]
        log = logs / f"{s}_{a.dataset}.log"
        print(f"[{time.strftime('%H:%M:%S')}] step {s}: {' '.join(steps[s])}  (log: {log})", flush=True)
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as f:
            r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        print(f"    exit {r.returncode} after {(time.time() - t0) / 60:.1f} min", flush=True)
        if r.returncode != 0:
            print(f"    step {s} failed; see {log}")
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
