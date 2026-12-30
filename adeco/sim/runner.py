"""Parallel execution of simulation jobs and result aggregation.

A job is a dict: {"cfg": {SimConfig overrides}, "scheme": name, "kwargs": {...}, "seed": int,
"label": display name, plus any tags}. Seeds are shared across schemes, so every scheme sees the same
topology, PU activity and traffic for a given seed (common random numbers, paired comparisons).
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed, parallel_config

from ..stats import mean_ci, wilcoxon_signed_rank
from ..utils import n_workers
from .detector_model import load_detectors
from .online import MLPPolicy, ensure_exported, load_weights
from .simulator import SCHEMES, SimConfig, Simulator

_CACHE: dict = {}


def _context(det_dir, models_dir, pfa):
    key = (str(det_dir), str(models_dir), pfa)
    if key not in _CACHE:
        dets = load_detectors(Path(det_dir), pfa)
        if "CNN" not in dets:
            raise FileNotFoundError(f"no CNN score pool in {det_dir}; run 02_train_detectors.py and 02b_robustness.py first")
        ctx = {}
        pp = Path(models_dir) / "pu_predictor.npz"
        if pp.exists():
            ctx["predictor"] = load_weights(pp)
        dq = Path(models_dir) / "dqn.npz"
        if dq.exists():
            ctx["dqn"] = MLPPolicy(load_weights(dq))
        _CACHE[key] = (dets, ctx)
    return _CACHE[key]


def run_job(job, det_dir, models_dir):
    cfg = SimConfig(**job.get("cfg", {}))
    dets, ctx = _context(det_dir, models_dir, cfg.local_pfa)
    sch = SCHEMES[job["scheme"]](**job.get("kwargs", {}))
    if job.get("local_detector"):  # give a baseline the same local detector as ADECO-CRN
        sch.detector = job["local_detector"]
    t0 = time.perf_counter()
    m = Simulator(cfg, sch, job["seed"], dets, ctx).run()
    tags = {k: v for k, v in job.items() if k not in ("cfg", "kwargs")}
    return {**tags, **{f"cfg_{k}": v for k, v in job.get("cfg", {}).items()}, "wall_s": time.perf_counter() - t0, **m}


def run_jobs(jobs, det_dir, models_dir, n_jobs=-2, verbose=5):
    """Workers are torch-free (numpy inference) and single-threaded; their number is capped by free RAM."""
    ensure_exported(models_dir)
    jobs = list(jobs)
    n = n_workers(n_jobs, mb_per_worker=200, n_tasks=len(jobs))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        res = Parallel(n_jobs=n, verbose=verbose, batch_size=1)(
            delayed(run_job)(j, det_dir, models_dir) for j in jobs)
    return pd.DataFrame(res)


def summarise(df, by, metrics):
    rows = []
    for key, g in df.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        row["n_runs"] = len(g)
        for m in metrics:
            row[m], row[m + "_ci95"] = mean_ci(g[m])
        rows.append(row)
    return pd.DataFrame(rows)


def paired_tests(df, by, label_col, ref, metrics):
    """Wilcoxon signed-rank of `ref` vs every other label, paired by seed, within each group."""
    rows = []
    for key, g in df.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        a = g[g[label_col] == ref].set_index("seed")
        for other in g[label_col].unique():
            if other == ref:
                continue
            b = g[g[label_col] == other].set_index("seed")
            common = a.index.intersection(b.index)
            for m in metrics:
                rows.append({**dict(zip(by, key)), "ref": ref, "vs": other, "metric": m,
                             "ref_mean": a.loc[common, m].mean(), "other_mean": b.loc[common, m].mean(),
                             "rel_change_%": 100 * (a.loc[common, m].mean() - b.loc[common, m].mean())
                             / max(abs(b.loc[common, m].mean()), 1e-12),
                             "p_value": wilcoxon_signed_rank(a.loc[common, m], b.loc[common, m])})
    return pd.DataFrame(rows)
