"""Paths, seeding and small I/O helpers shared by all experiments."""
from __future__ import annotations

import json
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"


def ensure_dirs(*paths: Path) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # torch is optional for the non-DL experiments
        pass


def save_json(obj, path: Path) -> None:
    path = Path(path)
    ensure_dirs(path.parent)

    def _conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))

    path.write_text(json.dumps(obj, indent=2, default=_conv), encoding="utf-8")


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def timer(label: str):
    t0 = time.perf_counter()
    yield
    print(f"[{label}] {time.perf_counter() - t0:.1f} s", flush=True)


def torch_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def n_workers(requested: int = -2, mb_per_worker: int = 400, n_tasks: int | None = None,
              reserve_mb: int = 1500) -> int:
    """Number of parallel worker processes that fits in the free RAM.

    `requested` follows the joblib convention (-1 = all cores, -2 = all but one). The result is
    additionally limited to (available RAM - reserve_mb) / mb_per_worker and to the number of tasks,
    so that long runs do not die with out-of-memory errors when other applications are open.
    """
    import os

    cpus = os.cpu_count() or 1
    n = requested if requested > 0 else max(1, cpus + 1 + requested)
    try:
        import psutil

        avail_mb = psutil.virtual_memory().available / 2 ** 20
        n = min(n, max(1, int((avail_mb - reserve_mb) // mb_per_worker)))
    except ImportError:
        n = min(n, 8)
    if n_tasks is not None:
        n = min(n, max(1, n_tasks))
    return int(n)
