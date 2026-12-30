"""Classical benchmark functions F1-F13 (Yao et al., 1999), optionally shifted.

Several metaheuristics (AVOA and GWO among them) contain operators that pull agents toward
the origin. On functions whose optimum is exactly at the origin this bias looks like
excellent convergence (errors of 1e-45 on Sphere) but says nothing about search ability.
The shifted variant moves the optimum to a random point o, f_s(x) = f(x - o + x*), which
removes that artefact; results on both variants should be reported.
F8 (Schwefel 2.26) is never shifted: its optimum is not at the origin, and shifting would move
part of the domain outside the region where its known optimum value holds.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _u(x, a, k, m):
    return k * ((x - a) ** m) * (x > a) + k * ((-x - a) ** m) * (x < -a)


def f1(x):  # Sphere
    return np.sum(x ** 2, axis=-1)


def f2(x):  # Schwefel 2.22
    ax = np.abs(x)
    return np.sum(ax, axis=-1) + np.prod(np.minimum(ax, 1e10), axis=-1)


def f3(x):  # Schwefel 1.2
    return np.sum(np.cumsum(x, axis=-1) ** 2, axis=-1)


def f4(x):  # Schwefel 2.21
    return np.max(np.abs(x), axis=-1)


def f5(x):  # Rosenbrock (optimum at 1)
    return np.sum(100 * (x[..., 1:] - x[..., :-1] ** 2) ** 2 + (x[..., :-1] - 1) ** 2, axis=-1)


def f6(x):  # Step
    return np.sum(np.floor(x + 0.5) ** 2, axis=-1)


def f7(x, rng=None):  # Quartic with noise
    rng = rng or np.random.default_rng()
    i = np.arange(1, x.shape[-1] + 1)
    return np.sum(i * x ** 4, axis=-1) + rng.random(x.shape[:-1])


def f8(x):  # Schwefel 2.26
    return -np.sum(x * np.sin(np.sqrt(np.abs(x))), axis=-1)


def f9(x):  # Rastrigin
    return np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x) + 10, axis=-1)


def f10(x):  # Ackley
    d = x.shape[-1]
    return (-20 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2, axis=-1) / d))
            - np.exp(np.sum(np.cos(2 * np.pi * x), axis=-1) / d) + 20 + np.e)


def f11(x):  # Griewank
    i = np.arange(1, x.shape[-1] + 1)
    return np.sum(x ** 2, axis=-1) / 4000 - np.prod(np.cos(x / np.sqrt(i)), axis=-1) + 1


def f12(x):  # Penalized 1 (optimum at -1)
    d = x.shape[-1]
    y = 1 + (x + 1) / 4
    t = (10 * np.sin(np.pi * y[..., 0]) ** 2
         + np.sum((y[..., :-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * y[..., 1:]) ** 2), axis=-1)
         + (y[..., -1] - 1) ** 2)
    return np.pi / d * t + np.sum(_u(x, 10, 100, 4), axis=-1)


def f13(x):  # Penalized 2 (optimum at 1)
    t = (np.sin(3 * np.pi * x[..., 0]) ** 2
         + np.sum((x[..., :-1] - 1) ** 2 * (1 + np.sin(3 * np.pi * x[..., 1:]) ** 2), axis=-1)
         + (x[..., -1] - 1) ** 2 * (1 + np.sin(2 * np.pi * x[..., -1]) ** 2))
    return 0.1 * t + np.sum(_u(x, 5, 100, 4), axis=-1)


# name, function, lower, upper, optimum location x*, optimum value per dimension rule
_TABLE = {
    "F1": ("Sphere", f1, -100, 100, 0.0),
    "F2": ("Schwefel 2.22", f2, -10, 10, 0.0),
    "F3": ("Schwefel 1.2", f3, -100, 100, 0.0),
    "F4": ("Schwefel 2.21", f4, -100, 100, 0.0),
    "F5": ("Rosenbrock", f5, -30, 30, 1.0),
    "F6": ("Step", f6, -100, 100, 0.0),
    "F7": ("Quartic+noise", f7, -1.28, 1.28, 0.0),
    "F8": ("Schwefel 2.26", f8, -500, 500, 420.9687),
    "F9": ("Rastrigin", f9, -5.12, 5.12, 0.0),
    "F10": ("Ackley", f10, -32, 32, 0.0),
    "F11": ("Griewank", f11, -600, 600, 0.0),
    "F12": ("Penalized 1", f12, -50, 50, -1.0),
    "F13": ("Penalized 2", f13, -50, 50, 1.0),
}
UNIMODAL = ["F1", "F2", "F3", "F4", "F5", "F6", "F7"]
MULTIMODAL = ["F8", "F9", "F10", "F11", "F12", "F13"]


@dataclass
class Problem:
    fid: str
    name: str
    dim: int
    lb: float
    ub: float
    f_opt: float
    shifted: bool
    _f: object
    _shift: np.ndarray | None
    _rng: np.random.Generator

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        Z = X - self._shift if self._shift is not None else X
        if self.fid == "F7":
            return self._f(Z, self._rng)
        return self._f(Z)


def get_problem(fid: str, dim: int = 30, shifted: bool = False, seed: int = 12345) -> Problem:
    name, f, lb, ub, xstar = _TABLE[fid]
    rng = np.random.default_rng(seed)
    shift = None
    if shifted and fid != "F8":
        # new optimum p uniformly inside 80 % of the domain; f_s(x) = f(x - (p - x*))
        p = rng.uniform(0.8 * lb, 0.8 * ub, size=dim)
        shift = p - xstar
    f_opt = -418.9829 * dim if fid == "F8" else 0.0
    return Problem(fid, name, dim, lb, ub, f_opt, shifted and fid != "F8", f, shift,
                   np.random.default_rng(seed + 1))
