"""Population-based optimisers with an explicit function-evaluation (FE) budget.

All optimisers minimise. Every call to the objective is counted, and every method stops at the
same `max_fe`, so comparisons are fair even when a method evaluates more than one candidate per
agent and iteration.

Implemented
    PSO        inertia weight 0.9 -> 0.4, c1 = c2 = 2.0, velocity clamp 0.2 * range, velocity
               reset to 0 on components that hit the domain bound (all PSO moves use this)
    AVOA       African Vultures Optimization Algorithm (Abdollahzadeh et al., 2021), parameters of
               the original paper: p1 = 0.6, p2 = 0.4, p3 = 0.6, L1 = 0.8, L2 = 0.2, w = 2.5
    GWO        Grey Wolf Optimizer (Mirjalili et al., 2014)
    HAP        hybrid AVOA-PSO of ADECO-CRN (Section 5.2): a single population that runs either
               AVOA moves or PSO moves and switches mode when the best fitness stagnates
               (relative improvement < delta for `patience` consecutive iterations). Shared
               best-solution archive {B1, B2}; in PSO mode the social attractor of each particle
               is the AVOA leader R_i chosen by roulette from {B1, B2}, which is how vulture
               knowledge reaches the particles; personal bests found in either mode guide PSO.
    HAP-seq    variant that applies an AVOA move and then a PSO move to every agent in each
               iteration and keeps the better one (2 FE per agent per iteration).
Each optimiser returns a Result with the best solution and the best-so-far curve sampled against
the number of FEs used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import gamma, pi, sin

import numpy as np


@dataclass
class Result:
    x: np.ndarray
    f: float
    fe_curve: np.ndarray  # FE count at each record
    f_curve: np.ndarray   # best-so-far at that FE count
    n_fe: int
    extra: dict = field(default_factory=dict)


class _Budget:
    def __init__(self, func, max_fe):
        self.func, self.max_fe, self.n = func, max_fe, 0
        self.best_f, self.best_x = np.inf, None
        self.fe_hist, self.f_hist = [], []

    def left(self):
        return self.max_fe - self.n

    def __call__(self, X):
        X = np.atleast_2d(X)
        k = min(len(X), self.left())
        if k <= 0:
            return np.full(len(X), np.inf)
        f = np.full(len(X), np.inf)
        f[:k] = self.func(X[:k])
        self.n += k
        i = int(np.argmin(f))
        if f[i] < self.best_f:
            self.best_f, self.best_x = float(f[i]), X[i].copy()
        self.fe_hist.append(self.n)
        self.f_hist.append(self.best_f)
        return f

    def result(self, **extra):
        return Result(self.best_x, self.best_f, np.array(self.fe_hist), np.array(self.f_hist),
                      self.n, extra)


def _pso_step(X, V, lb, ub):
    """Position update with velocity reset on the components that leave the domain."""
    Xn = X + V
    out = (Xn < lb) | (Xn > ub)
    V = np.where(out, 0.0, V)
    return np.clip(Xn, lb, ub), V


def _bounds(lb, ub, dim):
    lb = np.full(dim, lb, float) if np.isscalar(lb) else np.asarray(lb, float)
    ub = np.full(dim, ub, float) if np.isscalar(ub) else np.asarray(ub, float)
    return lb, ub


def levy(shape, rng, beta=1.5):
    sigma = (gamma(1 + beta) * sin(pi * beta / 2)
             / (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.normal(0, sigma, shape)
    v = rng.normal(0, 1, shape)
    return u / np.abs(v) ** (1 / beta)


# --------------------------------------------------------------------------------------- PSO
def pso(func, dim, lb, ub, max_fe, pop=30, rng=None, w_max=0.9, w_min=0.4, c1=2.0, c2=2.0,
        vclamp=0.2, X0=None):
    rng = rng or np.random.default_rng()
    lb, ub = _bounds(lb, ub, dim)
    B = _Budget(func, max_fe)
    X = rng.uniform(lb, ub, (pop, dim)) if X0 is None else X0.copy()
    V = np.zeros_like(X)
    vmax = vclamp * (ub - lb)
    fit = B(X)
    P, pf = X.copy(), fit.copy()
    T = max(1, max_fe // pop - 1)
    t = 0
    while B.left() > 0:
        t += 1
        w = w_max - (w_max - w_min) * min(t / T, 1.0)
        g = P[np.argmin(pf)]
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = np.clip(w * V + c1 * r1 * (P - X) + c2 * r2 * (g - X), -vmax, vmax)
        X, V = _pso_step(X, V, lb, ub)
        fit = B(X)
        imp = fit < pf
        P[imp], pf[imp] = X[imp], fit[imp]
    return B.result()


# -------------------------------------------------------------------------------------- AVOA
class _AVOAOps:
    """AVOA position update for one agent, following the authors' reference code."""

    def __init__(self, lb, ub, rng, p1=0.6, p2=0.4, p3=0.6, L1=0.8, w=2.5):
        self.lb, self.ub, self.rng = lb, ub, rng
        self.p1, self.p2, self.p3, self.L1, self.w = p1, p2, p3, L1, w

    def p_factor(self, t, T):
        r = self.rng
        a = r.uniform(-2, 2) * (np.sin(pi / 2 * t / T) ** self.w + np.cos(pi / 2 * t / T) - 1)
        return (2 * r.random() + 1) * (1 - t / T) + a

    def leader(self, b1, b2):
        return b1 if self.rng.random() < self.L1 else b2

    def move(self, x, b1, b2, P1):
        r, lb, ub = self.rng, self.lb, self.ub
        R = self.leader(b1, b2)
        F = P1 * (2 * r.random() - 1)
        if abs(F) >= 1:  # exploration
            if r.random() < self.p1:
                xn = R - np.abs(2 * r.random() * R - x) * F
            else:
                xn = R - F + r.random() * ((ub - lb) * r.random() + lb)
        elif abs(F) < 0.5:  # exploitation, phase 2 in the paper
            if r.random() < self.p2:
                d1 = b1 - x ** 2
                d2 = b2 - x ** 2
                d1 = np.where(np.abs(d1) < 1e-12, 1e-12, d1)
                d2 = np.where(np.abs(d2) < 1e-12, 1e-12, d2)
                A = b1 - (b1 * x) / d1 * F
                Bv = b2 - (b2 * x) / d2 * F
                xn = (A + Bv) / 2
            else:
                xn = R - np.abs(R - x) * F * levy(x.shape, r)
        else:  # exploitation, phase 1
            if r.random() < self.p3:
                xn = np.abs(2 * r.random() * R - x) * (F + r.random()) - (R - x)
            else:
                s1 = R * (r.random() * x / (2 * pi)) * np.cos(x)
                s2 = R * (r.random() * x / (2 * pi)) * np.sin(x)
                xn = R - (s1 + s2)
        xn = np.where(np.isfinite(xn), xn, r.uniform(lb, ub))
        return np.clip(xn, lb, ub), R


def _two_best(X, f):
    o = np.argsort(f)
    return X[o[0]].copy(), f[o[0]], X[o[1]].copy(), f[o[1]]


def _update_archive(b1, f1, b2, f2, X, f):
    for i in np.argsort(f)[:2]:
        if f[i] < f1:
            b2, f2 = b1, f1
            b1, f1 = X[i].copy(), f[i]
        elif f1 < f[i] < f2:
            b2, f2 = X[i].copy(), f[i]
    return b1, f1, b2, f2


def avoa(func, dim, lb, ub, max_fe, pop=30, rng=None, X0=None, **kw):
    rng = rng or np.random.default_rng()
    lb, ub = _bounds(lb, ub, dim)
    B = _Budget(func, max_fe)
    ops = _AVOAOps(lb, ub, rng, **kw)
    X = rng.uniform(lb, ub, (pop, dim)) if X0 is None else X0.copy()
    fit = B(X)
    b1, f1, b2, f2 = _two_best(X, fit)
    T = max(1, max_fe // pop - 1)
    t = 0
    while B.left() > 0:
        t += 1
        P1 = ops.p_factor(min(t, T), T)
        X = np.array([ops.move(X[i], b1, b2, P1)[0] for i in range(pop)])
        fit = B(X)
        b1, f1, b2, f2 = _update_archive(b1, f1, b2, f2, X, fit)
    return B.result()


# --------------------------------------------------------------------------------------- GWO
def gwo(func, dim, lb, ub, max_fe, pop=30, rng=None, X0=None):
    rng = rng or np.random.default_rng()
    lb, ub = _bounds(lb, ub, dim)
    B = _Budget(func, max_fe)
    X = rng.uniform(lb, ub, (pop, dim)) if X0 is None else X0.copy()
    fit = B(X)
    leaders = [(np.inf, None)] * 3

    def upd(leaders, X, fit):
        allc = leaders + [(fit[i], X[i].copy()) for i in range(len(X))]
        allc = [c for c in allc if c[1] is not None]
        allc.sort(key=lambda c: c[0])
        out, seen = [], set()
        for c in allc:
            key = c[1].tobytes()
            if key not in seen:
                out.append(c); seen.add(key)
            if len(out) == 3:
                break
        while len(out) < 3:
            out.append(out[-1])
        return out

    leaders = upd(leaders, X, fit)
    T = max(1, max_fe // pop - 1)
    t = 0
    while B.left() > 0:
        t += 1
        a = 2 - 2 * min(t / T, 1.0)
        Xn = np.zeros_like(X)
        for _, L in leaders:
            A = 2 * a * rng.random(X.shape) - a
            C = 2 * rng.random(X.shape)
            Xn += L - A * np.abs(C * L - X)
        X = np.clip(Xn / 3, lb, ub)
        fit = B(X)
        leaders = upd(leaders, X, fit)
    return B.result()


# ------------------------------------------------------------------------- Hybrid AVOA-PSO
def hap(func, dim, lb, ub, max_fe, pop=30, rng=None, X0=None, delta=1e-3, patience=5,
        w_max=0.9, w_min=0.4, c1=2.0, c2=2.0, vclamp=0.2, start_mode="AVOA", **avoa_kw):
    """Hybrid AVOA-PSO with stagnation-triggered switching (ADECO-CRN, Section 5.2)."""
    rng = rng or np.random.default_rng()
    lb, ub = _bounds(lb, ub, dim)
    B = _Budget(func, max_fe)
    ops = _AVOAOps(lb, ub, rng, **avoa_kw)
    X = rng.uniform(lb, ub, (pop, dim)) if X0 is None else X0.copy()
    V = np.zeros_like(X)
    vmax = vclamp * (ub - lb)
    fit = B(X)
    P, pf = X.copy(), fit.copy()
    b1, f1, b2, f2 = _two_best(X, fit)
    T = max(1, max_fe // pop - 1)
    mode, stall, t = start_mode, 0, 0
    modes, switches = [], 0
    while B.left() > 0:
        t += 1
        f_before = f1
        tt = min(t, T)
        if mode == "AVOA":
            P1 = ops.p_factor(tt, T)
            Xn = np.array([ops.move(X[i], b1, b2, P1)[0] for i in range(pop)])
            V = np.clip(Xn - X, -vmax, vmax)  # keep the trajectory as momentum for PSO mode
            X = Xn
        else:
            w = w_max - (w_max - w_min) * tt / T
            R = np.array([ops.leader(b1, b2) for _ in range(pop)])  # vulture leader as attractor
            r1, r2 = rng.random(X.shape), rng.random(X.shape)
            V = np.clip(w * V + c1 * r1 * (P - X) + c2 * r2 * (R - X), -vmax, vmax)
            X, V = _pso_step(X, V, lb, ub)
        fit = B(X)
        imp = fit < pf
        P[imp], pf[imp] = X[imp], fit[imp]
        b1, f1, b2, f2 = _update_archive(b1, f1, b2, f2, X, fit)
        rel = (f_before - f1) / max(abs(f_before), 1e-300) if np.isfinite(f_before) else 1.0
        stall = stall + 1 if rel < delta else 0
        modes.append(mode)
        if stall >= patience:
            mode = "PSO" if mode == "AVOA" else "AVOA"
            stall, switches = 0, switches + 1
    frac_pso = float(np.mean([m == "PSO" for m in modes])) if modes else 0.0
    return B.result(switches=switches, frac_pso_iterations=frac_pso)


def hap_adaptive(func, dim, lb, ub, max_fe, pop=30, rng=None, X0=None, w_max=0.9, w_min=0.4,
                 c1=2.0, c2=2.0, vclamp=0.2, p_init=0.5, p_min=0.1, p_max=0.9, lp=10, **avoa_kw):
    """Hybrid AVOA-PSO with success-rate-based adaptive operator selection (HAP-A).

    Every agent applies an AVOA move with probability p and a PSO move otherwise (1 FE per agent
    per iteration). p is re-estimated from the success rates of both operators over the last `lp`
    iterations (success = the move improved the agent's personal best), so the search shifts
    toward whichever operator is currently productive.
    """
    rng = rng or np.random.default_rng()
    lb, ub = _bounds(lb, ub, dim)
    B = _Budget(func, max_fe)
    ops = _AVOAOps(lb, ub, rng, **avoa_kw)
    X = rng.uniform(lb, ub, (pop, dim)) if X0 is None else X0.copy()
    V = np.zeros_like(X)
    vmax = vclamp * (ub - lb)
    fit = B(X)
    P, pf = X.copy(), fit.copy()
    b1, f1, b2, f2 = _two_best(X, fit)
    T = max(1, max_fe // pop - 1)
    p, t = p_init, 0
    hist = []  # (n_avoa, succ_avoa, n_pso, succ_pso) per iteration
    p_trace = []
    while B.left() > 0:
        t += 1
        tt = min(t, T)
        use_a = rng.random(pop) < p
        Xn = X.copy()
        if use_a.any():
            P1 = ops.p_factor(tt, T)
            for i in np.flatnonzero(use_a):
                Xn[i] = ops.move(X[i], b1, b2, P1)[0]
        if (~use_a).any():
            k = np.flatnonzero(~use_a)
            w = w_max - (w_max - w_min) * tt / T
            R = np.array([ops.leader(b1, b2) for _ in k])
            r1, r2 = rng.random((len(k), dim)), rng.random((len(k), dim))
            V[k] = np.clip(w * V[k] + c1 * r1 * (P[k] - X[k]) + c2 * r2 * (R - X[k]), -vmax, vmax)
            Xn[k], V[k] = _pso_step(X[k], V[k], lb, ub)
        if use_a.any():
            V[use_a] = np.clip(Xn[use_a] - X[use_a], -vmax, vmax)
        X = Xn
        fit = B(X)
        imp = fit < pf
        hist.append((use_a.sum(), (imp & use_a).sum(), (~use_a).sum(), (imp & ~use_a).sum()))
        P[imp], pf[imp] = X[imp], fit[imp]
        b1, f1, b2, f2 = _update_archive(b1, f1, b2, f2, X, fit)
        if t % lp == 0:
            h = np.array(hist[-lp:], float)
            sa = (h[:, 1].sum() + 1) / (h[:, 0].sum() + 2)
            sp = (h[:, 3].sum() + 1) / (h[:, 2].sum() + 2)
            p = float(np.clip(sa / (sa + sp), p_min, p_max))
        p_trace.append(p)
    return B.result(mean_p_avoa=float(np.mean(p_trace)) if p_trace else p_init)


def hap_seq(func, dim, lb, ub, max_fe, pop=30, rng=None, X0=None, w_max=0.9, w_min=0.4,
            c1=1.5, c2=2.0, vclamp=0.2, **avoa_kw):
    """AVOA move followed by a PSO move for every agent, greedy choice (2 FE / agent / iter)."""
    rng = rng or np.random.default_rng()
    lb, ub = _bounds(lb, ub, dim)
    B = _Budget(func, max_fe)
    ops = _AVOAOps(lb, ub, rng, **avoa_kw)
    X = rng.uniform(lb, ub, (pop, dim)) if X0 is None else X0.copy()
    V = np.zeros_like(X)
    vmax = vclamp * (ub - lb)
    fit = B(X)
    P, pf = X.copy(), fit.copy()
    b1, f1, b2, f2 = _two_best(X, fit)
    T = max(1, max_fe // (2 * pop) - 1)
    t = 0
    while B.left() > 0:
        t += 1
        tt = min(t, T)
        P1 = ops.p_factor(tt, T)
        Xa = np.array([ops.move(X[i], b1, b2, P1)[0] for i in range(pop)])
        fa = B(Xa)
        w = w_max - (w_max - w_min) * tt / T
        g = P[np.argmin(pf)]
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = np.clip(w * V + c1 * r1 * (P - Xa) + c2 * r2 * (g - Xa), -vmax, vmax)
        Xp, V = _pso_step(Xa, V, lb, ub)
        fp = B(Xp)
        use_p = fp < fa
        X = np.where(use_p[:, None], Xp, Xa)
        fit = np.where(use_p, fp, fa)
        imp = fit < pf
        P[imp], pf[imp] = X[imp], fit[imp]
        b1, f1, b2, f2 = _update_archive(b1, f1, b2, f2, X, fit)
    return B.result()


OPTIMIZERS = {"PSO": pso, "AVOA": avoa, "GWO": gwo, "HAP": hap, "HAP-A": hap_adaptive,
              "HAP-seq": hap_seq}
DISPLAY = {"PSO": "PSO", "AVOA": "AVOA", "GWO": "GWO", "HAP": "Hybrid AVOA-PSO (switching)",
           "HAP-A": "Hybrid AVOA-PSO (adaptive)", "HAP-seq": "AVOA-PSO (sequential)"}
