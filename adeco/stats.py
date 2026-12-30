"""Statistics used when reporting results: confidence intervals and non-parametric tests."""
from __future__ import annotations

import numpy as np
from scipy import stats


def mean_ci(x, conf: float = 0.95):
    """Mean and half-width of the Student-t confidence interval."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n == 0:
        return np.nan, np.nan
    m = x.mean()
    if n < 2:
        return m, 0.0
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, h


def wilcoxon_signed_rank(a, b):
    """Paired test (same seeds / topologies for both methods). Returns p-value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)


def holm(pvals):
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, float)
    o = np.argsort(p)
    adj = np.minimum(1.0, np.maximum.accumulate(p[o] * (p.size - np.arange(p.size))))
    out = np.empty_like(p)
    out[o] = adj
    return out


def ranksum(a, b):
    """Unpaired Wilcoxon rank-sum (Mann-Whitney U) test. Returns p-value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a, b) and np.ptp(np.concatenate([a, b])) == 0:
        return 1.0
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)


def sign_vs(a, b, alpha: float = 0.05, minimize: bool = True, paired: bool = False) -> str:
    """'+' if a is significantly better than b, '-' if worse, '=' otherwise."""
    p = wilcoxon_signed_rank(a, b) if paired else ranksum(a, b)
    if p >= alpha:
        return "="
    better = np.median(a) < np.median(b) if minimize else np.median(a) > np.median(b)
    return "+" if better else "-"


def friedman_ranks(results: dict[str, np.ndarray], minimize: bool = True):
    """Average Friedman rank of each method over problems.

    results[method] is an array (n_problems,) of a summary value (e.g. mean error).
    Returns (dict method->mean rank, Friedman chi2 p-value).
    """
    names = list(results)
    M = np.vstack([results[k] for k in names]).T  # problems x methods
    R = np.apply_along_axis(lambda r: stats.rankdata(r if minimize else -r), 1, M)
    mean_rank = dict(zip(names, R.mean(axis=0)))
    p = np.nan
    if M.shape[1] >= 3 and M.shape[0] >= 2:
        p = float(stats.friedmanchisquare(*[M[:, j] for j in range(M.shape[1])]).pvalue)
    return mean_rank, p
