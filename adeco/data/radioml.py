"""RadioML 2016.10a / 2016.10b loading and spectrum-sensing (H0/H1) dataset construction.

Dataset (DeepSig, CC BY-NC-SA 4.0):
    RML2016.10a  11 modulations, SNR -20:2:18 dB, 1000 vectors per (mod, SNR), 2x128 I/Q
    RML2016.10b  10 modulations, SNR -20:2:18 dB, 6000 vectors per (mod, SNR), 2x128 I/Q
Download page: https://www.deepsig.ai/datasets  (an e-mail form gives the download link)

The archive contains a Python-2 pickle. Pickles can execute code when loaded, so the file is
read with a restricted unpickler that only accepts the numpy classes needed to rebuild
arrays; anything else aborts the load.

H0/H1 construction (spectrum sensing as binary hypothesis testing), for data that are not L1-normalised
    H1 : the RadioML vector y = s + n at its labelled SNR
    H0 : complex white Gaussian noise with the same noise power as the H1 vectors of that SNR
Every vector is divided by the noise standard deviation sigma_n(SNR), so that under H0 the
input is CN(0,1) (a detector that knows the noise floor, as an energy detector does).
sigma_n^2(SNR) = mean_k(P_y,k) / (1 + SNR_lin), estimated per SNR group.

L1-normalised vectors (RadioML 2016.10a): the generator divides every vector by its L1 norm, sum_k |y_k| = 1. This
removes the absolute power and leaves a footprint in the shape of every H1 vector (energy CV ~1/3 of Gaussian noise,
energies of the two halves anti-correlated). Gaussian H0 noise without that footprint could be told apart from H1 by
the footprint alone. `build_sensing_dataset` detects the normalisation and then processes both classes identically:
every vector of both classes is rescaled to the energy of an independent complex Gaussian vector of power 1 (H0) or
1 + SNR (H1), i.e. a chi-square energy with mean L * (1 + SNR). The power that the generator removed is thereby
restored as a receiver would observe it; the classes then differ only in the signal and its power. (Rescaling to the
L1 norm of such a vector instead would inflate the energy variance and bias the power of constant-envelope signals.)

The RadioML 2016.10a noise is not white Gaussian either: its I/Q marginals are heavier-tailed (kurtosis 3.12 / 3.06
instead of 3), I and Q powers differ by 2 %, and ~2.2 % of the samples repeat the previous sample (~0.5 % the one
before), in bursts. These properties are the same at every SNR and for every modulation, so they belong to the noise.
H0 noise is therefore not drawn from a Gaussian model but built from the lowest-SNR (-20 dB, signal power 1 % of the
noise) H1 vectors of the same data split (`donor_surrogates`): their non-repeated samples are randomly permuted, which
destroys every temporal structure of the weak signal, and their repeat pattern is re-applied. `leak_check` measures
what is left: a classifier on scale, amplitude-distribution, I/Q-balance and repeat statistics only, next to the
energy statistic alone.

Energy-normalised vectors: if the generator normalised every vector to a fixed energy, all H1 vectors of
one SNR would have (almost) identical energy while H0 energies are chi-square distributed, and a
classifier could separate the classes from that artefact alone. `build_sensing_dataset` measures
the coefficient of variation of per-vector energy and, if it is far below the value expected for
a Gaussian signal, re-draws each H1 vector's energy from (1+SNR)*Gamma(L, 1/L).
"""
from __future__ import annotations

import importlib
import io
import pickle
import tarfile
from pathlib import Path

import numpy as np

_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"blocked global in pickle: {module}.{name}")
        if module.startswith("numpy.core"):
            module = module.replace("numpy.core", "numpy._core", 1)
        return getattr(importlib.import_module(module), name)


def _safe_load(fobj):
    return _SafeUnpickler(fobj, encoding="latin1").load()


def read_radioml_dict(path: str | Path) -> dict:
    """Return {(mod, snr): float32 array (n, 2, 128)} from .tar.bz2 / .pkl / .dat."""
    path = Path(path)
    if path.suffix in (".bz2", ".gz", ".tar") or path.name.endswith((".tar.bz2", ".tar.gz")):
        with tarfile.open(path, "r:*") as tar:
            members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith((".pkl", ".dat"))]
            if not members:
                raise FileNotFoundError(f"no .pkl/.dat member inside {path}")
            with tar.extractfile(members[0]) as f:  # streamed, nothing written to disk
                data = _safe_load(io.BufferedReader(f))
    else:
        with open(path, "rb") as f:
            data = _safe_load(f)
    out = {}
    for k, v in data.items():
        mod = k[0].decode() if isinstance(k[0], bytes) else str(k[0])
        out[(mod, int(k[1]))] = np.asarray(v, dtype=np.float32)
    return out


def dict_to_arrays(d: dict):
    """Flatten a RadioML-style dict to arrays X (n,2,L), mod_idx (n,), snr (n,), mod_names."""
    mods = sorted({k[0] for k in d})
    snrs = sorted({k[1] for k in d})
    X, M, S = [], [], []
    for m in mods:
        for s in snrs:
            if (m, s) not in d:
                continue
            a = d[(m, s)]
            X.append(a)
            M.append(np.full(len(a), mods.index(m), np.int16))
            S.append(np.full(len(a), s, np.int16))
    return np.concatenate(X), np.concatenate(M), np.concatenate(S), mods


def energy_diagnostics(X: np.ndarray, snr: np.ndarray) -> dict:
    """Per-SNR statistics used to detect normalisation artefacts and coloured noise."""
    y = X[:, 0, :].astype(np.float64) + 1j * X[:, 1, :]
    L = y.shape[1]
    p = np.mean(np.abs(y) ** 2, axis=1)
    out = {"L": int(L), "per_snr": {}}
    for s in np.unique(snr):
        ps = p[snr == s]
        out["per_snr"][int(s)] = {
            "mean_power": float(ps.mean()),
            "energy_cv": float(ps.std() / ps.mean()),
        }
    # Averaged periodogram of the lowest-SNR group (almost pure noise). For white noise the
    # spectral flatness (geometric / arithmetic mean) is close to 1 and max/min close to 1;
    # clearly smaller flatness means coloured noise, and H0 must then be coloured to match.
    s0 = int(np.min(snr))
    Y = np.fft.fftshift(np.fft.fft(y[snr == s0], axis=1), axes=1)
    psd = np.mean(np.abs(Y) ** 2, axis=0)
    out["lowest_snr"] = s0
    out["lowest_snr_psd_max_over_min"] = float(psd.max() / psd.min())
    out["lowest_snr_psd_flatness"] = float(np.exp(np.mean(np.log(psd))) / np.mean(psd))
    out["lowest_snr_psd"] = (psd / psd.mean()).tolist()
    return out


def build_sensing_dataset(
    X: np.ndarray,
    mod: np.ndarray,
    snr: np.ndarray,
    seed: int = 0,
    noise_uncertainty_db: float = 0.0,
    fix_energy_leak: bool = True,
    h0_psd: np.ndarray | None = None,
    l1_matched: bool | None = None,
    h0_model: str = "donor",
    split_seed: int | None = None,
    restore: str = "energy",
):
    """Create the balanced H0/H1 sensing dataset.

    Returns dict with
        x     float32 (2n, L, 2)   noise-normalised I/Q (time-major, ready for an LSTM)
        y     int8   (2n,)         1 = PU present (H1), 0 = noise only (H0)
        snr   int16  (2n,)         SNR label of the H1 vector (H0 copies the SNR of its pair)
        mod   int16  (2n,)         modulation index for H1, -1 for H0
        info  dict                 noise powers, leakage fix flag, uncertainty
    h0_psd: optional normalised noise PSD (length L, mean 1) used to colour the H0 noise so that it
            matches the noise spectrum of the dataset when that noise is not white.
    l1_matched: process both classes as L1-normalised vectors (see the module docstring); None = detect.
    h0_model: for L1-normalised input, "donor" (noise surrogates of the lowest-SNR vectors, see `donor_surrogates`)
              or "gaussian" (white or `h0_psd`-coloured complex Gaussian noise).
    split_seed: seed of the later `stratified_split`; donor vectors are taken from the split of each H0 vector.
    restore: power restoration for L1-normalised input, "energy" (default) or "l1" (see `_build_l1_matched`).
    """
    rng = np.random.default_rng(seed)
    y = X[:, 0, :].astype(np.float64) + 1j * X[:, 1, :]
    n, L = y.shape
    p = np.mean(np.abs(y) ** 2, axis=1)

    l1 = np.abs(y).sum(axis=1)
    l1_cv = float(l1.std() / l1.mean())
    if l1_matched is None:
        l1_matched = l1_cv < 1e-4
    if l1_matched:
        return _build_l1_matched(y, mod, snr, rng, noise_uncertainty_db, h0_psd, l1_cv, h0_model,
                                 seed if split_seed is None else split_seed, restore)

    sigma2 = {}
    # The lowest-SNR group is almost pure noise, so its per-vector energy should have
    # CV ~ 1/sqrt(L). A much smaller CV means the generator normalised every vector.
    expected_cv = 1.0 / np.sqrt(L)
    s_low = np.min(snr)
    cv_low = float(p[snr == s_low].std() / p[snr == s_low].mean())
    normalised_vectors = cv_low < 0.25 * expected_cv
    apply_fix = bool(fix_energy_leak and normalised_vectors)
    for s in np.unique(snr):
        idx = snr == s
        lin = 10 ** (s / 10)
        sigma2[int(s)] = float(p[idx].mean() / (1 + lin))
        y[idx] /= np.sqrt(sigma2[int(s)])
        if apply_fix:
            # energies artificially constant: redraw energy from (1+SNR) * Gamma(L, 1/L)
            target = (1 + lin) * rng.gamma(L, 1.0 / L, size=idx.sum())
            cur = np.mean(np.abs(y[idx]) ** 2, axis=1)
            y[idx] *= np.sqrt(target / cur)[:, None]

    h0 = (rng.standard_normal((n, L)) + 1j * rng.standard_normal((n, L))) / np.sqrt(2)
    if h0_psd is not None:
        H = np.fft.ifftshift(np.sqrt(np.asarray(h0_psd, float)))
        h0 = np.fft.ifft(np.fft.fft(h0, axis=1) * H[None, :], axis=1)

    allc = np.concatenate([y, h0])
    if noise_uncertainty_db > 0:
        u = rng.uniform(-noise_uncertainty_db, noise_uncertainty_db, size=2 * n)
        allc *= (10 ** (u / 20))[:, None]

    x = np.stack([allc.real, allc.imag], axis=-1).astype(np.float32)
    lab = np.concatenate([np.ones(n, np.int8), np.zeros(n, np.int8)])
    snr_all = np.concatenate([snr, snr]).astype(np.int16)
    mod_all = np.concatenate([mod, np.full(n, -1, np.int16)]).astype(np.int16)
    info = {
        "noise_power_per_snr": sigma2,
        "lowest_snr_energy_cv": cv_low,
        "expected_energy_cv": expected_cv,
        "energy_leak_fix_applied": apply_fix,
        "noise_uncertainty_db": noise_uncertainty_db,
        "h0_coloured": h0_psd is not None,
        "l1_normalised_input": False,
        "l1_norm_cv": l1_cv,
    }
    return {"x": x, "y": lab, "snr": snr_all, "mod": mod_all, "info": info}


def _random_energy(power, L, rng):
    """Energy sum_k |g_k|^2 of independent CN(0, power) vectors of length L: power * Gamma(L, 1)."""
    return np.asarray(power, float) * rng.gamma(L, 1.0, size=len(power))


def _random_l1_scale(power, L, rng):
    """L1 norm of independent CN(0, power) vectors of length L (one per entry of `power`)."""
    g = (rng.standard_normal((len(power), L)) + 1j * rng.standard_normal((len(power), L))) * np.sqrt(power / 2)[:, None]
    return np.abs(g).sum(axis=1)


REPEAT_EPS = 1e-3  # |y_t - y_{t-k}|^2 below this (unit-power vector) marks sample t as a repeat of t-k


def repeat_links(v, eps=REPEAT_EPS):
    """src[i, t] = t-1 or t-2 when sample t of unit-power vector i repeats that earlier sample, else -1.

    The RadioML 2016.10a noise repeats ~2.2 % of its samples at lag 1 and ~0.5 % at lag 2, in bursts. Under H1 the
    repeated noise sample carries a different signal sample, so the pair differs by the (small) signal increment;
    at -20 dB nearly all such pairs fall below eps = 1e-3, while unrelated Gaussian samples do so with probability
    5e-4."""
    n, L = v.shape
    src = np.full((n, L), -1, np.int16)
    d1 = np.abs(v[:, 1:] - v[:, :-1]) ** 2 < eps
    d2 = np.abs(v[:, 2:] - v[:, :-2]) ** 2 < eps
    t = np.arange(L, dtype=np.int16)
    src[:, 1:] = np.where(d1, t[None, :-1], -1)
    src[:, 2:] = np.where((src[:, 2:] < 0) & d2, t[None, :-2], src[:, 2:])
    return src


def donor_surrogates(donors, rng, eps=REPEAT_EPS):
    """Noise-only surrogates of unit-power donor vectors: the samples that are not repeats are randomly permuted (this
    removes every temporal structure of the weak signal they contain) and the donor's repeat pattern is re-applied,
    with each repeat differing from its source by the same amount as in the donor."""
    m, L = donors.shape
    src = repeat_links(donors, eps)
    base = src < 0
    nb = base.sum(1)
    pos = np.argsort(~base, axis=1, kind="stable")                           # base positions first, in order
    order = np.argsort(np.where(base, rng.random((m, L)), np.inf), axis=1)   # base positions first, shuffled
    keep = np.arange(L)[None, :] < nb[:, None]
    out = np.zeros_like(donors)
    rows = np.broadcast_to(np.arange(m)[:, None], (m, L))
    out[rows[keep], pos[keep]] = donors[rows[keep], order[keep]]
    for t in range(1, L):
        r = np.flatnonzero(src[:, t] >= 0)
        if r.size:
            s = src[r, t].astype(np.int64)
            out[r, t] = out[r, s] + (donors[r, t] - donors[r, s])
    return out


def _h0_donor(y, mod, snr, seed, rng):
    """H0 vectors built from donor_surrogates of the lowest-SNR H1 vectors (power ~1 % signal) of the same data split,
    so that no H0 vector of one split is derived from a vector of another split."""
    n, L = y.shape
    lab = np.concatenate([np.ones(n, np.int8), np.zeros(n, np.int8)])
    snr_all = np.concatenate([snr, snr]).astype(np.int16)
    mod_all = np.concatenate([mod, np.full(n, -1, np.int16)]).astype(np.int16)
    splits = stratified_split(lab, snr_all, mod_all, seed=seed)
    v = y / np.sqrt(np.mean(np.abs(y) ** 2, axis=1, keepdims=True))
    h0 = np.empty((n, L), complex)
    s0 = snr.min()
    stats = {}
    for name, idx in zip(("train", "val", "test"), splits):
        d = idx[(idx < n) & (snr[np.minimum(idx, n - 1)] == s0)]
        h = idx[idx >= n] - n
        pick = rng.choice(d, size=len(h), replace=True)
        h0[h] = donor_surrogates(v[pick], rng)
        stats[name] = {"donors": int(len(d)), "h0_vectors": int(len(h))}
    src = repeat_links(v[snr == s0])
    info = {"h0_model": "donor", "h0_donor_snr_db": int(s0), "h0_split_seed": int(seed), "h0_donor_counts": stats,
            "repeat_eps": REPEAT_EPS, "repeat_rate_lag1": float(np.mean(src[:, 1:] == np.arange(L - 1)[None])),
            "repeat_rate_lag2": float(np.mean(src[:, 2:] == np.arange(L - 2)[None]))}
    return h0, info


def _build_l1_matched(y, mod, snr, rng, noise_uncertainty_db, h0_psd, l1_cv, h0_model="donor", split_seed=0,
                      restore="energy"):
    """restore = "energy": every vector of both classes is rescaled to the energy of an independent CN(0, P) vector,
    P = 1 (H0) or 1 + SNR (H1): the mean energy is exactly L * P for every modulation and the energy is chi-square
    distributed, as for a receiver that observes the true power. restore = "l1" (not used): rescale to the L1 norm of
    such a vector; this inflates the energy variance by ~10 % and, because the L2/L1 ratio depends on the envelope,
    lowers the mean energy of constant-envelope signals by up to 21 % (about -1 dB) at high SNR."""
    n, L = y.shape
    lin = 10 ** (snr.astype(np.float64) / 10)
    h0_info = {"h0_model": h0_model}
    if h0_model == "donor":
        h0, h0_info = _h0_donor(y, mod, snr, split_seed, rng)
    else:
        h0 = (rng.standard_normal((n, L)) + 1j * rng.standard_normal((n, L))) / np.sqrt(2)
        if h0_psd is not None:
            H = np.fft.ifftshift(np.sqrt(np.asarray(h0_psd, float)))
            h0 = np.fft.ifft(np.fft.fft(h0, axis=1) * H[None, :], axis=1)
    if restore == "energy":
        y = y / np.sqrt(np.sum(np.abs(y) ** 2, axis=1, keepdims=True)) * np.sqrt(_random_energy(1 + lin, L, rng))[:, None]
        h0 = h0 / np.sqrt(np.sum(np.abs(h0) ** 2, axis=1, keepdims=True)) * np.sqrt(_random_energy(np.ones(n), L, rng))[:, None]
    elif restore == "l1":
        y = y / np.abs(y).sum(axis=1, keepdims=True) * _random_l1_scale(1 + lin, L, rng)[:, None]
        h0 = h0 / np.abs(h0).sum(axis=1, keepdims=True) * _random_l1_scale(np.ones(n), L, rng)[:, None]
    else:
        raise ValueError(restore)
    allc = np.concatenate([y, h0])
    if noise_uncertainty_db > 0:
        u = rng.uniform(-noise_uncertainty_db, noise_uncertainty_db, size=2 * n)
        allc *= (10 ** (u / 20))[:, None]
    x = np.stack([allc.real, allc.imag], axis=-1).astype(np.float32)
    lab = np.concatenate([np.ones(n, np.int8), np.zeros(n, np.int8)])
    p0 = np.mean(np.abs(h0) ** 2, axis=1)
    info = {"l1_normalised_input": True, "l1_norm_cv": l1_cv, "energy_leak_fix_applied": False,
            "h0_power_mean": float(p0.mean()), "h0_energy_cv": float(p0.std() / p0.mean()),
            "noise_uncertainty_db": noise_uncertainty_db, "h0_coloured": h0_psd is not None,
            "power_restoration": restore,
            "processing": ("both classes rescaled to the energy of an independent CN(0, 1 [+ SNR]) vector" if restore == "energy"
                           else "both classes L1-normalised, then scaled by the L1 norm of an independent CN(0, 1 [+ SNR]) vector"),
            **h0_info}
    return {"x": x, "y": lab, "snr": np.concatenate([snr, snr]).astype(np.int16),
            "mod": np.concatenate([mod, np.full(n, -1, np.int16)]).astype(np.int16), "info": info}


def nuisance_features(x):
    """Scale, amplitude-distribution, I/Q-balance and sample-repeat statistics: they describe the noise process and the
    processing, and carry (almost) no information about a signal 20 dB below the noise when H0 and H1 are built alike."""
    y = x[..., 0].astype(np.float64) + 1j * x[..., 1]
    a = np.abs(y)
    p = a ** 2
    L = y.shape[1]
    h1, h2 = p[:, :L // 2].sum(1), p[:, L // 2:].sum(1)
    l1, l2 = a.sum(1), np.sqrt(p.sum(1))
    i2, q2 = np.mean(y.real ** 2, 1), np.mean(y.imag ** 2, 1)
    src = repeat_links(y / np.sqrt(np.mean(p, 1, keepdims=True)))
    return np.stack([np.log(l1), np.log(l2), l2 / l1 * np.sqrt(L), (h1 - h2) / (h1 + h2), np.abs(h1 - h2) / (h1 + h2),
                     np.mean(p ** 2, 1) / np.mean(p, 1) ** 2, a.max(1) / a.mean(1),
                     np.mean(y.real ** 4, 1) / i2 ** 2, np.mean(y.imag ** 4, 1) / q2 ** 2, np.log(i2 / q2),
                     np.mean(y.real * y.imag, 1) / np.mean(p, 1),
                     (src[:, 1:] == np.arange(L - 1)).sum(1), (src[:, 2:] == np.arange(L - 2)).sum(1)], axis=1)


def leak_check(x, y, snr, s, seed=0, split=None):
    """AUC of a classifier that sees only `nuisance_features`, at SNR s, next to the AUC of the energy statistic alone.
    If the classes are processed alike the two values agree.

    split = (train_idx, test_idx): fit on the training split, score on the test split. Use this with donor H0: a
    donor and its surrogates share their amplitude statistics, and k-fold cross-validation over a pool that holds
    both would put a donor (H1) and its surrogate (H0) in different folds and bias the AUC below 0.5.
    split = None: 5-fold cross-validation."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed)
    if split is None:
        k = np.flatnonzero(snr == s)
        pr = cross_val_predict(clf, nuisance_features(x[k]), y[k], cv=5, method="predict_proba")[:, 1]
    else:
        tr, k = (np.asarray(i)[snr[i] == s] for i in split)
        clf.fit(nuisance_features(x[tr]), y[tr])
        pr = clf.predict_proba(nuisance_features(x[k]))[:, 1]
    t = y[k]
    e = np.mean(x[k].astype(np.float64) ** 2, axis=(1, 2))
    return {"snr": int(s), "auc_nuisance_features": float(roc_auc_score(t, pr)), "auc_energy": float(roc_auc_score(t, e)),
            "protocol": "5-fold CV" if split is None else "fit on train split, AUC on test split"}


def stratified_split(y, snr, mod, fractions=(0.6, 0.2, 0.2), seed: int = 0):
    """Indices for train/val/test, stratified by (class, modulation, SNR).

    The indices are SORTED, so a prefix (idx[:n]) holds one class and few modulations: draw any subset
    at random."""
    rng = np.random.default_rng(seed)
    key = (y.astype(np.int64) * 1000 + (mod.astype(np.int64) + 1)) * 100 + (snr.astype(np.int64) + 50)
    tr, va, te = [], [], []
    for k in np.unique(key):
        idx = np.flatnonzero(key == k)
        rng.shuffle(idx)
        a = int(round(fractions[0] * len(idx)))
        b = a + int(round(fractions[1] * len(idx)))
        tr.append(idx[:a]); va.append(idx[a:b]); te.append(idx[b:])
    return tuple(np.sort(np.concatenate(z)) for z in (tr, va, te))
