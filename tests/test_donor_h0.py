"""Donor-surrogate H0 for L1-normalised data whose noise is not white Gaussian (heavy tails, repeated samples).

Checks: (1) a surrogate keeps the donor's non-repeated samples and its repeat pattern; (2) every H0 vector comes from
a donor of its own data split; (3) with surrogate H0 the scale/shape/repeat statistics do not separate H0 from H1 at
the lowest SNR, while white Gaussian H0 is told apart by them."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from adeco.data import radioml

rng = np.random.default_rng(3)
L, n_per = 128, 1500


def noise(m):
    """Heavy-tailed noise (Student-t like scale mixture) with bursts of lag-1 repeats."""
    tau = rng.gamma(12.0, 1 / 12.0, size=(m, L))
    w = (rng.standard_normal((m, L)) + 1j * rng.standard_normal((m, L))) * np.sqrt(tau / 2)
    rate = rng.choice([0.0, 0.03, 0.12], size=m, p=[0.5, 0.35, 0.15])
    for t in range(1, L):
        r = rng.random(m) < rate
        w[r, t] = w[r, t - 1]
    return w


def bpsk(m, sps=8):
    sym = rng.choice([-1.0, 1.0], size=(m, L // sps + 2))
    s = np.repeat(sym, sps, axis=1)[:, :L]
    k = np.convolve(np.ones(sps) / sps, np.ones(1))
    s = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, s)
    return s * np.exp(1j * rng.uniform(0, 2 * np.pi, size=(m, 1))) / np.sqrt(np.mean(s ** 2, 1, keepdims=True))


snrs = np.repeat([-20, -10], n_per).astype(np.int16)
lin = 10 ** (snrs / 10)
y = np.sqrt(lin)[:, None] * bpsk(len(snrs)) + noise(len(snrs))
y /= np.abs(y).sum(1, keepdims=True)
X = np.stack([y.real, y.imag], 1).astype(np.float32)
mod = np.zeros(len(snrs), np.int16)

# (1) surrogate structure
v = y[:50] / np.sqrt(np.mean(np.abs(y[:50]) ** 2, 1, keepdims=True))
sur = radioml.donor_surrogates(v, np.random.default_rng(0))
src_d, src_s = radioml.repeat_links(v), radioml.repeat_links(sur)
kept = np.mean(src_s[src_d >= 0] == src_d[src_d >= 0])
extra = np.mean((src_s >= 0) & (src_d < 0))  # permuted neighbours closer than eps by chance (~5e-4 per position)
assert kept > 0.99 and extra < 3e-3, (kept, extra)
for a, b, s in zip(v, sur, src_d):
    assert np.allclose(np.sort_complex(a[s < 0]), np.sort_complex(b[s < 0])), "non-repeated samples changed"
assert not np.allclose(v, sur), "samples were not permuted"

# (2) split purity: every H0 surrogate's samples (up to scale) belong to a donor of the same split
ytrue = np.concatenate([np.ones(len(snrs), np.int8), np.zeros(len(snrs), np.int8)])
splits = radioml.stratified_split(ytrue, np.concatenate([snrs, snrs]), np.concatenate([mod, np.full(len(snrs), -1, np.int16)]), seed=7)
h0, info = radioml._h0_donor(y, mod, snrs, 7, np.random.default_rng(1))
vn = y / np.sqrt(np.mean(np.abs(y) ** 2, 1, keepdims=True))
key = lambda z: np.round(np.abs(z), 10)  # non-repeated samples of a surrogate are exact copies of donor samples
donor_keys = {i: key(vn[i]) for i in np.flatnonzero(snrs == -20)}
which = {i: name for name, idx in zip(("train", "val", "test"), splits) for i in idx}
for j in np.random.default_rng(2).choice(len(snrs), 60, replace=False):
    kj = key(h0[j])
    hits = {d: np.isin(kj, k).sum() for d, k in donor_keys.items()}
    i = max(hits, key=hits.get)
    assert hits[i] > 0.8 * L and which[i] == which[j + len(snrs)], ("H0 donor from another split", hits[i])

# (3) leak check
ok = radioml.build_sensing_dataset(X, mod, snrs, seed=7)
assert ok["info"]["h0_model"] == "donor"
tr, _, te = radioml.stratified_split(ok["y"], ok["snr"], ok["mod"], seed=7)
c = radioml.leak_check(ok["x"], ok["y"], ok["snr"], -20, split=(tr, te))
assert abs(c["auc_nuisance_features"] - c["auc_energy"]) < 0.05, c
gau = radioml.build_sensing_dataset(X, mod, snrs, seed=7, h0_model="gaussian")
d = radioml.leak_check(gau["x"], gau["y"], gau["snr"], -20, split=(tr, te))
assert d["auc_nuisance_features"] > 0.7, d
print(f"donor H0: nuisance AUC {c['auc_nuisance_features']:.3f} vs energy {c['auc_energy']:.3f}; "
      f"Gaussian H0: {d['auc_nuisance_features']:.3f}: ok")
