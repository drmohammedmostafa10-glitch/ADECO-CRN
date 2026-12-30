"""With L1-normalised inputs that contain no signal, H0 and H1 must be indistinguishable (no processing leak),
while plain Gaussian H0 noise is easy to tell apart from them."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from adeco.data import radioml

rng = np.random.default_rng(1)
n, L = 6000, 128
y = (rng.standard_normal((n, L)) + 1j * rng.standard_normal((n, L))) / np.sqrt(2)
y /= np.abs(y).sum(1, keepdims=True)  # what the RadioML 2016.10a generator does
X = np.stack([y.real, y.imag], 1).astype(np.float32)
mod, snr = np.zeros(n, np.int16), np.full(n, -60, np.int16)  # no signal power

ok = radioml.build_sensing_dataset(X, mod, snr, seed=0)
assert ok["info"]["l1_normalised_input"]
c = radioml.leak_check(ok["x"], ok["y"], ok["snr"], -60)
assert abs(c["auc_nuisance_features"] - 0.5) < 0.04, c
leaky = radioml.build_sensing_dataset(X, mod, snr, seed=0, l1_matched=False)
d = radioml.leak_check(leaky["x"], leaky["y"], leaky["snr"], -60)
assert d["auc_nuisance_features"] > 0.9, d
print(f"matched processing AUC {c['auc_nuisance_features']:.3f}; plain Gaussian H0 AUC {d['auc_nuisance_features']:.3f}: ok")
