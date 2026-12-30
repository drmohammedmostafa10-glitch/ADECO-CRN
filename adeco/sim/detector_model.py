"""Local-detector operating characteristics used by the network simulator.

A detector is represented by its measured Pd(SNR) at a given false-alarm probability: the threshold
is the (1 - Pfa) quantile of validation H0 scores, and Pd at each SNR of the test set is the fraction
of H1 test scores above it. Between grid points Pd is interpolated in dB; below the lowest SNR it
decays linearly (in dB) to Pfa at 10 dB below the grid, above the highest SNR it is held.
Score pools come from experiments/02_train_detectors.py, so the network results use exactly the
detectors evaluated on RadioML (or on the synthetic data).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..detectors import energy


class DetectorModel:
    def __init__(self, name, snr_grid, pd_grid, pfa):
        self.name, self.pfa = name, pfa
        g = np.asarray(snr_grid, float)
        p = np.maximum(np.asarray(pd_grid, float), pfa)
        p = np.maximum.accumulate(p)  # monotone in SNR
        self.grid = np.r_[g[0] - 10.0, g]
        self.pd = np.r_[pfa, p]

    def __call__(self, snr_db):
        return np.interp(snr_db, self.grid, self.pd, left=self.pfa, right=self.pd[-1])

    @classmethod
    def from_scores(cls, path: Path, name: str, pfa: float):
        z = np.load(path)
        thr = np.quantile(z["h0_val"], 1 - pfa, method="higher")
        snrs = np.unique(z["snr_h1"])
        pd = [np.mean(z["h1_test"][z["snr_h1"] == s] > thr) for s in snrs]
        return cls(name, snrs, pd, pfa)

    @classmethod
    def energy_theory(cls, pfa: float, L: int = 128):
        snrs = np.arange(-20, 20, 2)
        return cls("Energy detector (theory)", snrs, energy.pd_analytic(snrs, pfa, L), pfa)

    def mean_over_fading(self, snr_bar_db, fading="rayleigh", n=64):
        """E_h[Pd(snr_bar * |h|^2)] for the fusion centre's reliability estimate."""
        if fading == "awgn":
            return self(snr_bar_db)
        q = (np.arange(n) + 0.5) / n
        g_db = 10 * np.log10(-np.log(1 - q))  # Exp(1) quantiles
        return np.mean(self(np.asarray(snr_bar_db)[..., None] + g_db), axis=-1)


def load_detectors(det_dir: Path | None, pfa: float):
    """Return {'ED': model, 'DL': model, 'CNN': model?}; falls back to theory for ED."""
    out = {"ED": DetectorModel.energy_theory(pfa)}
    if det_dir is not None and Path(det_dir).exists():
        d = Path(det_dir)
        if (d / "scores_Energy_detector.npz").exists():
            out["ED"] = DetectorModel.from_scores(d / "scores_Energy_detector.npz", "Energy detector", pfa)
        if (d / "scores_ADTL_LSTM.npz").exists():
            out["DL"] = DetectorModel.from_scores(d / "scores_ADTL_LSTM.npz", "ADTL (LSTM)", pfa)
        if (d / "scores_CNN_aug.npz").exists():  # detector of ADECO-CRN: gain-augmented CNN (step 02b)
            out["CNN"] = DetectorModel.from_scores(d / "scores_CNN_aug.npz", "CNN (gain-augmented)", pfa)
    return out
