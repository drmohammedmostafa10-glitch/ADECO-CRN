"""Synthetic primary-user signals in the RadioML format, with a controllable channel.

Used (i) to test the whole pipeline before RadioML is available and (ii) for experiments that
need a chosen propagation condition, which RadioML does not offer:
    awgn       no fading
    rayleigh   flat Rayleigh block fading (one complex gain per vector)
    multipath  3-tap Rayleigh channel with exponential power-delay profile
All channels add a random carrier-frequency offset and a random phase. The signal is scaled to
unit average power before the channel; noise CN(0, 10^(-SNR/10)) is added after it, so the
label SNR is the average SNR.

Output: dict {(mod, snr): float32 (n, 2, L)}, identical to RadioML, so the same loaders apply.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import oaconvolve

MODS = ["BPSK", "QPSK", "8PSK", "QAM16", "QAM64", "PAM4", "GFSK", "CPFSK", "AM-DSB", "WBFM"]
SNRS = list(range(-20, 20, 2))


def _rrc(beta=0.35, sps=8, span=8):
    t = np.arange(-span * sps / 2, span * sps / 2 + 1) / sps
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if np.isclose(ti, 0):
            h[i] = 1 - beta + 4 * beta / np.pi
        elif np.isclose(abs(ti), 1 / (4 * beta)):
            h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                                        + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))) / (
                np.pi * ti * (1 - (4 * beta * ti) ** 2))
    return h / np.sqrt(np.sum(h ** 2))


def _constellation(mod):
    if mod == "BPSK":
        return np.array([1, -1], complex)
    if mod == "QPSK":
        return np.exp(1j * (np.pi / 4 + np.pi / 2 * np.arange(4)))
    if mod == "8PSK":
        return np.exp(1j * 2 * np.pi * np.arange(8) / 8)
    if mod == "PAM4":
        return np.array([-3, -1, 1, 3], complex)
    if mod in ("QAM16", "QAM64"):
        m = 4 if mod == "QAM16" else 8
        a = np.arange(-(m - 1), m, 2)
        return (a[:, None] + 1j * a[None, :]).ravel()
    raise ValueError(mod)


def _linear(mod, n, L, sps, rng, rrc):
    nsym = L // sps + 2 * (len(rrc) // sps) + 8
    c = _constellation(mod)
    sym = c[rng.integers(0, len(c), size=(n, nsym))]
    up = np.zeros((n, nsym * sps), complex)
    up[:, ::sps] = sym
    s = oaconvolve(up, rrc[None, :], mode="same", axes=1)
    off = rng.integers(len(rrc), s.shape[1] - L - len(rrc) // 2, size=n)
    return np.stack([s[i, o:o + L] for i, o in enumerate(off)])


def _fsk(mod, n, L, sps, rng):
    nsym = L // sps + 4
    bits = rng.integers(0, 2, size=(n, nsym)) * 2 - 1
    f = np.repeat(bits, sps, axis=1).astype(float)
    if mod == "GFSK":  # Gaussian pulse, BT = 0.35
        bt = 0.35
        tt = np.arange(-2 * sps, 2 * sps + 1) / sps
        g = np.exp(-2 * np.pi ** 2 * bt ** 2 * tt ** 2 / np.log(2))
        g /= g.sum()
        f = oaconvolve(f, g[None, :], mode="same", axes=1)
    h = 0.5  # modulation index
    phase = np.pi * h * np.cumsum(f, axis=1) / sps
    s = np.exp(1j * phase)
    off = rng.integers(0, s.shape[1] - L, size=n)
    return np.stack([s[i, o:o + L] for i, o in enumerate(off)])


def _message(n, L, rng, n_tones=3, fmax=0.02):
    t = np.arange(L)
    f = rng.uniform(0.002, fmax, size=(n, n_tones, 1))
    ph = rng.uniform(0, 2 * np.pi, size=(n, n_tones, 1))
    a = rng.uniform(0.3, 1.0, size=(n, n_tones, 1))
    m = np.sum(a * np.cos(2 * np.pi * f * t + ph), axis=1)
    return m / np.max(np.abs(m), axis=1, keepdims=True)


def _analog(mod, n, L, rng):
    m = _message(n, L, rng)
    if mod == "AM-DSB":
        return (1 + 0.5 * m).astype(complex)
    if mod == "WBFM":
        kf = 0.08  # peak deviation in cycles/sample
        return np.exp(1j * 2 * np.pi * kf * np.cumsum(m, axis=1))
    raise ValueError(mod)


def _channel(s, kind, rng, max_cfo=0.01):
    n, L = s.shape
    if kind == "rayleigh":
        h = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
        s = s * h[:, None]
    elif kind == "multipath":
        pdp = np.exp(-np.arange(3) / 1.0)
        pdp /= pdp.sum()
        taps = (rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3))) * np.sqrt(pdp / 2)
        out = np.zeros_like(s)
        for k in range(3):
            out[:, k:] += taps[:, k:k + 1] * s[:, :L - k]
        s = out
    elif kind != "awgn":
        raise ValueError(kind)
    t = np.arange(L)
    cfo = rng.uniform(-max_cfo, max_cfo, size=(n, 1))
    ph = rng.uniform(0, 2 * np.pi, size=(n, 1))
    return s * np.exp(1j * (2 * np.pi * cfo * t + ph))


def generate(n_per: int = 1000, snrs=SNRS, mods=MODS, channel: str = "rayleigh", L: int = 128,
             sps: int = 8, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    rrc = _rrc(sps=sps)
    out = {}
    for mod in mods:
        for snr in snrs:
            if mod in ("GFSK", "CPFSK"):
                s = _fsk(mod, n_per, L, sps, rng)
            elif mod in ("AM-DSB", "WBFM"):
                s = _analog(mod, n_per, L, rng)
            else:
                s = _linear(mod, n_per, L, sps, rng, rrc)
            s = s / np.sqrt(np.mean(np.abs(s) ** 2))  # unit average power over the class
            s = _channel(s, channel, rng)
            sig_n = np.sqrt(10 ** (-snr / 10) / 2)
            y = s + sig_n * (rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape))
            out[(mod, snr)] = np.stack([y.real, y.imag], axis=1).astype(np.float32)
    return out
