"""Deep detectors: a compact CNN on raw I/Q (the detector of ADECO-CRN) and the LSTM detector of the
original ADTL description (feature bank + 2-layer LSTM + dense head), kept for comparison.

ADTL as specified in the paper (Section 5.1):
    per-time-step feature vector (features chosen by hybrid AVOA-PSO from an 11-feature bank)
    LSTM 256 units (return sequences) -> LSTM 256 units -> Dropout 0.3
    Dense 128 ReLU -> Dense 64 ReLU -> Dense 32 ReLU -> Dense 1 (sigmoid in the loss)
Note: cuDNN LSTMs have no peephole connections; the paper text should not claim them.

Feature bank (each a length-L sequence):
    I, Q, amplitude, log10 power, cos(phase), sin(phase), instantaneous frequency,
    log10 moving-average power (w=8), moving std of amplitude (w=8), log power spectrum (fftshift),
    log10 autocorrelation magnitude |r(k)|
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURES = ["I", "Q", "amp", "power", "cos_phase", "sin_phase", "inst_freq", "mavg_power",
            "mstd_amp", "log_spectrum", "autocorr"]


def feature_bank(x: torch.Tensor, win: int = 8) -> torch.Tensor:
    """x: (B, L, 2) noise-normalised I/Q -> (B, L, 11)."""
    i, q = x[..., 0], x[..., 1]
    p = i * i + q * q
    amp = torch.sqrt(p + 1e-12)
    cosp, sinp = i / amp, q / amp
    re = i[:, 1:] * i[:, :-1] + q[:, 1:] * q[:, :-1]
    im = q[:, 1:] * i[:, :-1] - i[:, 1:] * q[:, :-1]
    ifreq = F.pad(torch.atan2(im, re) / torch.pi, (1, 0))

    def mavg(s):
        return F.avg_pool1d(F.pad(s.unsqueeze(1), (win - 1, 0), mode="replicate"), win, 1).squeeze(1)

    mp = mavg(p)
    ma = mavg(amp)
    mstd = torch.sqrt(torch.clamp(mp - ma * ma, min=0) + 1e-12)
    z = torch.complex(i.float(), q.float())
    L = z.shape[1]
    Z = torch.fft.fft(z, dim=1)
    spec = torch.log10(torch.fft.fftshift(Z.real ** 2 + Z.imag ** 2, dim=1) / L + 1e-6)
    Z2 = torch.fft.fft(z, n=2 * L, dim=1)
    ac = torch.fft.ifft(Z2.real ** 2 + Z2.imag ** 2, dim=1)[:, :L]
    acm = torch.abs(ac) / L
    # heavy-tailed magnitudes (power up to ~1e3 at high SNR) are log-compressed; without this the
    # standardised values reach ~70, saturate the LSTM and training collapses
    lp = torch.log10(p + 1e-2)
    lmp = torch.log10(mp + 1e-2)
    lac = torch.log10(acm.to(i.dtype) + 1e-2)
    return torch.stack([i, q, amp, lp, cosp, sinp, ifreq, lmp, mstd, spec.to(i.dtype), lac], dim=-1)


class FeatureLayer(nn.Module):
    def __init__(self, mask):
        super().__init__()
        m = torch.as_tensor(mask, dtype=torch.bool)
        self.register_buffer("mask", m)
        self.register_buffer("mean", torch.zeros(int(m.sum())))
        self.register_buffer("std", torch.ones(int(m.sum())))

    @property
    def n_out(self):
        return int(self.mask.sum())

    @torch.no_grad()
    def fit(self, x: torch.Tensor, batch: int = 4096):
        s1 = torch.zeros(self.n_out, device=x.device, dtype=torch.float64)
        s2 = torch.zeros_like(s1)
        n = 0
        for k in range(0, len(x), batch):
            f = feature_bank(x[k:k + batch].float())[..., self.mask].double()
            s1 += f.sum(dim=(0, 1)); s2 += (f * f).sum(dim=(0, 1)); n += f.shape[0] * f.shape[1]
        mu = s1 / n
        self.mean.copy_(mu.float())
        self.std.copy_(torch.sqrt(torch.clamp(s2 / n - mu * mu, min=1e-12)).float())

    def forward(self, x):
        f = feature_bank(x.float())[..., self.mask]
        return (f - self.mean) / self.std


class ADTLNet(nn.Module):
    def __init__(self, mask, hidden: int = 256, layers: int = 2, dense=(128, 64, 32), dropout: float = 0.3):
        super().__init__()
        self.features = FeatureLayer(mask)
        self.lstm = nn.LSTM(self.features.n_out, hidden, num_layers=layers, batch_first=True)
        self.drop = nn.Dropout(dropout)
        head, d = [], hidden
        for h in dense:
            head += [nn.Linear(d, h), nn.ReLU()]
            d = h
        head.append(nn.Linear(d, 1))
        self.head = nn.Sequential(*head)

    def embed(self, x):
        _, (h, _) = self.lstm(self.features(x))
        return h[-1]

    def forward(self, x):
        return self.head(self.drop(self.embed(x))).squeeze(-1)

    # transfer-learning helpers
    def freeze_backbone(self, frozen: bool = True):
        for p in self.lstm.parameters():
            p.requires_grad = not frozen


class CNNNet(nn.Module):
    """Compact 1-D CNN on raw I/Q (29,857 parameters, 3.1 M MACs per 128-sample vector)."""

    N_BACKBONE = 9  # net[:9] = convolutions + global pooling -> 32-dim embedding; net[9:] = dense head

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 64, 7, padding=3), nn.ReLU(),
            nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(32, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x.float().transpose(1, 2)).squeeze(-1)

    # transfer-learning helpers
    def embed(self, x):
        return self.net[:self.N_BACKBONE](x.float().transpose(1, 2))

    def freeze_backbone(self, frozen: bool = True):
        for p in self.net[:self.N_BACKBONE].parameters():
            p.requires_grad = not frozen


class GainAug(nn.Module):
    """Wrap a detector so that every training vector gets a random gain of +-max_db (none at inference). It
    makes the detector robust to errors of the noise-power estimate (experiments/02b)."""

    def __init__(self, net, max_db=2.0):
        super().__init__()
        self.net, self.max_db = net, max_db

    def forward(self, x):
        if self.training:
            u = (torch.rand(len(x), 1, 1, device=x.device) * 2 - 1) * self.max_db
            x = x * 10 ** (u / 20)
        return self.net(x)

    def embed(self, x):
        return self.net.embed(x)

    def freeze_backbone(self, frozen: bool = True):
        self.net.freeze_backbone(frozen)


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
