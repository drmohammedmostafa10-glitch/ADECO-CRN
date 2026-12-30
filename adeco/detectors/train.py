"""Training / evaluation loops and detection metrics."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve


# float32 everywhere (TF32 matmuls on Ampere+): float16 autocast overflowed inside the LSTM and
# produced NaN outputs for some feature subsets
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def to_tensor(a, device):
    return torch.as_tensor(np.ascontiguousarray(a), device=device)


@torch.no_grad()
def predict(model, x: torch.Tensor, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    for k in range(0, len(x), batch):
        out.append(model(x[k:k + batch]).float().cpu())
    return torch.cat(out).numpy()


def collapsed(val_losses, base):
    """Index of the first epoch at which a model that had learned falls back to chance level, else None.

    base: entropy of the label frequencies, i.e. the loss of a constant predictor (ln 2 if balanced)."""
    best = np.inf
    for i, v in enumerate(val_losses):
        if not np.isfinite(v) or (v > 0.99 * base and best < 0.9 * base):
            return i
        best = min(best, v)
    return None


def label_entropy(y):
    p = float(np.mean(y))
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))


def fit(model, xtr, ytr, xva, yva, epochs: int = 50, lr: float = 1e-3, batch: int = 256,
        patience: int = 5, weight_decay: float = 0.0, seed: int = 0, verbose: bool = True,
        params=None, clip: float = 1.0, lr_patience: int = 2, max_rollbacks: int = 5):
    """Adam + BCE-with-logits, gradient-norm clipping, learning rate halved after `lr_patience`
    epochs without validation improvement, early stopping on validation loss (best weights restored).

    Divergence guard, identical for every detector: if the validation loss returns to chance level after the
    model had learned, the best weights are restored, the Adam moments cleared and the learning rate halved
    (history column `rollback`). Some LSTM runs collapse like this in spite of the clipping.

    Returns (history list of dicts, epochs_run, seconds).
    """
    dev = xtr.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    opt = torch.optim.Adam(params if params is not None else
                           [p for p in model.parameters() if p.requires_grad],
                           lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=lr_patience)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, bad, hist, rollbacks = np.inf, None, 0, [], 0
    t0 = time.perf_counter()
    ytr_f, yva_np = ytr.float(), yva.cpu().numpy()
    base = label_entropy(yva_np)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr), generator=g).to(dev)
        tot, n = 0.0, 0
        for k in range(0, len(xtr), batch):
            idx = perm[k:k + batch]
            loss = lossf(model(xtr[idx]), ytr_f[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], clip)
            opt.step()
            tot += loss.item() * len(idx); n += len(idx)
        s = predict(model, xva)
        p = 1 / (1 + np.exp(-np.clip(s, -50, 50)))
        vl = float(-np.mean(yva_np * np.log(p + 1e-9) + (1 - yva_np) * np.log(1 - p + 1e-9)))
        va = float(np.mean((s > 0) == (yva_np > 0.5)))
        lost = collapsed([best, vl], base) == 1 and rollbacks < max_rollbacks
        if not lost:
            sched.step(vl)
        hist.append({"epoch": ep, "train_loss": tot / n, "val_loss": vl, "val_acc": va,
                     "lr": opt.param_groups[0]["lr"], "time_s": time.perf_counter() - t0,
                     "rollback": lost})
        if verbose:
            print(f"  ep {ep:2d} train {tot / n:.4f} val {vl:.4f} acc {va:.4f} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
        if lost:
            rollbacks, bad = rollbacks + 1, 0
            model.load_state_dict(best_state)
            opt.state.clear()
            for grp in opt.param_groups:
                grp["lr"] *= 0.5
            if verbose:
                print(f"  collapse to chance level: best weights restored, lr {opt.param_groups[0]['lr']:.2g}", flush=True)
            continue
        if vl < best - 1e-4:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    best_ep = int(np.nanargmin([h["val_loss"] for h in hist]) + 1)
    return hist, best_ep, time.perf_counter() - t0


# ------------------------------------------------------------------------------ metrics
def threshold_for_pfa(h0_scores, pfa):
    return float(np.quantile(h0_scores, 1 - pfa, method="higher"))


def per_snr_metrics(scores, y, snr, pfas=(0.01, 0.05, 0.1), h0_cal=None):
    """Pd at fixed Pfa (threshold from H0 calibration scores), AUC and accuracy per SNR.

    h0_cal: H0 scores used to set thresholds (validation set); defaults to test H0 scores.
    """
    h0 = scores[y == 0]
    cal = h0 if h0_cal is None else h0_cal
    thr = {p: threshold_for_pfa(cal, p) for p in pfas}
    rows = []
    for s in np.unique(snr[y == 1]):
        h1 = scores[(y == 1) & (snr == s)]
        h0s = scores[(y == 0) & (snr == s)]
        lab = np.r_[np.ones(len(h1)), np.zeros(len(h0))]
        row = {"snr": int(s), "auc": float(roc_auc_score(lab, np.r_[h1, h0])),
               "acc_at_0": float((np.mean(h1 > 0) + np.mean(h0s <= 0)) / 2)}
        for p in pfas:
            row[f"pd@pfa={p}"] = float(np.mean(h1 > thr[p]))
            row[f"pfa_actual@{p}"] = float(np.mean(h0 > thr[p]))
        rows.append(row)
    return rows, thr


def roc_at_snr(scores, y, snr, s):
    h1 = scores[(y == 1) & (snr == s)]
    h0 = scores[y == 0]
    fpr, tpr, _ = roc_curve(np.r_[np.ones(len(h1)), np.zeros(len(h0))], np.r_[h1, h0])
    return fpr, tpr
