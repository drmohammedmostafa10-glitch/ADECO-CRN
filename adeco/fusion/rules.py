"""Hard-decision fusion at the fusion centre and the trust model.

Report matrix convention: rep[i, c] = 1 (SU i says PU busy on channel c), 0 (idle), -1 (not sensed).
A channel with no report is treated as busy (no access without evidence).

Trust-weighted Chair-Varshney fusion (the ADECO-CRN rule)
    LLR_c = prior_c + sum_i tau_i * [ r_ic log(Pd_ic/Pfa) + (1 - r_ic) log((1-Pd_ic)/(1-Pfa)) ]
    decide busy if LLR_c > log(threshold_ratio)
Pd_ic is the fusion centre's estimate of SU i's detection probability on channel c from its
average SNR (known from RSS reports); prior_c is the log-odds of PU activity from the occupancy
predictor (0 without prediction). tau_i in [0, 1] is the trust of SU i:
    a_i  = exponential moving average of agreement between SU i's report and a reference
           (the true state revealed by ACK / collision feedback when the channel was used, otherwise
           the leave-one-out decision of the other SUs' reports)
    tau_i = clip((a_i - a_min) / (a_ref - a_min), 0, 1)
so an SU that agrees no better than chance (random or always-flip attackers) gets weight 0.
The leave-one-out reference excludes the predictor prior. If the prior were included, trust and prior
would reinforce each other: a prior that says 'busy' makes honest SUs that report 'idle' look
unreliable, their weights drop, the prior dominates even more, and every channel ends up locked in
'busy' with all trust at zero (observed in the network simulator). An optional confidence margin
(update only where |LLR of the other SUs| >= margin) was tested and not adopted: it did not help
against always-busy attackers and lowered accuracy with 40 % opposite attackers (0.88 vs 0.965).

Report-rate consistency (robust; on by default)
    Agreement alone fails when attackers dominate the reference: with >= 30 % always-busy SUs the
    centre rarely declares a channel idle, so no ACK reveals the truth and the leave-one-out decision
    is the attackers' decision. The consistency factor does not use any fused decision. For an honest
    SU the long-run fraction of 'busy' reports on channel c is
        q_ic = pi_c * Pd_ic + (1 - pi_c) * Pfa,
    where pi_c is the PU duty cycle of channel c. The centre estimates pi_c as the median over
    informative SUs (Pd_ic - Pfa >= 0.2) of (r_ic - Pfa) / (Pd_ic - Pfa), r_ic being the SU's
    exponentially weighted report rate (window ~200 reports), which is robust while fewer than half
    of the informative SUs are malicious. The SU's factor c_i is the mean over its channels of
    clip(2 - |r_ic - q_ic| / tol, 0, 1) (1 inside tol = 0.15, 0 beyond 2 tol), and tau_i is
    multiplied by c_i. It catches always-busy / always-idle SUs and opposite SUs on channels whose duty
    cycle is far from 1/2, and leaves random flippers (which agreement already catches) alone.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def fuse_or(rep):
    sensed = rep >= 0
    return np.where(sensed.any(0), (rep == 1).any(0), True)


def fuse_and(rep):
    sensed = rep >= 0
    allbusy = np.all((rep == 1) | ~sensed, axis=0)
    return np.where(sensed.any(0), allbusy, True)


def fuse_majority(rep, thr=0.5):
    sensed = (rep >= 0).sum(0)
    busy = (rep == 1).sum(0)
    return np.where(sensed > 0, busy >= thr * np.maximum(sensed, 1), True)


def llr_terms(pd, pfa):
    pd = np.clip(pd, pfa + 1e-4, 1 - 1e-4)
    return np.log(pd / pfa), np.log((1 - pd) / (1 - pfa))


def fuse_cv(rep, pd, pfa, tau=None, prior=None, log_thr=0.0, return_llr=False):
    """Chair-Varshney fusion. pd: (N, M) estimated per-SU detection probabilities."""
    lb, li = llr_terms(pd, pfa)
    w = np.ones(rep.shape[0]) if tau is None else tau
    contrib = np.where(rep == 1, lb, np.where(rep == 0, li, 0.0)) * w[:, None]
    llr = contrib.sum(0) + (0.0 if prior is None else prior)
    any_rep = ((rep >= 0) & (w[:, None] > 0)).any(0)
    dec = np.where(any_rep | (prior is not None), llr > log_thr, True)
    return (dec, llr, contrib) if return_llr else dec


class Trust:
    def __init__(self, n, a0=0.8, rate=0.03, a_min=0.55, a_ref=0.8, consistency=True, forget=0.995,
                 tol=0.15, min_count=5.0, min_informative=3):
        self.a = np.full(n, a0)
        self.rate, self.a_min, self.a_ref = rate, a_min, a_ref
        self.consistency, self.forget, self.tol = consistency, forget, tol
        self.min_count, self.min_informative = min_count, min_informative
        self.c = np.ones(n)
        self.cnt = self.bsy = None

    @property
    def tau(self):
        t = np.clip((self.a - self.a_min) / (self.a_ref - self.a_min), 0.0, 1.0)
        return t * self.c if self.consistency else t

    def observe_rates(self, rep, pd, pfa):
        """Report-rate consistency factor (module docstring). rep (N, M); pd (N, M) estimated Pd."""
        if not self.consistency:
            return
        if self.cnt is None:
            self.cnt, self.bsy = np.zeros(rep.shape), np.zeros(rep.shape)
        self.cnt = self.forget * self.cnt + (rep >= 0)
        self.bsy = self.forget * self.bsy + (rep == 1)
        ok = self.cnt >= self.min_count
        r = self.bsy / np.maximum(self.cnt, 1e-9)
        gain = pd - pfa
        inf = ok & (gain >= 0.2)
        x = np.where(inf, np.clip((r - pfa) / np.maximum(gain, 1e-9), 0.0, 1.0), np.nan)
        valid_c = inf.sum(0) >= self.min_informative
        if not valid_c.any():
            return
        pi = np.full(rep.shape[1], 0.5)
        xs, n = np.sort(x, axis=0), inf.sum(0)  # NaN sorts last; same result as np.nanmedian, faster
        col = np.arange(rep.shape[1])
        pi = np.where(valid_c, 0.5 * (xs[np.maximum(n - 1, 0) // 2, col] + xs[np.minimum(n // 2, len(xs) - 1), col]), pi)
        q = pi[None, :] * pd + (1 - pi[None, :]) * pfa
        f = np.clip(2.0 - np.abs(r - q) / self.tol, 0.0, 1.0)
        use = ok & valid_c[None, :]
        den = use.sum(1)
        self.c = np.where(den > 0, (f * use).sum(1) / np.maximum(den, 1), self.c)

    def update(self, rep, reference, ref_valid=None):
        """rep (N, M); reference (M,) or (N, M) bool; ref_valid (M,) or (N, M) bool (reference usable)."""
        ref = np.broadcast_to(np.asarray(reference, bool), rep.shape)
        mask = rep >= 0
        if ref_valid is not None:
            mask = mask & np.broadcast_to(np.asarray(ref_valid, bool), rep.shape)
        n_obs = mask.sum(1)
        agree = ((rep == ref.astype(int)) & mask).sum(1)
        has = n_obs > 0
        frac = np.where(has, agree / np.maximum(n_obs, 1), 0)
        k = 1 - (1 - self.rate) ** n_obs  # one EMA step per observation
        self.a = np.where(has, (1 - k) * self.a + k * frac, self.a)


def leave_one_out_reference(contrib, margin=0.0, log_thr=0.0):
    """Decision of the other SUs' reports for every (i, c), used as trust reference for SU i, and a mask
    of where it is usable (|LLR| >= margin nats; margin 0 = everywhere).
    The occupancy prior is deliberately not included (see the module docstring)."""
    loo = contrib.sum(0)[None, :] - contrib
    return loo > log_thr, np.abs(loo - log_thr) >= margin


def apply_attack(local, busy, malicious, attack, rng, slot=0, on_off_period=500):
    """Corrupt the reports of malicious SUs. local: (N, M) in {-1, 0, 1}; busy: (M,) truth."""
    if attack == "none" or not malicious.any():
        return local
    rep = local.copy()
    sensed = (rep >= 0) & malicious[:, None]
    truth = np.broadcast_to(busy[None, :].astype(int), rep.shape)
    if attack == "random":  # random flipping with probability 0.5
        flip = rng.random(rep.shape) < 0.5
        rep = np.where(sensed & flip, 1 - rep, rep)
    elif attack == "always_busy":
        rep = np.where(sensed, 1, rep)
    elif attack == "always_idle":
        rep = np.where(sensed, 0, rep)
    elif attack == "opposite":  # intelligent: knows the PU state, reports the opposite
        rep = np.where(sensed, 1 - truth, rep)
    elif attack == "on_off":  # honest for one period (builds trust), then opposite
        if (slot // on_off_period) % 2 == 1:
            rep = np.where(sensed, 1 - truth, rep)
    else:
        raise ValueError(attack)
    return rep
