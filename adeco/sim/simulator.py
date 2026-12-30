"""Slot-level simulator of a cognitive radio network with cooperative sensing.

Time is divided into slots (10 ms). In every slot:
  1. PU states evolve (adeco.sim.pu); SUs move (random waypoint, position update every 1 s).
  2. Packets arrive at the SUs (Poisson, `load_pps` packets/s network-wide, 512-byte packets).
  3. The scheme decides who senses which channel; each sensing SU draws a local decision from its
     detector's measured Pd at the instantaneous SNR (mean SNR from path loss and shadowing,
     Rayleigh block fading per slot) or Pfa when the channel is idle.
  4. Cooperative schemes send 1-bit reports to the fusion centre (malicious SUs may corrupt them),
     which fuses them and broadcasts the idle channels.
  5. SUs transmit on the channels they obtained during the data part of the slot; a transmission on
     a channel where the PU is active collides with the PU (packets lost and PU interfered), two SUs
     on one channel collide with each other.
  6. Energy of every SU is accounted (sensing, detector processing, reporting, control reception,
     transmission, idle listening, sleep) and RF energy is harvested during idle/sleep time.
Slot time budget: T_data = T_slot - tau_s * (max channels sensed by an SU) - [tau_report + tau_ctrl
for cooperative schemes]; a transmission carries floor(T_data * rate / packet_bits) packets.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from ..fusion.rules import (Trust, apply_attack, fuse_cv, fuse_majority, leave_one_out_reference)
from .assignment import form_groups, kl_bern, optimise_assignment, round_robin
from .pu import PUProcess

ALPHAS = (0.3, 0.5, 0.7)
GROUPS = (1, 2, 3)  # beta = 1 / G
ACTIONS = [(a, g) for a in ALPHAS for g in GROUPS]


@dataclass
class SimConfig:
    n_su: int = 20
    n_ch: int = 10
    area_m: float = 1000.0
    slot_ms: float = 10.0
    duration_s: float = 200.0
    bw_mhz: tuple = (10.0, 20.0, 40.0)
    fc_mhz: tuple = (700.0, 2400.0, 3500.0)
    pu_tx_dbm: float = 30.0
    pl_exp: float = 3.5
    shadow_db: float = 6.0
    fading: str = "rayleigh"            # rayleigh | awgn
    nf_db: float = 7.0
    pu_pattern: str = "mixed"           # markov | bursty | fast | periodic | mixed
    pu_activity: str = "medium"         # low | medium | high
    speed_max: float = 1.5              # m/s, random waypoint
    mobility_update_s: float = 1.0
    load_pps: float = 500.0             # network-wide packet requests per second
    packet_bits: int = 4096             # 512 bytes
    spec_eff: float = 0.05              # bit/s/Hz -> 0.5 / 1 / 2 Mbit/s on 10 / 20 / 40 MHz
    max_retx: int = 3
    queue_cap: int = 500
    local_pfa: float = 0.1
    tau_sense_ms: float = 0.2           # per sensed channel (128 samples + settling)
    tau_report_ms: float = 0.1
    tau_ctrl_ms: float = 0.2
    cw: int = 32                        # contention window of the distributed schemes (IEEE 802.11b CWmin + 1)
    tau_backoff_ms: float = 0.02        # 802.11b backoff slot
    p_sense_mw: float = 120.0
    p_tx_mw: float = 250.0
    p_rx_mw: float = 120.0
    p_idle_mw: float = 15.0
    p_sleep_mw: float = 0.05
    e_proc_ed_mj: float = 0.001         # energy detector, per decision
    # Inference energy = MACs per decision x 0.5 pJ/MAC. The pJ/MAC figure is an ASSUMPTION (efficient edge
    # accelerator), not a measurement; step 08 reports how the conclusions change with it.
    e_proc_dl_mj: float = 0.05          # ADTL, 101 M MACs (2 x LSTM-256 over 128 samples)
    e_proc_cnn_mj: float = 0.0016       # CNN, 3.1 M MACs
    harvester: str = "nonlinear"        # nonlinear | linear
    eta: float = 0.6                    # linear harvester efficiency
    harvest_sens_dbm: float = -30.0     # rectifier sensitivity (nonlinear model)
    byz_frac: float = 0.0
    byz_attack: str = "none"
    epoch_slots: int = 50               # DRL decision epoch (0.5 s)
    assign_period_s: float = 20.0


# ------------------------------------------------------------------------------- network
class Network:
    def __init__(self, cfg: SimConfig, rng):
        N, M, A = cfg.n_su, cfg.n_ch, cfg.area_m
        self.cfg, self.rng = cfg, rng
        self.pos = rng.uniform(0, A, (N, 2))
        self.wp = rng.uniform(0, A, (N, 2))
        self.speed = rng.uniform(0, cfg.speed_max, N)
        self.pu_pos = rng.uniform(0, A, (M, 2))
        self.bw = np.resize(np.array(cfg.bw_mhz, float), M) * 1e6
        self.fc = np.resize(np.array(cfg.fc_mhz, float), M) * 1e6
        self.noise_dbm = -174 + 10 * np.log10(self.bw) + cfg.nf_db
        self.pl0 = 20 * np.log10(4 * np.pi * self.fc / 3e8)
        self.shadow = rng.normal(0, cfg.shadow_db, (N, M))
        self.rate = cfg.spec_eff * self.bw
        self.update_snr()

    def update_snr(self):
        d = np.maximum(np.linalg.norm(self.pos[:, None, :] - self.pu_pos[None], axis=-1), 1.0)
        self.rx_dbm = self.cfg.pu_tx_dbm - (self.pl0 + 10 * self.cfg.pl_exp * np.log10(d)) + self.shadow
        self.snr_db = self.rx_dbm - self.noise_dbm

    def move(self, dt):
        d = self.wp - self.pos
        dist = np.linalg.norm(d, axis=1)
        step = self.speed * dt
        arrive = dist <= step
        self.pos = np.where(arrive[:, None], self.wp, self.pos + d / np.maximum(dist, 1e-9)[:, None] * step[:, None])
        n = int(arrive.sum())
        if n:
            self.wp[arrive] = self.rng.uniform(0, self.cfg.area_m, (n, 2))
        self.update_snr()

    def fading(self):
        if self.cfg.fading == "awgn":
            return np.ones(self.snr_db.shape)
        return self.rng.exponential(1.0, self.snr_db.shape)

    def harvest_mw(self, busy, g):
        p_in_w = np.sum(busy[None, :] * 10 ** ((self.rx_dbm - 30) / 10) * g, axis=1)
        return harvested_mw(p_in_w, self.cfg.harvester, self.cfg.eta, self.cfg.harvest_sens_dbm)


def harvested_mw(p_in_w, model="nonlinear", eta=0.6, sens_dbm=-30.0):
    """DC power (mW) harvested from RF input power p_in_w (W).
    linear: eta * P_in. nonlinear: logistic model of Boshkovska et al., IEEE Commun. Lett. 2015
    (a = 150, b = 0.014, M = 24 mW), zero below the rectifier sensitivity sens_dbm."""
    p_in_w = np.asarray(p_in_w, float)
    if model == "linear":
        return eta * p_in_w * 1e3
    a, b, msat = 150.0, 0.014, 0.024
    om = 1 / (1 + np.exp(a * b))
    p = (msat / (1 + np.exp(-a * (p_in_w - b))) - msat * om) / (1 - om)
    p = np.where(10 * np.log10(np.maximum(p_in_w, 1e-30)) + 30 < sens_dbm, 0.0, p)
    return np.maximum(p, 0) * 1e3


# ------------------------------------------------------------------------------- schemes
class Scheme:
    name = "base"
    cooperative = False
    harvesting = False
    detector = "ED"

    def setup(self, sim):
        self.sim, self.net, self.cfg, self.rng = sim, sim.net, sim.cfg, sim.rng
        self.N, self.M = self.cfg.n_su, self.cfg.n_ch

    def on_mobility(self):
        pass

    def epoch(self, t, st):
        pass

    def feedback(self, t, fb):
        pass

    def extra_metrics(self):
        return {}


class NonCooperative(Scheme):
    """Every SU senses every channel in every slot (paper Eq. 6) and decides alone."""
    name = "Non-cooperative"

    def plan(self, t, queue):
        return np.ones((self.N, self.M), bool), np.ones(self.N, bool)

    def decide(self, rep, t):
        return rep != 0  # (N, M) busy unless sensed idle

    def access(self, dec, queue, t):
        chan = np.full(self.N, -1)
        for i in np.flatnonzero(queue > 0):
            idle = np.flatnonzero(~dec[i])
            if len(idle):
                chan[i] = self.rng.choice(idle)
        return chan


class ECOM(Scheme):
    """Cooperative sensing with random sensing scheduling (p_s = 0.7), fixed round-robin channel
    assignment (alpha = 0.5), majority fusion (threshold 0.5), RF harvesting, FC channel allocation."""
    name = "ECOM"
    cooperative = True
    harvesting = True

    def __init__(self, p_sense=0.7, alpha=0.5, fusion_thr=0.5):
        self.p_sense, self.alpha, self.thr = p_sense, alpha, fusion_thr

    def setup(self, sim):
        super().setup(sim)
        k = max(1, round(self.alpha * self.M))
        self.A = round_robin(self.N, self.M, k)

    def plan(self, t, queue):
        part = self.rng.random(self.N) < self.p_sense
        sense = self.A & part[:, None]
        return sense, part | (queue > 0)

    def decide(self, rep, t):
        return fuse_majority(rep, self.thr)

    def access(self, dec, queue, t):
        chan = np.full(self.N, -1)
        idle = self.rng.permutation(np.flatnonzero(~dec))
        su = self.rng.permutation(np.flatnonzero(queue > 0))
        n = min(len(idle), len(su))
        chan[su[:n]] = idle[:n]
        return chan


class QLearning(Scheme):
    """Per-SU tabular Q-learning for channel selection (state = last channel, action = channel to
    sense and access). Learning rate 0.1, discount 0.9, epsilon 0.1."""
    name = "Q-learning"

    def __init__(self, lr=0.1, gamma=0.9, eps=0.1):
        self.lr, self.gamma, self.eps = lr, gamma, eps

    def setup(self, sim):
        super().setup(sim)
        self.Q = np.zeros((self.N, self.M, self.M))
        self.s = self.rng.integers(0, self.M, self.N)
        self.a = self.s.copy()

    def plan(self, t, queue):
        has = queue > 0
        greedy = self.Q[np.arange(self.N), self.s].argmax(1)
        rnd = self.rng.integers(0, self.M, self.N)
        self.a = np.where(self.rng.random(self.N) < self.eps, rnd, greedy)
        sense = np.zeros((self.N, self.M), bool)
        sense[np.flatnonzero(has), self.a[has]] = True
        self.acted = has
        return sense, has

    def decide(self, rep, t):
        return rep != 0

    def access(self, dec, queue, t):
        ok = self.acted & ~dec[np.arange(self.N), self.a]
        return np.where(ok, self.a, -1)

    def feedback(self, t, fb):
        i = np.flatnonzero(self.acted)
        if not len(i):
            return
        r = np.where(fb["success"][i], 1.0, np.where(fb["pu_coll"][i], -1.0, np.where(fb["su_coll"][i], -0.5, -0.1)))
        a, s = self.a[i], self.s[i]
        target = r + self.gamma * self.Q[i, a].max(1)
        self.Q[i, s, a] += self.lr * (target - self.Q[i, s, a])
        self.s[i] = a


class ADECO(Scheme):
    """ADECO-CRN. Components (each can be switched off for the ablation study):
        detector   'CNN' (default), 'DL' (LSTM, the original ADTL) or 'ED'
        optimizer  'HAP' | 'HAP-A' | 'AVOA' | 'PSO' | 'greedy' | 'round_robin' (channel assignment)
        predictor  'lstm' | 'markov' | 'duty' | 'none' (PU-activity prior and sensing skip)
        fusion     'trust_cv' | 'cv' (plain Chair-Varshney, every SU trusted) | 'majority'
        trust_consistency  False -> trust from agreement only (no report-rate consistency factor)
        drl        DQN chooses (alpha, G) every epoch; otherwise `fixed_action`
        scheduling False -> G = 1 (all SUs sense in every slot)
        harvesting False -> no RF harvesting
    """
    name = "ADECO-CRN"
    cooperative = True

    def __init__(self, detector="CNN", optimizer="HAP", predictor="lstm", fusion="trust_cv", drl=True,
                 scheduling=True, harvesting=True, fixed_action=(0.5, 2), skip_thr=0.95, refresh=10,
                 train=False, eps=0.0, reward_w=(0.3, 10.0, 0.02), trust_consistency=True, label=None):
        self.detector, self.optimizer, self.predictor_kind = detector, optimizer, predictor
        self.trust_consistency = trust_consistency
        self.fusion, self.drl, self.scheduling, self.harvesting = fusion, drl, scheduling, harvesting
        self.fixed_action, self.skip_thr, self.refresh = fixed_action, skip_thr, refresh
        self.train, self.eps, self.reward_w = train, eps, reward_w
        if label:
            self.name = label

    def setup(self, sim):
        super().setup(sim)
        from .online import OnlineDuty, OnlineLSTM, OnlineMarkov
        self.det = sim.dets[self.detector]
        self.trust = Trust(self.N, consistency=self.trust_consistency)
        kind = self.predictor_kind
        self.pred = (OnlineLSTM(sim.ctx["predictor"], self.M) if kind == "lstm" else
                     OnlineMarkov(self.M) if kind == "markov" else
                     OnlineDuty(self.M) if kind == "duty" else None)
        self.p_next = np.full(self.M, 0.5)
        self.last_seen = np.zeros(self.M)
        fa = self.fixed_action if self.scheduling else (self.fixed_action[0], 1)
        self.action = ACTIONS.index(fa) if fa in ACTIONS else 0
        self.fixed = ACTIONS[self.action] if fa in ACTIONS else fa
        self.cache, self.cache_epoch = {}, -1
        self.assign_slots = int(self.cfg.assign_period_s * 1000 / self.cfg.slot_ms)
        self.prev_s = self.prev_a = None
        self.actions_taken = []
        self.agent = sim.ctx.get("dqn") if self.drl else None
        self.update_pd()

    def update_pd(self):
        self.pd_est = self.det.mean_over_fading(self.net.snr_db, self.cfg.fading)
        self.K = kl_bern(self.pd_est, self.cfg.local_pfa)

    def on_mobility(self):
        self.update_pd()

    def current(self):
        a, g = ACTIONS[self.action] if self.drl else self.fixed
        return (a, g if self.scheduling else 1)

    def assignment(self, t):
        ep = t // self.assign_slots
        if ep != self.cache_epoch:
            self.cache, self.cache_epoch = {}, ep
        key = self.current()
        if key not in self.cache:
            alpha, G = key
            k = max(1, round(alpha * self.M))
            groups = form_groups(self.K.mean(1), G)
            A = np.zeros((self.N, self.M), bool)
            gid = np.zeros(self.N, int)
            for j, idx in enumerate(groups):
                A[idx] = optimise_assignment(self.K[idx], k, self.optimizer,
                                             rng=np.random.default_rng(self.rng.integers(1 << 31)))
                gid[idx] = j
            self.cache[key] = (A, gid, G)
        return self.cache[key]

    def plan(self, t, queue):
        A, gid, G = self.assignment(t)
        active = gid == (t % G)
        sense = A & active[:, None]
        if self.pred is not None and self.skip_thr < 1:
            skip = (self.p_next > self.skip_thr) & (self.last_seen < self.refresh)
            sense &= ~skip[None, :]
        return sense, sense.any(1) | (queue > 0)

    def decide(self, rep, t):
        prior = None
        if self.pred is not None:
            p = np.clip(self.p_next, 0.02, 0.98)
            prior = np.log(p / (1 - p))
        if self.fusion in ("trust_cv", "cv"):  # 'cv': the trust values stay at 1
            dec, _, self._contrib = fuse_cv(rep, self.pd_est, self.cfg.local_pfa,
                                            tau=self.trust.tau if self.fusion == "trust_cv" else None,
                                            prior=prior, return_llr=True)
            self._prior = prior
            # observation for the predictor: evidence of the reports alone (no prior), otherwise the
            # predictor would be fed its own belief and could lock a channel in 'busy' indefinitely
            self._obs = self._contrib.sum(0) > 0
            self._seen = ((rep >= 0) & (self.trust.tau[:, None] > 0)).any(0)
        else:
            dec = fuse_majority(rep)
            self._seen = (rep >= 0).any(0)
            self._obs = dec.copy()
            if prior is not None:
                dec = np.where(~self._seen, self.p_next > 0.5, dec)
        return dec

    def access(self, dec, queue, t):
        chan = np.full(self.N, -1)
        idle = np.flatnonzero(~dec)
        if not len(idle):
            return chan
        score = self.net.rate[idle] * (1 - self.p_next[idle])
        idle = idle[np.argsort(-score)]
        su = np.flatnonzero(queue > 0)
        su = su[np.argsort(-queue[su], kind="stable")]
        n = min(len(idle), len(su))
        chan[su[:n]] = idle[:n]
        return chan

    def feedback(self, t, fb):
        rep, dec = fb["rep"], fb["dec"]
        rv, rval = fb["revealed"], fb["revealed_busy"]
        if self.fusion == "trust_cv":
            ref, valid = leave_one_out_reference(self._contrib)
            ref[:, rv] = rval[rv][None, :]
            valid[:, rv] = True
            self.trust.observe_rates(rep, self.pd_est, self.cfg.local_pfa)
            self.trust.update(rep, ref, valid)
        if self.pred is not None:
            obs = self._obs.astype(float)
            obs[rv] = rval[rv]
            seen = self._seen | rv
            self.p_next = self.pred.step(obs, seen)
            self.last_seen = np.where(seen, 0, self.last_seen + 1)

    # ---------------------------------------------------------------- DRL interface
    def state(self, st):
        a, g = ACTIONS[self.action]
        oh_a = np.eye(len(ALPHAS))[ALPHAS.index(a)]
        oh_g = np.eye(len(GROUPS))[GROUPS.index(g)]
        conf = float(np.mean(np.abs(2 * self.p_next - 1))) if self.pred is not None else 0.0
        return np.r_[min(st["load_norm"], 3.0), np.log1p(st["mean_queue"]) / 5, st["frac_busy_dec"],
                     min(st["pu_coll_rate"] * 10, 1.0), conf, float(self.trust.tau.mean()),
                     self.N / 50, oh_a, oh_g].astype(np.float32)

    def reward(self, st):
        wE, wI, wQ = self.reward_w
        served = min(st["delivered"] / max(st["arrivals"], 1), 1.5)
        return float(served - wE * st["power_mw"] / 20 - wI * st["interference"] - wQ * np.log1p(st["mean_queue"]))

    def epoch(self, t, st):
        if not self.drl or self.agent is None:
            return
        s = self.state(st)
        if self.train and self.prev_s is not None:
            self.agent.buf.add(self.prev_s, self.prev_a, self.reward(st), s)
        a = self.agent.act(s, self.eps if self.train else 0.0, self.rng)
        self.prev_s, self.prev_a = s, a
        self.action = a
        self.actions_taken.append(a)

    def extra_metrics(self):
        out = {"mean_trust": float(self.trust.tau.mean())}
        if self.actions_taken:
            acts = np.array([ACTIONS[a] for a in self.actions_taken])
            out["mean_alpha"] = float(acts[:, 0].mean())
            out["mean_beta"] = float(np.mean(1 / acts[:, 1]))
        else:
            a, g = self.current()
            out["mean_alpha"], out["mean_beta"] = a, 1 / g
        mal = self.sim.malicious
        if mal.any():
            out["trust_malicious"] = float(self.trust.tau[mal].mean())
            out["trust_honest"] = float(self.trust.tau[~mal].mean())
        return out


class CooperativeCV(ADECO):
    """Strong conventional baseline: the same CNN detector, SNR-aware greedy channel assignment (alpha = 0.5),
    all SUs sensing in every slot, optimal Chair-Varshney fusion with known local Pd/Pfa, FC channel
    allocation. No trust, prediction, scheduling, learning or harvesting."""
    name = "Cooperative CV"
    harvesting = False

    def __init__(self, fixed_action=(0.5, 1), **kw):
        super().__init__(**{**dict(optimizer="greedy", predictor="none", fusion="cv", drl=False, scheduling=False,
                                   harvesting=False, fixed_action=fixed_action), **kw})


SCHEMES = {"Non-cooperative": NonCooperative, "ECOM": ECOM, "Q-learning": QLearning,
           "Cooperative CV": CooperativeCV, "ADECO-CRN": ADECO}


# ----------------------------------------------------------------------------- simulator
@dataclass
class _Acc:
    arrived: int = 0
    delivered: int = 0
    dropped: int = 0
    overflow: int = 0
    tx: int = 0
    pu_coll: int = 0          # SU transmissions on a channel where the PU is active
    pu_int_cs: int = 0        # busy channel-slots with at least one SU transmission (interference events)
    su_coll: int = 0
    busy_cs: int = 0
    idle_cs: int = 0
    used_idle_cs: int = 0
    det_busy: int = 0
    det_hit: int = 0
    det_idle: int = 0
    det_fa: int = 0
    e_cons: float = 0.0
    e_harv: float = 0.0
    e_sense: float = 0.0
    e_proc: float = 0.0
    e_tx: float = 0.0
    e_ctrl: float = 0.0
    e_idle: float = 0.0
    queue_sum: float = 0.0
    sensed: int = 0
    slots: int = 0
    dec_busy: int = 0
    extra: dict = field(default_factory=dict)


class Simulator:
    def __init__(self, cfg: SimConfig, scheme: Scheme, seed: int, dets: dict, ctx: dict | None = None):
        self.cfg, self.scheme, self.seed, self.dets, self.ctx = cfg, scheme, seed, dets, ctx or {}
        self.rng = np.random.default_rng(seed)
        topo_rng = np.random.default_rng(seed * 7919 + 1)  # same topology/PU process for every scheme
        self.net = Network(cfg, topo_rng)
        self.pu = PUProcess(cfg.n_ch, cfg.pu_pattern, cfg.pu_activity, np.random.default_rng(seed * 7919 + 2))
        self.traffic_rng = np.random.default_rng(seed * 7919 + 3)
        n_bad = int(round(cfg.byz_frac * cfg.n_su))
        self.malicious = np.zeros(cfg.n_su, bool)
        self.malicious[np.random.default_rng(seed * 7919 + 4).permutation(cfg.n_su)[:n_bad]] = True
        scheme.setup(self)

    def run(self):
        cfg, net, sch, rng = self.cfg, self.net, self.scheme, self.rng
        N, M = cfg.n_su, cfg.n_ch
        slot_s = cfg.slot_ms / 1000
        n_slots = int(round(cfg.duration_s / slot_s))
        mob = max(1, int(round(cfg.mobility_update_s / slot_s)))
        det = self.dets[sch.detector]
        e_proc = {"ED": cfg.e_proc_ed_mj, "CNN": cfg.e_proc_cnn_mj}.get(sch.detector, cfg.e_proc_dl_mj)
        cap_norm = np.sum(np.floor((cfg.slot_ms - 1.0) / 1000 * net.rate / cfg.packet_bits))
        queue = np.zeros(N, int)
        fails = np.zeros(N, int)
        A = _Acc()
        ep = dict(arrivals=0, delivered=0, tx=0, pu_coll=0, pu_int=0, busy_cs=0, dec_busy=0, energy=0.0, queue=0.0)
        lam = cfg.load_pps * slot_s / N
        for t in range(n_slots):
            if t and t % mob == 0:
                net.move(cfg.mobility_update_s)
                sch.on_mobility()
            busy = self.pu.step()
            arr = self.traffic_rng.poisson(lam, N)
            A.arrived += int(arr.sum()); ep["arrivals"] += int(arr.sum())
            q2 = queue + arr
            A.overflow += int(np.maximum(q2 - cfg.queue_cap, 0).sum())
            queue = np.minimum(q2, cfg.queue_cap)
            g = net.fading()

            sense, awake = sch.plan(t, queue)
            k_i = sense.sum(1)
            snr_inst = net.snr_db + 10 * np.log10(np.maximum(g, 1e-12))
            p1 = np.where(busy[None, :], det(snr_inst), cfg.local_pfa)
            local = np.where(sense, (rng.random((N, M)) < p1).astype(int), -1)
            rep = apply_attack(local, busy, self.malicious, cfg.byz_attack, rng, slot=t) if sch.cooperative else local
            dec = sch.decide(rep, t)
            chan = sch.access(dec, queue, t)

            k_max = int(k_i.max()) if k_i.size else 0
            over = cfg.tau_sense_ms * k_max + ((cfg.tau_report_ms + cfg.tau_ctrl_ms) if sch.cooperative else 0.0)
            t_data = max(cfg.slot_ms - over, 0.0)
            tx = chan >= 0
            c = np.where(tx, chan, 0)
            cont_ms = np.zeros(N)
            if not sch.cooperative and tx.any():
                # no fusion centre allocates the channels: CSMA/CA contention (all SUs hear each other). The
                # smallest backoff wins the slot, the others defer, equal smallest backoffs collide.
                bo = rng.integers(0, cfg.cw, N)
                first = np.full(M, cfg.cw)
                np.minimum.at(first, chan[tx], bo[tx])
                cont_ms = np.where(tx, first[c] * cfg.tau_backoff_ms, 0.0)  # listening until the channel is taken
                tx &= bo == first[c]
                chan = np.where(tx, chan, -1)
                c = np.where(tx, chan, 0)
            cap = np.floor(np.maximum(t_data - cont_ms, 0) / 1000 * net.rate[c] / cfg.packet_bits).astype(int)
            npk = np.where(tx, np.minimum(queue, cap), 0)
            tx &= npk > 0
            cnt = np.bincount(chan[tx], minlength=M)
            su_coll = tx & (cnt[c] > 1)
            pu_coll = tx & busy[c] & ~su_coll
            success = tx & ~su_coll & ~pu_coll
            pu_hit = tx & busy[c]
            n_int = int(np.unique(chan[pu_hit]).size)  # interfered PU channels in this slot
            deliv = np.where(success, npk, 0)
            queue = queue - deliv
            fails = np.where(tx & ~success, fails + 1, np.where(success, 0, fails))
            drop = fails > cfg.max_retx
            dropped = np.where(drop, npk, 0)
            queue = queue - dropped
            fails[drop] = 0

            # energy (mW * ms = uJ -> /1000 = mJ)
            tx_ms = np.where(tx, npk * cfg.packet_bits / net.rate[c] * 1000, 0.0)
            sense_ms = k_i * cfg.tau_sense_ms
            rep_ms = np.where(k_i > 0, cfg.tau_report_ms, 0.0) if sch.cooperative else np.zeros(N)
            ctrl_ms = np.where(awake, cfg.tau_ctrl_ms, 0.0) if sch.cooperative else np.zeros(N)
            busy_ms = sense_ms + rep_ms + ctrl_ms + cont_ms + tx_ms
            idle_ms = np.where(awake, np.maximum(cfg.slot_ms - busy_ms, 0), 0.0)
            sleep_ms = np.where(awake, 0.0, cfg.slot_ms)
            e_sense = cfg.p_sense_mw * sense_ms / 1000
            e_pr = e_proc * k_i
            e_tx = cfg.p_tx_mw * (rep_ms + tx_ms) / 1000
            e_ctrl = cfg.p_rx_mw * (ctrl_ms + cont_ms) / 1000
            e_idle = (cfg.p_idle_mw * idle_ms + cfg.p_sleep_mw * sleep_ms) / 1000
            e = e_sense + e_pr + e_tx + e_ctrl + e_idle
            eh = net.harvest_mw(busy, g) * (idle_ms + sleep_ms) / 1000 if sch.harvesting else np.zeros(N)
            A.e_cons += e.sum(); A.e_harv += eh.sum(); A.e_sense += e_sense.sum(); A.e_proc += e_pr.sum()
            A.e_tx += e_tx.sum(); A.e_ctrl += e_ctrl.sum(); A.e_idle += e_idle.sum()

            # counters
            A.delivered += int(deliv.sum()); A.dropped += int(dropped.sum()); A.tx += int(tx.sum())
            A.pu_coll += int(pu_hit.sum()); A.pu_int_cs += n_int; A.su_coll += int(su_coll.sum())
            A.busy_cs += int(busy.sum()); A.idle_cs += int((~busy).sum())
            A.used_idle_cs += len(np.unique(chan[success]))
            A.sensed += int(k_i.sum()); A.slots += 1
            if sch.cooperative:
                A.det_busy += int(busy.sum()); A.det_hit += int((dec & busy).sum())
                A.det_idle += int((~busy).sum()); A.det_fa += int((dec & ~busy).sum())
                A.dec_busy += int(dec.sum())
            else:
                s = local >= 0
                bb = np.broadcast_to(busy[None, :], s.shape)
                A.det_busy += int((s & bb).sum()); A.det_hit += int((s & bb & (local == 1)).sum())
                A.det_idle += int((s & ~bb).sum()); A.det_fa += int((s & ~bb & (local == 1)).sum())
            A.queue_sum += float(queue.sum())

            # feedback: a used channel reveals its state (ACK -> idle; NACK of a lone SU -> busy)
            revealed = np.zeros(M, bool)
            rbusy = np.zeros(M, bool)
            for i in np.flatnonzero(tx & ~su_coll):
                revealed[chan[i]] = True
                rbusy[chan[i]] = bool(pu_coll[i])
            sch.feedback(t, {"rep": rep, "dec": dec, "chan": chan, "success": success, "pu_coll": pu_hit,
                             "su_coll": su_coll, "npk": npk, "revealed": revealed, "revealed_busy": rbusy})

            ep["delivered"] += int(deliv.sum()); ep["tx"] += int(tx.sum()); ep["pu_coll"] += int(pu_hit.sum())
            ep["pu_int"] += n_int
            ep["busy_cs"] += int(busy.sum()); ep["energy"] += float((e - eh).sum())
            ep["queue"] += float(queue.mean())
            ep["dec_busy"] += int(dec.sum()) if sch.cooperative else int((dec.mean(0) > 0.5).sum())
            if (t + 1) % cfg.epoch_slots == 0:
                E = cfg.epoch_slots
                st = {"arrivals": ep["arrivals"], "delivered": ep["delivered"],
                      "load_norm": ep["arrivals"] / (E * max(cap_norm, 1)),
                      "mean_queue": ep["queue"] / E, "frac_busy_dec": ep["dec_busy"] / (E * M),
                      "pu_coll_rate": ep["pu_coll"] / max(ep["tx"], 1),
                      "interference": ep["pu_int"] / max(ep["busy_cs"], 1),
                      "power_mw": ep["energy"] / (N * E * slot_s)}
                sch.epoch(t, st)
                ep = dict.fromkeys(ep, 0)
                ep["energy"] = ep["queue"] = 0.0
        return self._metrics(A, n_slots * slot_s)

    def _metrics(self, A: _Acc, T):
        cfg, N = self.cfg, self.cfg.n_su
        thr_pps = A.delivered / T
        net_mj = A.e_cons - A.e_harv
        m = {
            "throughput_bps": A.delivered * cfg.packet_bits / T,
            "delivered_pkts": A.delivered, "arrived_pkts": A.arrived,
            "pdr": A.delivered / max(A.arrived, 1),
            "dropped_pkts": A.dropped + A.overflow,
            "delay_ms": (A.queue_sum / A.slots) / max(thr_pps, 1e-9) * 1000,
            "power_consumed_mw": A.e_cons / (N * T),
            "power_harvested_mw": A.e_harv / (N * T),
            "power_net_mw": net_mj / (N * T),
            "energy_net_j_per_su": net_mj / 1000 / N,
            "harvest_fraction": A.e_harv / max(A.e_cons, 1e-12),
            "energy_eff_bits_per_mj": A.delivered * cfg.packet_bits / max(net_mj, 1e-9),
            "p_sense_mw": A.e_sense / (N * T), "p_proc_mw": A.e_proc / (N * T), "p_tx_mw": A.e_tx / (N * T),
            "p_ctrl_mw": A.e_ctrl / (N * T), "p_idle_mw": A.e_idle / (N * T),
            "pd": A.det_hit / max(A.det_busy, 1), "pfa": A.det_fa / max(A.det_idle, 1),
            "pmd": 1 - A.det_hit / max(A.det_busy, 1),
            "pu_interference": A.pu_int_cs / max(A.busy_cs, 1),  # P(SU transmits | PU active), per channel-slot
            "pu_collisions_per_busy_cs": A.pu_coll / max(A.busy_cs, 1),
            "collision_per_tx": (A.pu_coll + A.su_coll) / max(A.tx, 1),
            "su_collisions": A.su_coll,
            "spectrum_utilisation": A.used_idle_cs / max(A.idle_cs, 1),
            "channels_sensed_per_su_slot": A.sensed / (N * A.slots),
        }
        m.update(self.scheme.extra_metrics())
        return m


def config_dict(cfg: SimConfig):
    return asdict(cfg)
