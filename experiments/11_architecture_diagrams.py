"""Architecture and flow diagrams of ADECO-CRN as implemented.

    python -I experiments/11_architecture_diagrams.py

Writes results/figures/diagrams/{system_model,architecture,flowchart,hybrid_optimizer}.png/.pdf. The text in
every box follows the code: adeco/sim/simulator.py (ADECO class), adeco/sim/assignment.py, adeco/fusion/rules.py,
adeco/optim/algorithms.py (hap). system_model (replaces paper Fig. 1) is drawn from an actual realisation of the
simulated network (adeco.sim.simulator.Network with the default SimConfig).
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

from adeco import plotting
from adeco.plotting import GRID, SLOTS, TEXT, TEXT2
from adeco.sim.simulator import Network, SimConfig

SU_FC, SU_EC = "#e9f2fd", SLOTS[0]       # secondary-user side
FC_FC, FC_EC = "#fdeee6", SLOTS[1]       # fusion-centre side
NE_FC, NE_EC = "#f3f3f3", TEXT2          # neutral
SUB = "f"  # placeholder, set in main


def box(ax, x, y, w, h, title, body=None, fc=NE_FC, ec=NE_EC, fs=8.0, bold=True, ls="-", lw=1.0, r=0.012):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.004,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls))
    if body:
        ax.text(x + w / 2, y + h - 0.012, title, ha="center", va="top", fontsize=fs, color=TEXT,
                fontweight="bold" if bold else "normal")
        ax.text(x + w / 2, y + h / 2 - 0.012, body, ha="center", va="center", fontsize=max(fs - 0.8, 7.0), color=TEXT,
                linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, color=TEXT,
                fontweight="bold" if bold else "normal", linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, p, q, text=None, color=TEXT2, ls="-", fs=7.2, off=(0, 0.012), rad=0.0, ha="center", lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha=ha, va="bottom", fontsize=fs,
                color=TEXT2, linespacing=1.2)


def mid(b, side):
    x, y, w, h = b
    return {"top": (x + w / 2, y + h), "bottom": (x + w / 2, y), "left": (x, y + h / 2), "right": (x + w, y + h / 2)}[side]


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


# ------------------------------------------------------------------------------------------------ system model
def _clear_seed(cfg, min_fc=120.0, min_pu=70.0):
    """First realisation in which no PU transmitter hides under the fusion-centre marker or another PU."""
    c = np.array([cfg.area_m / 2] * 2)
    for seed in range(1000):
        pu = Network(cfg, np.random.default_rng(seed)).pu_pos
        d = np.linalg.norm(pu[:, None] - pu[None], axis=-1) + np.eye(len(pu)) * 1e9
        if np.linalg.norm(pu - c, axis=1).min() > min_fc and d.min() > min_pu:
            return seed
    return 0


def system_model(sub, byz_frac=0.2, n_real=200):
    """(a) one realisation of the simulated network, (b) mean SNR of all SU-channel links over n_real realisations."""
    cfg = SimConfig()
    N, M, A = cfg.n_su, cfg.n_ch, cfg.area_m
    seed = _clear_seed(cfg)
    net = Network(cfg, np.random.default_rng(seed))
    band_of = np.resize(np.arange(len(cfg.fc_mhz)), M)
    bw_of = np.resize(np.array(cfg.bw_mhz), len(cfg.fc_mhz))
    band_lbl = [f"{f / 1000:g} GHz, {b:g} MHz" if f >= 1000 else f"{f:g} MHz, {b:g} MHz"
                for f, b in zip(cfg.fc_mhz, bw_of)]
    mal = np.zeros(N, bool)
    mal[np.random.default_rng(seed + 1).permutation(N)[:int(round(byz_frac * N))]] = True
    start = net.pos.copy()
    traj = [start]
    for _ in range(int(cfg.duration_s / cfg.mobility_update_s)):
        net.move(cfg.mobility_update_s)
        traj.append(net.pos.copy())
    traj = np.array(traj)

    fig, (ax, bx) = plotting.subplots(1, 2, height=4.15, gridspec_kw={"width_ratios": [1, 1.12]})
    fc_xy = (A / 2, A / 2)
    for i in range(N):
        ax.plot([start[i, 0], fc_xy[0]], [start[i, 1], fc_xy[1]], color=GRID, lw=0.5, ls="--", zorder=1)
        ax.plot(traj[:, i, 0], traj[:, i, 1], color="#b9c7d8", lw=0.7, zorder=2)
    for b in range(len(cfg.fc_mhz)):
        k = band_of == b
        ax.plot(net.pu_pos[k, 0], net.pu_pos[k, 1], "^", ms=7, color=SLOTS[b], mec="white", mew=0.8, ls="none",
                zorder=5.5, label="PU transmitter (colour = band)" if b == 0 else None)
    for m in range(M):
        ax.annotate(f"{m + 1}", net.pu_pos[m], xytext=(4, 3), textcoords="offset points", fontsize=7, color=TEXT2)
    ax.plot(start[~mal, 0], start[~mal, 1], "o", ms=4.5, color=TEXT2, mec="white", mew=0.7, ls="none", zorder=5,
            label="honest SU")
    ax.plot(start[mal, 0], start[mal, 1], "X", ms=6, color=TEXT, mec="white", mew=0.7, ls="none", zorder=5,
            label=f"malicious SU ({int(mal.sum())} of {N})")
    ax.plot(*fc_xy, "s", ms=8, color="white", mec=TEXT, mew=1.2, zorder=6, ls="none", label="fusion centre")
    ax.plot([], [], color="#b9c7d8", lw=0.9, label=f"SU path, {cfg.duration_s:g} s")
    ax.plot([], [], color="#c8c8c8", lw=0.8, ls="--", label="control link")
    ax.set_xlim(-0.04 * A, 1.04 * A)
    ax.set_ylim(-0.04 * A, 1.04 * A)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"(a) simulated network: {M} channels, {N} SUs", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=7, frameon=False,
              handletextpad=0.4, columnspacing=1.0, handlelength=1.8)

    snr = np.array([Network(cfg, np.random.default_rng(r)).snr_db for r in range(n_real)])  # R x N x M
    bins = np.arange(-50, 52.5, 2.5)
    bx.axvspan(-20, 18, color="#f2f2f2", zorder=0)
    bx.text(-1, 0.0548, "SNR range of\nRML2016.10a", ha="center", va="top", fontsize=7, color=TEXT2, linespacing=1.1)
    for b in range(len(cfg.fc_mhz)):
        v = snr[:, :, band_of == b].ravel()
        c, ls = SLOTS[b], ["-", "--", "-."][b]
        bx.hist(v, bins=bins, density=True, histtype="step", lw=1.3, color=c, ls=ls, zorder=3)
        bx.plot([], [], color=c, ls=ls, lw=1.3,
                label=f"{band_lbl[b]}: median {np.median(v):.0f} dB, {100 * np.mean(v < -10):.0f} % < −10 dB")
    allv = snr.ravel()
    bx.axvline(-10, ymax=0.83, color=TEXT2, lw=0.8, ls=":", zorder=2)
    bx.text(-11, 0.0455, f"all links:\n{100 * np.mean(allv < -10):.0f} % < −10 dB", ha="right", va="top",
            fontsize=7, color=TEXT2, linespacing=1.1)
    bx.set_xlim(-50, 50)
    bx.set_ylim(0, 0.056)
    bx.set_xlabel("Mean SNR of an SU-channel link (dB)")
    bx.set_ylabel("Density")
    bx.set_title(f"(b) link SNR over {n_real} network realisations", loc="left")
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=7, frameon=False, handlelength=2.4,
              title="band: path loss + shadowing (fading varies it per slot)", title_fontsize=7)
    plotting.save(fig, "system_model", sub)


# ------------------------------------------------------------------------------------------------ architecture
def link(ax, p, q, text, color, fs=7.0):
    """SU <-> FC link: straight arrow, label centred on it with a white background."""
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=color, lw=1.1, shrinkA=2, shrinkB=2,
                                 zorder=3))
    ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, text, ha="center", va="center", fontsize=fs, color=TEXT,
            linespacing=1.2, zorder=4, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, lw=0.8))


def architecture(sub):
    # drawn at print size (page width 7.0 in): no text below 7 pt
    fig, ax = canvas(plotting.FULL, 7.0)
    # primary network
    box(ax, 0.02, 0.845, 0.37, 0.115, "Primary network",
        "M licensed channels; PU activity: Markov,\nbursty, periodic or fast switching", fc=NE_FC, ec=NE_EC)
    # secondary-user side
    ax.add_patch(FancyBboxPatch((0.02, 0.03), 0.37, 0.745, boxstyle="round,pad=0.004,rounding_size=0.015",
                                fc="white", ec=SU_EC, lw=1.2, ls="--"))
    ax.text(0.03, 0.765, "Secondary user i  (N SUs)", fontsize=8.6, color=SU_EC, fontweight="bold", va="top")
    x, w = 0.04, 0.33
    rf = box(ax, x, 0.615, w, 0.085, "RF front end", "128 complex I/Q samples per sensed channel",
             fc=SU_FC, ec=SU_EC)
    cnn = box(ax, x, 0.42, w, 0.14, "Local detector: compact CNN",
              "29.9 k parameters, raw I/Q input,\ngain augmentation (robust to\nnoise-power uncertainty)\n"
              "-> 1-bit decision at Pfa = 0.1", fc=SU_FC, ec=SU_EC)
    tx = box(ax, x, 0.235, w, 0.10, "Data transmission",
             "on the idle channel granted by\nthe fusion centre (no contention)", fc=SU_FC, ec=SU_EC)
    box(ax, x, 0.075, w, 0.10, "Energy accounting + RF harvesting",
        "sensing, inference, reporting, control,\nTX, idle listening, sleep", fc=SU_FC, ec=SU_EC)
    arrow(ax, mid(rf, "bottom"), mid(cnn, "top"))
    arrow(ax, (0.30, 0.845), (0.30, 0.70))
    ax.text(0.29, 0.81, "PU signals + noise", fontsize=7.2, color=TEXT2, ha="right", va="center")
    # fusion-centre side
    ax.add_patch(FancyBboxPatch((0.57, 0.03), 0.41, 0.94, boxstyle="round,pad=0.004,rounding_size=0.015",
                                fc="white", ec=FC_EC, lw=1.2, ls="--"))
    ax.text(0.58, 0.96, "Fusion centre", fontsize=8.6, color=FC_EC, fontweight="bold", va="top")
    x, w = 0.60, 0.355
    cx = x + w / 2
    dqn = box(ax, x, 0.765, w, 0.155, "DQN controller (every epoch)",
              "state: load, queue, busy fraction,\nPU-collision rate, predictor confidence,\nmean trust, N\n"
              r"action: $\alpha$ (share of channels per SU)," "\n" r"$\beta$ = 1/G (share of SUs per slot)",
              fc=FC_FC, ec=FC_EC)
    hap = box(ax, x, 0.595, w, 0.12, "Hybrid AVOA-PSO (HAP) scheduler",
              "G sensing groups take turns (snake draft);\n"
              r"each SU senses k = round($\alpha$M) channels" "\nchosen to maximise the fused KL information",
              fc=FC_FC, ec=FC_EC)
    pred = box(ax, x, 0.435, w, 0.10, "LSTM PU-activity predictor",
               "P(busy in next slot) per channel,\nrun on the fused decisions (trained offline)", fc=FC_FC, ec=FC_EC)
    fus = box(ax, x, 0.225, w, 0.14, "Trust-weighted Chair-Varshney fusion",
              "LLR weights from each SU's Pd, Pfa;\n"
              "trust = agreement (EMA, leave-one-out) x\nreport-rate consistency;\n"
              "+ log-prior from the predictor", fc=FC_FC, ec=FC_EC)
    acc = box(ax, x, 0.075, w, 0.085, "Channel access",
              "idle channels -> SUs with queued packets", fc=FC_FC, ec=FC_EC)
    arrow(ax, mid(dqn, "bottom"), mid(hap, "top"))
    ax.text(cx + 0.01, 0.74, r"($\alpha$, G)", fontsize=7.2, color=TEXT2, ha="left", va="center")
    arrow(ax, mid(pred, "top"), mid(hap, "bottom"))
    ax.text(cx - 0.01, 0.565, "skip mask\n(P > 0.95, refresh 10 slots)", fontsize=7.0, color=TEXT2, ha="right",
            va="center", linespacing=1.15)
    arrow(ax, (0.70, 0.435), (0.70, 0.365))
    ax.text(0.692, 0.40, "log-prior", fontsize=7.0, color=TEXT2, ha="right", va="center")
    arrow(ax, (0.855, 0.365), (0.855, 0.435))
    ax.text(0.863, 0.40, "fused\ndecisions", fontsize=7.0, color=TEXT2, ha="left", va="center", linespacing=1.15)
    arrow(ax, mid(fus, "bottom"), mid(acc, "top"))
    ax.text(cx + 0.01, 0.1925, "busy / idle per channel", fontsize=7.0, color=TEXT2, ha="left", va="center")
    # SU <-> FC links
    link(ax, mid(hap, "left"), mid(rf, "right"), "sensing assignment\n(channels, group, slot)", FC_EC, fs=7)
    link(ax, mid(cnn, "right"), mid(fus, "left"), "1-bit reports\n(malicious SUs\nmay falsify)", SU_EC, fs=7)
    link(ax, mid(acc, "left"), mid(tx, "right"), "idle-channel\ngrant", FC_EC, fs=7)
    plotting.save(fig, "architecture", sub)


# ------------------------------------------------------------------------------------------------ flowchart
def diamond(ax, cx, cy, w, h, text, fc=NE_FC, ec=NE_EC):
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)], closed=True,
                         fc=fc, ec=ec, lw=1.0))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=7.8, color=TEXT)
    return (cx - w / 2, cy - h / 2, w, h)


def flowchart(sub):
    fig, ax = canvas(plotting.FULL, 9.2)
    x, w = 0.15, 0.68
    s = box(ax, 0.37, 0.955, 0.24, 0.032, "Start (trained CNN, LSTM, DQN)", fc=NE_FC, ec=NE_EC, fs=8, bold=False,
            r=0.016)
    b1 = box(ax, x, 0.855, w, 0.075, "Epoch start: observe state s",
             "load, mean queue, fraction of channels decided busy, PU-collision rate,\n"
             "predictor confidence, mean trust, number of SUs, current action", fc=FC_FC, ec=FC_EC)
    b2 = box(ax, x, 0.775, w, 0.058, r"DQN selects action a = ($\alpha$, G)",
             r"$\alpha \in$ {0.3, 0.5, 0.7},  G $\in$ {1, 2, 3}  ($\beta$ = 1/G);  greedy at run time, $\epsilon$-greedy in training",
             fc=FC_FC, ec=FC_EC)
    b3 = box(ax, x, 0.69, w, 0.065, "HAP: groups and sensing assignment",
             r"split SUs into G groups; each SU gets k = round($\alpha$M) channels" "\n"
             "maximising  sum_c min(J_c, J*) + 0.01 sum_c J_c,  J_c = sum of KL information", fc=FC_FC, ec=FC_EC)
    b4 = box(ax, x, 0.595, w, 0.07, "Slot t: active group g = t mod G senses",
             "only its assigned channels; channels predicted busy (P > 0.95)\n"
             "are skipped unless unobserved for 10 slots", fc=SU_FC, ec=SU_EC)
    b5 = box(ax, x, 0.515, w, 0.058, "Local detection at each sensing SU",
             "CNN score on 128 I/Q samples -> 1-bit decision -> report to the fusion centre", fc=SU_FC, ec=SU_EC)
    b6 = box(ax, x, 0.42, w, 0.072, "Trust-weighted Chair-Varshney fusion",
             "sum over reports of trust x LLR(Pd, Pfa) + predictor log-prior\n"
             "-> busy / idle decision for every channel", fc=FC_FC, ec=FC_EC)
    b7 = box(ax, x, 0.34, w, 0.058, "Channel access and data transmission",
             "fusion centre grants idle channels to SUs with queued packets (best rate x P(idle))", fc=SU_FC, ec=SU_EC)
    b8 = box(ax, x, 0.245, w, 0.072, "Updates after the slot",
             "trust: agreement with the leave-one-out fused decision x report-rate consistency\n"
             "predictor: fused observation; energy: all states, RF harvesting", fc=FC_FC, ec=FC_EC)
    d = diamond(ax, 0.49, 0.18, 0.30, 0.07, "end of epoch?")
    b9 = box(ax, x, 0.03, w, 0.085, "Epoch reward and learning",
             "r = served - 0.3 P/20 mW - 10 x interference - 0.02 log(1 + queue)\n"
             "store (s, a, r, s'); Double-DQN update with target network (training only)", fc=FC_FC, ec=FC_EC)
    chain = [s, b1, b2, b3, b4, b5, b6, b7, b8]
    for a_, b_ in zip(chain[:-1], chain[1:]):
        arrow(ax, mid(a_, "bottom"), mid(b_, "top"))
    arrow(ax, mid(b8, "bottom"), (0.49, 0.215))
    arrow(ax, (0.49, 0.145), mid(b9, "top"))
    ax.text(0.50, 0.13, "yes", fontsize=7.6, color=TEXT2, va="center")
    # no -> next slot (right side loop)
    ax.plot([0.64, 0.90, 0.90], [0.18, 0.18, 0.63], color=TEXT2, lw=1.0)
    arrow(ax, (0.90, 0.63), (0.83, 0.63))
    ax.text(0.65, 0.185, "no: next slot", fontsize=7.6, color=TEXT2, va="bottom")
    # epoch loop (left side)
    ax.plot([0.15, 0.07, 0.07], [0.0725, 0.0725, 0.892], color=TEXT2, lw=1.0)
    arrow(ax, (0.07, 0.892), (0.15, 0.892))
    ax.text(0.063, 0.49, "next epoch (0.5 s = 50 slots)", fontsize=7.6, color=TEXT2, rotation=90, ha="right", va="center")
    # legend
    for i, (fc, ec, t) in enumerate(((SU_FC, SU_EC, "at the secondary users"), (FC_FC, FC_EC, "at the fusion centre"))):
        ax.add_patch(FancyBboxPatch((0.64, 0.970 - 0.023 * i), 0.025, 0.013, boxstyle="round,pad=0.002", fc=fc, ec=ec))
        ax.text(0.672, 0.9765 - 0.023 * i, t, fontsize=7.6, va="center", color=TEXT)
    plotting.save(fig, "flowchart", sub)


# ------------------------------------------------------------------------------------------------ hybrid optimiser
def hybrid(sub):
    fig, ax = canvas(plotting.FULL, 6.0)
    a = box(ax, 0.25, 0.865, 0.50, 0.10, "Initialise X (30 agents), V = 0",
            "evaluate fitness; personal bests P;\ntwo best vultures b1, b2; mode = AVOA")
    diamond(ax, 0.50, 0.775, 0.22, 0.075, "mode?")
    av = box(ax, 0.04, 0.47, 0.40, 0.20, "AVOA move (exploration)",
             "starvation factor P1 decides between\nexploration and exploitation (rotation,\n"
             "Levy flight, siege) around b1 / b2;\nmomentum V = clip(X_new - X)", fc=SU_FC, ec=SU_EC)
    ps = box(ax, 0.56, 0.47, 0.40, 0.20, "PSO move (exploitation)",
             "V = w V + c1 r1 (P - X) + c2 r2 (R - X)\nR = vulture leader (b1 or b2)\n"
             "w: 0.9 -> 0.4, |V| <= 0.2 (ub - lb)\nX = X + V", fc=FC_FC, ec=FC_EC)
    ev = box(ax, 0.25, 0.335, 0.50, 0.09, "Evaluate X; update P, b1, b2",
             "relative improvement of the best fitness")
    diamond(ax, 0.50, 0.245, 0.36, 0.10, "improvement < 1e-3\nfor 5 iterations?")
    sw = box(ax, 0.76, 0.21, 0.20, 0.07, "switch mode\nAVOA <-> PSO", fs=7.8, bold=False)
    diamond(ax, 0.50, 0.125, 0.26, 0.07, "FE budget left?")
    out = box(ax, 0.37, 0.005, 0.26, 0.06, "return best solution b1", fs=8.0, bold=False)
    arrow(ax, mid(a, "bottom"), (0.50, 0.8125))
    arrow(ax, (0.39, 0.775), mid(av, "top"), "AVOA", off=(-0.05, 0.0))
    arrow(ax, (0.61, 0.775), mid(ps, "top"), "PSO", off=(0.05, 0.0))
    arrow(ax, mid(av, "bottom"), (0.36, 0.425))
    arrow(ax, mid(ps, "bottom"), (0.64, 0.425))
    arrow(ax, mid(ev, "bottom"), (0.50, 0.295))
    arrow(ax, (0.68, 0.245), mid(sw, "left"), "yes", off=(0.0, 0.004))
    ax.plot([0.86, 0.86, 0.645], [0.21, 0.125, 0.125], color=TEXT2, lw=1.0)
    arrow(ax, (0.645, 0.125), (0.63, 0.125))
    arrow(ax, (0.50, 0.195), (0.50, 0.16), "no", off=(0.02, -0.01), ha="left")
    arrow(ax, (0.50, 0.09), mid(out, "top"), "no", off=(0.02, -0.01), ha="left")
    ax.plot([0.37, 0.015, 0.015], [0.125, 0.125, 0.775], color=TEXT2, lw=1.0)
    arrow(ax, (0.015, 0.775), (0.39, 0.775))
    ax.text(0.025, 0.13, "yes: next iteration", fontsize=7.6, color=TEXT2, va="bottom")
    ax.text(0.985, 0.005, "Used for (i) the SU-channel sensing\nassignment (continuous priority matrix;\n"
            "each SU keeps its k highest-priority\nchannels) and (ii) feature selection\n"
            "for the LSTM baseline (binary mask).", ha="right", va="bottom", fontsize=7.0, color=TEXT2,
            linespacing=1.2)
    plotting.save(fig, "hybrid_optimizer", sub)


def main():
    plotting.setup()
    plt.rcParams["axes.grid"] = False
    sub = "figures/diagrams"
    for f in (system_model, architecture, flowchart, hybrid):
        f(sub)
        print(f.__name__, "written")


if __name__ == "__main__":
    main()
