"""Train the PU-activity predictor (LSTM) and the DQN that selects (alpha, beta).

Part A  LSTM predictor: trained on simulated occupancy of all patterns; evaluated against the duty-
        cycle and online-Markov predictors per pattern, with 5 % observation errors and 30 % missing
        observations (results/models/predictor_eval.csv).
Part B  DQN: episodes with randomised conditions (load 100-1500 packets/s, N in {10..50}, activity
        low/medium/high, mixed patterns); 16 episodes are simulated in parallel per round with the
        current policy, then the network is updated from the replay buffer.
        `--dqn-seeds` independent trainings; seed 0 (fixed in advance) is the deployed network.
Part C  Evaluation protocol, fixed before the results were seen:
          validation conditions (condition seeds 700 000+)  choose the best fixed (alpha, G) action
          test conditions       (condition seeds 800 000+)  every DQN seed, random policy, all fixed actions
        Primary comparison: DQN (mean over training seeds, per condition) vs the fixed action chosen on the
        validation conditions, paired Wilcoxon signed-rank test. All other comparisons are Holm-corrected.
Outputs: results/models/<dataset>/pu_predictor.pt, dqn.pt (= seed 0), dqn_s<k>.pt, dqn_eval.csv, dqn_primary.json,
dqn_eval_raw.csv, training histories.
"""
import argparse
import pathlib
import shutil
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed, parallel_config

from adeco.rl.collect import episode, evaluate
from adeco.rl.dqn import DQNAgent
from adeco.sim.online import (OnlineDuty, OnlineLSTM, OnlineMarkov, export_weights, load_weights,
                               state_dict_to_numpy)
from adeco.sim.predictor import LSTMPredictor, train_predictor
from adeco.sim.pu import PATTERNS, simulate_sequences
from adeco.sim.simulator import ACTIONS
from adeco.stats import holm, wilcoxon_signed_rank
from adeco.utils import RESULTS_DIR, ensure_dirs, n_workers, save_json

N_STATE = 7 + 3 + 3


def eval_predictors(model, seed=7, n_seq=200, length=1500, err=0.05, miss=0.3):
    rng = np.random.default_rng(seed)
    rows = []
    for pat in PATTERNS:
        for act in ["low", "medium", "high"]:
            truth = simulate_sequences(n_seq, length + 1, rng, pattern=pat, activity=act)
            obs = truth[:, :-1] ^ (rng.random((n_seq, length)) < err)
            seen = rng.random((n_seq, length)) >= miss
            preds = {"LSTM": OnlineLSTM(model, n_seq), "Markov": OnlineMarkov(n_seq), "Duty cycle": OnlineDuty(n_seq)}
            correct = {k: 0 for k in preds}
            brier = {k: 0.0 for k in preds}
            for t in range(length):
                for k, p in preds.items():
                    pr = p.step(obs[:, t].astype(float), seen[:, t])
                    if t >= 50:
                        correct[k] += np.sum((pr > 0.5) == truth[:, t + 1])
                        brier[k] += np.sum((pr - truth[:, t + 1]) ** 2)
            n = n_seq * (length - 50)
            for k in preds:
                rows.append({"pattern": pat, "activity": act, "predictor": k,
                             "accuracy": correct[k] / n, "brier": brier[k] / n})
    return pd.DataFrame(rows)


METS = ["reward", "power_net_mw", "pdr", "pu_interference", "energy_eff_bits_per_mj"]


def eval_policy(a, det_dir):
    """Part C (see the module docstring)."""
    pred_w = load_weights(MODELS / "pu_predictor.npz")
    qs = {k: load_weights(MODELS / f"dqn_s{k}.npz") for k in range(a.dqn_seeds)}
    fixed = list(ACTIONS)
    jobs = [("val", 700_000 + k, p, 0) for k in range(a.eval_conditions) for p in fixed]
    jobs += [("test", 800_000 + k, p, 0) for k in range(a.eval_conditions) for p in ["random"] + fixed]
    jobs += [("test", 800_000 + k, "DRL", q) for k in range(a.eval_conditions) for q in qs]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        res = Parallel(n_jobs=n_workers(-2, 200, len(jobs)), verbose=1)(
            delayed(evaluate)(s, p, qs[q], pred_w, det_dir, a.duration) for _, s, p, q in jobs)
    df = pd.DataFrame(res)
    df["split"], df["dqn_seed"] = [j[0] for j in jobs], [j[3] for j in jobs]
    df.to_csv(MODELS / "dqn_eval_raw.csv", index=False)
    best = df[df.split == "val"].groupby("policy").reward.mean().idxmax()
    T = df[df.split == "test"]
    per = T.groupby(["policy", "seed"])[METS].mean()  # DRL: mean over training seeds, per condition
    ref = per.loc["DRL"]
    t = T.groupby("policy")[METS].mean()
    others = [p for p in t.index if p != "DRL"]
    for m in ("reward", "energy_eff_bits_per_mj"):
        pv = dict(zip(others, holm([wilcoxon_signed_rank(ref[m], per.loc[p][m].loc[ref.index]) for p in others])))
        t[f"p_holm_{m}"] = [pv.get(p, np.nan) for p in t.index]
    t["chosen_on_validation"] = t.index == best
    t = t.sort_values("reward", ascending=False).reset_index()
    t.to_csv(MODELS / "dqn_eval.csv", index=False)
    b = per.loc[best].loc[ref.index]
    by_seed = T[T.policy == "DRL"].groupby("dqn_seed")[METS].mean()
    name = {f"alpha={x}, beta={1 / g:.2f}": [x, g] for x, g in ACTIONS}
    prim = {"fixed_chosen_on_validation": best, "fixed_action": name[best], "n_conditions": len(ref), "dqn_seeds": len(qs)}
    for m in METS:
        prim[m] = {"DQN": float(ref[m].mean()), "fixed": float(b[m].mean()), "p": wilcoxon_signed_rank(ref[m], b[m]),
                   "median_difference": float((ref[m] - b[m]).median()),
                   "DQN_std_over_training_seeds": float(by_seed[m].std()) if len(qs) > 1 else None}
    save_json(prim, MODELS / "dqn_primary.json")
    print(f"\ntest set: {len(ref)} conditions, {len(qs)} DQN training seeds; fixed action chosen on validation: {best}")
    print(t.round(4).to_string(index=False))
    print(pd.DataFrame({m: prim[m] for m in METS}).T.round(5).to_string())
    print("per training seed\n" + by_seed.round(4).to_string())


def train_dqn(a, seed, pred, det_dir):
    """One independent DQN training; writes dqn_s<seed>.pt/.npz and dqn_training_log_s<seed>.csv."""
    agent = DQNAgent(N_STATE, len(ACTIONS), seed=seed)
    pred_w = state_dict_to_numpy(pred.state_dict())
    log = []
    t0 = time.time()
    nw = n_workers(min(a.per_round, 16), mb_per_worker=200, n_tasks=a.per_round)
    print(f"DQN seed {seed}: {a.rounds} rounds x {a.per_round} episodes, {nw} workers", flush=True)
    for r in range(a.rounds):
        eps = max(0.05, 1.0 - r / (0.6 * a.rounds))
        seeds = [1_000_000 * seed + r * 1000 + k for k in range(a.per_round)]
        q_w = state_dict_to_numpy(agent.q.state_dict())
        with parallel_config(backend="loky", inner_max_num_threads=1):
            res = Parallel(n_jobs=nw)(
                delayed(episode)(s, q_w, eps, pred_w, det_dir, a.duration) for s in seeds)
        for data, info in res:
            for tr in data:
                agent.buf.add(*tr)
            log.append({"dqn_seed": seed, "round": r, "eps": eps, **info})
        loss = agent.learn(a.updates)
        df = pd.DataFrame([x for x in log if x["round"] == r])
        print(f"round {r:2d} eps {eps:.2f} reward {df.mean_reward.mean():.3f} power {df.power_net_mw.mean():.1f} "
              f"pdr {df.pdr.mean():.3f} intf {df.interference.mean():.4f} loss {loss} ({time.time() - t0:.0f}s)",
              flush=True)
    torch.save(agent.q.state_dict(), MODELS / f"dqn_s{seed}.pt")
    export_weights(MODELS / f"dqn_s{seed}.pt")
    pd.DataFrame(log).to_csv(MODELS / f"dqn_training_log_s{seed}.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="RML2016.10a", help="detector score pools to use for DL")
    ap.add_argument("--rounds", type=int, default=120)
    ap.add_argument("--per-round", type=int, default=16)
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--updates", type=int, default=300)
    ap.add_argument("--skip-predictor", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="only evaluate the saved DQN on held-out conditions")
    ap.add_argument("--eval-conditions", type=int, default=200, help="validation and test conditions (each)")
    ap.add_argument("--dqn-seeds", type=int, default=5, help="independent DQN trainings")
    ap.add_argument("--reuse-dqn", action="store_true", help="keep the dqn_s<k> networks that already exist")
    a = ap.parse_args()
    global MODELS
    MODELS = RESULTS_DIR / "models" / a.dataset
    ensure_dirs(MODELS)
    det_dir = RESULTS_DIR / "detectors" / a.dataset
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # ---------------- A. predictor
    if (a.skip_predictor or a.eval_only) and (MODELS / "pu_predictor.pt").exists():
        pred = LSTMPredictor(); pred.load_state_dict(torch.load(MODELS / "pu_predictor.pt"))
    else:
        t0 = time.time()
        pred, hist = train_predictor(device=dev)
        torch.save(pred.state_dict(), MODELS / "pu_predictor.pt")
        export_weights(MODELS / "pu_predictor.pt")
        pd.DataFrame(hist).to_csv(MODELS / "predictor_history.csv", index=False)
        print(f"predictor trained in {time.time() - t0:.0f} s")
        ev = eval_predictors(pred)
        ev.to_csv(MODELS / "predictor_eval.csv", index=False)
        print(ev.pivot_table(index=["pattern"], columns="predictor", values="accuracy").round(3))

    # ---------------- B. DQN
    if a.eval_only:
        return eval_policy(a, det_dir)
    if a.rounds <= 0:
        return
    for k in range(a.dqn_seeds):
        if a.reuse_dqn and (MODELS / f"dqn_s{k}.npz").exists():
            print(f"DQN seed {k}: reused", flush=True)
        else:
            train_dqn(a, k, pred, det_dir)
    for ext in ("pt", "npz"):
        shutil.copyfile(MODELS / f"dqn_s0.{ext}", MODELS / f"dqn.{ext}")
    save_json({"args": vars(a), "actions": ACTIONS, "n_state": N_STATE}, MODELS / "drl_config.json")
    eval_policy(a, det_dir)


if __name__ == "__main__":
    main()
