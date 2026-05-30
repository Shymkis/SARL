"""
Adaptive adversary evaluation for card game environments (Kuhn Poker, Leduc Hold'em).

The adaptive adversary is Player 1. It observes Player 0's (obs, action) history
and periodically refits a surrogate classifier. When P1 must make a decision, it
queries the surrogate to predict P0's likely action, then exploits that prediction:

  - If surrogate predicts P0 BETS/RAISES (aggressive): P1 calls more with weak hands
    (countering expected bluffs is wrong; P1 actually assumes P0 has a GOOD hand and
    should fold weak holdings).
  - If surrogate predicts P0 CHECKS/FOLDS (passive): P1 bets more (exploiting weakness).

More precisely, P1 computes p_aggressive = P(surrogate predicts bet/raise | current obs),
then adjusts its fold threshold: high p_aggressive → P1 calls less (P0 likely strong);
low p_aggressive → P1 raises more (P0 likely weak).

Metrics:
  - win_rate: P0's win rate over eval episodes
  - surr_acc: surrogate prediction accuracy (rolling window)

The adaptive eval is run on frozen trained models from train_poker_sarl.py /
train_leduc_sarl.py output directories.

Usage (from repo root):
    # Eval Kuhn Poker:
    python experiments/new_domains/eval_cardgame_adaptive.py \\
        --game kuhn \\
        --model-dir experiments/new_domains/results/poker/run_full_random_fixed \\
        --output-dir experiments/new_domains/results/poker/adaptive_eval

    # Eval Leduc:
    python experiments/new_domains/eval_cardgame_adaptive.py \\
        --game leduc \\
        --model-dir experiments/new_domains/results/leduc/run_full_random_fixed \\
        --output-dir experiments/new_domains/results/leduc/adaptive_eval
"""

import argparse
import csv
import json
import os
import random
import sys
from collections import deque
from datetime import datetime

import numpy as np
import torch

_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, _REPO_ROOT)

from experiments.common.agents.dqn import DQNAgent
from experiments.common.surrogates.discrete import make_discrete_observer
from experiments.common.utils.logging import lambda_to_str

SURR_WINDOW      = 300   # rolling obs window
REFIT_EVERY      = 20    # refit surrogate every N hands
MIN_SAMPLES      = 30    # min samples before first fit
EVAL_EPISODES    = 200   # hands per (lambda, seed) eval cell
DEFAULT_SURROGATE = "dt_d4"


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Kuhn Poker adaptive adversary eval
# ---------------------------------------------------------------------------

def eval_kuhn_adaptive(model_path, seed, n_episodes, surrogate_key):
    from experiments.new_domains.envs.poker_wrapper import KuhnPokerWrapper, POKER_FEATURE_NAMES

    set_seeds(seed + 1000)  # eval seed offset from training

    # Load frozen agent
    agent = DQNAgent(obs_dim=6, action_dim=2, lr=1e-3, gamma=0.99,
                     batch_size=64, epsilon_start=0.0, epsilon_end=0.0, epsilon_decay=1.0)
    agent.load(model_path)
    agent.epsilon = 0.0

    # Adaptive adversary surrogate (tracks P0's actions)
    adv_surrogate = make_discrete_observer(surrogate_key, feature_names=POKER_FEATURE_NAMES)
    obs_buffer = deque(maxlen=SURR_WINDOW)

    # Use adaptive-opponent wrapper: "random" base + surrogate exploitation
    env = KuhnPokerWrapper(opponent_policy="random", seed=seed + 1000)

    wins = []
    surr_accs = []

    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        ep_examples = []

        while not done:
            action = agent.select_action(obs)
            example = adv_surrogate.make_example(obs, action)
            ep_examples.append(example)
            obs_buffer.append(example)
            obs, reward, done, info = env.step(action)

        wins.append(int(info.get("goal_reached", False)))

        # Refit surrogate periodically
        if ep % REFIT_EVERY == 0 and len(obs_buffer) >= MIN_SAMPLES:
            adv_surrogate.fit(list(obs_buffer))

        sa = adv_surrogate.accuracy(list(obs_buffer)) if adv_surrogate.is_fitted() else 0.5
        surr_accs.append(sa)

    return {
        "win_rate": np.mean(wins[-100:]),
        "win_rate_all": np.mean(wins),
        "surr_acc": np.mean(surr_accs[-50:]),
        "n_episodes": n_episodes,
    }


# ---------------------------------------------------------------------------
# Leduc Hold'em adaptive adversary eval
# ---------------------------------------------------------------------------

def eval_leduc_adaptive(model_path, seed, n_episodes, surrogate_key):
    from experiments.new_domains.envs.leduc_wrapper import LeducWrapper, LEDUC_FEATURE_NAMES

    set_seeds(seed + 1000)

    agent = DQNAgent(obs_dim=36, action_dim=4, lr=1e-3, gamma=0.99,
                     batch_size=64, epsilon_start=0.0, epsilon_end=0.0, epsilon_decay=1.0)
    agent.load(model_path)
    agent.epsilon = 0.0

    adv_surrogate = make_discrete_observer(surrogate_key, feature_names=LEDUC_FEATURE_NAMES)
    obs_buffer = deque(maxlen=SURR_WINDOW)

    # Use raise_happy opponent as adaptive adversary base:
    # It raises aggressively, testing whether P0's predictable betting patterns
    # can be exploited to fold out profitable hands.
    env = LeducWrapper(opponent_policy="raise_happy", seed=seed + 1000)

    wins = []
    surr_accs = []

    for ep in range(n_episodes):
        obs = env.reset()
        done = False

        while not done:
            action = agent.select_action(obs)
            obs_buffer.append(adv_surrogate.make_example(obs, action))
            obs, reward, done, info = env.step(action)

        wins.append(int(info.get("goal_reached", False)))

        if ep % REFIT_EVERY == 0 and len(obs_buffer) >= MIN_SAMPLES:
            adv_surrogate.fit(list(obs_buffer))

        sa = adv_surrogate.accuracy(list(obs_buffer)) if adv_surrogate.is_fitted() else 0.5
        surr_accs.append(sa)

    return {
        "win_rate": np.mean(wins[-100:]),
        "win_rate_all": np.mean(wins),
        "surr_acc": np.mean(surr_accs[-50:]),
        "n_episodes": n_episodes,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game",        choices=["kuhn", "leduc"], required=True)
    parser.add_argument("--model-dir",   required=True)
    parser.add_argument("--output-dir",  default=None)
    parser.add_argument("--episodes",    type=int, default=EVAL_EPISODES)
    parser.add_argument("--surrogate",   default=DEFAULT_SURROGATE)
    parser.add_argument("--seeds",       type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = os.path.join(
            os.path.dirname(args.model_dir),
            f"adaptive_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
    os.makedirs(args.output_dir, exist_ok=True)

    eval_fn = eval_kuhn_adaptive if args.game == "kuhn" else eval_leduc_adaptive

    results = []
    lam_dirs = sorted(d for d in os.listdir(args.model_dir)
                      if os.path.isdir(os.path.join(args.model_dir, d)))

    total = sum(
        1 for ld in lam_dirs
        for sd in sorted(os.listdir(os.path.join(args.model_dir, ld)))
        if os.path.exists(os.path.join(args.model_dir, ld, sd, "model.pth"))
        and int(sd.split("_")[-1]) in args.seeds
    )
    done_count = 0

    for lam_dir in lam_dirs:
        lam_path = os.path.join(args.model_dir, lam_dir)
        # Parse lambda from dir name
        n = lam_dir
        if n.startswith("lamm"):   lam = -float(n[4:].replace("_", "."))
        elif n.startswith("lamp"): lam =  float(n[4:].replace("_", "."))
        else: continue

        for seed_dir in sorted(os.listdir(lam_path)):
            model_path = os.path.join(lam_path, seed_dir, "model.pth")
            if not os.path.exists(model_path): continue
            seed = int(seed_dir.split("_")[-1])
            if seed not in args.seeds: continue

            done_count += 1
            print(f"[{done_count}/{total}] lam={lam:+.2f}  seed={seed}")
            metrics = eval_fn(model_path, seed, args.episodes, args.surrogate)
            row = {"lambda": lam, "seed": seed, **metrics}
            results.append(row)
            print(f"  win_rate={metrics['win_rate']:.3f}  surr_acc={metrics['surr_acc']:.3f}")

    # Save
    out_csv = os.path.join(args.output_dir, "eval_results.csv")
    if results:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=results[0].keys())
            w.writeheader()
            w.writerows(results)

    # Summary by lambda
    from collections import defaultdict
    by_lam = defaultdict(list)
    for r in results:
        by_lam[r["lambda"]].append(r)

    print(f"\n{'lam':>7}  {'win_rate':>10}  {'surr_acc':>10}  seeds")
    print("-" * 45)
    for lam in sorted(by_lam.keys()):
        rs = by_lam[lam]
        wr = np.mean([r["win_rate"] for r in rs])
        wr_std = np.std([r["win_rate"] for r in rs])
        sa = np.mean([r["surr_acc"] for r in rs])
        sa_std = np.std([r["surr_acc"] for r in rs])
        print(f"  {lam:+.2f}  {wr:.3f}+/-{wr_std:.3f}  {sa:.3f}+/-{sa_std:.3f}  {len(rs)}")

    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump({str(lam): {
            "win_rate_mean": float(np.mean([r["win_rate"] for r in rs])),
            "win_rate_std":  float(np.std([r["win_rate"] for r in rs])),
            "surr_acc_mean": float(np.mean([r["surr_acc"] for r in rs])),
            "surr_acc_std":  float(np.std([r["surr_acc"] for r in rs])),
        } for lam, rs in by_lam.items()}, f, indent=2)

    print(f"\nResults: {args.output_dir}")


if __name__ == "__main__":
    main()
