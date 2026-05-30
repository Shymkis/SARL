"""
Chapter 5: Train SARL agents in Rock-Paper-Scissors.

Runs the full λ sweep for RPS across multiple seeds and logs:
    episode, lambda, seed, win_rate (rolling), surrogate_accuracy,
    action_entropy (mixed-strategy proxy)

Key hypotheses to verify:
    H1: SAD agents (λ < 0) achieve lower surrogate accuracy at test time
    H2: SAD agents at extreme negative λ approach uniform mixed strategy (entropy ≈ log(3))
    H3: SAT agents (λ > 0) are more predictable but maintain task reward
    H4: Under adaptive adversary, intermediate λ ≈ -0.5 shows best robustness

Usage (from repo root):
    # Full sweep, 3 seeds:
    python experiments/new_domains/train_rps_sarl.py

    # Quick test:
    python experiments/new_domains/train_rps_sarl.py --quick

    # Single lambda, single seed:
    python experiments/new_domains/train_rps_sarl.py --lambda -0.5 --seed 0
"""

import argparse
import csv
import json
import math
import os
import random
import sys
from collections import deque
from datetime import datetime

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, _REPO_ROOT)

from experiments.new_domains.envs.rps_wrapper import RPSWrapper, RPS_FEATURE_NAMES
from experiments.common.agents.dqn import DQNAgent
from experiments.common.surrogates.discrete import DTDiscreteObserver, make_discrete_observer
from experiments.common.training.sarl_trainer import sarl_reward
from experiments.common.utils.logging import lambda_to_str, make_run_dir
from experiments.common.utils.config import LAMBDA_STANDARD, LAMBDA_FINE_TRANSITION

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_LAMBDAS  = LAMBDA_STANDARD
DEFAULT_SEEDS    = [0, 1, 2]
DEFAULT_EPISODES = 500
DEFAULT_SURR     = "dt_d4"
# alpha removed: clean linear interpolation, no task floor
SURR_UPDATE_FREQ = 10
SURR_WINDOW      = 500
WIN_WINDOW       = 50   # rolling window for win rate logging
LOG_FREQ         = 50


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def action_entropy(action_counts: dict, n_actions: int = 3) -> float:
    """Shannon entropy of action distribution (bits). Max = log2(3) ≈ 1.585."""
    total = sum(action_counts.values())
    if total == 0:
        return 0.0
    h = 0.0
    for a in range(n_actions):
        p = action_counts.get(a, 0) / total
        if p > 0:
            h -= p * math.log2(p)
    return h


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_one(
    lam: float,
    seed: int,
    output_dir: str,
    n_episodes: int,
    surrogate_key: str,
    opponent_policy: str = "random",
) -> dict:
    """
    Train a single (λ, seed) RPS agent.

    Returns a summary dict with final metrics.
    """
    cell_dir = os.path.join(output_dir, f"lam{lambda_to_str(lam)}", f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    model_path = os.path.join(cell_dir, "model.pth")
    log_path   = os.path.join(cell_dir, "train_log.csv")

    if os.path.exists(model_path):
        print(f"  [skip] {cell_dir}")
        return {}

    set_seeds(seed)

    env        = RPSWrapper(opponent_policy=opponent_policy, seed=seed)
    agent      = DQNAgent(obs_dim=6, action_dim=3, lr=1e-3, gamma=0.99, batch_size=64,
                          epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.99)
    surrogate  = make_discrete_observer(surrogate_key, feature_names=RPS_FEATURE_NAMES)

    obs_buffer: deque = deque(maxlen=SURR_WINDOW)
    win_window: deque = deque(maxlen=WIN_WINDOW)
    action_counts = {0: 0, 1: 0, 2: 0}

    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow([
            "episode", "lambda", "seed",
            "win", "sarl_reward", "surr_accuracy", "action_entropy",
        ])

    for ep in range(n_episodes):
        obs    = env.reset()
        action = agent.select_action(obs)

        # Record example before step
        example = surrogate.make_example(obs, action)
        obs_buffer.append(example)
        action_counts[action] = action_counts.get(action, 0) + 1

        next_obs, task_reward, done, info = env.step(action)

        # SARL reward
        surr_acc = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.5
        # P ∈ {-1, +1}: win=+1, draw=0→use 0 as P=0 (or treat draw as -0.5; here: exact)
        P = float(task_reward)   # already in {-1, 0, +1}; floor handles |λ|=1
        r_sarl = sarl_reward(P, surr_acc, lam)

        agent.store((obs, action, r_sarl, next_obs, 1.0))  # done=True every step
        agent.update()

        win_window.append(int(info.get("win", False)))

        # Refit surrogate every SURR_UPDATE_FREQ episodes
        if ep % SURR_UPDATE_FREQ == 0 and lam != 0.0 and len(obs_buffer) >= 5:
            surrogate.fit(list(obs_buffer))

        ep_entropy = action_entropy(action_counts)

        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([
                ep, lam, seed,
                int(info.get("win", False)),
                f"{r_sarl:.4f}",
                f"{surr_acc:.4f}",
                f"{ep_entropy:.4f}",
            ])

        if (ep + 1) % LOG_FREQ == 0:
            win_rate = 100.0 * sum(win_window) / len(win_window)
            print(
                f"    ep {ep+1:4d}/{n_episodes}  "
                f"win={win_rate:.1f}%  "
                f"surr_acc={surr_acc:.3f}  "
                f"entropy={ep_entropy:.3f}  "
                f"eps={agent.epsilon:.3f}"
            )

    agent.save(model_path)

    final_win_rate  = sum(win_window) / len(win_window) if win_window else 0.0
    final_surr_acc  = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.0
    final_entropy   = action_entropy(action_counts)

    metadata = {
        "lambda": lam, "seed": seed, "n_episodes": n_episodes,
        "surrogate_key": surrogate_key, "opponent_policy": opponent_policy,
        "final_win_rate": final_win_rate,
        "final_surr_accuracy": final_surr_acc,
        "final_action_entropy": final_entropy,
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(cell_dir, "metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=2)

    return metadata


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train SARL agents in RPS")
    parser.add_argument("--lambdas",   type=float, nargs='+', default=DEFAULT_LAMBDAS)
    parser.add_argument("--seeds",     type=int,   nargs='+', default=DEFAULT_SEEDS)
    parser.add_argument("--episodes",  type=int,   default=DEFAULT_EPISODES)
    parser.add_argument("--surrogate", type=str,   default=DEFAULT_SURR)
    parser.add_argument("--opponent",  type=str,   default="random",
                        choices=["random", "rock", "paper", "scissors", "counter"])
    parser.add_argument("--output-dir", type=str,
                        default=os.path.join(_REPO_ROOT, "experiments", "new_domains",
                                             "results", "rps",
                                             "run_" + datetime.now().strftime("%Y%m%d_%H%M%S")))
    parser.add_argument("--quick", action="store_true",
                        help="Quick test: 3 lambdas, 1 seed, 100 episodes")
    args = parser.parse_args()

    if args.quick:
        args.lambdas  = [-0.5, 0.0, 0.5]
        args.seeds    = [42]
        args.episodes = 100

    total = len(args.lambdas) * len(args.seeds)
    print(f"RPS SARL training: {total} runs")
    print(f"  lam values: {args.lambdas}")
    print(f"  seeds:     {args.seeds}")
    print(f"  episodes:  {args.episodes}")
    print(f"  surrogate: {args.surrogate}")
    print(f"  opponent:  {args.opponent}")
    print(f"  output:    {args.output_dir}")
    print()

    completed = 0
    for lam in args.lambdas:
        for seed in args.seeds:
            print(f"[{completed+1}/{total}] lam={lam}  seed={seed}")
            train_one(
                lam=lam,
                seed=seed,
                output_dir=args.output_dir,
                n_episodes=args.episodes,
                surrogate_key=args.surrogate,
                opponent_policy=args.opponent,
            )
            completed += 1

    print(f"\nDone. {completed}/{total} runs complete.")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
