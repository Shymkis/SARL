"""
Chapter 5: Train SARL agents in Leduc Hold'em (RLCard standard environment).

Leduc Hold'em is the canonical card-game RL benchmark (Southey et al. 2005).
Using RLCard grounds the SARL evaluation in a peer-reviewed environment.

The agent plays as Player 0 against a fixed opponent (default: random).
Each episode is one full hand; P0 may take 1-4 actions per hand across
two betting rounds.

Key hypotheses:
  H1: SAD agents (lambda < 0) achieve lower surrogate accuracy (unpredictable play)
  H2: At lambda=-1, surrogate accuracy -> chance (0.25 for 4-action space)
  H3: SAT agents (lambda > 0) become more readable (higher surrogate accuracy)
  H4: Win rate degrades at extreme |lambda| vs. neutral (task-predictability trade-off)

Metrics: win_rate (goal_reached), surr_accuracy, raise_freq (aggressive action rate)

Usage (from repo root):
    # Full sweep, 3 seeds, random opponent:
    python experiments/new_domains/train_leduc_sarl.py

    # Quick test:
    python experiments/new_domains/train_leduc_sarl.py --quick

    # Single lambda/seed:
    python experiments/new_domains/train_leduc_sarl.py --lambda -0.5 --seed 0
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

from experiments.new_domains.envs.leduc_wrapper import LeducWrapper, LEDUC_FEATURE_NAMES
from experiments.common.agents.dqn import DQNAgent
from experiments.common.surrogates.discrete import make_discrete_observer
from experiments.common.training.sarl_trainer import sarl_reward
from experiments.common.utils.logging import lambda_to_str
from experiments.common.utils.config import LAMBDA_STANDARD

DEFAULT_LAMBDAS  = LAMBDA_STANDARD
DEFAULT_SEEDS    = [0, 1, 2]
DEFAULT_EPISODES = 500
DEFAULT_SURR     = "dt_d4"
# alpha removed: clean linear interpolation, no task floor
SURR_UPDATE_FREQ = 10
SURR_WINDOW      = 500
WIN_WINDOW       = 50
LOG_FREQ         = 50


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one(
    lam: float,
    seed: int,
    output_dir: str,
    n_episodes: int,
    surrogate_key: str,
    opponent_policy: str = "random",
) -> dict:
    cell_dir   = os.path.join(output_dir, f"lam{lambda_to_str(lam)}", f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    model_path = os.path.join(cell_dir, "model.pth")
    log_path   = os.path.join(cell_dir, "train_log.csv")

    if os.path.exists(model_path):
        print(f"  [skip] {cell_dir}")
        return {}

    set_seeds(seed)

    env       = LeducWrapper(opponent_policy=opponent_policy, seed=seed)
    agent     = DQNAgent(obs_dim=36, action_dim=4, lr=1e-3, gamma=0.99, batch_size=64,
                         epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.99)
    surrogate = make_discrete_observer(surrogate_key, feature_names=LEDUC_FEATURE_NAMES)

    obs_buffer: deque = deque(maxlen=SURR_WINDOW)
    win_window: deque = deque(maxlen=WIN_WINDOW)
    total_actions   = 0
    raise_actions   = 0  # action=3 (raise) as aggression proxy

    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow([
            "episode", "lambda", "seed",
            "win", "raw_payoff", "sarl_reward", "surr_accuracy", "raise_freq",
        ])

    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        ep_task_reward = 0.0

        while not done:
            action = agent.select_action(obs)
            next_obs, task_reward, done, info = env.step(action)

            example = surrogate.make_example(obs, action)
            obs_buffer.append(example)
            total_actions += 1
            if action == 3:
                raise_actions += 1

            surr_acc = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.5
            P = float(np.clip(task_reward / 1.0, -1.0, 1.0))  # already normalized to ~[-1,1]
            r_sarl = sarl_reward(P, surr_acc, lam)

            agent.store((obs, action, r_sarl, next_obs, float(done)))
            agent.update()
            obs = next_obs
            ep_task_reward += task_reward

        win_window.append(int(info.get("goal_reached", False)))

        if ep % SURR_UPDATE_FREQ == 0 and lam != 0.0 and len(obs_buffer) >= 5:
            surrogate.fit(list(obs_buffer))

        surr_acc_ep  = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.0
        raise_freq   = raise_actions / total_actions if total_actions > 0 else 0.0
        raw_payoff   = info.get("raw_payoff", 0.0)

        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([
                ep, lam, seed,
                int(info.get("goal_reached", False)),
                f"{raw_payoff:.2f}",
                f"{ep_task_reward:.4f}",
                f"{surr_acc_ep:.4f}",
                f"{raise_freq:.4f}",
            ])

        if (ep + 1) % LOG_FREQ == 0:
            win_rate = 100.0 * sum(win_window) / len(win_window)
            print(
                f"    ep {ep+1:4d}/{n_episodes}  "
                f"win={win_rate:.1f}%  "
                f"surr_acc={surr_acc_ep:.3f}  "
                f"raise_freq={raise_freq:.3f}  "
                f"eps={agent.epsilon:.3f}"
            )

    agent.save(model_path)

    final_win_rate = sum(win_window) / len(win_window) if win_window else 0.0
    final_surr_acc = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.0
    final_raise_freq = raise_actions / total_actions if total_actions > 0 else 0.0

    metadata = {
        "lambda": lam, "seed": seed, "n_episodes": n_episodes,
        "surrogate_key": surrogate_key, "opponent_policy": opponent_policy,
        "final_win_rate": final_win_rate,
        "final_surr_accuracy": final_surr_acc,
        "final_raise_freq": final_raise_freq,
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(cell_dir, "metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=2)

    return metadata


def main():
    parser = argparse.ArgumentParser(description="Train SARL agents in Leduc Hold'em")
    parser.add_argument("--lambdas",    type=float, nargs='+', default=DEFAULT_LAMBDAS)
    parser.add_argument("--seeds",      type=int,   nargs='+', default=DEFAULT_SEEDS)
    parser.add_argument("--episodes",   type=int,   default=DEFAULT_EPISODES)
    parser.add_argument("--surrogate",  type=str,   default=DEFAULT_SURR)
    parser.add_argument("--opponent",   type=str,   default="random",
                        choices=["random", "call_any", "raise_happy", "fold_any"])
    parser.add_argument("--output-dir", type=str,
                        default=os.path.join(_REPO_ROOT, "experiments", "new_domains",
                                             "results", "leduc",
                                             "run_" + datetime.now().strftime("%Y%m%d_%H%M%S")))
    parser.add_argument("--quick", action="store_true",
                        help="Quick test: 3 lambdas, 1 seed, 100 episodes")
    parser.add_argument("--lambda", dest="lam_single", type=float, default=None)
    parser.add_argument("--seed",   dest="seed_single", type=int,   default=None)
    args = parser.parse_args()

    if args.quick:
        args.lambdas  = [-0.5, 0.0, 0.5]
        args.seeds    = [42]
        args.episodes = 100

    if args.lam_single is not None:
        args.lambdas = [args.lam_single]
    if args.seed_single is not None:
        args.seeds = [args.seed_single]

    total = len(args.lambdas) * len(args.seeds)
    print(f"Leduc Hold'em SARL training: {total} runs")
    print(f"  lambdas:  {args.lambdas}")
    print(f"  seeds:    {args.seeds}")
    print(f"  episodes: {args.episodes}")
    print(f"  surrogate:{args.surrogate}")
    print(f"  opponent: {args.opponent}")
    print(f"  output:   {args.output_dir}")
    print()

    completed = 0
    for lam in args.lambdas:
        for seed in args.seeds:
            print(f"[{completed+1}/{total}] lam={lam}  seed={seed}")
            train_one(
                lam=lam, seed=seed, output_dir=args.output_dir,
                n_episodes=args.episodes, surrogate_key=args.surrogate,
                opponent_policy=args.opponent,
            )
            completed += 1

    print(f"\nDone. {completed}/{total} runs complete.")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
