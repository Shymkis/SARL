"""
Chapter 5: Train SARL agents in Kuhn Poker.

Kuhn Poker is a 2-player, 3-card game (Jack < Queen < King). The agent plays
as Player 0 and may take 1 or 2 actions per hand (check/bet on the first
action; fold/call on the second if P1 re-raises after P0 checked).

Key hypotheses:
  H1: SAD agents (λ < 0) achieve lower surrogate accuracy — they bluff
      unpredictably, mixing bet/check independent of card strength.
  H2: At λ=-1, surrogate accuracy → 0.5 (chance-level binary prediction).
  H3: SAT agents (λ > 0) become more readable — betting patterns correlate
      more strongly with card strength.
  H4: Non-monotonic robustness: intermediate λ outperforms λ=-1 under
      adaptive adversary pressure.

Metrics logged per episode:
  win, sarl_reward, surr_accuracy, bet_freq (fraction of aggressive actions)

Usage (from repo root):
    # Full sweep, 3 seeds, call_any opponent:
    python experiments/new_domains/train_poker_sarl.py

    # Quick test:
    python experiments/new_domains/train_poker_sarl.py --quick

    # Single lambda/seed:
    python experiments/new_domains/train_poker_sarl.py --lambda -0.5 --seed 0

    # Different opponent:
    python experiments/new_domains/train_poker_sarl.py --opponent strong_hand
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

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, _REPO_ROOT)

from experiments.new_domains.envs.poker_wrapper import KuhnPokerWrapper, POKER_FEATURE_NAMES
from experiments.common.agents.dqn import DQNAgent
from experiments.common.surrogates.discrete import make_discrete_observer
from experiments.common.training.sarl_trainer import sarl_reward
from experiments.common.utils.logging import lambda_to_str
from experiments.common.utils.config import LAMBDA_STANDARD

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
WIN_WINDOW       = 50
LOG_FREQ         = 50


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_one(
    lam: float,
    seed: int,
    output_dir: str,
    n_episodes: int,
    surrogate_key: str,
    opponent_policy: str = "call_any",
) -> dict:
    """
    Train a single (lambda, seed) Kuhn Poker agent.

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

    env       = KuhnPokerWrapper(opponent_policy=opponent_policy, seed=seed)
    agent     = DQNAgent(obs_dim=6, action_dim=2, lr=1e-3, gamma=0.99, batch_size=64,
                         epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.99)
    surrogate = make_discrete_observer(surrogate_key, feature_names=POKER_FEATURE_NAMES)

    obs_buffer: deque = deque(maxlen=SURR_WINDOW)
    win_window: deque = deque(maxlen=WIN_WINDOW)
    total_actions = 0
    aggressive_actions = 0  # count of bet/call (action=1)

    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow([
            "episode", "lambda", "seed",
            "win", "sarl_reward", "surr_accuracy", "bet_freq",
        ])

    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        ep_task_reward = 0.0
        ep_examples = []

        while not done:
            action = agent.select_action(obs)
            next_obs, task_reward, done, info = env.step(action)

            example = surrogate.make_example(obs, action)
            ep_examples.append(example)
            obs_buffer.append(example)

            total_actions += 1
            if action == 1:
                aggressive_actions += 1

            # SARL reward: apply at every step, non-zero task reward only at terminal
            surr_acc = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.5
            # task_reward is 0.0 at intermediate steps, ±1.0 at terminal
            P = float(task_reward)
            r_sarl = sarl_reward(P, surr_acc, lam)

            agent.store((obs, action, r_sarl, next_obs, float(done)))
            agent.update()
            obs = next_obs
            ep_task_reward += task_reward

        # End of episode
        win_window.append(int(info.get("goal_reached", False)))

        if ep % SURR_UPDATE_FREQ == 0 and lam != 0.0 and len(obs_buffer) >= 5:
            surrogate.fit(list(obs_buffer))

        surr_acc_ep = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.0
        bet_freq = aggressive_actions / total_actions if total_actions > 0 else 0.0

        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([
                ep, lam, seed,
                int(info.get("goal_reached", False)),
                f"{ep_task_reward:.4f}",
                f"{surr_acc_ep:.4f}",
                f"{bet_freq:.4f}",
            ])

        if (ep + 1) % LOG_FREQ == 0:
            win_rate = 100.0 * sum(win_window) / len(win_window)
            print(
                f"    ep {ep+1:4d}/{n_episodes}  "
                f"win={win_rate:.1f}%  "
                f"surr_acc={surr_acc_ep:.3f}  "
                f"bet_freq={bet_freq:.3f}  "
                f"eps={agent.epsilon:.3f}"
            )

    agent.save(model_path)

    final_win_rate = sum(win_window) / len(win_window) if win_window else 0.0
    final_surr_acc = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.0
    final_bet_freq = aggressive_actions / total_actions if total_actions > 0 else 0.0

    metadata = {
        "lambda": lam,
        "seed": seed,
        "n_episodes": n_episodes,
        "surrogate_key": surrogate_key,
        "opponent_policy": opponent_policy,
        "final_win_rate": final_win_rate,
        "final_surr_accuracy": final_surr_acc,
        "final_bet_freq": final_bet_freq,
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(cell_dir, "metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=2)

    return metadata


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train SARL agents in Kuhn Poker")
    parser.add_argument("--lambdas",    type=float, nargs='+', default=DEFAULT_LAMBDAS)
    parser.add_argument("--seeds",      type=int,   nargs='+', default=DEFAULT_SEEDS)
    parser.add_argument("--episodes",   type=int,   default=DEFAULT_EPISODES)
    parser.add_argument("--surrogate",  type=str,   default=DEFAULT_SURR)
    parser.add_argument("--opponent",   type=str,   default="call_any",
                        choices=["random", "call_any", "strong_hand", "always_fold"])
    parser.add_argument("--output-dir", type=str,
                        default=os.path.join(_REPO_ROOT, "experiments", "new_domains",
                                             "results", "poker",
                                             "run_" + datetime.now().strftime("%Y%m%d_%H%M%S")))
    parser.add_argument("--quick", action="store_true",
                        help="Quick test: 3 lambdas, 1 seed, 100 episodes")
    parser.add_argument("--lambda", dest="lam_single", type=float, default=None,
                        help="Train a single lambda value")
    parser.add_argument("--seed", dest="seed_single", type=int, default=None,
                        help="Train a single seed")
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
    print(f"Kuhn Poker SARL training: {total} runs")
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
