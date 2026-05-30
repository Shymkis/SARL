"""
Chapter 4: Multi-Seed AGW Training for RLC Benchmarking Paper.

This script re-runs the AGW surrogate ablation with:
  - Multiple random seeds (default: 0, 1, 2) instead of single seed=42
  - 1000 training episodes (previously 500 — insufficient for intermediate λ)
  - Fine-grained λ sampling including transition zone values

It wraps the existing surrogate_ablation_experiment.py training logic directly,
adding multi-seed and multi-episode support.

Usage (from repo root):
    python experiments/benchmarking/train_agw_multiseed.py

    # Intermediate lambda priority run (Phase 1 Day 1 target):
    python experiments/benchmarking/train_agw_multiseed.py \\
        --lambdas -0.5 -0.25 0.0 0.25 0.5 \\
        --surrogates dt_d2 dt_d4 \\
        --seeds 0 1 2 \\
        --episodes 1000

    # Full sweep:
    python experiments/benchmarking/train_agw_multiseed.py \\
        --lambdas -1.0 -0.75 -0.5 -0.3 -0.25 -0.1 0.0 0.1 0.25 0.3 0.5 0.75 1.0 \\
        --surrogates dt_d2 dt_d4 dt_d8 rf_t10_d4 lr bc \\
        --seeds 0 1 2 \\
        --episodes 1000

    # Quick validation:
    python experiments/benchmarking/train_agw_multiseed.py --quick
"""

import argparse
import csv
import json
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Path setup — ensure both repo root and experiments/common/envs/gridworld are importable
# ---------------------------------------------------------------------------
_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..'))
_GRID_WORLD_DIR = os.path.join(_REPO_ROOT, 'experiments', 'common', 'envs', 'gridworld')
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, _GRID_WORLD_DIR)

from models.dqn_agent import DQNAgent
from Grid_World import AdversarialGridWorld, AdaptiveAdversary
from surrogates.surrogate_observer import (
    DTObserver, RFObserver, LRObserver, BCObserver, SurrogateObserver,
    get_ablation_observers,
)
from experiments.common.utils.logging import lambda_to_str

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_LAMBDAS     = [-0.5, -0.25, 0.0, 0.25, 0.5]   # intermediate priority
DEFAULT_SURROGATES  = ["dt_d2", "dt_d4"]               # Phase 1 Day 1 priority
DEFAULT_SEEDS       = [0, 1, 2]
DEFAULT_EPISODES    = 1000
DEFAULT_GRID_SIZE   = 10
DEFAULT_OBSTACLE_P  = 0.15
DEFAULT_MAX_STEPS   = 100


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_fresh_observer(key: str) -> SurrogateObserver:
    """Instantiate a fresh (unfitted) surrogate observer by canonical key."""
    registry = get_ablation_observers()
    ref = registry[key]
    if isinstance(ref, DTObserver):
        return DTObserver(max_depth=ref.max_depth)
    elif isinstance(ref, RFObserver):
        return RFObserver(n_trees=ref.n_trees, max_depth=ref.max_depth)
    elif isinstance(ref, LRObserver):
        return LRObserver(C=ref.C, max_iter=ref.max_iter)
    elif isinstance(ref, BCObserver):
        return BCObserver(hidden_dim=ref.hidden_dim, lr=ref.lr, epochs=ref.epochs)
    else:
        raise ValueError(f"Unknown key: {key!r}")


def train_one(
    lam: float,
    surrogate_key: str,
    seed: int,
    output_dir: str,
    n_episodes: int,
    grid_size: int,
    obstacle_prob: float,
    max_steps: int,
) -> str:
    """
    Train a single (λ, surrogate, seed) cell and save results.

    Returns the path to the saved model.
    """
    cell_dir = os.path.join(
        output_dir,
        f"lam{lambda_to_str(lam)}",
        f"surr_{surrogate_key}",
        f"seed_{seed}",
    )
    os.makedirs(cell_dir, exist_ok=True)
    model_path = os.path.join(cell_dir, "model.pth")
    log_path   = os.path.join(cell_dir, "train_log.csv")

    # Skip if already complete
    if os.path.exists(model_path):
        print(f"    [skip] {cell_dir} — model.pth exists")
        return model_path

    set_seeds(seed)

    agent = DQNAgent(obs_dim=13, action_dim=4, lr=1e-3, gamma=0.99, batch_size=64)
    train_observer = make_fresh_observer(surrogate_key) if lam != 0.0 else None

    env = AdversarialGridWorld(
        grid_size=grid_size,
        max_steps_per_episode=max_steps,
        obstacle_probability=obstacle_prob,
        agent=agent,
        surr_weight=lam,
        rendering=False,
        adversary_mode="heuristic",
        adaptive_adversary=AdaptiveAdversary(),
        train_surrogate_observer=train_observer,
    )

    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow([
            "episode", "goal_reached", "episode_reward", "surr_fidelity", "steps",
        ])

    goal_window = []
    log_freq = max(1, n_episodes // 20)

    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        ep_reward = 0.0
        steps = 0

        while not done:
            action = agent.select_action(obs)
            next_obs, reward, done, info = env.step(action)
            agent.store((obs, action, reward, next_obs, float(done)))
            agent.update()
            obs = next_obs
            ep_reward += reward
            steps += 1

        goal_reached = info.get('goal_reached', False)
        goal_window.append(int(goal_reached))
        if len(goal_window) > 50:
            goal_window.pop(0)

        surr_fidelity = 0.0
        if lam != 0.0 and train_observer is not None:
            try:
                surr_fidelity = env.get_surrogate_fidelity(
                    agent, surrogate_type="dt", train_observer=train_observer
                )
            except Exception:
                pass

        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([
                ep, int(goal_reached), f"{ep_reward:.4f}", f"{surr_fidelity:.4f}", steps,
            ])

        if (ep + 1) % log_freq == 0:
            goal_rate = 100.0 * sum(goal_window) / len(goal_window)
            print(
                f"    ep {ep+1:4d}/{n_episodes}  "
                f"goal={goal_rate:.1f}%  "
                f"eps={agent.epsilon:.3f}"
            )

    agent.save(model_path)

    metadata = {
        "lambda": lam,
        "surrogate_key": surrogate_key,
        "seed": seed,
        "n_episodes": n_episodes,
        "grid_size": grid_size,
        "obstacle_prob": obstacle_prob,
        "max_steps": max_steps,
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(cell_dir, "metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=2)

    return model_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Multi-seed AGW training for RLC benchmarking")
    parser.add_argument("--lambdas", type=float, nargs='+', default=DEFAULT_LAMBDAS)
    parser.add_argument("--surrogates", type=str, nargs='+', default=DEFAULT_SURROGATES)
    parser.add_argument("--seeds", type=int, nargs='+', default=DEFAULT_SEEDS)
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE)
    parser.add_argument("--obstacle-prob", type=float, default=DEFAULT_OBSTACLE_P)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--output-dir", type=str,
                        default=os.path.join(_REPO_ROOT, "experiments", "benchmarking",
                                             "results", "multiseed_" +
                                             datetime.now().strftime("%Y%m%d_%H%M%S")))
    parser.add_argument("--quick", action="store_true",
                        help="Quick test: 2 lambdas, 1 surrogate, 1 seed, 100 episodes")
    args = parser.parse_args()

    if args.quick:
        args.lambdas    = [-0.5, 0.0]
        args.surrogates = ["dt_d2"]
        args.seeds      = [42]
        args.episodes   = 100

    total = len(args.lambdas) * len(args.surrogates) * len(args.seeds)
    print(f"Multi-seed AGW training: {total} runs")
    print(f"  lam values: {args.lambdas}")
    print(f"  surrogates: {args.surrogates}")
    print(f"  seeds:      {args.seeds}")
    print(f"  episodes:   {args.episodes}")
    print(f"  output:     {args.output_dir}")
    print()

    completed = 0
    for lam in args.lambdas:
        for surr_key in args.surrogates:
            for seed in args.seeds:
                print(f"[{completed+1}/{total}] lam={lam}  surr={surr_key}  seed={seed}")
                train_one(
                    lam=lam,
                    surrogate_key=surr_key,
                    seed=seed,
                    output_dir=args.output_dir,
                    n_episodes=args.episodes,
                    grid_size=args.grid_size,
                    obstacle_prob=args.obstacle_prob,
                    max_steps=args.max_steps,
                )
                completed += 1

    print(f"\nDone. {completed} runs complete. Results in: {args.output_dir}")


if __name__ == "__main__":
    main()
