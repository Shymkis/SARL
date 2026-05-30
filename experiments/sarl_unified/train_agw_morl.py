"""
MORL Scalarization Baseline — AGW Training.

Trains DQN agents in AdversarialGridWorld using the MORL scalarized reward:

    R_MORL = (1 - w) * P + w * H_norm(pi)

where H_norm is the normalized Shannon entropy of the DQN's softmax
action distribution. This is the "handcrafted unpredictability" baseline
that replaces SARL's surrogate-mediated feedback with a fixed entropy
objective.

Sweep w in {0.0, 0.25, 0.5, 0.75, 1.0} to parallel the lambda sweep.
w=0.0 is equivalent to vanilla DQN (pure task reward).
w=1.0 is maximum entropy (no task signal).

Usage:
    python experiments/sarl_unified/train_agw_morl.py --seeds 0 1 2
    python experiments/sarl_unified/train_agw_morl.py --quick
    python experiments/sarl_unified/train_agw_morl.py --weights 0.0 0.25 0.5 --seeds 0 1 2
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import deque
from datetime import datetime

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
_GRID_WORLD_DIR = os.path.join(_REPO_ROOT, 'experiments', 'common', 'envs', 'gridworld')
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, _GRID_WORLD_DIR)

from models.dqn_agent import DQNAgent
from Grid_World import AdversarialGridWorld, AdaptiveAdversary
from experiments.common.training.morl_trainer import policy_entropy, morl_reward
from experiments.common.utils.logging import lambda_to_str

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]
DEFAULT_SEEDS = [0, 1, 2]
DEFAULT_EPISODES = 1000
DEFAULT_GRID_SIZE = 10
DEFAULT_OBSTACLE_P = 0.15
DEFAULT_MAX_STEPS = 100
SOFTMAX_TEMPERATURE = 1.0


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one(
    weight: float,
    seed: int,
    output_dir: str,
    n_episodes: int,
    grid_size: int,
    obstacle_prob: float,
    max_steps: int,
    temperature: float,
) -> str:
    """Train one (weight, seed) cell."""
    # Use 'w' prefix for weight directories to distinguish from lambda
    w_str = f"w{weight:.2f}".replace('.', '_').replace('-', 'm')
    cell_dir = os.path.join(output_dir, w_str, f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    model_path = os.path.join(cell_dir, "model.pth")
    log_path = os.path.join(cell_dir, "train_log.csv")

    # Skip if already complete
    if os.path.exists(model_path):
        print(f"    [skip] {cell_dir} -- model.pth exists")
        return model_path

    set_seeds(seed)

    agent = DQNAgent(obs_dim=13, action_dim=4, lr=1e-3, gamma=0.99, batch_size=64)

    # Use vanilla AGW (surr_weight=0 → no surrogate shaping from env)
    env = AdversarialGridWorld(
        grid_size=grid_size,
        max_steps_per_episode=max_steps,
        obstacle_probability=obstacle_prob,
        agent=agent,
        surr_weight=0.0,
        rendering=False,
        adversary_mode="heuristic",
        adaptive_adversary=AdaptiveAdversary(),
        train_surrogate_observer=None,
    )

    with open(log_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "episode", "weight", "seed", "goal_reached",
            "task_reward", "morl_reward", "policy_entropy", "steps",
        ])

    goal_window = deque(maxlen=100)
    entropy_window = deque(maxlen=100)
    log_freq = max(1, n_episodes // 20)

    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        ep_task_reward = 0.0
        ep_morl_reward = 0.0
        ep_entropy_sum = 0.0
        steps = 0

        while not done:
            action = agent.select_action(obs)
            next_obs, task_reward, done, info = env.step(action)

            # Compute policy entropy at current obs
            h_norm = policy_entropy(agent, obs, temperature)

            # Compute MORL reward
            # Map task_reward to comparable scale: env gives shaped reward
            # For terminal: +1 (goal) or -1 (timeout); for intermediate: small shaping
            reward = morl_reward(task_reward, h_norm, weight)

            agent.store((obs, action, reward, next_obs, float(done)))
            agent.update()
            obs = next_obs
            ep_task_reward += task_reward
            ep_morl_reward += reward
            ep_entropy_sum += h_norm
            steps += 1

        goal_reached = info.get('goal_reached', False)
        goal_window.append(int(goal_reached))
        avg_entropy = ep_entropy_sum / max(steps, 1)
        entropy_window.append(avg_entropy)

        with open(log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                ep, weight, seed, int(goal_reached),
                f"{ep_task_reward:.4f}", f"{ep_morl_reward:.4f}",
                f"{avg_entropy:.4f}", steps,
            ])

        if (ep + 1) % log_freq == 0:
            goal_rate = 100.0 * sum(goal_window) / len(goal_window)
            avg_h = sum(entropy_window) / len(entropy_window)
            print(
                f"    ep {ep+1:4d}/{n_episodes}  "
                f"goal={goal_rate:.1f}%  "
                f"H_norm={avg_h:.3f}  "
                f"eps={agent.epsilon:.3f}"
            )

    agent.save(model_path)

    metadata = {
        "weight": weight,
        "seed": seed,
        "n_episodes": n_episodes,
        "grid_size": grid_size,
        "obstacle_prob": obstacle_prob,
        "max_steps": max_steps,
        "temperature": temperature,
        "method": "morl_entropy_scalarization",
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(cell_dir, "metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"    Saved: {model_path}")
    return model_path


def main():
    parser = argparse.ArgumentParser(description="MORL Entropy Scalarization Baseline (AGW)")
    parser.add_argument("--weights", type=float, nargs='+', default=DEFAULT_WEIGHTS,
                        help="Scalarization weights w (0=task only, 1=entropy only)")
    parser.add_argument("--seeds", type=int, nargs='+', default=DEFAULT_SEEDS)
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE)
    parser.add_argument("--obstacle-prob", type=float, default=DEFAULT_OBSTACLE_P)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--temperature", type=float, default=SOFTMAX_TEMPERATURE,
                        help="Softmax temperature for entropy computation")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--quick", action="store_true",
                        help="Quick test: 2 weights, 1 seed, 100 episodes")
    args = parser.parse_args()

    if args.quick:
        args.weights = [0.0, 0.5]
        args.seeds = [42]
        args.episodes = 100

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(
        _SCRIPT_DIR, "results", f"morl_{timestamp}"
    )

    total = len(args.weights) * len(args.seeds)
    print(f"=== MORL Entropy Scalarization Baseline (AGW) ===")
    print(f"  R_MORL = (1-w)*P + w*H_norm(pi)")
    print(f"  Weights:  {args.weights}")
    print(f"  Seeds:    {args.seeds}")
    print(f"  Episodes: {args.episodes}")
    print(f"  Obstacle: {args.obstacle_prob}")
    print(f"  Temp:     {args.temperature}")
    print(f"  Output:   {output_dir}")
    print(f"  Total runs: {total}")
    print()

    t0 = time.time()
    completed = 0
    for w in args.weights:
        for seed in args.seeds:
            print(f"[{completed+1}/{total}] w={w:.2f}  seed={seed}")
            train_one(
                weight=w,
                seed=seed,
                output_dir=output_dir,
                n_episodes=args.episodes,
                grid_size=args.grid_size,
                obstacle_prob=args.obstacle_prob,
                max_steps=args.max_steps,
                temperature=args.temperature,
            )
            completed += 1
            print()

    elapsed = time.time() - t0
    print(f"=== Done in {elapsed:.1f}s ===")
    print(f"Results: {output_dir}")

    # Quick summary
    print("\n=== Summary (last 100 episodes) ===")
    for w in args.weights:
        w_str = f"w{w:.2f}".replace('.', '_').replace('-', 'm')
        goals, entropies = [], []
        for seed in args.seeds:
            log_path = os.path.join(output_dir, w_str, f"seed_{seed}", "train_log.csv")
            if os.path.exists(log_path):
                with open(log_path) as f:
                    rows = list(csv.DictReader(f))
                    if rows:
                        last100 = rows[-100:]
                        gr = sum(int(r["goal_reached"]) for r in last100) / len(last100)
                        he = sum(float(r["policy_entropy"]) for r in last100) / len(last100)
                        goals.append(gr)
                        entropies.append(he)
        if goals:
            print(f"  w={w:.2f}: goal_rate={np.mean(goals):.3f} +/- {np.std(goals):.3f}  "
                  f"H_norm={np.mean(entropies):.3f}")


if __name__ == "__main__":
    main()
