"""
Smooth Lambda Optimization — Learnable Lambda via Gradient Descent.

Instead of fixing lambda at training time, lambda is a learnable parameter
updated by gradient ascent on the smooth SARL reward after each batch of
episodes. The agent discovers its own optimal alignment level.

The smooth SARL reward (differentiable in lambda):
    w(lam) = (sqrt(lam^2 + eps^2) - eps) / (sqrt(1 + eps^2) - eps)
    R = (1 - w(lam)) * P + tanh(10/eps * lam) * w(lam) * (2A - 1)

Lambda is updated via:
    lam += lr_lambda * dR/dlam  (gradient ascent, maximizing R)
    lam = clamp(lam, -1, 1)

Usage:
  python experiments/benchmarking/train_agw_smooth_lambda.py --seeds 0 1 2
  python experiments/benchmarking/train_agw_smooth_lambda.py --obstacle-prob 0.50 --seeds 0 1 2
  python experiments/benchmarking/train_agw_smooth_lambda.py --quick
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import deque
from datetime import datetime

import numpy as np
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
_GRID_WORLD_DIR = os.path.join(_REPO_ROOT, 'experiments', 'common', 'envs', 'gridworld')
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, _GRID_WORLD_DIR)

from models.dqn_agent import DQNAgent
from Grid_World import AdversarialGridWorld, AdaptiveAdversary
from surrogates.surrogate_observer import get_ablation_observers


def smooth_sarl_reward(P, A, lam, eps=1e-3):
    """
    Compute the smooth SARL reward as a differentiable torch scalar.

    Args:
        P: task performance (float, will be wrapped in tensor)
        A: surrogate accuracy (float, will be wrapped in tensor)
        lam: torch.Parameter (learnable lambda)
        eps: smoothing constant

    Returns:
        R: torch scalar (differentiable w.r.t. lam)
    """
    # w(lambda): smooth approximation of |lambda|
    w = (torch.sqrt(lam ** 2 + eps ** 2) - eps) / (math.sqrt(1 + eps ** 2) - eps)
    # sign approximation: tanh(10/eps * lambda)
    sign_approx = torch.tanh((10.0 / eps) * lam)
    # fidelity signal
    fidelity = 2.0 * A - 1.0
    # smooth SARL reward
    R = (1.0 - w) * P + sign_approx * w * fidelity
    return R


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one(
    seed: int,
    n_episodes: int,
    lr_lambda: float,
    lambda_batch: int,
    obstacle_prob: float,
    output_dir: str,
    surrogate_key: str = "dt_d4",
    init_lambda: float = 0.1,
):
    set_seeds(seed)

    init_tag = f"init{'p' if init_lambda >= 0 else 'm'}{abs(init_lambda):.2f}".replace('.', '_')
    cell_dir = os.path.join(output_dir, init_tag, f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    log_path = os.path.join(cell_dir, "train_log.csv")

    agent = DQNAgent(obs_dim=13, action_dim=4, lr=1e-3, gamma=0.99, batch_size=64)
    observers = get_ablation_observers()
    train_observer = observers[surrogate_key]

    # Learnable lambda (initialized away from zero to avoid vanishing gradient)
    lam = torch.tensor(init_lambda, requires_grad=True)
    lam_optimizer = torch.optim.SGD([lam], lr=lr_lambda)

    # Tracking
    goal_window = deque(maxlen=100)
    lam_history = []
    batch_rewards = []

    csv_file = open(log_path, 'w', newline='')
    writer = csv.DictWriter(csv_file, fieldnames=[
        "episode", "seed", "lambda", "goal_reached",
        "task_perf", "surr_accuracy", "smooth_reward",
        "dlam", "goal_rate_window", "steps",
    ])
    writer.writeheader()

    log_freq = max(1, n_episodes // 20)

    for ep in range(n_episodes):
        # Use current lambda value (detached) for the environment
        current_lam = float(lam.detach().clamp(-1, 1).item())

        # Always pass the surrogate observer so surr_acc is always computed
        # (needed for the lambda gradient even when lambda is near zero)
        env = AdversarialGridWorld(
            grid_size=10,
            max_steps_per_episode=100,
            obstacle_probability=obstacle_prob,
            agent=agent,
            surr_weight=current_lam,
            rendering=False,
            adversary_mode="heuristic",
            adaptive_adversary=AdaptiveAdversary(),
            train_surrogate_observer=train_observer,
        )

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

        # Get surrogate accuracy (always computed, even at lambda~0)
        surr_acc = 0.5
        try:
            surr_acc = env.get_surrogate_fidelity(
                agent, surrogate_type="dt", train_observer=train_observer
            )
        except Exception:
            surr_acc = 0.5

        # Task performance
        P = 1.0 if goal_reached else -1.0

        # Compute smooth reward (differentiable in lam)
        R_smooth = smooth_sarl_reward(P, surr_acc, lam)
        batch_rewards.append(R_smooth)

        # Update lambda every lambda_batch episodes
        dlam = 0.0
        if len(batch_rewards) >= lambda_batch:
            # Average smooth reward over batch
            batch_R = torch.stack(batch_rewards).mean()
            # Gradient ascent on lambda
            lam_optimizer.zero_grad()
            (-batch_R).backward()  # negate because optimizer minimizes
            lam_optimizer.step()

            dlam = float(lam.grad.item()) if lam.grad is not None else 0.0

            # Clamp lambda to [-1, 1]
            with torch.no_grad():
                lam.clamp_(-1.0, 1.0)

            batch_rewards = []

        lam_val = float(lam.detach().item())
        lam_history.append(lam_val)

        row = {
            "episode": ep,
            "seed": seed,
            "lambda": round(lam_val, 6),
            "goal_reached": int(goal_reached),
            "task_perf": round(P, 2),
            "surr_accuracy": round(surr_acc, 4),
            "smooth_reward": round(float(R_smooth.detach().item()), 4),
            "dlam": round(dlam, 6),
            "goal_rate_window": round(sum(goal_window) / len(goal_window), 4),
            "steps": steps,
        }
        writer.writerow(row)

        if (ep + 1) % log_freq == 0:
            gr = sum(goal_window) / len(goal_window)
            print(
                f"    ep {ep+1:4d}/{n_episodes}  "
                f"lam={lam_val:+.4f}  "
                f"goal={100*gr:.1f}%  "
                f"surr_acc={surr_acc:.3f}  "
                f"eps={agent.epsilon:.3f}"
            )

    csv_file.close()
    agent.save(os.path.join(cell_dir, "model.pth"))

    final_lam = float(lam.detach().item())
    metadata = {
        "seed": seed,
        "n_episodes": n_episodes,
        "lr_lambda": lr_lambda,
        "lambda_batch": lambda_batch,
        "obstacle_prob": obstacle_prob,
        "surrogate_key": surrogate_key,
        "initial_lambda": init_lambda,
        "final_lambda": round(final_lam, 6),
        "final_goal_rate": round(sum(list(goal_window)[-100:]) / min(100, len(goal_window)), 4),
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(cell_dir, "metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"    Final lambda: {final_lam:+.4f}  |  Saved: {log_path}")
    return final_lam


def main():
    parser = argparse.ArgumentParser(description="Smooth Lambda Optimization (AGW)")
    parser.add_argument("--seeds", type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=1500)
    parser.add_argument("--lr-lambda", type=float, default=0.05,
                        help="Learning rate for lambda updates")
    parser.add_argument("--lambda-batch", type=int, default=10,
                        help="Update lambda every N episodes")
    parser.add_argument("--init-lambdas", type=float, nargs='+', default=[0.1, -0.1],
                        help="Initial lambda values to try (one run per value per seed)")
    parser.add_argument("--obstacle-prob", type=float, default=0.15)
    parser.add_argument("--surrogate", type=str, default="dt_d4")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.seeds = [0]
        args.episodes = 300
        args.lambda_batch = 5

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    obs_tag = f"obs{int(args.obstacle_prob*100)}"
    output_dir = args.output_dir or os.path.join(
        _SCRIPT_DIR, "results", f"smooth_lam_{obs_tag}_{timestamp}"
    )

    print(f"=== Smooth Lambda Optimization (AGW) ===")
    print(f"  Seeds:       {args.seeds}")
    print(f"  Episodes:    {args.episodes}")
    print(f"  lr_lambda:   {args.lr_lambda}")
    print(f"  Batch size:  {args.lambda_batch} episodes")
    print(f"  Obstacle:    {args.obstacle_prob}")
    print(f"  Surrogate:   {args.surrogate}")
    print(f"  Output:      {output_dir}")
    print()

    t0 = time.time()
    all_results = []
    for init_lam in args.init_lambdas:
        print(f"=== init_lambda = {init_lam:+.2f} ===")
        for seed in args.seeds:
            print(f"--- init={init_lam:+.2f} / seed {seed} ---")
            fl = train_one(
                seed=seed,
                n_episodes=args.episodes,
                lr_lambda=args.lr_lambda,
                lambda_batch=args.lambda_batch,
                obstacle_prob=args.obstacle_prob,
                output_dir=output_dir,
                surrogate_key=args.surrogate,
                init_lambda=init_lam,
            )
            all_results.append((init_lam, seed, fl))
            print()

    elapsed = time.time() - t0
    print(f"=== Done in {elapsed:.1f}s ===")
    print(f"\n=== Summary ===")
    from collections import defaultdict
    by_init = defaultdict(list)
    for init_lam, seed, fl in all_results:
        by_init[init_lam].append(fl)
    for init_lam in sorted(by_init.keys()):
        finals = by_init[init_lam]
        print(f"  init={init_lam:+.2f}: final={np.mean(finals):+.4f} +/- {np.std(finals):.4f}  [{', '.join(f'{f:+.4f}' for f in finals)}]")


if __name__ == "__main__":
    main()
