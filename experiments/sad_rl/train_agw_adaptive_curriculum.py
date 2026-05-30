"""
Adaptive Curriculum Lambda Training for AGW.

Instead of fixed phase durations, lambda advances only when the agent
demonstrates competence at the current level. Like graduating from each
grade before moving to the next.

Schedule:
  1. Start at lambda=0 (pure navigation)
  2. When goal_rate over last `window` episodes >= `gate_threshold`,
     increment |lambda| by `lambda_step` toward the target
  3. If the agent plateaus (hasn't graduated in `patience` episodes),
     stop and record the maximum lambda achieved
  4. Continue until target lambda is reached or patience runs out

This produces a per-agent "lambda frontier" — the maximum alignment
strength the agent can sustain while maintaining task competence.

Usage:
  python experiments/sad_rl/train_agw_adaptive_curriculum.py --seeds 0 1 2
  python experiments/sad_rl/train_agw_adaptive_curriculum.py --targets -0.25 -0.50 -0.75 -1.0 --seeds 0 1 2
  python experiments/sad_rl/train_agw_adaptive_curriculum.py --quick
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

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
_GRID_WORLD_DIR = os.path.join(_REPO_ROOT, 'experiments', 'common', 'envs', 'gridworld')
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, _GRID_WORLD_DIR)

from models.dqn_agent import DQNAgent
from Grid_World import AdversarialGridWorld, AdaptiveAdversary
from surrogates.surrogate_observer import get_ablation_observers
from experiments.common.utils.logging import lambda_to_str


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one(
    target_lam: float,
    seed: int,
    output_dir: str,
    max_episodes: int,
    gate_threshold: float,
    gate_window: int,
    lambda_step: float,
    patience: int,
    grid_size: int,
    obstacle_prob: float,
    max_steps: int,
    surrogate_key: str,
):
    """
    Train one adaptive curriculum run.

    Returns dict with final stats including max_lambda_achieved.
    """
    sign = -1.0 if target_lam < 0 else 1.0
    target_abs = abs(target_lam)

    lam_tag = lambda_to_str(target_lam)
    cell_dir = os.path.join(output_dir, f"lam{lam_tag}", f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    model_path = os.path.join(cell_dir, "model.pth")
    log_path = os.path.join(cell_dir, "train_log.csv")

    if os.path.exists(model_path):
        print(f"    [skip] {cell_dir}")
        return {}

    set_seeds(seed)

    agent = DQNAgent(obs_dim=13, action_dim=4, lr=1e-3, gamma=0.99, batch_size=64)
    observers = get_ablation_observers()
    train_observer = observers[surrogate_key] if surrogate_key in observers else None

    # Current lambda magnitude (starts at 0, increments toward target)
    current_lam_abs = 0.0
    current_lam = 0.0
    episodes_at_current_level = 0
    graduated = True  # Start as graduated (at lam=0, ready to advance)
    max_lam_achieved = 0.0
    plateau_stopped = False

    goal_window = deque(maxlen=gate_window)

    csv_file = open(log_path, 'w', newline='')
    writer = csv.DictWriter(csv_file, fieldnames=[
        "episode", "lambda", "target_lambda", "seed",
        "goal_reached", "episode_reward", "surr_fidelity",
        "steps", "goal_rate_window", "graduated", "plateau_stopped",
    ])
    writer.writeheader()

    log_freq = max(1, max_episodes // 20)

    for ep in range(max_episodes):
        # Check graduation at current level
        if len(goal_window) >= gate_window:
            window_gr = sum(goal_window) / len(goal_window)
        else:
            window_gr = 0.0

        # Try to advance lambda (with cooldown: must spend at least
        # gate_window episodes at current level before graduating)
        if (window_gr >= gate_threshold and
                len(goal_window) >= gate_window and
                episodes_at_current_level >= gate_window):
            if current_lam_abs < target_abs:
                prev_lam = current_lam
                current_lam_abs = min(current_lam_abs + lambda_step, target_abs)
                current_lam = sign * current_lam_abs
                max_lam_achieved = current_lam_abs
                episodes_at_current_level = 0
                graduated = True

                train_obs = observers[surrogate_key] if current_lam != 0 else None
                print(f"    [GRADUATE] ep {ep}: lambda {prev_lam:+.2f} -> {current_lam:+.2f} (goal_rate={window_gr:.3f})")

        # Check plateau timeout
        episodes_at_current_level += 1
        if episodes_at_current_level > patience and current_lam_abs < target_abs and current_lam_abs > 0:
            if window_gr < gate_threshold:
                plateau_stopped = True
                print(f"    [PLATEAU] ep {ep}: stuck at lambda={current_lam:+.2f} for {patience} eps (goal_rate={window_gr:.3f})")
                # Don't break — keep training at current level to get stable final stats

        # Create env with current lambda
        env = AdversarialGridWorld(
            grid_size=grid_size,
            max_steps_per_episode=max_steps,
            obstacle_probability=obstacle_prob,
            agent=agent,
            surr_weight=current_lam,
            rendering=False,
            adversary_mode="heuristic",
            adaptive_adversary=AdaptiveAdversary(),
            train_surrogate_observer=train_observer if current_lam != 0 else None,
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

        surr_fidelity = 0.0
        if current_lam != 0 and train_observer is not None:
            try:
                surr_fidelity = env.get_surrogate_fidelity(
                    agent, surrogate_type="dt", train_observer=train_observer
                )
            except Exception:
                pass

        window_gr_now = sum(goal_window) / len(goal_window) if goal_window else 0.0

        row = {
            "episode": ep,
            "lambda": round(current_lam, 4),
            "target_lambda": target_lam,
            "seed": seed,
            "goal_reached": int(goal_reached),
            "episode_reward": round(ep_reward, 4),
            "surr_fidelity": round(surr_fidelity, 4),
            "steps": steps,
            "goal_rate_window": round(window_gr_now, 4),
            "graduated": int(not plateau_stopped and current_lam_abs >= target_abs),
            "plateau_stopped": int(plateau_stopped),
        }
        writer.writerow(row)

        if (ep + 1) % log_freq == 0:
            print(
                f"    ep {ep+1:4d}/{max_episodes}  "
                f"lam={current_lam:+.3f}  "
                f"goal={100*window_gr_now:.1f}%  "
                f"eps={agent.epsilon:.3f}"
                f"{'  [PLATEAU]' if plateau_stopped else ''}"
            )

    csv_file.close()
    agent.save(model_path)

    result = {
        "target_lambda": target_lam,
        "max_lambda_achieved": sign * max_lam_achieved,
        "plateau_stopped": plateau_stopped,
        "final_goal_rate": sum(list(goal_window)[-100:]) / min(100, len(goal_window)),
        "total_episodes": max_episodes,
    }

    with open(os.path.join(cell_dir, "metadata.json"), 'w') as f:
        json.dump({
            **result,
            "seed": seed,
            "gate_threshold": gate_threshold,
            "gate_window": gate_window,
            "lambda_step": lambda_step,
            "patience": patience,
            "grid_size": grid_size,
            "obstacle_prob": obstacle_prob,
            "surrogate_key": surrogate_key,
            "timestamp": datetime.now().isoformat(),
        }, f, indent=2)

    print(f"    Result: target={target_lam:+.2f}  achieved={result['max_lambda_achieved']:+.2f}  "
          f"plateau={'YES' if plateau_stopped else 'NO'}  final_gr={result['final_goal_rate']:.3f}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Adaptive Curriculum Lambda Training (AGW)")
    parser.add_argument("--targets", type=float, nargs='+',
                        default=[-0.25, -0.50, -0.75, -1.0, 0.25, 0.50, 0.75, 1.0])
    parser.add_argument("--seeds", type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument("--max-episodes", type=int, default=2000,
                        help="Max episodes per run (hard ceiling)")
    parser.add_argument("--gate-threshold", type=float, default=0.85,
                        help="Goal rate required to advance lambda")
    parser.add_argument("--gate-window", type=int, default=50,
                        help="Window size for goal rate computation")
    parser.add_argument("--lambda-step", type=float, default=0.05,
                        help="Lambda increment per graduation")
    parser.add_argument("--patience", type=int, default=300,
                        help="Episodes without graduating before plateau cutoff")
    parser.add_argument("--obstacle-prob", type=float, default=0.15)
    parser.add_argument("--surrogate", type=str, default="dt_d4")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.targets = [-0.25, -0.50]
        args.seeds = [0]
        args.max_episodes = 500
        args.patience = 150

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(
        _SCRIPT_DIR, "results", f"adaptive_curriculum_{timestamp}"
    )

    total = len(args.targets) * len(args.seeds)
    print(f"=== Adaptive Curriculum Lambda Training (AGW) ===")
    print(f"  Targets:    {args.targets}")
    print(f"  Seeds:      {args.seeds}")
    print(f"  Max eps:    {args.max_episodes}")
    print(f"  Gate:       {args.gate_threshold:.0%} over {args.gate_window} eps")
    print(f"  Lambda step: {args.lambda_step}")
    print(f"  Patience:   {args.patience} eps")
    print(f"  Obstacle:   {args.obstacle_prob}")
    print(f"  Surrogate:  {args.surrogate}")
    print(f"  Output:     {output_dir}")
    print(f"  Total runs: {total}")
    print()

    t0 = time.time()
    results = []
    completed = 0
    for target in args.targets:
        for seed in args.seeds:
            print(f"[{completed+1}/{total}] target={target:+.2f}  seed={seed}")
            r = train_one(
                target_lam=target, seed=seed, output_dir=output_dir,
                max_episodes=args.max_episodes,
                gate_threshold=args.gate_threshold,
                gate_window=args.gate_window,
                lambda_step=args.lambda_step,
                patience=args.patience,
                grid_size=10,
                obstacle_prob=args.obstacle_prob,
                max_steps=100,
                surrogate_key=args.surrogate,
            )
            if r:
                results.append(r)
            completed += 1
            print()

    elapsed = time.time() - t0
    print(f"=== Done in {elapsed:.1f}s ===")

    # Summary: lambda frontier
    print("\n=== Lambda Frontier (max achievable lambda per target) ===")
    from collections import defaultdict
    by_target = defaultdict(list)
    for r in results:
        by_target[r['target_lambda']].append(r)
    for target in sorted(by_target.keys()):
        runs = by_target[target]
        achieved = [abs(r['max_lambda_achieved']) for r in runs]
        plateaus = sum(1 for r in runs if r['plateau_stopped'])
        gr = [r['final_goal_rate'] for r in runs]
        print(f"  target={target:+.2f}: achieved={np.mean(achieved):.2f}+/-{np.std(achieved):.2f}  "
              f"plateau={plateaus}/{len(runs)}  final_gr={np.mean(gr):.3f}")


if __name__ == "__main__":
    main()
