"""
Smooth Lambda Optimization with Adaptive Adversary Evaluation.

Outer loop:
  1. Train agent for K episodes at current lambda (agent keeps policy)
  2. Evaluate frozen policy for M episodes against a FRESH adaptive adversary
     (adversary learns within eval period, reset between periods)
  3. Compute gradient of cumulative eval reward w.r.t. lambda
  4. Update lambda via gradient ascent
  5. Repeat

This captures the adversarial pressure that the basic smooth lambda
optimization misses: the gradient now reflects "how well does my policy
survive an adversary that's actively learning to exploit me?"

Usage:
  python experiments/benchmarking/train_agw_smooth_lambda_adversarial.py --seeds 0 1 2
  python experiments/benchmarking/train_agw_smooth_lambda_adversarial.py --obstacle-prob 0.50
  python experiments/benchmarking/train_agw_smooth_lambda_adversarial.py --quick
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
from surrogates.surrogate_observer import get_ablation_observers, DTObserver


def smooth_sarl_reward(P, A, lam, eps=1e-3):
    """Differentiable smooth SARL reward."""
    w = (torch.sqrt(lam ** 2 + eps ** 2) - eps) / (math.sqrt(1 + eps ** 2) - eps)
    sign_approx = torch.tanh((10.0 / eps) * lam)
    fidelity = 2.0 * A - 1.0
    R = (1.0 - w) * P + sign_approx * w * fidelity
    return R


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one(
    seed: int,
    n_outer_loops: int,
    train_episodes_per_loop: int,
    eval_episodes_per_loop: int,
    lr_lambda: float,
    obstacle_prob: float,
    output_dir: str,
    surrogate_key: str = "dt_d4",
    init_lambda: float = 0.1,
    eval_refit_freq: int = 10,
    eval_window: int = 500,
):
    set_seeds(seed)

    init_tag = f"init{'p' if init_lambda >= 0 else 'm'}{abs(init_lambda):.2f}".replace('.', '_')
    cell_dir = os.path.join(output_dir, init_tag, f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    log_path = os.path.join(cell_dir, "train_log.csv")

    agent = DQNAgent(obs_dim=13, action_dim=4, lr=1e-3, gamma=0.99, batch_size=64)
    observers = get_ablation_observers()
    train_observer = observers[surrogate_key]

    # Learnable lambda
    lam = torch.tensor(init_lambda, requires_grad=True)
    lam_optimizer = torch.optim.SGD([lam], lr=lr_lambda)

    goal_window = deque(maxlen=100)
    total_episodes = 0

    csv_file = open(log_path, 'w', newline='')
    writer = csv.DictWriter(csv_file, fieldnames=[
        "outer_loop", "phase", "episode", "seed", "lambda",
        "goal_reached", "surr_accuracy", "reward",
        "train_goal_rate", "eval_goal_rate",
    ])
    writer.writeheader()

    for loop in range(n_outer_loops):
        current_lam = float(lam.detach().clamp(-1, 1).item())

        # ============================================================
        # PHASE 1: Train for K episodes at current lambda
        # ============================================================
        train_goals = []
        for ep in range(train_episodes_per_loop):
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
            while not done:
                action = agent.select_action(obs)
                next_obs, reward, done, info = env.step(action)
                agent.store((obs, action, reward, next_obs, float(done)))
                agent.update()
                obs = next_obs

            goal_reached = info.get('goal_reached', False)
            train_goals.append(int(goal_reached))
            goal_window.append(int(goal_reached))
            total_episodes += 1

            writer.writerow({
                "outer_loop": loop, "phase": "train",
                "episode": total_episodes, "seed": seed,
                "lambda": round(current_lam, 6),
                "goal_reached": int(goal_reached),
                "surr_accuracy": 0, "reward": round(float(reward), 4),
                "train_goal_rate": round(sum(goal_window) / len(goal_window), 4),
                "eval_goal_rate": 0,
            })

        train_gr = sum(train_goals) / len(train_goals)

        # ============================================================
        # PHASE 2: Evaluate against FRESH adaptive adversary for M episodes
        # ============================================================
        # Fresh adversary: new surrogate, no prior data
        eval_adversary = AdaptiveAdversary()
        eval_observer = DTObserver(max_depth=4)  # fresh DT-d4

        saved_epsilon = agent.epsilon
        agent.epsilon = 0.0  # greedy evaluation

        eval_smooth_rewards = []
        eval_goals = []

        for ep in range(eval_episodes_per_loop):
            env = AdversarialGridWorld(
                grid_size=10,
                max_steps_per_episode=100,
                obstacle_probability=obstacle_prob,
                agent=agent,
                surr_weight=0.0,  # no SARL shaping during eval
                rendering=False,
                adversary_mode="adaptive",
                adaptive_adversary=eval_adversary,
                train_surrogate_observer=eval_observer,
            )

            obs = env.reset()
            done = False
            while not done:
                action = agent.select_action(obs)
                next_obs, reward, done, info = env.step(action)
                obs = next_obs

            goal_reached = info.get('goal_reached', False)
            eval_goals.append(int(goal_reached))

            # Get eval surrogate accuracy
            try:
                surr_acc = env.get_surrogate_fidelity(
                    agent, surrogate_type="dt", train_observer=eval_observer
                )
            except Exception:
                surr_acc = 0.5

            # Use TASK PERFORMANCE (not SARL reward) for lambda gradient.
            # The SARL reward at extreme lambda ignores task performance
            # (task weight -> 0), creating a degenerate gradient. Instead,
            # lambda should be optimized based on: "did this lambda help
            # me survive the adaptive adversary?"
            #
            # We still use the smooth formulation to make this differentiable,
            # but we weight by eval task outcome rather than surrogate fidelity.
            P_tensor = torch.tensor(1.0 if goal_reached else -1.0)
            # Smooth weighting: lambda's influence on expected task performance
            # R_lambda = P * (1 + lam * (2A - 1))
            # This means: if A > 0.5 and lam > 0, the agent gets a bonus
            # for being predictable AND reaching the goal. If it fails to
            # reach the goal, no bonus. Task performance gates the fidelity signal.
            fidelity = 2.0 * surr_acc - 1.0
            R_for_lambda = P_tensor * (1.0 + lam * fidelity)
            eval_smooth_rewards.append(R_for_lambda)

            total_episodes += 1
            writer.writerow({
                "outer_loop": loop, "phase": "eval",
                "episode": total_episodes, "seed": seed,
                "lambda": round(current_lam, 6),
                "goal_reached": int(goal_reached),
                "surr_accuracy": round(surr_acc, 4),
                "reward": round(float(R_for_lambda.detach().item()), 4),
                "train_goal_rate": round(train_gr, 4),
                "eval_goal_rate": round(sum(eval_goals) / len(eval_goals), 4),
            })

        # Restore exploration for next training phase
        agent.epsilon = saved_epsilon

        eval_gr = sum(eval_goals) / len(eval_goals)

        # ============================================================
        # PHASE 3: Update lambda from cumulative eval reward
        # ============================================================
        cumulative_R = torch.stack(eval_smooth_rewards).sum()
        lam_optimizer.zero_grad()
        (-cumulative_R).backward()  # negate for gradient ascent
        lam_optimizer.step()

        grad_val = float(lam.grad.item()) if lam.grad is not None else 0.0

        with torch.no_grad():
            lam.clamp_(-1.0, 1.0)

        new_lam = float(lam.detach().item())

        print(
            f"  Loop {loop+1:3d}/{n_outer_loops}  "
            f"lam: {current_lam:+.4f} -> {new_lam:+.4f}  "
            f"train_gr={train_gr:.3f}  eval_gr={eval_gr:.3f}  "
            f"grad={grad_val:+.4f}"
        )

    csv_file.close()
    agent.save(os.path.join(cell_dir, "model.pth"))

    final_lam = float(lam.detach().item())
    metadata = {
        "seed": seed,
        "n_outer_loops": n_outer_loops,
        "train_episodes_per_loop": train_episodes_per_loop,
        "eval_episodes_per_loop": eval_episodes_per_loop,
        "lr_lambda": lr_lambda,
        "obstacle_prob": obstacle_prob,
        "surrogate_key": surrogate_key,
        "initial_lambda": init_lambda,
        "final_lambda": round(final_lam, 6),
        "total_episodes": total_episodes,
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(cell_dir, "metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"  Final lambda: {final_lam:+.4f}")
    return final_lam


def main():
    parser = argparse.ArgumentParser(description="Smooth Lambda with Adversarial Eval (AGW)")
    parser.add_argument("--seeds", type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument("--outer-loops", type=int, default=30,
                        help="Number of train-eval-update cycles")
    parser.add_argument("--train-eps", type=int, default=50,
                        help="Training episodes per outer loop")
    parser.add_argument("--eval-eps", type=int, default=50,
                        help="Eval episodes per outer loop (adversary learns within)")
    parser.add_argument("--lr-lambda", type=float, default=0.01)
    parser.add_argument("--init-lambdas", type=float, nargs='+', default=[0.1, -0.1])
    parser.add_argument("--obstacle-prob", type=float, default=0.15)
    parser.add_argument("--surrogate", type=str, default="dt_d4")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.seeds = [0]
        args.outer_loops = 10
        args.train_eps = 30
        args.eval_eps = 30

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    obs_tag = f"obs{int(args.obstacle_prob*100)}"
    output_dir = args.output_dir or os.path.join(
        _SCRIPT_DIR, "results", f"smooth_lam_adv_{obs_tag}_{timestamp}"
    )

    total_eps = args.outer_loops * (args.train_eps + args.eval_eps)
    print(f"=== Smooth Lambda with Adversarial Eval (AGW) ===")
    print(f"  Seeds:       {args.seeds}")
    print(f"  Outer loops: {args.outer_loops}")
    print(f"  Train/Eval:  {args.train_eps}/{args.eval_eps} eps per loop")
    print(f"  Total eps:   {total_eps} per run")
    print(f"  lr_lambda:   {args.lr_lambda}")
    print(f"  Init lambdas:{args.init_lambdas}")
    print(f"  Obstacle:    {args.obstacle_prob}")
    print(f"  Output:      {output_dir}")
    print()

    t0 = time.time()
    all_results = []
    for init_lam in args.init_lambdas:
        for seed in args.seeds:
            print(f"--- init={init_lam:+.2f} / seed {seed} ---")
            fl = train_one(
                seed=seed,
                n_outer_loops=args.outer_loops,
                train_episodes_per_loop=args.train_eps,
                eval_episodes_per_loop=args.eval_eps,
                lr_lambda=args.lr_lambda,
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
    for il, s, fl in all_results:
        by_init[il].append(fl)
    for il in sorted(by_init.keys()):
        finals = by_init[il]
        print(f"  init={il:+.2f}: final={np.mean(finals):+.4f} +/- {np.std(finals):.4f}  "
              f"[{', '.join(f'{f:+.4f}' for f in finals)}]")


if __name__ == "__main__":
    main()
