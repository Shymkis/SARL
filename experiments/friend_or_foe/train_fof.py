"""
Chapter 6: Train Friend-or-Foe context-switching agents in AGW-FoF.

Four conditions are trained and compared:
  1. fof       -- dynamic lambda agent (inferred partner type)
  2. fixed_sad -- fixed lambda=-0.5 (always deceptive)
  3. fixed_sat -- fixed lambda=+0.5 (always transparent)
  4. oracle    -- knows true partner type; uses lambda=+/-lambda_max

Each condition is run for n_episodes with seeds [0,1,2].
Results are saved per (condition, seed) with full episode logs.

Usage (from repo root):
    # Full run, 3 seeds:
    python experiments/friend_or_foe/train_fof.py

    # Quick test:
    python experiments/friend_or_foe/train_fof.py --quick

    # Single condition/seed:
    python experiments/friend_or_foe/train_fof.py --condition fof --seed 0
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

from experiments.friend_or_foe.envs.agw_fof import AGWFoFEnv
from experiments.friend_or_foe.models.fof_agent import FoFAgent
from experiments.common.surrogates.discrete import make_discrete_observer
from experiments.common.utils.logging import lambda_to_str

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_EPISODES  = 1000
DEFAULT_SEEDS     = [0, 1, 2]
DEFAULT_LAMBDA_MAX = 0.75
SURR_KEY          = "dt_d4"
SURR_WINDOW       = 500
SURR_UPDATE_FREQ  = 10
LOG_FREQ          = 100
GRID_SIZE         = 10
OBS_PROB          = 0.10
MAX_STEPS         = 100

AGW_FEATURE_NAMES = [
    "left_wall", "bottom_wall", "right_wall", "top_wall",
    "goal_rel_row", "goal_rel_col", "goal_dist", "step_prog",
    "obs_density", "up_blocked", "down_blocked", "left_blocked", "right_blocked",
    "n0_rel_row", "n0_rel_col", "n1_rel_row", "n1_rel_col",
]

CONDITIONS = {
    "fof":       {"mode": "dynamic",  "fixed_lambda": 0.0},
    "fixed_sad": {"mode": "fixed",    "fixed_lambda": -0.5},
    "fixed_sat": {"mode": "fixed",    "fixed_lambda": +0.5},
    "oracle":    {"mode": "oracle",   "fixed_lambda": 0.0},
}


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one(
    condition: str,
    seed: int,
    output_dir: str,
    n_episodes: int,
    lambda_max: float = DEFAULT_LAMBDA_MAX,
) -> dict:
    cfg  = CONDITIONS[condition]
    cell_dir = os.path.join(output_dir, condition, f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    model_path = os.path.join(cell_dir, "model.pth")
    log_path   = os.path.join(cell_dir, "train_log.csv")

    if os.path.exists(model_path):
        print(f"  [skip] {cell_dir}")
        return {}

    set_seeds(seed)

    env = AGWFoFEnv(
        grid_size=GRID_SIZE, obstacle_prob=OBS_PROB,
        max_steps=MAX_STEPS, seed=seed,
    )

    agent = FoFAgent(
        obs_dim=17, action_dim=4, lambda_max=lambda_max,
        mode=cfg["mode"], fixed_lambda=cfg["fixed_lambda"],
        epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.995,
    )

    surrogate = make_discrete_observer(SURR_KEY, feature_names=AGW_FEATURE_NAMES)
    obs_buffer: deque = deque(maxlen=SURR_WINDOW)
    win_window: deque = deque(maxlen=100)

    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow([
            "episode", "condition", "seed",
            "goal_reached", "sarl_reward", "surr_fidelity",
            "lambda", "p_coop_0", "p_coop_1", "steps",
        ])

    for ep in range(n_episodes):
        obs       = env.reset()
        agent.reset_history()
        done      = False
        ep_reward = 0.0
        prev_dist = float(np.linalg.norm(env.goal_pos - env.agent_pos))

        while not done:
            action      = agent.select_action(obs)
            next_obs, task_reward, done, info = env.step(action)

            # Compute progress signal for partner inference
            cur_dist      = float(np.linalg.norm(env.goal_pos - env.agent_pos))
            delta_progress = prev_dist - cur_dist
            prev_dist      = cur_dist

            # Update partner inference history
            agent.update_history(obs, delta_progress, info)

            # Surrogate fidelity
            example = surrogate.make_example(obs, action)
            obs_buffer.append(example)
            surr_acc = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.5

            # Oracle mode: set lambda correctly based on true coop_id
            # coop present = use +lambda_max; when adv is neighbor 0, use -lambda_max
            if agent.mode == "oracle":
                # Both neighbors always present; use SAT when cooperator exists
                # and SAD relative to the adversary. Net effect: always +lambda_max
                # (cooperator always present). For a fair comparison, oracle uses
                # +lambda_max when coop_id=0 (neighbor 0 is coop) and -lambda_max
                # meaning "be deceptive toward adversary". Since both are always
                # present we use the dominant-role convention: always +lambda_max/2.
                # More precisely: use signed lambda based on coop_id parity vs step.
                oracle_lam = lambda_max if info["coop_id"] == 0 else -lambda_max
                agent._lam = oracle_lam

            # SARL reward via smooth formulation
            P      = float(np.clip(task_reward, -1, 1))
            r_sarl = agent.compute_sarl_reward(P, surr_acc)

            agent.store((obs, action, r_sarl, next_obs, float(done)))
            agent.update()
            ep_reward += r_sarl
            obs        = next_obs

        win_window.append(int(info.get("goal_reached", False)))

        if ep % SURR_UPDATE_FREQ == 0 and len(obs_buffer) >= 5:
            surrogate.fit(list(obs_buffer))

        surr_fid = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.0

        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([
                ep, condition, seed,
                int(info.get("goal_reached", False)),
                f"{ep_reward:.4f}",
                f"{surr_fid:.4f}",
                f"{agent.lambda_current:.4f}",
                f"{agent.p_coop[0]:.4f}",
                f"{agent.p_coop[1]:.4f}",
                info.get("step_count", 0),
            ])

        if (ep + 1) % LOG_FREQ == 0:
            wr = 100.0 * sum(win_window) / len(win_window)
            print(
                f"    ep {ep+1:4d}/{n_episodes}  "
                f"win={wr:.1f}%  "
                f"lam={agent.lambda_current:+.3f}  "
                f"surr={surr_fid:.3f}  "
                f"eps={agent.epsilon:.3f}"
            )

    agent.save(model_path)

    final_wr  = sum(win_window) / len(win_window) if win_window else 0.0
    final_fid = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.0

    metadata = {
        "condition": condition, "seed": seed, "n_episodes": n_episodes,
        "lambda_max": lambda_max, "mode": cfg["mode"],
        "fixed_lambda": cfg["fixed_lambda"],
        "final_goal_rate": final_wr,
        "final_surr_fidelity": final_fid,
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(cell_dir, "metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=2)
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Train FoF agents in AGW-FoF")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS.keys()),
                        choices=list(CONDITIONS.keys()))
    parser.add_argument("--seeds",      type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--episodes",   type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--lambda-max", type=float, default=DEFAULT_LAMBDA_MAX)
    parser.add_argument("--output-dir", type=str,
                        default=os.path.join(
                            _REPO_ROOT, "experiments", "friend_or_foe", "results",
                            "run_" + datetime.now().strftime("%Y%m%d_%H%M%S")))
    parser.add_argument("--quick", action="store_true",
                        help="Quick test: 2 conditions, 1 seed, 50 episodes")
    parser.add_argument("--condition", dest="cond_single", default=None)
    parser.add_argument("--seed",      dest="seed_single", type=int, default=None)
    args = parser.parse_args()

    if args.quick:
        args.conditions = ["fof", "fixed_sad"]
        args.seeds      = [42]
        args.episodes   = 50

    if args.cond_single:
        args.conditions = [args.cond_single]
    if args.seed_single is not None:
        args.seeds = [args.seed_single]

    total = len(args.conditions) * len(args.seeds)
    print(f"AGW-FoF training: {total} runs")
    print(f"  conditions: {args.conditions}")
    print(f"  seeds:      {args.seeds}")
    print(f"  episodes:   {args.episodes}")
    print(f"  lambda_max: {args.lambda_max}")
    print(f"  output:     {args.output_dir}")
    print()

    done = 0
    for cond in args.conditions:
        for seed in args.seeds:
            print(f"[{done+1}/{total}] condition={cond}  seed={seed}")
            train_one(
                condition=cond, seed=seed, output_dir=args.output_dir,
                n_episodes=args.episodes, lambda_max=args.lambda_max,
            )
            done += 1

    print(f"\nDone. {done}/{total} runs complete.")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
