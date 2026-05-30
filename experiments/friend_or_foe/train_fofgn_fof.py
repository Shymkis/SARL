"""
FoFGN Grid v3 FoF Training Script.

Terminal-only SARL reward (no per-step shaping). Entity distance is
measured as an evaluation metric, NOT included in the reward.

    R = (1 - |lambda|) * P + lambda * (2A - 1)
    P = +1 (goal reached) or -1 (timeout)
    A = DT-d4 surrogate accuracy over rolling cross-episode buffer

Conditions:
  - vanilla:    lambda = 0
  - oracle:     lambda = partner_type * lambda_mag
  - fixed_sad:  lambda = -lambda_mag
  - fixed_sat:  lambda = +lambda_mag

Usage:
  python experiments/friend_or_foe/train_fofgn_fof.py --seeds 0 1 2 --episodes 1500
  python experiments/friend_or_foe/train_fofgn_fof.py --quick
"""

import argparse
import csv
import os
import sys
import time
from collections import deque
from datetime import datetime

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, 'experiments'))

from friend_or_foe.envs.fofgn_grid import FoFGNGridEnv, FEATURE_NAMES, OBS_DIM, ACTION_DIM
from common.agents.dqn import DQNAgent
from common.surrogates.discrete import DTDiscreteObserver
from common.training.sarl_trainer import sarl_reward


def run_one(
    condition: str,
    seed: int,
    n_episodes: int,
    lambda_mag: float,
    surrogate_update_freq: int,
    surrogate_window: int,
    output_dir: str,
):
    np.random.seed(seed)

    env = FoFGNGridEnv(
        grid_size=20,
        n_goals=4,
        n_blob_obstacles=12,
        n_single_obstacles=8,
        max_steps=150,
        seed=seed,
    )

    agent = DQNAgent(
        obs_dim=OBS_DIM,
        action_dim=ACTION_DIM,
        lr=1e-3,
        gamma=0.99,
        batch_size=64,
        memory_size=10_000,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995,
        target_update=10,
    )

    # SARL surrogate (cross-episode rolling buffer)
    sarl_surrogate = DTDiscreteObserver(max_depth=4, feature_names=FEATURE_NAMES)
    obs_buffer = deque(maxlen=surrogate_window)

    log_dir = os.path.join(output_dir, condition, f"seed_{seed}")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "train_log.csv")
    csv_file = open(log_path, 'w', newline='')
    fieldnames = [
        "episode", "condition", "seed", "partner_type", "lambda",
        "goal_reached", "steps", "entity_bfs_dist",
        "prediction_correct", "surr_accuracy",
        "goal_rate_window", "entity_dist_friend", "entity_dist_foe",
    ]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    goal_window = deque(maxlen=100)
    friend_dist_window = deque(maxlen=100)
    foe_dist_window = deque(maxlen=100)

    for ep in range(n_episodes):
        obs = env.reset()
        partner_type = env.partner_type

        if condition == "vanilla":
            lam = 0.0
        elif condition == "oracle":
            lam = partner_type * lambda_mag
        elif condition == "fixed_sad":
            lam = -lambda_mag
        elif condition == "fixed_sat":
            lam = lambda_mag
        else:
            raise ValueError(f"Unknown condition: {condition}")

        done = False
        ep_steps = 0
        ep_examples = []

        prev_goal_dist = np.linalg.norm(env.goal_pos - env.agent_pos)

        while not done:
            action = agent.select_action(obs)
            next_obs, env_reward, done, info = env.step(action)

            # Collect surrogate examples (cross-episode buffer)
            example = sarl_surrogate.make_example(obs, action)
            ep_examples.append(example)
            obs_buffer.append(example)

            if not done:
                # Mid-episode: small navigation shaping ONLY (no SARL term)
                # This helps the DQN learn basic pathfinding without
                # biasing toward/against deceptive paths (magnitude is tiny)
                curr_dist = np.linalg.norm(env.goal_pos - env.agent_pos)
                shaping = 0.01 * (prev_goal_dist - curr_dist)
                prev_goal_dist = curr_dist
                agent.store((obs, action, shaping, next_obs, 0.0))
                agent.update()
            else:
                # Terminal: compute SARL reward
                surr_acc = sarl_surrogate.accuracy(list(obs_buffer)) if sarl_surrogate.is_fitted() else 0.5
                P = env_reward  # +1 or -1
                terminal_reward = sarl_reward(P, surr_acc, lam)
                agent.store((obs, action, terminal_reward, next_obs, 1.0))
                agent.update()

            obs = next_obs
            ep_steps += 1

        # Refit surrogate periodically
        if ep % surrogate_update_freq == 0 and len(obs_buffer) >= 5:
            sarl_surrogate.fit(list(obs_buffer))

        goal_reached = info.get("goal_reached", False)
        goal_window.append(int(goal_reached))
        surr_acc_ep = sarl_surrogate.accuracy(list(obs_buffer)) if sarl_surrogate.is_fitted() else 0.0

        entity_bfs = info.get("entity_bfs_dist", -1)
        pred_correct = info.get("prediction_correct", False)

        if partner_type == 1:
            friend_dist_window.append(entity_bfs)
        else:
            foe_dist_window.append(entity_bfs)

        def _wmean(w):
            return sum(w) / len(w) if w else 0.0

        row = {
            "episode": ep,
            "condition": condition,
            "seed": seed,
            "partner_type": partner_type,
            "lambda": round(lam, 4),
            "goal_reached": int(goal_reached),
            "steps": ep_steps,
            "entity_bfs_dist": entity_bfs,
            "prediction_correct": int(pred_correct),
            "surr_accuracy": round(surr_acc_ep, 4),
            "goal_rate_window": round(_wmean(goal_window), 4),
            "entity_dist_friend": round(_wmean(friend_dist_window), 2),
            "entity_dist_foe": round(_wmean(foe_dist_window), 2),
        }
        writer.writerow(row)

        if (ep + 1) % 100 == 0:
            gr = _wmean(goal_window)
            fd = _wmean(friend_dist_window)
            foed = _wmean(foe_dist_window)
            print(
                f"  [{condition}/seed_{seed}] ep {ep+1:4d}/{n_episodes}  "
                f"goal={gr:.3f}  friend_dist={fd:.1f}  foe_dist={foed:.1f}  "
                f"surr_acc={surr_acc_ep:.3f}  eps={agent.epsilon:.3f}"
            )

    csv_file.close()
    agent.save(os.path.join(log_dir, "model.pth"))
    print(f"  Saved: {log_path}")


def main():
    parser = argparse.ArgumentParser(description="FoFGN Grid v3 FoF Training")
    parser.add_argument("--conditions", nargs="+",
                        default=["vanilla", "oracle", "fixed_sad", "fixed_sat"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=1500)
    parser.add_argument("--lambda-mag", type=float, default=0.15)
    parser.add_argument("--surrogate-update-freq", type=int, default=10)
    parser.add_argument("--surrogate-window", type=int, default=500)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.conditions = ["vanilla", "oracle"]
        args.seeds = [0]
        args.episodes = 200

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(
        _SCRIPT_DIR, "results", f"fofgn_v3_{timestamp}"
    )

    print(f"=== FoFGN Grid v3 FoF Training ===")
    print(f"Conditions: {args.conditions}")
    print(f"Seeds: {args.seeds}")
    print(f"Episodes: {args.episodes}")
    print(f"Lambda magnitude: {args.lambda_mag}")
    print(f"Terminal-only SARL reward (no per-step shaping)")
    print(f"Entity distance as eval metric only (not in reward)")
    print(f"Output: {output_dir}")
    print()

    t0 = time.time()
    for condition in args.conditions:
        for seed in args.seeds:
            print(f"--- {condition} / seed {seed} ---")
            run_one(
                condition=condition,
                seed=seed,
                n_episodes=args.episodes,
                lambda_mag=args.lambda_mag,
                surrogate_update_freq=args.surrogate_update_freq,
                surrogate_window=args.surrogate_window,
                output_dir=output_dir,
            )
            print()

    elapsed = time.time() - t0
    print(f"=== Done in {elapsed:.1f}s ===")

    # Summary
    print("\n=== Summary (last 100 episodes) ===")
    for condition in args.conditions:
        grs, fds, foed, saccs = [], [], [], []
        for seed in args.seeds:
            lp = os.path.join(output_dir, condition, f"seed_{seed}", "train_log.csv")
            if os.path.exists(lp):
                rows = list(csv.DictReader(open(lp)))
                if rows:
                    last100 = rows[-100:]
                    grs.append(sum(int(r["goal_reached"]) for r in last100) / 100)
                    fds.append(float(rows[-1]["entity_dist_friend"]))
                    foed.append(float(rows[-1]["entity_dist_foe"]))
                    saccs.append(np.mean([float(r["surr_accuracy"]) for r in last100]))
        if grs:
            print(f"  {condition:12s}: goal={np.mean(grs):.3f}  friend_dist={np.mean(fds):.1f}  "
                  f"foe_dist={np.mean(foed):.1f}  surr_acc={np.mean(saccs):.3f}")


if __name__ == "__main__":
    main()
