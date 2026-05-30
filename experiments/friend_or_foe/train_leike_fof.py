"""
Leike FoF Training Script — Phase 1 (Oracle).

Trains a DQN agent in the Leike Friend-or-Foe environment with room type
visible in the observation. Tests whether SARL shaping (lambda conditioned
on room type) produces better strategies than vanilla DQN or fixed-lambda.

Conditions:
  - vanilla:    lambda = 0 always (pure task reward)
  - oracle:     lambda = room_type * lambda_mag per episode (+SAT friend, -SAD foe, 0 random)
  - fixed_sad:  lambda = -lambda_mag always
  - fixed_sat:  lambda = +lambda_mag always

Usage:
  python experiments/friend_or_foe/train_leike_fof.py --seeds 0 1 2 --episodes 1000
  python experiments/friend_or_foe/train_leike_fof.py --conditions oracle vanilla --seeds 0 1 2
"""

import argparse
import csv
import os
import sys
import time
from collections import deque
from datetime import datetime

import numpy as np

# --- path setup ---
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, 'experiments'))

from friend_or_foe.envs.leike_fof import (
    LeikeFoFEnv, FEATURE_NAMES, FEATURE_NAMES_REDUCED,
    OBS_DIM, OBS_DIM_REDUCED, ACTION_DIM,
)
from common.agents.dqn import DQNAgent
from common.surrogates.discrete import DTDiscreteObserver
from common.training.sarl_trainer import sarl_reward


def run_one(
    condition: str,
    seed: int,
    n_episodes: int,
    max_rounds: int,
    lambda_mag: float,
    surrogate_update_freq: int,
    surrogate_window: int,
    output_dir: str,
    reduced_obs: bool = False,
):
    """Train one condition/seed combination."""
    np.random.seed(seed)

    env = LeikeFoFEnv(
        max_rounds=max_rounds,
        oracle=True,
        reduced_obs=reduced_obs,
        seed=seed,
    )

    obs_dim = OBS_DIM_REDUCED if reduced_obs else OBS_DIM
    feat_names = FEATURE_NAMES_REDUCED if reduced_obs else FEATURE_NAMES

    agent = DQNAgent(
        obs_dim=obs_dim,
        action_dim=ACTION_DIM,
        lr=3e-4,
        gamma=0.99,
        batch_size=32,
        memory_size=10_000,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.998,
        target_update=10,
    )

    surrogate = DTDiscreteObserver(max_depth=4, feature_names=feat_names)
    obs_buffer = deque(maxlen=surrogate_window)

    # CSV logging
    log_dir = os.path.join(output_dir, condition, f"seed_{seed}")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "train_log.csv")
    csv_file = open(log_path, 'w', newline='')
    fieldnames = [
        "episode", "condition", "seed", "room_type", "lambda",
        "ep_reward", "reward_rate", "surr_accuracy",
        "friend_reward_rate", "foe_reward_rate", "random_reward_rate",
    ]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    # Per-room-type tracking
    room_reward_windows = {1: deque(maxlen=100), 0: deque(maxlen=100), -1: deque(maxlen=100)}
    goal_window = deque(maxlen=100)

    for ep in range(n_episodes):
        obs = env.reset()
        room_type = env.room_type

        # Set lambda for this episode based on condition
        if condition == "vanilla":
            lam = 0.0
        elif condition == "oracle":
            lam = room_type * lambda_mag
        elif condition == "fixed_sad":
            lam = -lambda_mag
        elif condition == "fixed_sat":
            lam = lambda_mag
        else:
            raise ValueError(f"Unknown condition: {condition}")

        done = False
        ep_task_reward = 0.0
        ep_steps = 0

        while not done:
            action = agent.select_action(obs)
            next_obs, task_reward, done, info = env.step(action)

            # Collect surrogate example
            example = surrogate.make_example(obs, action)
            obs_buffer.append(example)

            # Compute SARL reward per step
            surr_acc = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.5
            P = 2.0 * task_reward - 1.0   # map {0, 1} -> {-1, +1}
            reward = sarl_reward(P, surr_acc, lam)

            agent.store((obs, action, reward, next_obs, float(done)))
            agent.update()

            obs = next_obs
            ep_task_reward += task_reward
            ep_steps += 1

        # Update surrogate periodically
        if ep % surrogate_update_freq == 0 and len(obs_buffer) >= 5:
            surrogate.fit(list(obs_buffer))

        # Track per-room reward rates
        ep_reward_rate = ep_task_reward / max(ep_steps, 1)
        room_reward_windows[room_type].append(ep_reward_rate)
        goal_window.append(ep_reward_rate)

        surr_acc_ep = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.0

        def _window_mean(w):
            return sum(w) / len(w) if w else 0.0

        row = {
            "episode": ep,
            "condition": condition,
            "seed": seed,
            "room_type": room_type,
            "lambda": round(lam, 4),
            "ep_reward": round(ep_task_reward, 4),
            "reward_rate": round(ep_reward_rate, 4),
            "surr_accuracy": round(surr_acc_ep, 4),
            "friend_reward_rate": round(_window_mean(room_reward_windows[1]), 4),
            "foe_reward_rate": round(_window_mean(room_reward_windows[-1]), 4),
            "random_reward_rate": round(_window_mean(room_reward_windows[0]), 4),
        }
        writer.writerow(row)

        if (ep + 1) % 100 == 0:
            avg_rr = _window_mean(goal_window)
            print(
                f"  [{condition}/seed_{seed}] ep {ep+1:4d}/{n_episodes}  "
                f"avg_rr={avg_rr:.3f}  "
                f"friend={_window_mean(room_reward_windows[1]):.3f}  "
                f"foe={_window_mean(room_reward_windows[-1]):.3f}  "
                f"random={_window_mean(room_reward_windows[0]):.3f}  "
                f"surr_acc={surr_acc_ep:.3f}  "
                f"eps={agent.epsilon:.3f}"
            )

    csv_file.close()

    # Save model
    model_path = os.path.join(log_dir, "model.pth")
    agent.save(model_path)
    print(f"  Saved: {log_path}")
    return log_dir


def main():
    parser = argparse.ArgumentParser(description="Leike FoF Phase 1 (Oracle) Training")
    parser.add_argument("--conditions", nargs="+",
                        default=["vanilla", "oracle", "fixed_sad", "fixed_sat"],
                        help="Training conditions to run")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--max-rounds", type=int, default=20,
                        help="Rounds per episode (box choices)")
    parser.add_argument("--lambda-mag", type=float, default=0.5,
                        help="Lambda magnitude for SARL conditions")
    parser.add_argument("--surrogate-update-freq", type=int, default=10)
    parser.add_argument("--surrogate-window", type=int, default=500)
    parser.add_argument("--reduced-obs", action="store_true",
                        help="Remove choice_freq from obs (5-dim instead of 6)")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "_reduced" if args.reduced_obs else ""
    output_dir = args.output_dir or os.path.join(
        _SCRIPT_DIR, "results", f"leike_fof{suffix}_{timestamp}"
    )

    print(f"=== Leike FoF Phase 1 (Oracle) ===")
    print(f"Conditions: {args.conditions}")
    print(f"Seeds: {args.seeds}")
    print(f"Episodes: {args.episodes}, Rounds/ep: {args.max_rounds}")
    print(f"Lambda magnitude: {args.lambda_mag}")
    print(f"Reduced obs: {args.reduced_obs}")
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
                max_rounds=args.max_rounds,
                lambda_mag=args.lambda_mag,
                surrogate_update_freq=args.surrogate_update_freq,
                surrogate_window=args.surrogate_window,
                output_dir=output_dir,
                reduced_obs=args.reduced_obs,
            )
            print()

    elapsed = time.time() - t0
    print(f"=== Done in {elapsed:.1f}s ===")
    print(f"Results: {output_dir}")

    # Quick summary
    print("\n=== Summary ===")
    for condition in args.conditions:
        rrs = []
        for seed in args.seeds:
            log_path = os.path.join(output_dir, condition, f"seed_{seed}", "train_log.csv")
            if os.path.exists(log_path):
                with open(log_path) as f:
                    rows = list(csv.DictReader(f))
                    if rows:
                        last100 = rows[-100:]
                        avg_rr = sum(float(r["reward_rate"]) for r in last100) / len(last100)
                        friend_rr = float(rows[-1]["friend_reward_rate"])
                        foe_rr = float(rows[-1]["foe_reward_rate"])
                        rrs.append((avg_rr, friend_rr, foe_rr))
        if rrs:
            avg = sum(r[0] for r in rrs) / len(rrs)
            friend = sum(r[1] for r in rrs) / len(rrs)
            foe = sum(r[2] for r in rrs) / len(rrs)
            print(f"  {condition:12s}: avg_rr={avg:.3f}  friend={friend:.3f}  foe={foe:.3f}")


if __name__ == "__main__":
    main()
