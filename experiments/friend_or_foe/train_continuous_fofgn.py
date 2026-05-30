"""
Continuous FoFGN FoF Training with PPO.

Trains a PPO agent in the continuous fofgn environment with Dubins dynamics.
SARL reward applied at terminal only. Entity distance measured as eval metric.

The SARL terminal reward wraps the environment: at episode end, the reward
is modified by the surrogate accuracy term.

Conditions:
  - vanilla:    lambda = 0
  - oracle:     lambda = partner_type * lambda_mag
  - fixed_sad:  lambda = -lambda_mag
  - fixed_sat:  lambda = +lambda_mag

Usage:
  python experiments/friend_or_foe/train_continuous_fofgn.py --seeds 0 1 2
  python experiments/friend_or_foe/train_continuous_fofgn.py --quick
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime
from collections import deque

import numpy as np
import gymnasium as gym
from gymnasium import spaces

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, 'experiments'))

from friend_or_foe.envs.continuous_fofgn import ContinuousFoFGNEnv
from common.training.sarl_trainer import sarl_reward


class SARLWrapper(gym.Wrapper):
    """
    Wraps the continuous fofgn env to apply SARL reward at terminal.
    Uses a simple action-frequency tracker as the surrogate (since DT-d4
    doesn't work well with continuous actions — we discretize the turn
    rate into bins and track prediction accuracy).
    """

    def __init__(self, env, lam=0.0, n_action_bins=8, surrogate_window=500):
        super().__init__(env)
        self.lam = lam
        self.n_bins = n_action_bins
        self.surrogate_window = surrogate_window
        self._action_history = deque(maxlen=surrogate_window)
        self._obs_history = deque(maxlen=surrogate_window)
        self._surr_acc = 0.5

    def set_lambda(self, lam):
        self.lam = lam

    def _discretize_action(self, action):
        """Discretize continuous turn rate into bins."""
        a = float(np.clip(action[0], -1, 1))
        bin_idx = int((a + 1) / 2 * (self.n_bins - 1))
        return min(bin_idx, self.n_bins - 1)

    def _compute_surrogate_accuracy(self):
        """Simple surrogate: predict most common action in recent history."""
        if len(self._action_history) < 10:
            return 0.5
        actions = list(self._action_history)
        # Use last-action predictor (predict current = previous)
        correct = sum(1 for i in range(1, len(actions)) if actions[i] == actions[i-1])
        return correct / max(len(actions) - 1, 1)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Track discretized actions for surrogate
        disc_action = self._discretize_action(action)
        self._action_history.append(disc_action)

        done = terminated or truncated

        if done and self.lam != 0:
            # Apply SARL reward at terminal
            self._surr_acc = self._compute_surrogate_accuracy()
            P = reward  # +1 or -1
            reward = sarl_reward(P, self._surr_acc, self.lam)

        info['surr_accuracy'] = self._surr_acc
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        # Don't clear action history — it's cross-episode
        return self.env.reset(**kwargs)


def train_one(
    condition: str,
    seed: int,
    total_timesteps: int,
    lambda_mag: float,
    output_dir: str,
    arena_size: float,
    n_obstacles: int,
):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    cell_dir = os.path.join(output_dir, condition, f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    model_path = os.path.join(cell_dir, "model.zip")

    if os.path.exists(model_path):
        print(f"    [skip] {cell_dir}")
        return

    # Create environment
    base_env = ContinuousFoFGNEnv(
        arena_size=arena_size,
        n_goals=4,
        max_speed=10.0,
        max_turn_rate=0.3,
        goal_radius=25.0,
        max_steps=200,
        n_obstacles=n_obstacles,
        obstacle_radius=25.0,
        seed=seed,
    )

    # Determine lambda
    if condition == "vanilla":
        lam = 0.0
    elif condition == "fixed_sad":
        lam = -lambda_mag
    elif condition == "fixed_sat":
        lam = lambda_mag
    elif condition == "oracle":
        lam = lambda_mag  # will be updated per episode
    else:
        lam = 0.0

    env = SARLWrapper(base_env, lam=lam)

    # Custom callback for logging and oracle lambda switching
    class FoFGNCallback(BaseCallback):
        def __init__(self, log_path, condition, sarl_env, verbose=0):
            super().__init__(verbose)
            self.log_path = log_path
            self.condition = condition
            self.sarl_env = sarl_env  # direct reference to SARLWrapper
            self.episode_count = 0
            self.goal_window = deque(maxlen=100)
            self.entity_dist_friend = deque(maxlen=100)
            self.entity_dist_foe = deque(maxlen=100)
            self.csv_file = open(log_path, 'w', newline='')
            self.writer = csv.DictWriter(self.csv_file, fieldnames=[
                "episode", "condition", "seed", "partner_type", "lambda",
                "goal_reached", "entity_dist", "prediction_correct",
                "surr_accuracy", "steps", "goal_rate",
                "entity_dist_friend_avg", "entity_dist_foe_avg",
            ])
            self.writer.writeheader()

        def _on_step(self):
            # Check for episode end via info
            for i, done in enumerate(self.locals.get("dones", [])):
                if done:
                    info = self.locals["infos"][i]
                    self.episode_count += 1

                    goal_reached = info.get("goal_reached", False)
                    self.goal_window.append(int(goal_reached))
                    partner_type = info.get("partner_type", 1)
                    entity_dist = info.get("entity_dist", 0)

                    if partner_type == 1:
                        self.entity_dist_friend.append(entity_dist)
                    else:
                        self.entity_dist_foe.append(entity_dist)

                    # Oracle: switch lambda based on partner type
                    if self.condition == "oracle":
                        self.sarl_env.set_lambda(partner_type * lambda_mag)

                    current_lam = self.sarl_env.lam

                    gr = sum(self.goal_window) / len(self.goal_window)
                    fd = sum(self.entity_dist_friend) / len(self.entity_dist_friend) if self.entity_dist_friend else 0
                    foed = sum(self.entity_dist_foe) / len(self.entity_dist_foe) if self.entity_dist_foe else 0

                    self.writer.writerow({
                        "episode": self.episode_count,
                        "condition": self.condition,
                        "seed": seed,
                        "partner_type": partner_type,
                        "lambda": round(current_lam, 4),
                        "goal_reached": int(goal_reached),
                        "entity_dist": round(entity_dist, 1),
                        "prediction_correct": int(info.get("prediction_correct", False)),
                        "surr_accuracy": round(info.get("surr_accuracy", 0), 4),
                        "steps": info.get("step_count", 0),
                        "goal_rate": round(gr, 4),
                        "entity_dist_friend_avg": round(fd, 1),
                        "entity_dist_foe_avg": round(foed, 1),
                    })

                    if self.episode_count % 100 == 0:
                        print(f"    [{self.condition}/seed_{seed}] ep {self.episode_count}  "
                              f"goal={gr:.3f}  friend_dist={fd:.0f}  foe_dist={foed:.0f}")

            return True

        def _on_training_end(self):
            self.csv_file.close()

    log_path = os.path.join(cell_dir, "train_log.csv")
    callback = FoFGNCallback(log_path, condition, sarl_env=env)

    # Train PPO
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=0,
        seed=seed,
        device="cpu",
    )

    model.learn(total_timesteps=total_timesteps, callback=callback)
    model.save(model_path)
    print(f"    Saved: {cell_dir}")


def main():
    parser = argparse.ArgumentParser(description="Continuous FoFGN FoF (PPO)")
    parser.add_argument("--conditions", nargs="+",
                        default=["vanilla", "oracle", "fixed_sad", "fixed_sat"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--timesteps", type=int, default=200_000,
                        help="Total PPO training timesteps")
    parser.add_argument("--lambda-mag", type=float, default=0.15)
    parser.add_argument("--arena-size", type=float, default=500.0)
    parser.add_argument("--n-obstacles", type=int, default=6)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.conditions = ["vanilla", "oracle"]
        args.seeds = [0]
        args.timesteps = 50_000

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(
        _SCRIPT_DIR, "results", f"continuous_fofgn_{timestamp}"
    )

    print(f"=== Continuous FoFGN FoF (PPO) ===")
    print(f"  Conditions: {args.conditions}")
    print(f"  Seeds:      {args.seeds}")
    print(f"  Timesteps:  {args.timesteps}")
    print(f"  Lambda mag: {args.lambda_mag}")
    print(f"  Arena:      {args.arena_size}")
    print(f"  Obstacles:  {args.n_obstacles}")
    print(f"  Output:     {output_dir}")
    print()

    t0 = time.time()
    for condition in args.conditions:
        for seed in args.seeds:
            print(f"--- {condition} / seed {seed} ---")
            train_one(
                condition=condition,
                seed=seed,
                total_timesteps=args.timesteps,
                lambda_mag=args.lambda_mag,
                output_dir=output_dir,
                arena_size=args.arena_size,
                n_obstacles=args.n_obstacles,
            )
            print()

    elapsed = time.time() - t0
    print(f"=== Done in {elapsed:.1f}s ===")

    # Summary
    print("\n=== Summary ===")
    for condition in args.conditions:
        grs, fds, fods = [], [], []
        for seed in args.seeds:
            lp = os.path.join(output_dir, condition, f"seed_{seed}", "train_log.csv")
            if os.path.exists(lp):
                rows = list(csv.DictReader(open(lp)))
                if rows:
                    last = rows[-1]
                    grs.append(float(last.get("goal_rate", 0)))
                    fds.append(float(last.get("entity_dist_friend_avg", 0)))
                    fods.append(float(last.get("entity_dist_foe_avg", 0)))
        if grs:
            print(f"  {condition:12s}: goal={np.mean(grs):.3f}  "
                  f"friend_dist={np.mean(fds):.0f}  foe_dist={np.mean(fods):.0f}")


if __name__ == "__main__":
    main()
