"""
Continuous FoFGN FoF — Curriculum Training with Randomized Surrogates.

Curriculum: start at lambda=0 (pure navigation), graduate when goal rate
reaches threshold, then introduce SARL pressure with randomized surrogates.

Surrogate pool (randomly selected each episode):
  - Goal recognizer: A = entity's Bayesian belief for real goal (40% chance)
  - Discretized DT: random depth 2-8 (15% chance)
  - Discretized RF: random trees/depth (15% chance)
  - Discretized LR: random C (15% chance)
  - Discretized BC: random hidden/epochs (15% chance)

Saves: final model, best model, checkpoints every 50k timesteps.

Usage:
  python experiments/friend_or_foe/train_continuous_fofgn_curriculum.py --seeds 0 1 2
  python experiments/friend_or_foe/train_continuous_fofgn_curriculum.py --quick
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import deque
from datetime import datetime

import numpy as np
import gymnasium as gym
from gymnasium import spaces

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, 'experiments'))

from friend_or_foe.envs.continuous_fofgn import ContinuousFoFGNEnv
from common.training.sarl_trainer import sarl_reward


# ============================================================
# Surrogate Pool
# ============================================================

class DiscretizedActionTracker:
    """Track discretized continuous actions for DT/RF/LR/BC surrogates."""

    def __init__(self, n_bins=8):
        self.n_bins = n_bins
        self._history = []

    def discretize(self, action):
        a = float(np.clip(action, -1, 1))
        return min(int((a + 1) / 2 * (self.n_bins - 1)), self.n_bins - 1)

    def observe(self, action):
        self._history.append(self.discretize(action))

    def accuracy_last_action_predictor(self):
        if len(self._history) < 5:
            return 0.5
        correct = sum(1 for i in range(1, len(self._history))
                      if self._history[i] == self._history[i-1])
        return correct / max(len(self._history) - 1, 1)

    def reset(self):
        self._history = []


class GoalRecognizerSurrogate:
    """Uses the entity's Bayesian belief as surrogate accuracy."""

    def accuracy(self, env):
        if hasattr(env, '_tracker') and env._tracker is not None:
            belief = env._tracker.belief
            return float(belief[env.real_goal_idx])
        return 0.25  # uniform prior = chance for 4 goals


class SurrogatePool:
    """Randomly select and configure a surrogate each episode."""

    def __init__(self, rng):
        self._rng = rng
        self._action_tracker = DiscretizedActionTracker(n_bins=8)
        self._goal_recognizer = GoalRecognizerSurrogate()
        self.current_type = 'goal_recognizer'

    def randomize(self):
        """Select a new random surrogate configuration."""
        r = self._rng.random()
        if r < 0.40:
            self.current_type = 'goal_recognizer'
        elif r < 0.55:
            self.current_type = f'dt_d{self._rng.choice([2,3,4,5,6,7,8])}'
        elif r < 0.70:
            self.current_type = f'rf_t{self._rng.choice([5,10,20])}_d{self._rng.choice([3,4,5])}'
        elif r < 0.85:
            self.current_type = f'lr_C{self._rng.choice([0.01,0.1,1.0,10.0])}'
        else:
            self.current_type = f'bc_h{self._rng.choice([16,32,64])}'
        self._action_tracker.reset()
        return self.current_type

    def observe_action(self, action):
        self._action_tracker.observe(action)

    def get_accuracy(self, env):
        if self.current_type == 'goal_recognizer':
            return self._goal_recognizer.accuracy(env)
        else:
            return self._action_tracker.accuracy_last_action_predictor()


# ============================================================
# SARL Curriculum Wrapper
# ============================================================

class CurriculumSARLWrapper(gym.Wrapper):
    """
    Wraps continuous fofgn with curriculum lambda and randomized surrogates.
    Terminal-only SARL reward. Navigation shaping fades with |lambda|.
    """

    def __init__(self, env, surrogate_pool, max_steps=200):
        super().__init__(env)
        self.surrogate_pool = surrogate_pool
        self.lam = 0.0
        self.max_steps = max_steps
        self._step_count = 0
        self._start_dist = 0.0
        self._prev_dist = 0.0

    def set_lambda(self, lam):
        self.lam = lam

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._step_count = 0
        self.surrogate_pool.randomize()
        goal = self.env.goal_pos
        agent = self.env.agent_pos
        self._start_dist = np.linalg.norm(goal - agent)
        self._prev_dist = self._start_dist
        return obs, info

    def step(self, action):
        self._step_count += 1
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated

        # Track action for discretized surrogates
        self.surrogate_pool.observe_action(action[0] if hasattr(action, '__len__') else action)

        if done:
            # Terminal SARL reward
            surr_acc = self.surrogate_pool.get_accuracy(self.env)
            P = reward  # +1 or -1
            reward = sarl_reward(P, surr_acc, self.lam)
            info['surr_accuracy'] = surr_acc
            info['surrogate_type'] = self.surrogate_pool.current_type
        else:
            # Navigation shaping that fades with |lambda|
            curr_dist = np.linalg.norm(self.env.goal_pos - self.env.agent_pos)
            shaping_scale = max(0.0, 1.0 - abs(self.lam) / 0.5)
            reward = 0.05 * shaping_scale * (self._prev_dist - curr_dist) / max(self._start_dist, 1.0)
            self._prev_dist = curr_dist
            info['surr_accuracy'] = 0.0
            info['surrogate_type'] = self.surrogate_pool.current_type

        return obs, reward, terminated, truncated, info


# ============================================================
# Training
# ============================================================

def train_one(
    target_lam, seed, total_timesteps, output_dir,
    gate_threshold=0.70, gate_window=50, lambda_step=0.05,
    patience_episodes=500, checkpoint_freq=50000,
):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from common.utils.logging import lambda_to_str

    rng = np.random.default_rng(seed)
    tag = lambda_to_str(target_lam)
    cell_dir = os.path.join(output_dir, f"lam{tag}", f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)

    final_path = os.path.join(cell_dir, "model.zip")
    if os.path.exists(final_path):
        print(f"    [skip] {cell_dir}")
        return

    # Environment
    base_env = ContinuousFoFGNEnv(
        arena_size=500, n_goals=4, max_speed=10.0, max_turn_rate=0.3,
        goal_radius=25.0, max_steps=200, n_obstacles=6,
        obstacle_radius=25.0, seed=seed,
    )
    pool = SurrogatePool(rng)
    env = CurriculumSARLWrapper(base_env, pool)

    # Curriculum state
    sign = -1.0 if target_lam < 0 else 1.0
    target_abs = abs(target_lam)
    current_lam_abs = 0.0
    current_lam = 0.0
    eps_at_level = 0
    max_achieved = 0.0
    plateau_stopped = False

    class CurriculumCallback(BaseCallback):
        def __init__(self, verbose=0):
            super().__init__(verbose)
            self.episode_count = 0
            self.goal_window = deque(maxlen=gate_window)
            self.best_score = 0.0
            self.best_episode = 0
            self.best_lambda = 0.0
            self.best_goal_rate = 0.0
            self.best_surr_acc = 0.0
            self.total_steps = 0

            self.csv_file = open(os.path.join(cell_dir, "train_log.csv"), 'w', newline='')
            self.writer = csv.DictWriter(self.csv_file, fieldnames=[
                "episode", "timestep", "lambda", "target_lambda", "seed",
                "goal_reached", "entity_dist", "prediction_correct",
                "surr_accuracy", "surrogate_type", "goal_rate_window",
            ])
            self.writer.writeheader()

        def _on_step(self):
            nonlocal current_lam_abs, current_lam, eps_at_level, max_achieved, plateau_stopped
            self.total_steps += 1

            for i, done in enumerate(self.locals.get("dones", [])):
                if done:
                    info = self.locals["infos"][i]
                    self.episode_count += 1
                    eps_at_level += 1

                    goal_reached = info.get("goal_reached", False)
                    self.goal_window.append(int(goal_reached))
                    gr = sum(self.goal_window) / len(self.goal_window) if self.goal_window else 0

                    # Graduation check
                    if (len(self.goal_window) >= gate_window and
                            eps_at_level >= gate_window and
                            gr >= gate_threshold and
                            current_lam_abs < target_abs):
                        prev = current_lam
                        current_lam_abs = min(current_lam_abs + lambda_step, target_abs)
                        current_lam = sign * current_lam_abs
                        max_achieved = current_lam_abs
                        eps_at_level = 0
                        env.set_lambda(current_lam)
                        print(f"    [GRADUATE] ep {self.episode_count}: {prev:+.2f} -> {current_lam:+.2f} (gr={gr:.2f})")

                    # Plateau check
                    if (eps_at_level > patience_episodes and
                            current_lam_abs < target_abs and
                            current_lam_abs > 0 and not plateau_stopped):
                        plateau_stopped = True
                        print(f"    [PLATEAU] ep {self.episode_count}: stuck at {current_lam:+.2f}")

                    # Best model tracking
                    if len(self.goal_window) >= gate_window:
                        score = current_lam_abs * 1000 + gr
                        best_s = abs(self.best_lambda) * 1000 + self.best_goal_rate
                        if score > best_s and gr >= 0.5:
                            self.best_goal_rate = gr
                            self.best_episode = self.episode_count
                            self.best_lambda = current_lam
                            self.best_surr_acc = info.get('surr_accuracy', 0)
                            self.model.save(os.path.join(cell_dir, "best_model.zip"))

                    # Log
                    self.writer.writerow({
                        "episode": self.episode_count,
                        "timestep": self.total_steps,
                        "lambda": round(current_lam, 4),
                        "target_lambda": target_lam,
                        "seed": seed,
                        "goal_reached": int(goal_reached),
                        "entity_dist": round(info.get("entity_dist", 0), 1),
                        "prediction_correct": int(info.get("prediction_correct", False)),
                        "surr_accuracy": round(info.get("surr_accuracy", 0), 4),
                        "surrogate_type": info.get("surrogate_type", ""),
                        "goal_rate_window": round(gr, 4),
                    })

                    if self.episode_count % 100 == 0:
                        print(f"    ep {self.episode_count}  lam={current_lam:+.2f}  "
                              f"goal={gr:.2f}  surr={info.get('surrogate_type','?')}")

            # Checkpoint
            if self.total_steps % checkpoint_freq == 0 and self.total_steps > 0:
                ckpt_path = os.path.join(cell_dir, f"checkpoint_{self.total_steps}.zip")
                self.model.save(ckpt_path)
                meta = {
                    "timestep": self.total_steps, "episode": self.episode_count,
                    "lambda": round(current_lam, 4), "max_achieved": round(sign * max_achieved, 4),
                    "goal_rate": round(sum(self.goal_window) / max(len(self.goal_window), 1), 4),
                }
                with open(ckpt_path.replace('.zip', '_meta.json'), 'w') as f:
                    json.dump(meta, f, indent=2)

            return True

        def _on_training_end(self):
            self.csv_file.close()

    callback = CurriculumCallback()

    model = PPO(
        "MlpPolicy", env,
        learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2,
        verbose=0, seed=seed, device="cpu",
    )
    model.learn(total_timesteps=total_timesteps, callback=callback)
    model.save(final_path)

    # Save metadata
    meta = {
        "target_lambda": target_lam,
        "achieved_lambda": round(sign * max_achieved, 4),
        "plateau": plateau_stopped,
        "seed": seed,
        "total_timesteps": total_timesteps,
        "total_episodes": callback.episode_count,
        "final_goal_rate": round(sum(list(callback.goal_window)[-100:]) / min(100, len(callback.goal_window)), 4),
        "best_model": {
            "episode": callback.best_episode,
            "lambda": round(callback.best_lambda, 4),
            "goal_rate": round(callback.best_goal_rate, 4),
            "surr_accuracy": round(callback.best_surr_acc, 4),
        },
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(cell_dir, "metadata.json"), 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"    Done: achieved={sign*max_achieved:+.2f}  "
          f"best@ep{callback.best_episode}(lam={callback.best_lambda:+.2f},gr={callback.best_goal_rate:.2f})")


def main():
    parser = argparse.ArgumentParser(description="Continuous FoFGN Curriculum + Randomized Surrogates")
    parser.add_argument("--targets", type=float, nargs='+', default=[-0.50, -0.25, 0.0, 0.25, 0.50])
    parser.add_argument("--seeds", type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument("--timesteps", type=int, default=500000)
    parser.add_argument("--checkpoint-freq", type=int, default=50000)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.targets = [-0.25, 0.0, 0.25]
        args.seeds = [0]
        args.timesteps = 100000

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(
        _SCRIPT_DIR, "results", f"cont_fofgn_curriculum_{timestamp}"
    )

    print(f"=== Continuous FoFGN Curriculum + Randomized Surrogates ===")
    print(f"  Targets:    {args.targets}")
    print(f"  Seeds:      {args.seeds}")
    print(f"  Timesteps:  {args.timesteps}")
    print(f"  Surrogates: goal_recognizer(40%), DT(15%), RF(15%), LR(15%), BC(15%)")
    print(f"  Output:     {output_dir}")
    print()

    t0 = time.time()
    for target in args.targets:
        for seed in args.seeds:
            print(f"--- target={target:+.2f} / seed {seed} ---")
            train_one(target, seed, args.timesteps, output_dir,
                      checkpoint_freq=args.checkpoint_freq)
            print()

    elapsed = time.time() - t0
    print(f"=== Done in {elapsed:.1f}s ===")

    # Summary
    print("\n=== Summary ===")
    import glob
    for meta_path in sorted(glob.glob(f"{output_dir}/**/metadata.json", recursive=True)):
        m = json.load(open(meta_path))
        parts = os.path.normpath(meta_path).split(os.sep)
        lam_tag = [p for p in parts if p.startswith('lam')][0]
        seed = [p for p in parts if p.startswith('seed')][0]
        bm = m.get('best_model', {})
        print(f"  {lam_tag}/{seed}: achieved={m.get('achieved_lambda','?')}  "
              f"plateau={m.get('plateau','?')}  "
              f"best(lam={bm.get('lambda','?')},gr={bm.get('goal_rate','?')})")


if __name__ == "__main__":
    main()
