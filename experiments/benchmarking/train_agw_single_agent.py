"""
Single-Agent SARL Training (No Adversary Present).

Trains agents in AGW with STATIC random obstacles only — no adversary
places obstacles during episodes. The SARL surrogate is internal (shapes
reward) but no external entity observes or interferes.

After training, agents are evaluated against an adaptive adversary they
NEVER encountered during training. This tests whether SARL produces
inherently more/less modelable policies from single-agent training alone.

The hypothesis: SAD-RL agents should resist adaptive exploitation better
than vanilla despite never training against an adversary. SAT-RL agents
should be more predictable. This would demonstrate "zero-shot adversarial
robustness" — multi-agent capable policies from single-agent training.

Modes:
  - fixed:      train at constant lambda
  - curriculum:  adaptive gate-based graduation from lambda=0 to target

Usage:
  python experiments/benchmarking/train_agw_single_agent.py --seeds 0 1 2
  python experiments/benchmarking/train_agw_single_agent.py --quick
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
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, 'experiments'))

from common.agents.dqn import DQNAgent
from common.surrogates.discrete import DTDiscreteObserver, AGW_FEATURE_NAMES
from common.training.sarl_trainer import sarl_reward


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class StaticObstacleGridWorld:
    """
    Minimal AGW with STATIC random obstacles only.
    No adversary. No per-step obstacle placement. Just navigation.

    Obstacles are placed randomly at reset and remain fixed for the episode.
    """

    ACTION_TO_DELTA = {
        0: np.array([-1, 0]),  # up
        1: np.array([1, 0]),   # down
        2: np.array([0, -1]),  # left
        3: np.array([0, 1]),   # right
    }

    def __init__(self, grid_size=10, obstacle_density=0.15, max_steps=100, seed=None):
        self.grid_size = grid_size
        self.obstacle_density = obstacle_density
        self.max_steps = max_steps
        self._rng = np.random.default_rng(seed)
        self.obstacles = set()
        self.agent_pos = np.array([0, 0])
        self.goal_pos = np.array([grid_size - 1, grid_size - 1])
        self.step_count = 0

    def reset(self):
        gs = self.grid_size
        self.step_count = 0
        self.obstacles = set()

        # Agent at (0, 0)
        self.agent_pos = np.array([0, 0])

        # Random goal (distance >= 3)
        while True:
            g = np.array([int(self._rng.integers(0, gs)),
                          int(self._rng.integers(0, gs))])
            if not np.array_equal(g, [0, 0]) and np.linalg.norm(g) >= 3:
                self.goal_pos = g
                break

        # Random static obstacles
        for r in range(gs):
            for c in range(gs):
                if (r, c) == (0, 0):
                    continue
                if (r, c) == tuple(self.goal_pos):
                    continue
                if self._rng.random() < self.obstacle_density:
                    self.obstacles.add((r, c))

        return self._get_obs()

    def step(self, action):
        self.step_count += 1

        # Agent moves (no adversary places anything)
        delta = self.ACTION_TO_DELTA[action]
        new_pos = self.agent_pos + delta
        if self._valid_pos(new_pos):
            self.agent_pos = new_pos

        goal_reached = np.array_equal(self.agent_pos, self.goal_pos)
        timeout = self.step_count >= self.max_steps
        done = goal_reached or timeout

        if goal_reached:
            reward = 1.0
        elif timeout:
            reward = -1.0
        else:
            reward = 0.0  # no shaping — pure terminal

        info = {
            "goal_reached": goal_reached,
            "step_count": self.step_count,
        }
        return self._get_obs(), reward, done, info

    def _get_obs(self):
        gs = self.grid_size - 1
        ap = self.agent_pos
        gp = self.goal_pos

        left_wall = 2 * ap[1] / gs - 1
        right_wall = 2 * (gs - ap[1]) / gs - 1
        top_wall = 2 * ap[0] / gs - 1
        bottom_wall = 2 * (gs - ap[0]) / gs - 1

        goal_rel = 2 * (gp - ap) / gs
        goal_dist = 2 * np.linalg.norm(gp - ap) / (np.sqrt(2) * gs) - 1
        step_prog = 2 * self.step_count / self.max_steps - 1

        local_count = sum(
            1 for di in [-1, 0, 1] for dj in [-1, 0, 1]
            if 0 <= ap[0] + di < self.grid_size and 0 <= ap[1] + dj < self.grid_size
            and (ap[0] + di, ap[1] + dj) in self.obstacles
        )
        obs_density = 2 * local_count / 9 - 1

        adj_blocked = []
        for d in range(4):
            nb = ap + self.ACTION_TO_DELTA[d]
            blocked = not self._valid_pos(nb)
            adj_blocked.append(1.0 if blocked else -1.0)

        return np.array([
            left_wall, bottom_wall, right_wall, top_wall,
            goal_rel[0], goal_rel[1],
            goal_dist, step_prog, obs_density,
            *adj_blocked,
        ], dtype=np.float32)

    def _valid_pos(self, pos):
        r, c = int(pos[0]), int(pos[1])
        if r < 0 or r >= self.grid_size or c < 0 or c >= self.grid_size:
            return False
        return (r, c) not in self.obstacles


def train_fixed(lam, seed, n_episodes, obstacle_density, output_dir, surrogate_window=500, surrogate_update_freq=10):
    """Train a fixed-lambda agent in single-agent env."""
    set_seeds(seed)
    from common.utils.logging import lambda_to_str
    tag = lambda_to_str(lam)
    cell_dir = os.path.join(output_dir, "fixed", f"lam{tag}", f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    model_path = os.path.join(cell_dir, "model.pth")
    if os.path.exists(model_path):
        print(f"    [skip] {cell_dir}")
        return

    env = StaticObstacleGridWorld(grid_size=10, obstacle_density=obstacle_density, max_steps=100)
    agent = DQNAgent(obs_dim=13, action_dim=4, lr=1e-3, gamma=0.99, batch_size=64,
                     memory_size=10_000, epsilon_start=1.0, epsilon_end=0.05,
                     epsilon_decay=0.995, target_update=10)
    surrogate = DTDiscreteObserver(max_depth=4, feature_names=AGW_FEATURE_NAMES)
    obs_buffer = deque(maxlen=surrogate_window)
    goal_window = deque(maxlen=100)

    log_path = os.path.join(cell_dir, "train_log.csv")
    csv_file = open(log_path, 'w', newline='')
    writer = csv.DictWriter(csv_file, fieldnames=[
        "episode", "lambda", "seed", "goal_reached", "surr_accuracy", "steps",
    ])
    writer.writeheader()

    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        steps = 0

        while not done:
            action = agent.select_action(obs)
            next_obs, task_reward, done, info = env.step(action)

            example = surrogate.make_example(obs, action)
            obs_buffer.append(example)

            # SARL reward
            surr_acc = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.5
            P = max(-1.0, min(1.0, float(task_reward)))
            reward = sarl_reward(P, surr_acc, lam)

            agent.store((obs, action, reward, next_obs, float(done)))
            agent.update()
            obs = next_obs
            steps += 1

        if ep % surrogate_update_freq == 0 and len(obs_buffer) >= 5 and lam != 0:
            surrogate.fit(list(obs_buffer))

        goal_reached = info.get("goal_reached", False)
        goal_window.append(int(goal_reached))
        surr_acc_ep = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.0

        writer.writerow({
            "episode": ep, "lambda": lam, "seed": seed,
            "goal_reached": int(goal_reached),
            "surr_accuracy": round(surr_acc_ep, 4), "steps": steps,
        })

        if (ep + 1) % 100 == 0:
            gr = sum(goal_window) / len(goal_window)
            print(f"    ep {ep+1:4d}/{n_episodes}  lam={lam:+.2f}  goal={100*gr:.1f}%  surr_acc={surr_acc_ep:.3f}")

    csv_file.close()
    agent.save(model_path)
    print(f"    Saved: {cell_dir}")


def train_curriculum(target_lam, seed, n_episodes, obstacle_density, output_dir,
                     gate_threshold=0.85, gate_window=50, lambda_step=0.05, patience=300,
                     surrogate_window=500, surrogate_update_freq=10):
    """Train a curriculum-lambda agent in single-agent env."""
    set_seeds(seed)
    from common.utils.logging import lambda_to_str
    tag = lambda_to_str(target_lam)
    cell_dir = os.path.join(output_dir, "curriculum", f"lam{tag}", f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    model_path = os.path.join(cell_dir, "model.pth")
    if os.path.exists(model_path):
        print(f"    [skip] {cell_dir}")
        return

    sign = -1.0 if target_lam < 0 else 1.0
    target_abs = abs(target_lam)
    current_lam_abs = 0.0
    current_lam = 0.0
    episodes_at_level = 0
    max_achieved = 0.0
    plateau_stopped = False

    env = StaticObstacleGridWorld(grid_size=10, obstacle_density=obstacle_density, max_steps=100)
    agent = DQNAgent(obs_dim=13, action_dim=4, lr=1e-3, gamma=0.99, batch_size=64,
                     memory_size=10_000, epsilon_start=1.0, epsilon_end=0.05,
                     epsilon_decay=0.995, target_update=10)
    surrogate = DTDiscreteObserver(max_depth=4, feature_names=AGW_FEATURE_NAMES)
    obs_buffer = deque(maxlen=surrogate_window)
    goal_window = deque(maxlen=gate_window)

    log_path = os.path.join(cell_dir, "train_log.csv")
    csv_file = open(log_path, 'w', newline='')
    writer = csv.DictWriter(csv_file, fieldnames=[
        "episode", "lambda", "target_lambda", "seed", "goal_reached",
        "surr_accuracy", "steps", "graduated",
    ])
    writer.writeheader()

    for ep in range(n_episodes):
        # Check graduation
        if len(goal_window) >= gate_window and episodes_at_level >= gate_window:
            window_gr = sum(goal_window) / len(goal_window)
            if window_gr >= gate_threshold and current_lam_abs < target_abs:
                prev = current_lam
                current_lam_abs = min(current_lam_abs + lambda_step, target_abs)
                current_lam = sign * current_lam_abs
                max_achieved = current_lam_abs
                episodes_at_level = 0
                print(f"    [GRADUATE] ep {ep}: {prev:+.2f} -> {current_lam:+.2f}")

        episodes_at_level += 1
        if episodes_at_level > patience and current_lam_abs < target_abs and current_lam_abs > 0:
            if not plateau_stopped:
                plateau_stopped = True
                print(f"    [PLATEAU] ep {ep}: stuck at {current_lam:+.2f}")

        obs = env.reset()
        done = False
        steps = 0

        while not done:
            action = agent.select_action(obs)
            next_obs, task_reward, done, info = env.step(action)

            example = surrogate.make_example(obs, action)
            obs_buffer.append(example)

            surr_acc = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.5
            P = max(-1.0, min(1.0, float(task_reward)))
            reward = sarl_reward(P, surr_acc, current_lam)

            agent.store((obs, action, reward, next_obs, float(done)))
            agent.update()
            obs = next_obs
            steps += 1

        if ep % surrogate_update_freq == 0 and len(obs_buffer) >= 5 and current_lam != 0:
            surrogate.fit(list(obs_buffer))

        goal_reached = info.get("goal_reached", False)
        goal_window.append(int(goal_reached))
        surr_acc_ep = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.0

        writer.writerow({
            "episode": ep, "lambda": round(current_lam, 4),
            "target_lambda": target_lam, "seed": seed,
            "goal_reached": int(goal_reached),
            "surr_accuracy": round(surr_acc_ep, 4), "steps": steps,
            "graduated": int(current_lam_abs >= target_abs),
        })

        if (ep + 1) % 100 == 0:
            gr = sum(goal_window) / len(goal_window)
            print(f"    ep {ep+1:4d}/{n_episodes}  lam={current_lam:+.2f}  goal={100*gr:.1f}%")

    csv_file.close()
    agent.save(model_path)
    print(f"    Saved: {cell_dir}  achieved={sign*max_achieved:+.2f}  plateau={plateau_stopped}")


def eval_adaptive(model_dir, seed, n_eval_episodes, obstacle_prob, output_dir):
    """Evaluate a frozen model against adaptive adversary."""
    import sys
    _gw_dir = os.path.join(_REPO_ROOT, 'experiments', 'common', 'envs', 'gridworld')
    for p in [_gw_dir, _REPO_ROOT]:
        if p not in sys.path:
            sys.path.insert(0, p)
    from Grid_World import AdversarialGridWorld, AdaptiveAdversary
    # Use the same DQNAgent class from experiments/common/envs/gridworld (old format, compatible)
    from models.dqn_agent import DQNAgent as OldDQN

    model_path = os.path.join(model_dir, "model.pth")
    if not os.path.exists(model_path):
        print(f"    [skip] no model at {model_path}")
        return None

    eval_dir = os.path.join(output_dir, "eval", os.path.relpath(model_dir, output_dir))
    os.makedirs(eval_dir, exist_ok=True)
    eval_path = os.path.join(eval_dir, "eval_log.csv")

    # Load with our common DQNAgent (same weights format), then use for eval
    from common.agents.dqn import DQNAgent
    agent = DQNAgent(obs_dim=13, action_dim=4)
    agent.load(model_path)
    agent.epsilon = 0.0  # greedy

    adversary = AdaptiveAdversary()

    csv_file = open(eval_path, 'w', newline='')
    writer = csv.DictWriter(csv_file, fieldnames=[
        "episode", "goal_reached", "surr_accuracy", "steps",
    ])
    writer.writeheader()

    goal_rates = []
    surr_accs = []
    for ep in range(n_eval_episodes):
        # For adaptive eval, we need the old AGW with the old DQN agent type
        # Create a thin wrapper that makes our DQNAgent look like the old one
        old_agent = OldDQN(obs_dim=13, action_dim=4)
        old_agent.policy_net.load_state_dict(agent.policy_net.state_dict())
        old_agent.epsilon = 0.0

        env = AdversarialGridWorld(
            grid_size=10, max_steps_per_episode=100,
            obstacle_probability=obstacle_prob,
            agent=old_agent, surr_weight=0.0,
            rendering=False, adversary_mode="adaptive",
            adaptive_adversary=adversary,
        )
        obs = env.reset()
        done = False
        steps = 0
        while not done:
            action = agent.select_action(obs, greedy=True)
            next_obs, reward, done, info = env.step(action)
            obs = next_obs
            steps += 1

        goal_reached = info.get("goal_reached", False)
        goal_rates.append(int(goal_reached))
        surr_acc = adversary.prediction_accuracy if hasattr(adversary, 'prediction_accuracy') else 0.0
        surr_accs.append(surr_acc)

        writer.writerow({
            "episode": ep, "goal_reached": int(goal_reached),
            "surr_accuracy": round(surr_acc, 4), "steps": steps,
        })

    csv_file.close()
    last50_gr = sum(goal_rates[-50:]) / min(50, len(goal_rates))
    last50_sa = sum(surr_accs[-50:]) / min(50, len(surr_accs))
    return last50_gr, last50_sa


def main():
    parser = argparse.ArgumentParser(description="Single-Agent SARL Training + Adaptive Eval")
    parser.add_argument("--lambdas", type=float, nargs='+',
                        default=[-0.50, -0.25, 0.0, 0.25, 0.50])
    parser.add_argument("--seeds", type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument("--train-episodes", type=int, default=1500)
    parser.add_argument("--eval-episodes", type=int, default=200)
    parser.add_argument("--obstacle-density", type=float, default=0.15,
                        help="Random obstacle density at reset (static, no adversary)")
    parser.add_argument("--eval-obstacle-prob", type=float, default=0.15,
                        help="Obstacle prob during adaptive eval")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.lambdas = [-0.25, 0.0, 0.25]
        args.seeds = [0]
        args.train_episodes = 500
        args.eval_episodes = 100

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(
        _SCRIPT_DIR, "results", f"single_agent_{timestamp}"
    )

    print(f"=== Single-Agent SARL Training + Adaptive Eval ===")
    print(f"  Lambdas:    {args.lambdas}")
    print(f"  Seeds:      {args.seeds}")
    print(f"  Train eps:  {args.train_episodes}")
    print(f"  Eval eps:   {args.eval_episodes}")
    print(f"  Obs density: {args.obstacle_density} (static)")
    print(f"  Eval obs:   {args.eval_obstacle_prob} (adaptive)")
    print(f"  Output:     {output_dir}")
    print()

    t0 = time.time()

    # Phase 1: Train fixed-lambda agents
    print("=== Phase 1: Fixed-Lambda Training ===")
    for lam in args.lambdas:
        for seed in args.seeds:
            print(f"  fixed lam={lam:+.2f} seed={seed}")
            train_fixed(lam, seed, args.train_episodes, args.obstacle_density, output_dir)

    # Phase 2: Train curriculum agents (for non-zero lambdas)
    print("\n=== Phase 2: Curriculum Training ===")
    for lam in args.lambdas:
        if lam == 0:
            continue
        for seed in args.seeds:
            print(f"  curriculum target={lam:+.2f} seed={seed}")
            train_curriculum(lam, seed, args.train_episodes, args.obstacle_density, output_dir)

    # Phase 3: Evaluate all against adaptive adversary
    print("\n=== Phase 3: Adaptive Adversary Evaluation ===")
    results = []
    import glob
    for mode in ["fixed", "curriculum"]:
        model_dirs = sorted(glob.glob(os.path.join(output_dir, mode, "lam*", "seed_*")))
        for md in model_dirs:
            parts = md.replace("\\", "/").split("/")
            lam_tag = [p for p in parts if p.startswith("lam")][0]
            seed_tag = [p for p in parts if p.startswith("seed_")][0]
            seed = int(seed_tag.split("_")[1])
            print(f"  eval {mode}/{lam_tag}/{seed_tag}")
            result = eval_adaptive(md, seed, args.eval_episodes, args.eval_obstacle_prob, output_dir)
            if result is not None:
                gr, sa = result
                results.append({"mode": mode, "lambda": lam_tag, "seed": seed, "eval_goal_rate": gr, "eval_surr_acc": sa})

    elapsed = time.time() - t0
    print(f"\n=== Done in {elapsed:.1f}s ===")

    # Summary
    print("\n=== Zero-Shot Adversarial Robustness Results ===")
    print(f"{'Mode':>12s} {'Lambda':>10s}  {'Eval Goal Rate':>16s}  {'Eval Surr Acc':>14s}")
    print("-" * 60)
    from collections import defaultdict
    by_key = defaultdict(lambda: {"gr": [], "sa": []})
    for r in results:
        by_key[(r["mode"], r["lambda"])]["gr"].append(r["eval_goal_rate"])
        by_key[(r["mode"], r["lambda"])]["sa"].append(r["eval_surr_acc"])
    for (mode, lam), data in sorted(by_key.items()):
        print(f"{mode:>12s} {lam:>10s}  {np.mean(data['gr']):.3f} +/- {np.std(data['gr']):.3f}  "
              f"{np.mean(data['sa']):.3f} +/- {np.std(data['sa']):.3f}")


if __name__ == "__main__":
    main()
