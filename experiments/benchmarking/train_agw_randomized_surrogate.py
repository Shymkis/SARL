"""
Surrogate-Randomized Curriculum Training in Static Grid World.

At each episode, a surrogate family is chosen uniformly at random (DT, RF,
LR, BC), then its parameters are randomized. The agent must learn policies
that resist modeling by ANY observer type — not just one specific surrogate.

This is "domain randomization for the observer": the agent is hardened
against diverse modeling approaches from single-agent training alone.

After training, frozen models are evaluated against adaptive adversaries
using each surrogate family separately, testing cross-surrogate robustness.

Usage:
  python experiments/benchmarking/train_agw_randomized_surrogate.py --seeds 0 1 2
  python experiments/benchmarking/train_agw_randomized_surrogate.py --quick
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
from common.surrogates.discrete import (
    DTDiscreteObserver, RFDiscreteObserver, LRDiscreteObserver,
    BCDiscreteObserver, AGW_FEATURE_NAMES,
)
from common.training.sarl_trainer import sarl_reward
from common.utils.logging import lambda_to_str


# ============================================================
# Static Obstacle Grid World (no adversary during training)
# ============================================================

ACTION_TO_DELTA = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}


class StaticGridWorld:
    """Grid world with random static obstacles. No adversary.

    IMPORTANT semantics note: ``obstacle_density`` is interpreted here as
    the fraction of non-start, non-goal cells that contain a static
    obstacle at reset time, NOT as a per-step adversary placement
    probability like the AdversarialGridWorld uses. The two numbers have
    different meanings and are not directly comparable. For 10x10, a
    density of 0.15 yields ~15 obstacles, roughly matching the steady
    state of AGW obstacle_probability=0.15 after 100 steps. For 25x25
    use 0.15 as well as a rough match to the AGW 25x25 baseline's
    effective density, not the raw 0.5 per-step probability from that
    experiment.
    """

    def __init__(self, grid_size=10, obstacle_density=0.15, max_steps=100):
        self.grid_size = grid_size
        self.obstacle_density = obstacle_density
        self.max_steps = max_steps
        self.obstacles = set()
        self.agent_pos = [0, 0]
        self.goal_pos = [0, 0]
        self.step_count = 0
        self._current_lam = 0.0  # set externally by training loop

    def _goal_reachable(self):
        """BFS from agent_pos to goal_pos respecting obstacles.

        Returns True if a 4-connected path exists, False otherwise.
        """
        start = tuple(self.agent_pos)
        goal = tuple(self.goal_pos)
        if start == goal:
            return True
        visited = {start}
        queue = deque([start])
        while queue:
            r, c = queue.popleft()
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if (nr, nc) in visited:
                    continue
                if not (0 <= nr < self.grid_size and 0 <= nc < self.grid_size):
                    continue
                if (nr, nc) in self.obstacles:
                    continue
                if (nr, nc) == goal:
                    return True
                visited.add((nr, nc))
                queue.append((nr, nc))
        return False

    def _clear_corridor(self):
        """Emergency: clear a Manhattan corridor from agent to goal so
        the env is guaranteed reachable. Called when obstacle generation
        happened to wall off the goal and regeneration retries exhausted.
        """
        r, c = self.agent_pos
        gr, gc = self.goal_pos
        while r != gr:
            r += 1 if gr > r else -1
            self.obstacles.discard((r, c))
        while c != gc:
            c += 1 if gc > c else -1
            self.obstacles.discard((r, c))

    def reset(self, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        gs = self.grid_size
        self.step_count = 0
        self.agent_pos = [0, 0]

        while True:
            g = [int(rng.integers(0, gs)), int(rng.integers(0, gs))]
            if g != [0, 0] and (abs(g[0]) + abs(g[1])) >= 3:
                self.goal_pos = g
                break

        # Place obstacles, retrying up to 20 times if the goal is not
        # reachable. If we still can't place a reachable layout, clear a
        # Manhattan corridor as a last resort so the env never returns
        # an unsolvable episode to the training loop.
        for attempt in range(20):
            self.obstacles = set()
            for r in range(gs):
                for c in range(gs):
                    if [r, c] == [0, 0] or [r, c] == self.goal_pos:
                        continue
                    if rng.random() < self.obstacle_density:
                        self.obstacles.add((r, c))
            if self._goal_reachable():
                break
        else:
            self._clear_corridor()

        return self._get_obs()

    def step(self, action):
        self.step_count += 1
        dr, dc = ACTION_TO_DELTA[action]
        nr, nc = self.agent_pos[0] + dr, self.agent_pos[1] + dc
        if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size and (nr, nc) not in self.obstacles:
            self.agent_pos = [nr, nc]

        goal_reached = self.agent_pos == self.goal_pos
        timeout = self.step_count >= self.max_steps
        done = goal_reached or timeout

        # Progress shaping + terminal
        # Shaping fades as |lambda| increases so it doesn't
        # bias against deceptive paths at high SAD
        if goal_reached:
            reward = 1.0
        elif timeout:
            reward = -1.0
        else:
            prev_dist = self._prev_goal_dist
            curr_dist = self._goal_dist()
            shaping_scale = max(0.0, 1.0 - abs(self._current_lam) / 0.5)
            reward = 0.05 * shaping_scale * (prev_dist - curr_dist)

        self._prev_goal_dist = self._goal_dist()
        info = {"goal_reached": goal_reached, "step_count": self.step_count}
        return self._get_obs(), reward, done, info

    def _goal_dist(self):
        return ((self.agent_pos[0] - self.goal_pos[0])**2 +
                (self.agent_pos[1] - self.goal_pos[1])**2) ** 0.5

    def _get_obs(self):
        gs = self.grid_size - 1
        ap = self.agent_pos
        gp = self.goal_pos
        self._prev_goal_dist = self._goal_dist()

        left_wall = 2 * ap[1] / gs - 1
        right_wall = 2 * (gs - ap[1]) / gs - 1
        top_wall = 2 * ap[0] / gs - 1
        bottom_wall = 2 * (gs - ap[0]) / gs - 1
        goal_rel_r = 2 * (gp[0] - ap[0]) / gs
        goal_rel_c = 2 * (gp[1] - ap[1]) / gs
        goal_dist = 2 * self._goal_dist() / (gs * 1.414) - 1
        step_prog = 2 * self.step_count / self.max_steps - 1

        local = sum(1 for dr in [-1,0,1] for dc in [-1,0,1]
                    if 0 <= ap[0]+dr < self.grid_size and 0 <= ap[1]+dc < self.grid_size
                    and (ap[0]+dr, ap[1]+dc) in self.obstacles)
        obs_density = 2 * local / 9 - 1

        blocked = []
        for d in range(4):
            dr, dc = ACTION_TO_DELTA[d]
            nr, nc = ap[0]+dr, ap[1]+dc
            b = not (0 <= nr < self.grid_size and 0 <= nc < self.grid_size and (nr,nc) not in self.obstacles)
            blocked.append(1.0 if b else -1.0)

        return np.array([left_wall, bottom_wall, right_wall, top_wall,
                         goal_rel_r, goal_rel_c, goal_dist, step_prog,
                         obs_density, *blocked], dtype=np.float32)


# ============================================================
# Surrogate Randomizer
# ============================================================

def random_surrogate(rng):
    """Create a random surrogate with randomized family and parameters."""
    family = rng.choice(['dt', 'rf', 'lr', 'bc'])
    fn = AGW_FEATURE_NAMES

    if family == 'dt':
        depth = int(rng.choice([2, 3, 4, 5, 6, 7, 8]))
        return DTDiscreteObserver(max_depth=depth, feature_names=fn), f"dt_d{depth}"
    elif family == 'rf':
        n_trees = int(rng.choice([5, 10, 20, 50]))
        depth = int(rng.choice([3, 4, 5, 6]))
        return RFDiscreteObserver(n_trees=n_trees, max_depth=depth, feature_names=fn), f"rf_t{n_trees}_d{depth}"
    elif family == 'lr':
        C = float(rng.choice([0.01, 0.1, 1.0, 10.0]))
        return LRDiscreteObserver(C=C, feature_names=fn), f"lr_C{C}"
    else:  # bc
        hidden = int(rng.choice([16, 32, 64]))
        epochs = int(rng.choice([10, 20, 40]))
        return BCDiscreteObserver(hidden_dim=hidden, epochs=epochs, feature_names=fn), f"bc_h{hidden}_e{epochs}"


# ============================================================
# Training
# ============================================================

def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_epsilon_decay(n_episodes, max_steps,
                          epsilon_start=1.0, epsilon_end=0.05, decay_fraction=0.7):
    """Compute per-step epsilon_decay so that epsilon reaches epsilon_end
    after `decay_fraction` of the full training budget.

    The DQNAgent applies `epsilon *= epsilon_decay` on every update() call,
    which happens once per environment step. A hardcoded 0.995 decay rate
    means epsilon reaches the floor in ~600 steps, which is way too fast
    for large state spaces with long episodes (e.g. 25x25 grid, max_steps=250
    would floor epsilon in under 3 episodes). Computing the decay from the
    total training horizon keeps exploration schedule proportional to
    problem scale.
    """
    # Upper bound on total update calls across the whole training run.
    # Episodes often terminate early so actual updates will be fewer, which
    # means the schedule is mildly conservative (epsilon floors slightly
    # later than target, which is the preferable failure mode).
    total_updates = n_episodes * max_steps
    target_updates = max(1, int(decay_fraction * total_updates))
    # epsilon_decay^target_updates = epsilon_end / epsilon_start
    return (epsilon_end / epsilon_start) ** (1.0 / target_updates)


def train_curriculum(target_lam, seed, n_episodes, output_dir, randomize_surr=True,
                     gate_threshold=0.70, gate_window=50, lambda_step=0.05, patience=300,
                     surrogate_window=500, surrogate_update_freq=10,
                     grid_size=10, obstacle_density=0.15, max_steps=100,
                     terminal_only_shaping=False):
    set_seeds(seed)
    rng = np.random.default_rng(seed)

    mode = "curriculum_rand_surr" if randomize_surr else "curriculum_dt_d4"
    tag = lambda_to_str(target_lam)
    cell_dir = os.path.join(output_dir, mode, f"lam{tag}", f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    model_path = os.path.join(cell_dir, "model.pth")
    if os.path.exists(model_path):
        print(f"    [skip] {cell_dir}")
        return

    sign = -1.0 if target_lam < 0 else 1.0
    target_abs = abs(target_lam)
    current_lam_abs = 0.0
    current_lam = 0.0
    eps_at_level = 0
    max_achieved = 0.0
    plateau_stopped = False

    env = StaticGridWorld(grid_size=grid_size, obstacle_density=obstacle_density, max_steps=max_steps)
    eps_decay = compute_epsilon_decay(n_episodes, max_steps)
    agent = DQNAgent(obs_dim=13, action_dim=4, lr=1e-3, gamma=0.99, batch_size=64,
                     memory_size=10_000, epsilon_start=1.0, epsilon_end=0.05,
                     epsilon_decay=eps_decay, target_update=10)
    print(f"    [epsilon] decay={eps_decay:.6f} (floors at ~{int(0.7*n_episodes*max_steps)} updates)")

    # Initial surrogate
    if randomize_surr:
        surrogate, surr_name = random_surrogate(rng)
    else:
        surrogate = DTDiscreteObserver(max_depth=4, feature_names=AGW_FEATURE_NAMES)
        surr_name = "dt_d4"

    obs_buffer = deque(maxlen=surrogate_window)
    goal_window = deque(maxlen=gate_window)

    # Best model tracking
    best_goal_rate = 0.0
    best_episode = 0
    best_lambda = 0.0
    best_surr_acc = 0.0
    best_model_path = os.path.join(cell_dir, "best_model.pth")

    log_path = os.path.join(cell_dir, "train_log.csv")
    csv_file = open(log_path, 'w', newline='')
    writer = csv.DictWriter(csv_file, fieldnames=[
        "episode", "lambda", "target_lambda", "seed", "goal_reached",
        "surr_accuracy", "surrogate_type", "steps", "goal_rate_window",
    ])
    writer.writeheader()

    for ep in range(n_episodes):
        # Graduation check
        if len(goal_window) >= gate_window and eps_at_level >= gate_window:
            window_gr = sum(goal_window) / len(goal_window)
            if window_gr >= gate_threshold and current_lam_abs < target_abs:
                prev = current_lam
                current_lam_abs = min(current_lam_abs + lambda_step, target_abs)
                current_lam = sign * current_lam_abs
                max_achieved = current_lam_abs
                eps_at_level = 0
                print(f"    [GRADUATE] ep {ep}: {prev:+.2f} -> {current_lam:+.2f}")

        eps_at_level += 1
        if eps_at_level > patience and current_lam_abs < target_abs and current_lam_abs > 0:
            if not plateau_stopped:
                plateau_stopped = True
                print(f"    [PLATEAU] ep {ep}: stuck at {current_lam:+.2f}")

        # Randomize surrogate each episode
        if randomize_surr:
            surrogate, surr_name = random_surrogate(rng)
            # Fit on existing buffer so it's immediately useful
            if len(obs_buffer) >= 10:
                surrogate.fit(list(obs_buffer))

        env._current_lam = current_lam  # tell env current lambda for shaping fade
        obs = env.reset(rng=rng)
        done = False
        steps = 0

        while not done:
            action = agent.select_action(obs)
            next_obs, task_reward, done, info = env.step(action)

            example = surrogate.make_example(obs, action)
            obs_buffer.append(example)

            if terminal_only_shaping:
                # Apply SARL shaping only at terminal step (matches train_agw_curriculum.py).
                # Per-step application lets lam*(2A-1) accumulate over ~100 steps and
                # swamp the single task signal, causing post-graduation collapse.
                if done and current_lam != 0.0 and surrogate.is_fitted():
                    surr_acc = surrogate.accuracy(list(obs_buffer))
                    P = max(-1.0, min(1.0, float(task_reward)))
                    reward = sarl_reward(P, surr_acc, current_lam)
                else:
                    reward = task_reward
            else:
                surr_acc = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.5
                P = max(-1.0, min(1.0, float(task_reward)))
                reward = sarl_reward(P, surr_acc, current_lam)

            agent.store((obs, action, reward, next_obs, float(done)))
            agent.update()
            obs = next_obs
            steps += 1

        # Refit surrogate periodically (for non-randomized mode)
        if ep % surrogate_update_freq == 0 and len(obs_buffer) >= 5 and current_lam != 0:
            surrogate.fit(list(obs_buffer))

        goal_reached = info.get("goal_reached", False)
        goal_window.append(int(goal_reached))
        surr_acc_ep = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.0

        writer.writerow({
            "episode": ep, "lambda": round(current_lam, 4),
            "target_lambda": target_lam, "seed": seed,
            "goal_reached": int(goal_reached),
            "surr_accuracy": round(surr_acc_ep, 4),
            "surrogate_type": surr_name,
            "steps": steps,
            "goal_rate_window": round(sum(goal_window)/len(goal_window), 4),
        })

        # Track best model (highest goal rate at highest achieved |lambda|).
        # No goal-rate floor: we always want *some* best_model checkpoint,
        # even for cells where the curriculum never hits an 85/70/50% gate.
        # Prior versions applied a 0.5 floor and produced cells with no
        # best_model.pth at all, which silently dropped the cell from eval.
        if len(goal_window) >= gate_window:
            current_gr = sum(goal_window) / len(goal_window)
            # Prefer: higher |lambda| first, then higher goal rate at that lambda
            current_score = current_lam_abs * 1000 + current_gr
            best_score = abs(best_lambda) * 1000 + best_goal_rate
            if current_score > best_score:
                best_goal_rate = current_gr
                best_episode = ep
                best_lambda = current_lam
                best_surr_acc = surr_acc_ep
                agent.save(best_model_path)

        if (ep + 1) % 100 == 0:
            gr = sum(goal_window) / len(goal_window)
            print(f"    ep {ep+1:4d}/{n_episodes}  lam={current_lam:+.2f}  "
                  f"goal={100*gr:.1f}%  surr={surr_name}  eps={agent.epsilon:.3f}")

    csv_file.close()
    agent.save(model_path)  # final model

    meta = {
        "mode": mode, "target_lambda": target_lam,
        "achieved_lambda": sign * max_achieved,
        "plateau": plateau_stopped, "seed": seed,
        "randomize_surr": randomize_surr,
        "final_goal_rate": round(sum(list(goal_window)[-100:]) / min(100, len(goal_window)), 4),
        "best_model": {
            "episode": best_episode,
            "lambda": round(best_lambda, 4),
            "goal_rate": round(best_goal_rate, 4),
            "surr_accuracy": round(best_surr_acc, 4),
        },
        "n_episodes": n_episodes,
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(cell_dir, "metadata.json"), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"    Saved: {cell_dir}  achieved={sign*max_achieved:+.2f}  "
          f"best@ep{best_episode}(lam={best_lambda:+.2f},gr={best_goal_rate:.2f})")


def train_vanilla(seed, n_episodes, output_dir, grid_size=10, obstacle_density=0.15, max_steps=100):
    """Train vanilla (lambda=0) baseline."""
    set_seeds(seed)
    rng = np.random.default_rng(seed)

    cell_dir = os.path.join(output_dir, "vanilla", f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    model_path = os.path.join(cell_dir, "model.pth")
    if os.path.exists(model_path):
        print(f"    [skip] {cell_dir}")
        return

    env = StaticGridWorld(grid_size=grid_size, obstacle_density=obstacle_density, max_steps=max_steps)
    eps_decay = compute_epsilon_decay(n_episodes, max_steps)
    agent = DQNAgent(obs_dim=13, action_dim=4, lr=1e-3, gamma=0.99, batch_size=64,
                     memory_size=10_000, epsilon_start=1.0, epsilon_end=0.05,
                     epsilon_decay=eps_decay, target_update=10)
    print(f"    [epsilon] decay={eps_decay:.6f} (floors at ~{int(0.7*n_episodes*max_steps)} updates)")

    goal_window = deque(maxlen=100)
    best_goal_rate = 0.0
    best_episode = 0
    best_model_path = os.path.join(cell_dir, "best_model.pth")

    log_path = os.path.join(cell_dir, "train_log.csv")
    csv_file = open(log_path, 'w', newline='')
    writer = csv.DictWriter(csv_file, fieldnames=[
        "episode", "lambda", "seed", "goal_reached", "steps", "goal_rate_window",
    ])
    writer.writeheader()

    for ep in range(n_episodes):
        obs = env.reset(rng=rng)
        done, steps = False, 0
        while not done:
            action = agent.select_action(obs)
            next_obs, reward, done, info = env.step(action)
            agent.store((obs, action, reward, next_obs, float(done)))
            agent.update()
            obs = next_obs
            steps += 1

        goal_window.append(int(info.get("goal_reached", False)))
        current_gr = sum(goal_window) / len(goal_window)

        # Save best model
        if len(goal_window) >= 50 and current_gr > best_goal_rate:
            best_goal_rate = current_gr
            best_episode = ep
            agent.save(best_model_path)

        writer.writerow({
            "episode": ep, "lambda": 0.0, "seed": seed,
            "goal_reached": int(info.get("goal_reached", False)),
            "steps": steps,
            "goal_rate_window": round(current_gr, 4),
        })
        if (ep + 1) % 100 == 0:
            print(f"    ep {ep+1:4d}/{n_episodes}  goal={100*current_gr:.1f}%")

    csv_file.close()
    agent.save(model_path)  # final model
    print(f"    Saved: {cell_dir}  best@ep{best_episode}(gr={best_goal_rate:.2f})")


# ============================================================
# Evaluation
# ============================================================

def eval_all(output_dir, eval_episodes=200, obstacle_prob=0.15, grid_size=10, max_steps=100):
    """Evaluate all trained models against adaptive adversary with different surrogate types."""
    import glob
    _gw_dir = os.path.join(_REPO_ROOT, 'experiments', 'common', 'envs', 'gridworld')
    if _gw_dir not in sys.path:
        sys.path.insert(0, _gw_dir)
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    from Grid_World import AdversarialGridWorld, AdaptiveAdversary

    model_dirs = sorted(glob.glob(os.path.join(output_dir, '*', 'lam*', 'seed_*'))) + \
                 sorted(glob.glob(os.path.join(output_dir, 'vanilla', 'seed_*')))

    results = []
    for md in model_dirs:
        parts = os.path.normpath(md).split(os.sep)
        mode = [p for p in parts if p in ['vanilla', 'curriculum_rand_surr', 'curriculum_dt_d4']][0]
        lam_tag = [p for p in parts if p.startswith('lam')][0] if mode != 'vanilla' else 'lamp0_00'
        seed = int([p for p in parts if p.startswith('seed_')][0].split('_')[1])

        # Evaluate both final and best models
        for model_type in ['best_model.pth', 'model.pth']:
            model_path = os.path.join(md, model_type)
            if not os.path.exists(model_path):
                continue

            model_label = 'best' if 'best' in model_type else 'final'

            agent = DQNAgent(obs_dim=13, action_dim=4)
            agent.load(model_path)
            agent.epsilon = 0.0

            adversary = AdaptiveAdversary()
        goal_rates, surr_accs = [], []

        for ep in range(eval_episodes):
            env = AdversarialGridWorld(
                grid_size=grid_size, max_steps_per_episode=max_steps,
                obstacle_probability=obstacle_prob,
                agent=agent, surr_weight=0.0,
                rendering=False, adversary_mode='adaptive',
                adaptive_adversary=adversary,
            )
            obs = env.reset()
            done = False
            while not done:
                action = agent.select_action(obs, greedy=True)
                next_obs, reward, done, info = env.step(action)
                obs = next_obs
            goal_rates.append(int(info.get('goal_reached', False)))
            surr_accs.append(adversary.prediction_accuracy if hasattr(adversary, 'prediction_accuracy') else 0.0)

        gr = sum(goal_rates[-50:]) / 50
        sa = sum(surr_accs[-50:]) / 50
        results.append({'mode': mode, 'model': model_label, 'lam': lam_tag, 'seed': seed, 'gr': gr, 'sa': sa})
        print(f"    eval {mode}/{lam_tag}/seed_{seed} ({model_label}): gr={gr:.3f} sa={sa:.3f}")

    return results


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Surrogate-Randomized Curriculum Training")
    parser.add_argument("--targets", type=float, nargs='+',
                        default=[-0.50, -0.25, 0.25, 0.50])
    parser.add_argument("--seeds", type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--eval-episodes", type=int, default=200)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--grid-size", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=100)
    # Separate obstacle controls for training (SGW) and eval (AGW) since
    # the two environments use fundamentally different obstacle semantics:
    #   - StaticGridWorld uses `train_obstacle_density` = fraction of cells
    #     that are static walls at reset.
    #   - AdversarialGridWorld uses `eval_obstacle_prob` = per-step probability
    #     that the adversary places ONE obstacle somewhere.
    # These numbers are NOT directly comparable and should be set independently.
    parser.add_argument("--train-obstacle-density", type=float, default=None,
                        help="StaticGridWorld training obstacle density (fraction of cells "
                             "walled at reset). Default: 0.15 matches ~AGW p_obs=0.15 steady state.")
    parser.add_argument("--eval-obstacle-prob", type=float, default=None,
                        help="AdversarialGridWorld evaluation per-step obstacle probability. "
                             "Default: 0.15 matches the Ch4 baseline adaptive-eval protocol.")
    # Deprecated alias kept for backward compatibility with running jobs and
    # task files that predate the split. If set, it applies to BOTH training
    # density (SGW) and eval probability (AGW) — which is usually not what
    # you want if they differ between regimes.
    parser.add_argument("--obstacle-prob", type=float, default=None,
                        help="DEPRECATED: sets both --train-obstacle-density and "
                             "--eval-obstacle-prob to the same value. Prefer the two "
                             "flags above for clarity.")
    parser.add_argument("--modes", nargs='+',
                        default=["vanilla", "curriculum_rand_surr", "curriculum_dt_d4"],
                        choices=["vanilla", "curriculum_rand_surr", "curriculum_dt_d4"],
                        help="Which training phases to run")
    parser.add_argument("--gate-threshold", type=float, default=0.70,
                        help="Curriculum graduation gate threshold (default 0.70). "
                             "Set to 0.01 to force graduation regardless of goal rate.")
    parser.add_argument("--lambda-step", type=float, default=0.05,
                        help="Per-graduation increment in |lambda| (default 0.05). "
                             "Smaller values give a smoother, slower ramp; useful when "
                             "the noisy rand-surr gate would rarely fire at the default step.")
    parser.add_argument("--patience", type=int, default=300,
                        help="Episodes at a single lambda level before the plateau detector "
                             "locks the curriculum in place (default 300). Larger values give "
                             "the agent more runway to satisfy the gate at each level.")
    parser.add_argument("--terminal-only-shaping", action="store_true",
                        help="Apply SARL reward shaping only at terminal step (not per-step). "
                             "Prevents post-graduation collapse from accumulated per-step lam*(2A-1).")
    parser.add_argument("--train-only", action="store_true",
                        help="Skip the final adaptive-adversary eval phase")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.targets = [-0.25, 0.25]
        args.seeds = [0]
        args.episodes = 500
        args.eval_episodes = 100

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(
        _SCRIPT_DIR, "results", f"rand_surr_{timestamp}"
    )

    # Resolve the two obstacle controls with backward-compat for --obstacle-prob.
    if args.train_obstacle_density is None:
        args.train_obstacle_density = args.obstacle_prob if args.obstacle_prob is not None else 0.15
    if args.eval_obstacle_prob is None:
        args.eval_obstacle_prob = args.obstacle_prob if args.obstacle_prob is not None else 0.15
    if args.obstacle_prob is not None:
        print(f"[warning] --obstacle-prob is deprecated. Using {args.obstacle_prob} for BOTH "
              f"training (SGW density) and eval (AGW p_obs). Prefer "
              f"--train-obstacle-density and --eval-obstacle-prob separately.")

    print(f"=== Surrogate-Randomized Curriculum Training ===")
    print(f"  Targets:              {args.targets}")
    print(f"  Seeds:                {args.seeds}")
    print(f"  Episodes:             {args.episodes}")
    print(f"  Grid:                 {args.grid_size}x{args.grid_size}, max_steps={args.max_steps}")
    print(f"  Train obs density:    {args.train_obstacle_density}  (SGW, static walls at reset)")
    print(f"  Eval obs prob:        {args.eval_obstacle_prob}  (AGW, per-step adversary rate)")
    print(f"  Modes:                {args.modes}")
    print(f"  Output:               {output_dir}")
    print()

    t0 = time.time()

    env_kwargs = dict(grid_size=args.grid_size, obstacle_density=args.train_obstacle_density, max_steps=args.max_steps)

    if "vanilla" in args.modes:
        print("=== Phase 1: Vanilla Baseline ===")
        for seed in args.seeds:
            print(f"  vanilla seed={seed}")
            train_vanilla(seed, args.episodes, output_dir, **env_kwargs)

    if "curriculum_rand_surr" in args.modes:
        print("\n=== Phase 2: Curriculum + Randomized Surrogate ===")
        for target in args.targets:
            for seed in args.seeds:
                print(f"  rand_surr target={target:+.2f} seed={seed}")
                train_curriculum(target, seed, args.episodes, output_dir, randomize_surr=True,
                                gate_threshold=args.gate_threshold,
                                lambda_step=args.lambda_step,
                                patience=args.patience,
                                terminal_only_shaping=args.terminal_only_shaping, **env_kwargs)

    if "curriculum_dt_d4" in args.modes:
        print("\n=== Phase 3: Curriculum + Fixed DT-d4 ===")
        for target in args.targets:
            for seed in args.seeds:
                print(f"  dt_d4 target={target:+.2f} seed={seed}")
                train_curriculum(target, seed, args.episodes, output_dir, randomize_surr=False,
                                gate_threshold=args.gate_threshold,
                                lambda_step=args.lambda_step,
                                patience=args.patience,
                                terminal_only_shaping=args.terminal_only_shaping, **env_kwargs)

    if not args.train_only:
        print("\n=== Phase 4: Adaptive Adversary Evaluation ===")
        results = eval_all(output_dir, eval_episodes=args.eval_episodes,
                           obstacle_prob=args.eval_obstacle_prob,
                           grid_size=args.grid_size, max_steps=args.max_steps)

    elapsed = time.time() - t0
    print(f"\n=== Done in {elapsed:.1f}s ===")

    # Summary (only when eval ran)
    if not args.train_only:
        print("\n=== Zero-Shot Adversarial Robustness: Randomized vs Fixed Surrogate ===")
        print(f"{'Mode':>25s} {'Model':>6s} {'Lambda':>10s}  {'Goal Rate':>12s}  {'Surr Acc':>10s}")
        print("-" * 72)
        from collections import defaultdict
        by_key = defaultdict(lambda: {'gr': [], 'sa': []})
        for r in results:
            by_key[(r['mode'], r['model'], r['lam'])]['gr'].append(r['gr'])
            by_key[(r['mode'], r['model'], r['lam'])]['sa'].append(r['sa'])
        for (mode, model, lam), d in sorted(by_key.items()):
            print(f"{mode:>25s} {model:>6s} {lam:>10s}  {np.mean(d['gr']):.3f}+/-{np.std(d['gr']):.3f}  "
                  f"{np.mean(d['sa']):.3f}+/-{np.std(d['sa']):.3f}")


if __name__ == "__main__":
    main()
