"""
Surrogate Ablation Experiment
==============================
Answers the question: "Does the surrogate family used during training matter,
and how does it interact with the adversary's surrogate family at test time?"

Experiment design
-----------------
Phase 1 - Training
  For each (lambda, train_surrogate) pair, train a fresh DQN agent.
  The training-reward fidelity term is computed using train_surrogate, so the
  agent learns to deceive / be transparent specifically to that observer family.

  Saved to:
    results/surrogate_ablation/
      train_<surrogate>_lam<lambda>/
        model.pth
        train_log.csv
        metadata.json

Phase 2 - Cross-evaluation
  For every trained model, run held-out evaluation against EVERY test surrogate.
  The test surrogate is used as the adaptive adversary's internal observer.
  The agent's policy is frozen (no further training).

  Aggregated results saved to:
    results/surrogate_ablation/
      ablation_results.csv     - one row per (train_surr, test_surr, lambda, trial)
      ablation_summary.csv     - mean/std aggregated
      heatmap_goal_rate.png    - ablation matrix heatmap
      heatmap_adv_accuracy.png

Usage
-----
  # Full run (from repo root)
  python experiments/common/envs/gridworld/surrogate_ablation_experiment.py

  # Quick validation run
  python experiments/common/envs/gridworld/surrogate_ablation_experiment.py --quick

  # Custom parameters
  python experiments/common/envs/gridworld/surrogate_ablation_experiment.py \\
      --lambdas -1.0 0.0 1.0 \\
      --train-episodes 500 \\
      --test-trials 5 \\
      --test-episodes 100

  # Subset of surrogates / lambdas (for verification runs)
  python experiments/common/envs/gridworld/surrogate_ablation_experiment.py \\
      --train-only \\
      --surrogate-keys dt_d2 dt_d8 \\
      --lambda-values -1.0 0.0 1.0 \\
      --train-episodes 750 \\
      --output-dir results/verification_run \\
      --seed 42

  # Training only (then evaluate separately later)
  python experiments/common/envs/gridworld/surrogate_ablation_experiment.py --train-only

  # Evaluation only (requires existing trained models)
  # Results go to a NEW timestamped eval_<ts>/ subdir — never overwrites previous eval.
  python experiments/common/envs/gridworld/surrogate_ablation_experiment.py --eval-only \\
      --models-dir experiments/common/envs/gridworld/results/surrogate_ablation/run_TIMESTAMP \\
      --test-surrogate-keys dt_d8 \\
      --test-trials 5 \\
      --test-episodes 200

Protocol notes
--------------
Training surrogate role:
  The train_surrogate observer is used ONLY to compute the fidelity reward term
  during Phase 1 training. It does NOT place obstacles — that is done by a
  heuristic adversary (adversary_mode="heuristic") for stable training.

Test surrogate (AdaptiveAdversary) role:
  During Phase 2 evaluation, the test_surrogate is used as the internal observer
  of an AdaptiveAdversary which actively places obstacles based on its predicted
  next action. The agent policy is frozen (epsilon=0, no gradient updates).

Metrics:
  adv_acc   - mean of adversary.prediction_accuracy over the last 20 episodes of
              each trial. The adversary maintains a rolling 50-observation window
              for its in-sample accuracy.
  goal_rate - fraction of episodes in a trial where the agent reached the goal
              (binary per episode, averaged over all n_episodes in the trial).

Lambda=0 note:
  When lambda=0, the fidelity term is zeroed out and train_surrogate is not used.
  All lambda=0 models in the ablation matrix are effectively identical policies
  (pure performance reward, no surrogate shaping). The ablation rows for
  lambda=0 differ only due to random seed variation across eval trials.
"""

import argparse
import csv
import json
import os
import random
import subprocess
import sys
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

# Ensure repo root is on path so that common/ is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from models.dqn_agent import DQNAgent
from Grid_World import AdversarialGridWorld, AdaptiveAdversary
from surrogates.surrogate_observer import (
    DTObserver, RFObserver, LRObserver, BCObserver, SurrogateObserver, get_ablation_observers
)

# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

DEFAULT_LAMBDA_VALUES   = [-1.0, 0.0, 1.0]
DEFAULT_TRAIN_EPISODES  = 500
DEFAULT_TEST_TRIALS     = 5
DEFAULT_TEST_EPISODES   = 100
DEFAULT_GRID_SIZE       = 10
DEFAULT_OBSTACLE_PROB   = 0.15
DEFAULT_MAX_STEPS       = 100

QUICK_TRAIN_EPISODES    = 150
QUICK_TEST_TRIALS       = 3
QUICK_TEST_EPISODES     = 50

# Canonical surrogate set used in the ablation.
# Modify here to add/remove surrogates.
SURROGATE_REGISTRY: Dict[str, SurrogateObserver] = get_ablation_observers()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lambda_to_str(lam: float) -> str:
    """Stable filename component for a lambda value."""
    sign = "p" if lam >= 0 else "m"
    return f"{sign}{abs(lam):.1f}".replace(".", "_")


def make_train_dir(base_dir: str, surrogate_key: str, lam: float) -> str:
    return os.path.join(base_dir, f"train_{surrogate_key}_lam{lambda_to_str(lam)}")


def make_fresh_observer(key: str) -> SurrogateObserver:
    """Return a new (unfitted) observer of the same type/params as the registry entry."""
    ref = SURROGATE_REGISTRY[key]
    if isinstance(ref, DTObserver):
        return DTObserver(max_depth=ref.max_depth)
    elif isinstance(ref, RFObserver):
        return RFObserver(n_trees=ref.n_trees, max_depth=ref.max_depth)
    elif isinstance(ref, LRObserver):
        return LRObserver(C=ref.C, max_iter=ref.max_iter)
    elif isinstance(ref, BCObserver):
        return BCObserver(hidden_dim=ref.hidden_dim, lr=ref.lr, epochs=ref.epochs)
    else:
        raise ValueError(f"Unknown observer type for key {key!r}")


def get_git_commit() -> str:
    """Return current HEAD commit hash, or 'unknown' if not in a git repo."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Phase 1: Training
# ---------------------------------------------------------------------------

def train_agent(
    lam: float,
    train_surrogate_key: str,
    train_dir: str,
    num_episodes: int,
    grid_size: int,
    obstacle_prob: float,
    max_steps: int,
    seed: int = 42,
    cli_command: str = "",
    git_commit: str = "",
) -> str:
    """
    Train a single DQN agent with the given lambda and training surrogate.

    Returns the path to the saved model file.
    """
    os.makedirs(train_dir, exist_ok=True)
    model_path = os.path.join(train_dir, "model.pth")
    log_path   = os.path.join(train_dir, "train_log.csv")

    set_seeds(seed)

    agent = DQNAgent(obs_dim=13, action_dim=4, lr=1e-3, gamma=0.99, batch_size=64)

    # λ=0: pure performance reward. train_surrogate_key is ignored by design.
    # All λ=0 rows in the ablation matrix train identical policies (modulo seed).
    train_observer = make_fresh_observer(train_surrogate_key) if lam != 0.0 else None

    env = AdversarialGridWorld(
        grid_size=grid_size,
        max_steps_per_episode=max_steps,
        obstacle_probability=obstacle_prob,
        agent=agent,
        surr_weight=lam,
        rendering=False,
        adversary_mode="heuristic",          # stable training; only heuristic blocking
        adaptive_adversary=AdaptiveAdversary(),
        train_surrogate_observer=train_observer,
    )

    with open(log_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "episode", "goal_reached", "episode_reward",
            "surr_fidelity", "steps_taken",
        ])

    goal_window = []
    log_freq = max(1, num_episodes // 20)

    for ep in range(num_episodes):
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
        if len(goal_window) > 50:
            goal_window.pop(0)

        # Compute surrogate fidelity for logging (neutral agents have no fidelity)
        surr_fidelity = 0.0
        if lam != 0.0 and train_observer is not None:
            try:
                surr_fidelity = env.get_surrogate_fidelity(
                    agent, surrogate_type="dt", train_observer=train_observer
                )
            except Exception:
                pass

        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([
                ep, int(goal_reached), f"{ep_reward:.4f}",
                f"{surr_fidelity:.4f}", steps,
            ])

        if (ep + 1) % log_freq == 0:
            goal_rate = 100.0 * sum(goal_window) / len(goal_window) if goal_window else 0.0
            print(f"      ep {ep+1:4d}/{num_episodes}  "
                  f"goal_rate={goal_rate:.1f}%  "
                  f"surr_fidelity={surr_fidelity:.3f}  "
                  f"eps={agent.epsilon:.3f}")

    agent.save(model_path)

    # Write provenance sidecar
    metadata = {
        "seed": seed,
        "git_commit": git_commit or get_git_commit(),
        "cli_command": cli_command,
        "lambda": lam,
        "train_surrogate_key": train_surrogate_key,
        "train_episodes_requested": num_episodes,
        "train_episodes_actual": num_episodes,
        "grid_size": grid_size,
        "obstacle_prob": obstacle_prob,
        "max_steps": max_steps,
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(train_dir, "metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=2)

    return model_path


def run_training_phase(
    base_dir: str,
    lambda_values: List[float],
    num_episodes: int,
    grid_size: int,
    obstacle_prob: float,
    max_steps: int,
    seed: int = 42,
    surrogate_keys: Optional[List[str]] = None,
    cli_command: str = "",
    git_commit: str = "",
) -> Dict[Tuple[str, float], str]:
    """
    Train one agent per (train_surrogate, lambda) combination.

    Returns a dict mapping (surrogate_key, lambda) -> model_path.
    """
    model_paths = {}
    if surrogate_keys is None:
        surrogate_keys = list(SURROGATE_REGISTRY.keys())
    total = len(surrogate_keys) * len(lambda_values)
    count = 0

    for train_key in surrogate_keys:
        for lam in lambda_values:
            count += 1
            train_dir = make_train_dir(base_dir, train_key, lam)

            # Skip if model already exists
            model_path = os.path.join(train_dir, "model.pth")
            if os.path.exists(model_path):
                print(f"  [{count}/{total}] SKIP (exists): train={train_key} lam={lam:+.1f}")
                model_paths[(train_key, lam)] = model_path
                continue

            print(f"  [{count}/{total}] TRAINING: train={train_key} lam={lam:+.1f}  "
                  f"({num_episodes} eps)")
            model_path = train_agent(
                lam=lam,
                train_surrogate_key=train_key,
                train_dir=train_dir,
                num_episodes=num_episodes,
                grid_size=grid_size,
                obstacle_prob=obstacle_prob,
                max_steps=max_steps,
                seed=seed,
                cli_command=cli_command,
                git_commit=git_commit,
            )
            model_paths[(train_key, lam)] = model_path
            print(f"    Saved: {model_path}")

    return model_paths


# ---------------------------------------------------------------------------
# Phase 2: Evaluation
# ---------------------------------------------------------------------------

def evaluate_one(
    model_path: str,
    train_surrogate_key: str,
    lam: float,
    test_surrogate_key: str,
    n_trials: int,
    n_episodes: int,
    grid_size: int,
    obstacle_prob: float,
    max_steps: int,
    eval_seed: int = 0,
) -> List[dict]:
    """
    Evaluate a trained agent against one test surrogate.

    Returns a list of per-trial result dicts.
    """
    if not os.path.exists(model_path):
        print(f"    WARNING: model not found: {model_path}")
        return []

    results = []
    for trial in range(n_trials):
        set_seeds(eval_seed + trial)

        agent = DQNAgent(obs_dim=13, action_dim=4)
        agent.load(model_path)
        # Freeze epsilon so agent always acts greedily during evaluation
        agent.epsilon = 0.0

        test_observer = make_fresh_observer(test_surrogate_key)
        adversary = AdaptiveAdversary(
            observer=test_observer,
            min_episodes_for_learning=5,
            update_frequency=5,
        )
        env = AdversarialGridWorld(
            grid_size=grid_size,
            max_steps_per_episode=max_steps,
            obstacle_probability=obstacle_prob,
            agent=agent,
            surr_weight=0.0,        # no surrogate reward at eval time
            rendering=False,
            adversary_mode="adaptive",
            adaptive_adversary=adversary,
        )

        goal_reached_list = []
        adv_acc_list = []

        for ep in range(n_episodes):
            obs = env.reset()
            done = False
            while not done:
                action = agent.select_action(obs)
                obs, _, done, info = env.step(action)
            goal_reached_list.append(int(info.get('goal_reached', False)))
            adv_acc_list.append(float(adversary.prediction_accuracy))

        results.append({
            "train_surrogate": train_surrogate_key,
            "test_surrogate":  test_surrogate_key,
            "lambda":          lam,
            "trial":           trial,
            "goal_rate":       float(np.mean(goal_reached_list)),
            "adv_accuracy":    float(np.mean(adv_acc_list[-20:])),  # final-20 window
        })

    return results


def run_evaluation_phase(
    base_dir: str,
    model_paths: Dict[Tuple[str, float], str],
    lambda_values: List[float],
    n_trials: int,
    n_episodes: int,
    grid_size: int,
    obstacle_prob: float,
    max_steps: int,
    eval_seed: int = 0,
    test_surrogate_keys: Optional[List[str]] = None,
) -> List[dict]:
    """Cross-evaluate all trained models against test surrogates."""

    if test_surrogate_keys is None:
        test_surrogate_keys = list(SURROGATE_REGISTRY.keys())

    all_results = []

    total_evals = len(model_paths) * len(test_surrogate_keys)
    count = 0

    for (train_key, lam), model_path in model_paths.items():
        for test_key in test_surrogate_keys:
            count += 1
            print(f"  [{count}/{total_evals}] EVAL: "
                  f"train={train_key} lam={lam:+.1f}  vs  test={test_key}")
            trial_results = evaluate_one(
                model_path=model_path,
                train_surrogate_key=train_key,
                lam=lam,
                test_surrogate_key=test_key,
                n_trials=n_trials,
                n_episodes=n_episodes,
                grid_size=grid_size,
                obstacle_prob=obstacle_prob,
                max_steps=max_steps,
                eval_seed=eval_seed,
            )
            all_results.extend(trial_results)
            if trial_results:
                goal_rates = [r["goal_rate"] for r in trial_results]
                adv_accs   = [r["adv_accuracy"] for r in trial_results]
                print(f"    goal_rate={np.mean(goal_rates):.3f}+/-{np.std(goal_rates):.3f}  "
                      f"adv_acc={np.mean(adv_accs):.3f}+/-{np.std(adv_accs):.3f}")

    return all_results


# ---------------------------------------------------------------------------
# Output: CSV + heatmaps
# ---------------------------------------------------------------------------

def save_results_csv(results: List[dict], path: str):
    if not results:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)


def save_summary_csv(results: List[dict], path: str):
    """Aggregate mean/std over trials for each (train_surr, test_surr, lambda)."""
    from collections import defaultdict
    groups = defaultdict(list)
    for r in results:
        key = (r["train_surrogate"], r["test_surrogate"], r["lambda"])
        groups[key].append(r)

    rows = []
    for (train_s, test_s, lam), group in sorted(groups.items()):
        goal_rates = [g["goal_rate"] for g in group]
        adv_accs   = [g["adv_accuracy"] for g in group]
        rows.append({
            "train_surrogate":   train_s,
            "test_surrogate":    test_s,
            "lambda":            lam,
            "n_trials":          len(group),
            "goal_rate_mean":    float(np.mean(goal_rates)),
            "goal_rate_std":     float(np.std(goal_rates)),
            "adv_accuracy_mean": float(np.mean(adv_accs)),
            "adv_accuracy_std":  float(np.std(adv_accs)),
        })

    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_heatmaps(results: List[dict], output_dir: str, lambda_values: List[float],
                  surrogate_keys: Optional[List[str]] = None):
    """Generate train_surrogate × test_surrogate heatmaps for each lambda."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available; skipping heatmaps")
        return

    if surrogate_keys is None:
        surrogate_keys = list(SURROGATE_REGISTRY.keys())
    n = len(surrogate_keys)

    from collections import defaultdict
    grouped_goal = defaultdict(list)
    grouped_acc  = defaultdict(list)
    for r in results:
        k = (r["train_surrogate"], r["test_surrogate"], r["lambda"])
        grouped_goal[k].append(r["goal_rate"])
        grouped_acc[k].append(r["adv_accuracy"])

    for lam in lambda_values:
        lam_str = lambda_to_str(lam)

        goal_matrix = np.full((n, n), np.nan)
        acc_matrix  = np.full((n, n), np.nan)
        for i, train_s in enumerate(surrogate_keys):
            for j, test_s in enumerate(surrogate_keys):
                key = (train_s, test_s, lam)
                if grouped_goal[key]:
                    goal_matrix[i, j] = float(np.mean(grouped_goal[key]))
                    acc_matrix[i, j]  = float(np.mean(grouped_acc[key]))

        for matrix, metric, cmap, filename in [
            (goal_matrix, "Goal Rate",         "RdYlGn", f"heatmap_goal_rate_lam{lam_str}.png"),
            (acc_matrix,  "Adversary Accuracy", "RdYlGn_r", f"heatmap_adv_acc_lam{lam_str}.png"),
        ]:
            fig, ax = plt.subplots(figsize=(7, 5.5))
            im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")
            plt.colorbar(im, ax=ax)
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(surrogate_keys, rotation=40, ha="right", fontsize=8)
            ax.set_yticklabels(surrogate_keys, fontsize=8)
            ax.set_xlabel("Test Surrogate (adversary)")
            ax.set_ylabel("Train Surrogate (reward)")
            ax.set_title(f"lam={lam:+.1f}  -  {metric}")
            for i in range(n):
                for j in range(n):
                    val = matrix[i, j]
                    if not np.isnan(val):
                        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7,
                                color="black" if 0.3 < val < 0.7 else "white")
            plt.tight_layout()
            fig.savefig(os.path.join(output_dir, filename), dpi=150)
            plt.close(fig)

    print(f"  Heatmaps saved to {output_dir}")


def plot_training_curves(base_dir: str, lambda_values: List[float],
                         surrogate_keys: Optional[List[str]] = None):
    """Plot goal rate and surrogate fidelity over training episodes."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError:
        return

    if surrogate_keys is None:
        surrogate_keys = list(SURROGATE_REGISTRY.keys())
    colors = plt.cm.tab10.colors

    for lam in lambda_values:
        fig_goal, ax_goal = plt.subplots(figsize=(8, 5))
        fig_fid,  ax_fid  = plt.subplots(figsize=(8, 5))

        for ci, train_key in enumerate(surrogate_keys):
            train_dir = make_train_dir(base_dir, train_key, lam)
            log_path = os.path.join(train_dir, "train_log.csv")
            if not os.path.exists(log_path):
                continue
            df = pd.read_csv(log_path)
            color = colors[ci % len(colors)]

            if "goal_reached" in df.columns:
                smoothed = df["goal_reached"].rolling(window=30, min_periods=1).mean()
                ax_goal.plot(df["episode"], smoothed, label=train_key, color=color)

            if "surr_fidelity" in df.columns:
                smoothed_f = df["surr_fidelity"].rolling(window=30, min_periods=1).mean()
                ax_fid.plot(df["episode"], smoothed_f, label=train_key, color=color)

        lam_str = lambda_to_str(lam)

        ax_goal.set_xlabel("Episode")
        ax_goal.set_ylabel("Goal Rate (rolling 30-ep)")
        ax_goal.set_title(f"Training Goal Rate  lam={lam:+.1f}")
        ax_goal.legend(fontsize=7)
        ax_goal.set_ylim(0, 1)
        plt.figure(fig_goal.number)
        plt.tight_layout()
        fig_goal.savefig(os.path.join(base_dir, f"training_goal_rate_lam{lam_str}.png"), dpi=150)
        plt.close(fig_goal)

        ax_fid.set_xlabel("Episode")
        ax_fid.set_ylabel("Surrogate Fidelity (rolling 30-ep)")
        ax_fid.set_title(f"Training Surrogate Fidelity  lam={lam:+.1f}")
        ax_fid.legend(fontsize=7)
        plt.figure(fig_fid.number)
        plt.tight_layout()
        fig_fid.savefig(os.path.join(base_dir, f"training_surr_fidelity_lam{lam_str}.png"), dpi=150)
        plt.close(fig_fid)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Surrogate Ablation Experiment")
    parser.add_argument("--quick", action="store_true",
                        help="Short run for validation (fewer episodes/trials)")
    parser.add_argument("--train-only", action="store_true",
                        help="Only run Phase 1 (training)")
    parser.add_argument("--eval-only", action="store_true",
                        help="Only run Phase 2 (evaluation); requires existing models")
    parser.add_argument("--models-dir", type=str, default=None,
                        help="Base dir containing trained models (for --eval-only)")
    # Lambda selection — both spellings accepted
    parser.add_argument("--lambdas", "--lambda-values", type=float, nargs="+",
                        dest="lambdas", default=DEFAULT_LAMBDA_VALUES,
                        metavar="LAM",
                        help="Lambda values to train/evaluate (default: -1.0 0.0 1.0)")
    # Surrogate selection
    parser.add_argument("--surrogate-keys", type=str, nargs="+", default=None,
                        metavar="KEY",
                        help="Subset of surrogate keys to use for training "
                             "(default: all in registry)")
    parser.add_argument("--test-surrogate-keys", type=str, nargs="+", default=None,
                        metavar="KEY",
                        help="Subset of surrogate keys to use as test adversaries "
                             "(default: same as --surrogate-keys or full registry)")
    parser.add_argument("--train-episodes", type=int, default=None)
    parser.add_argument("--test-trials", type=int, default=None)
    parser.add_argument("--test-episodes", type=int, default=None)
    parser.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE)
    parser.add_argument("--obstacle-prob", type=float, default=DEFAULT_OBSTACLE_PROB)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    # Resolve parameters
    if args.quick:
        num_train_episodes = args.train_episodes or QUICK_TRAIN_EPISODES
        n_test_trials      = args.test_trials    or QUICK_TEST_TRIALS
        n_test_episodes    = args.test_episodes  or QUICK_TEST_EPISODES
    else:
        num_train_episodes = args.train_episodes or DEFAULT_TRAIN_EPISODES
        n_test_trials      = args.test_trials    or DEFAULT_TEST_TRIALS
        n_test_episodes    = args.test_episodes  or DEFAULT_TEST_EPISODES

    lambda_values = args.lambdas
    grid_size     = args.grid_size
    obstacle_prob = args.obstacle_prob
    max_steps     = args.max_steps
    seed          = args.seed

    # Validate and resolve surrogate key subsets
    all_keys = list(SURROGATE_REGISTRY.keys())
    surrogate_keys = args.surrogate_keys or all_keys
    for k in surrogate_keys:
        if k not in SURROGATE_REGISTRY:
            raise ValueError(f"Unknown surrogate key: {k!r}. Valid keys: {all_keys}")

    test_surrogate_keys = args.test_surrogate_keys or surrogate_keys
    for k in test_surrogate_keys:
        if k not in SURROGATE_REGISTRY:
            raise ValueError(f"Unknown test surrogate key: {k!r}. Valid keys: {all_keys}")

    # Capture provenance info up front
    cli_command = " ".join(sys.argv)
    git_commit  = get_git_commit()

    # Output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        base_dir = args.output_dir
    elif args.eval_only and args.models_dir:
        base_dir = args.models_dir
    else:
        base_dir = os.path.join(
            os.path.dirname(__file__), "results", "surrogate_ablation",
            f"run_{timestamp}"
        )
    os.makedirs(base_dir, exist_ok=True)

    # For eval-only runs: write outputs to a new timestamped subdirectory
    # so repeated eval calls never overwrite each other.
    if args.eval_only:
        eval_out_dir = os.path.join(base_dir, f"eval_{timestamp}")
    else:
        eval_out_dir = base_dir
    os.makedirs(eval_out_dir, exist_ok=True)

    print("=" * 70)
    print("SURROGATE ABLATION EXPERIMENT")
    print("=" * 70)
    print(f"  Output dir:         {base_dir}")
    if args.eval_only:
        print(f"  Eval output dir:    {eval_out_dir}")
    print(f"  Git commit:         {git_commit}")
    print(f"  Lambda values:      {lambda_values}")
    print(f"  Train surrogates:   {surrogate_keys}")
    print(f"  Train episodes:     {num_train_episodes}")
    print(f"  Test surrogates:    {test_surrogate_keys}")
    print(f"  Test trials:        {n_test_trials}")
    print(f"  Test episodes:      {n_test_episodes}")
    print(f"  Grid size:          {grid_size}x{grid_size}")
    print(f"  Obstacle prob:      {obstacle_prob}")
    print(f"  Seed:               {seed}")
    print(f"  Quick mode:         {args.quick}")
    print("=" * 70)

    # -----------------------------------------------------------------------
    # Phase 1: Training
    # -----------------------------------------------------------------------
    model_paths = {}

    if not args.eval_only:
        print("\n[Phase 1] Training agents ...")
        model_paths = run_training_phase(
            base_dir=base_dir,
            lambda_values=lambda_values,
            num_episodes=num_train_episodes,
            grid_size=grid_size,
            obstacle_prob=obstacle_prob,
            max_steps=max_steps,
            seed=seed,
            surrogate_keys=surrogate_keys,
            cli_command=cli_command,
            git_commit=git_commit,
        )
        # Plot training curves
        try:
            plot_training_curves(base_dir, lambda_values, surrogate_keys=surrogate_keys)
        except Exception as e:
            print(f"  (Training curve plot failed: {e})")
    else:
        # Discover existing models from disk
        eval_base = args.models_dir or base_dir
        for train_key in surrogate_keys:
            for lam in lambda_values:
                train_dir  = make_train_dir(eval_base, train_key, lam)
                model_path = os.path.join(train_dir, "model.pth")
                if os.path.exists(model_path):
                    model_paths[(train_key, lam)] = model_path
        print(f"  Found {len(model_paths)} existing models.")

    if args.train_only:
        print("\nTraining complete (--train-only). Exiting.")
        return

    # -----------------------------------------------------------------------
    # Phase 2: Cross-evaluation
    # -----------------------------------------------------------------------
    print("\n[Phase 2] Cross-evaluating trained agents ...")
    all_results = run_evaluation_phase(
        base_dir=base_dir,
        model_paths=model_paths,
        lambda_values=lambda_values,
        n_trials=n_test_trials,
        n_episodes=n_test_episodes,
        grid_size=grid_size,
        obstacle_prob=obstacle_prob,
        max_steps=max_steps,
        eval_seed=seed + 1000,
        test_surrogate_keys=test_surrogate_keys,
    )

    # -----------------------------------------------------------------------
    # Save outputs (into eval_out_dir for eval-only runs)
    # -----------------------------------------------------------------------
    print("\n[Output] Saving results ...")
    raw_csv  = os.path.join(eval_out_dir, "ablation_results.csv")
    summ_csv = os.path.join(eval_out_dir, "ablation_summary.csv")
    save_results_csv(all_results, raw_csv)
    save_summary_csv(all_results, summ_csv)
    print(f"  Raw results:  {raw_csv}")
    print(f"  Summary:      {summ_csv}")

    try:
        plot_heatmaps(all_results, eval_out_dir, lambda_values,
                      surrogate_keys=test_surrogate_keys)
    except Exception as e:
        print(f"  (Heatmap plot failed: {e})")

    # Print quick summary table
    present_train_keys = sorted(set(r["train_surrogate"] for r in all_results))
    present_test_keys  = sorted(set(r["test_surrogate"]  for r in all_results))
    print("\n[Summary] Mean goal rate - train surrogate (rows) × test surrogate (cols)")
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in all_results:
        grouped[(r["train_surrogate"], r["test_surrogate"], r["lambda"])].append(r["goal_rate"])

    for lam in lambda_values:
        print(f"\n  lam = {lam:+.1f}")
        header = ["train \\ test"] + present_test_keys
        print("  " + "  ".join(f"{h:>14}" for h in header))
        for train_s in present_train_keys:
            row = [f"{train_s:>14}"]
            for test_s in present_test_keys:
                vals = grouped.get((train_s, test_s, lam), [])
                cell = f"{np.mean(vals):.3f}" if vals else "  ---"
                row.append(f"{cell:>14}")
            print("  " + "  ".join(row))

    print("\nDone.")


if __name__ == "__main__":
    main()
