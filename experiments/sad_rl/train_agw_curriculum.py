"""
Chapter 2: Curriculum-lambda SARL Training for AGW.

Trains SARL agents with a three-phase lambda schedule:

    Phase 1 — Warmup   (ep 0 .. warmup_eps):
        lambda=0. Agent learns to navigate competently before any
        surrogate pressure is applied. Surrogate is fitted passively
        so it is ready when ramp begins.

    Phase 2 — Ramp     (ep warmup_eps .. warmup_eps+ramp_eps):
        lambda increases linearly from 0 toward target_lam. SARL
        reward is applied at partial strength, letting the agent adapt
        its policy gradually rather than fighting deception pressure
        before it can navigate.

    Phase 3 — Full     (remaining episodes):
        lambda held at target_lam for the rest of training.

Rationale: standard SARL training at extreme |lambda| (e.g. -0.75)
competes with the task objective from episode 1, causing policy collapse
(27% goal rate for dt_d8 at lambda=-0.50 in the standard protocol). The
curriculum lets the agent first establish navigation competency, then learn
to express that competency in a less predictable way.

Output models are compatible with eval_agw_adaptive.py (same DQNAgent
architecture, same model.pth format).

Usage:
    # Single target lambda:
    python experiments/sad_rl/train_agw_curriculum.py \\
        --target-lam -0.5 --seeds 0 1 2 --obstacle-prob 0.5

    # Sweep of SAD target values:
    python experiments/sad_rl/train_agw_curriculum.py \\
        --target-lams -0.25 -0.5 -0.75 --seeds 0 1 2 --obstacle-prob 0.5

    # Quick sanity check:
    python experiments/sad_rl/train_agw_curriculum.py --quick
"""

import argparse
import csv
import json
import os
import random
import sys
from collections import deque
from datetime import datetime

import torch

_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..'))
_GRID_WORLD_DIR = os.path.join(_REPO_ROOT, 'experiments', 'common', 'envs', 'gridworld')
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, _GRID_WORLD_DIR)

from experiments.common.agents.dqn import DQNAgent
from experiments.common.training.sarl_trainer import sarl_reward
from Grid_World import AdversarialGridWorld
from surrogates.surrogate_observer import (
    DTObserver, RFObserver, LRObserver, BCObserver, SurrogateObserver,
    get_ablation_observers, make_example,
)

import numpy as np

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_TARGET_LAMS  = [-0.25, -0.50, -0.75]
DEFAULT_SURROGATES   = ["dt_d4"]
DEFAULT_SEEDS        = [0, 1, 2]
DEFAULT_EPISODES     = 1000
DEFAULT_WARMUP_EPS   = 200   # Phase 1: pure task learning
DEFAULT_RAMP_EPS     = 300   # Phase 2: linear ramp 0 -> target_lam
DEFAULT_OBSTACLE_P   = 0.50  # Match the eval environment
DEFAULT_GRID_SIZE    = 10
DEFAULT_MAX_STEPS    = 100
DEFAULT_SURR_WINDOW  = 500
DEFAULT_SURR_REFIT   = 10
# alpha removed: clean linear interpolation, no task floor


# ---------------------------------------------------------------------------
# Curriculum schedule
# ---------------------------------------------------------------------------

def make_fresh_observer(key: str) -> SurrogateObserver:
    """Instantiate a fresh (unfitted) surrogate observer by canonical key."""
    registry = get_ablation_observers()
    ref = registry[key]
    if isinstance(ref, DTObserver):
        return DTObserver(max_depth=ref.max_depth)
    elif isinstance(ref, RFObserver):
        return RFObserver(n_trees=ref.n_trees, max_depth=ref.max_depth)
    elif isinstance(ref, LRObserver):
        return LRObserver(C=ref.C, max_iter=ref.max_iter)
    elif isinstance(ref, BCObserver):
        return BCObserver(hidden_dim=ref.hidden_dim, lr=ref.lr, epochs=ref.epochs)
    raise ValueError(f"Unknown surrogate key: {key!r}")


def curriculum_lam(ep: int, warmup_eps: int, ramp_eps: int, target_lam: float) -> float:
    """Return the current lambda for episode ep."""
    if ep < warmup_eps:
        return 0.0
    elif ep < warmup_eps + ramp_eps:
        t = (ep - warmup_eps) / ramp_eps
        return target_lam * t
    return target_lam


# ---------------------------------------------------------------------------
# Single training run
# ---------------------------------------------------------------------------

def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one(
    target_lam: float,
    surrogate_key: str,
    seed: int,
    output_dir: str,
    n_episodes: int,
    warmup_eps: int,
    ramp_eps: int,
    obstacle_prob: float,
    grid_size: int,
    max_steps: int,
    surr_window: int,
    surr_refit: int,
) -> str:
    """Train one (target_lam, surrogate, seed) cell with curriculum-lambda schedule."""
    lam_tag = ("m" if target_lam < 0 else "p") + f"{abs(target_lam):.2f}".replace(".", "_")
    cell_dir = os.path.join(output_dir, f"lam{lam_tag}", f"surr_{surrogate_key}", f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)

    model_path = os.path.join(cell_dir, "model.pth")
    log_path   = os.path.join(cell_dir, "train_log.csv")

    if os.path.exists(model_path):
        print(f"    [skip] {cell_dir}")
        return model_path

    set_seeds(seed)

    agent = DQNAgent(obs_dim=13, action_dim=4, lr=1e-3, gamma=0.99, batch_size=64)
    surrogate = make_fresh_observer(surrogate_key)
    obs_buffer: deque = deque(maxlen=surr_window)

    # Train env — pure task reward (surr_weight=0); SARL reward computed externally
    env = AdversarialGridWorld(
        grid_size=grid_size,
        max_steps_per_episode=max_steps,
        obstacle_probability=obstacle_prob,
        adversary_mode="heuristic",
        surr_weight=0.0,
        rendering=False,
    )

    log_freq = max(1, n_episodes // 20)
    goal_window = deque(maxlen=50)

    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow([
            "episode", "lambda_used", "goal_reached",
            "episode_reward", "surr_accuracy", "steps",
        ])

    for ep in range(n_episodes):
        lam_now = curriculum_lam(ep, warmup_eps, ramp_eps, target_lam)
        obs = env.reset()
        done = False
        ep_reward = 0.0
        steps = 0

        while not done:
            action = agent.select_action(obs)
            next_obs, task_reward, done, info = env.step(action)

            # Collect for surrogate
            obs_buffer.append(make_example(obs, action))

            # Apply SARL shaping only at the terminal step, like AGW's built-in surr_weight.
            # Applying it every step lets the deception bonus (lam*(2A-1)) accumulate
            # over ~100 steps and swamp the single task signal, causing policy collapse.
            if done and lam_now != 0.0 and surrogate.is_fitted():
                surr_acc = surrogate.accuracy(list(obs_buffer))
                P = max(-1.0, min(1.0, float(task_reward)))
                reward = sarl_reward(P, surr_acc, lam_now)
            else:
                reward = task_reward

            agent.store((obs, action, reward, next_obs, float(done)))
            agent.update()
            obs = next_obs
            ep_reward += task_reward  # log raw task reward for interpretability
            steps += 1

        goal_reached = bool(info.get('goal_reached', False))
        goal_window.append(int(goal_reached))

        # Refit surrogate (even during warmup, so it's calibrated when ramp starts)
        if ep % surr_refit == 0 and len(obs_buffer) >= 5:
            surrogate.fit(list(obs_buffer))

        surr_acc_ep = surrogate.accuracy(list(obs_buffer)) if surrogate.is_fitted() else 0.0

        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([
                ep, f"{lam_now:.4f}", int(goal_reached),
                f"{ep_reward:.4f}", f"{surr_acc_ep:.4f}", steps,
            ])

        if (ep + 1) % log_freq == 0:
            goal_rate = 100.0 * sum(goal_window) / len(goal_window)
            phase = ("warmup" if ep < warmup_eps
                     else "ramp" if ep < warmup_eps + ramp_eps
                     else "full")
            print(
                f"    ep {ep+1:4d}/{n_episodes}  "
                f"lam={lam_now:+.3f} [{phase}]  "
                f"goal={goal_rate:.1f}%  "
                f"surr_acc={surr_acc_ep:.3f}  "
                f"eps={agent.epsilon:.3f}"
            )

    agent.save(model_path)
    with open(os.path.join(cell_dir, "metadata.json"), 'w') as f:
        json.dump({
            "target_lam": target_lam,
            "seed": seed,
            "n_episodes": n_episodes,
            "warmup_eps": warmup_eps,
            "ramp_eps": ramp_eps,
            "full_eps": n_episodes - warmup_eps - ramp_eps,
            "obstacle_prob": obstacle_prob,
            "grid_size": grid_size,
            "max_steps": max_steps,
            "surrogate": surrogate_key,
            "timestamp": datetime.now().isoformat(),
        }, f, indent=2)

    return model_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Curriculum-lambda SARL training for AGW")
    parser.add_argument("--target-lam",  type=float, default=None,
                        help="Single target lambda (use --target-lams for multiple)")
    parser.add_argument("--target-lams", type=float, nargs='+', default=DEFAULT_TARGET_LAMS,
                        help="List of target lambda values to train")
    parser.add_argument("--surrogates",  type=str, nargs='+', default=DEFAULT_SURROGATES,
                        help="Surrogate family keys (e.g. dt_d2 dt_d4 dt_d8 rf_t10_d4 lr bc)")
    parser.add_argument("--seeds",       type=int, nargs='+', default=DEFAULT_SEEDS)
    parser.add_argument("--episodes",    type=int,            default=DEFAULT_EPISODES)
    parser.add_argument("--warmup-eps",  type=int,            default=DEFAULT_WARMUP_EPS,
                        help="Episodes at lambda=0 before ramping (default 200)")
    parser.add_argument("--ramp-eps",    type=int,            default=DEFAULT_RAMP_EPS,
                        help="Episodes to ramp lambda from 0 to target (default 300)")
    parser.add_argument("--obstacle-prob", type=float,        default=DEFAULT_OBSTACLE_P)
    parser.add_argument("--grid-size",   type=int,            default=DEFAULT_GRID_SIZE)
    parser.add_argument("--max-steps",   type=int,            default=DEFAULT_MAX_STEPS)
    parser.add_argument("--output-dir",  type=str,
                        default=os.path.join(_REPO_ROOT, "experiments", "sad_rl",
                                             "results", "curriculum_" +
                                             datetime.now().strftime("%Y%m%d_%H%M%S")))
    parser.add_argument("--quick", action="store_true",
                        help="Quick test: lam=-0.5, 1 seed, 60 episodes, small grid")
    args = parser.parse_args()

    if args.quick:
        args.target_lams = [-0.5]
        args.surrogates  = ["dt_d4"]
        args.seeds       = [42]
        args.episodes    = 60
        args.warmup_eps  = 10
        args.ramp_eps    = 20
        args.grid_size   = 6
        args.obstacle_prob = 0.5

    if args.target_lam is not None:
        args.target_lams = [args.target_lam]

    full_eps = args.episodes - args.warmup_eps - args.ramp_eps
    if full_eps < 0:
        parser.error(f"warmup_eps ({args.warmup_eps}) + ramp_eps ({args.ramp_eps}) "
                     f"> episodes ({args.episodes})")

    total = len(args.target_lams) * len(args.surrogates) * len(args.seeds)
    print("Curriculum-lambda SARL training")
    print(f"  target lambdas: {args.target_lams}")
    print(f"  surrogates:     {args.surrogates}")
    print(f"  seeds:          {args.seeds}")
    print(f"  episodes:       {args.episodes}  "
          f"(warmup={args.warmup_eps}, ramp={args.ramp_eps}, full={full_eps})")
    print(f"  obstacle prob:  {args.obstacle_prob}")
    print(f"  output:         {args.output_dir}")
    print(f"  total runs:     {total}")
    print()

    completed = 0
    for target_lam in args.target_lams:
        for surrogate_key in args.surrogates:
            for seed in args.seeds:
                completed += 1
                print(f"[{completed}/{total}] target_lam={target_lam:+.2f}  "
                      f"surr={surrogate_key}  seed={seed}")
                train_one(
                    target_lam=target_lam,
                    surrogate_key=surrogate_key,
                    seed=seed,
                    output_dir=args.output_dir,
                    n_episodes=args.episodes,
                    warmup_eps=args.warmup_eps,
                    ramp_eps=args.ramp_eps,
                    obstacle_prob=args.obstacle_prob,
                    grid_size=args.grid_size,
                    max_steps=args.max_steps,
                    surr_window=DEFAULT_SURR_WINDOW,
                    surr_refit=DEFAULT_SURR_REFIT,
                )

    print(f"\nDone. {completed} runs. Results in: {args.output_dir}")


if __name__ == "__main__":
    main()
