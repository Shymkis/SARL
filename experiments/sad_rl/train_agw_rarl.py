"""
Chapter 2: RARL Baseline Training in AGW.

Trains a RARL (Robust Adversarial Reinforcement Learning) protagonist against
a learned adversary DQN that controls obstacle placement. Used as a baseline
comparison against SARL SAD-RL (lambda<0) and vanilla DQN (lambda=0).

Pinto et al. 2017 "Robust Adversarial Reinforcement Learning":
    - Protagonist and adversary are trained in alternating cycles.
    - Adversary reward = -protagonist reward (zero-sum).
    - Protagonist stabilizes against the adversary; adversary learns to disrupt.

AGW adversary action space (4 actions):
    Place obstacle one cell in direction {up, down, left, right} from agent.
    Invalid placements (out of bounds, occupied, goal) are silently skipped.

Protocol:
    - N_CYCLES cycles, each with N_PROTO protagonist episodes then N_ADV adversary episodes.
    - Default: 10 cycles x 50+50 episodes = 1000 total protagonist episodes.
    - Comparison: also run vanilla DQN (no adversary, no surrogate shaping).

Usage:
    python experiments/sad_rl/train_agw_rarl.py
    python experiments/sad_rl/train_agw_rarl.py --seeds 0 1 2 --cycles 10 --proto-eps 100 --adv-eps 100
    python experiments/sad_rl/train_agw_rarl.py --quick
"""

import argparse
import csv
import json
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..'))
_GRID_WORLD_DIR = os.path.join(_REPO_ROOT, 'experiments', 'common', 'envs', 'gridworld')
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, _GRID_WORLD_DIR)

from experiments.common.agents.dqn import DQNAgent
from experiments.common.training.rarl_trainer import RARLConfig, RARLTrainer
from experiments.common.utils.logging import lambda_to_str
from experiments.sad_rl.envs.rarl_agw_wrapper import RARLGridWorldWrapper

from Grid_World import AdversarialGridWorld

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_SEEDS       = [0, 1, 2]
DEFAULT_CYCLES      = 10
DEFAULT_PROTO_EPS   = 50    # protagonist episodes per cycle  (10*50 = 500 total)
DEFAULT_ADV_EPS     = 50    # adversary episodes per cycle
DEFAULT_GRID_SIZE   = 10
DEFAULT_OBSTACLE_P  = 0.0   # MUST be 0.0 for RARL — adversary DQN places obstacles
DEFAULT_MAX_STEPS   = 100
DEFAULT_ADV_ACT_PROB = 0.15  # matches heuristic baseline obstacle_probability


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_vanilla_baseline(
    seed: int,
    output_dir: str,
    n_episodes: int,
    grid_size: int,
    max_steps: int,
) -> str:
    """
    Run vanilla DQN baseline (no adversary, no surrogate shaping).
    This is the lambda=0 condition with obstacle_probability=0.
    """
    cell_dir = os.path.join(output_dir, "vanilla", f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    model_path = os.path.join(cell_dir, "model.pth")
    log_path   = os.path.join(cell_dir, "train_log.csv")

    if os.path.exists(model_path):
        print(f"    [skip] {cell_dir} -- model.pth exists")
        return model_path

    set_seeds(seed)

    agent = DQNAgent(obs_dim=13, action_dim=4, lr=1e-3, gamma=0.99, batch_size=64)
    env = AdversarialGridWorld(
        grid_size=grid_size,
        max_steps_per_episode=max_steps,
        obstacle_probability=0.0,
        adversary_mode="heuristic",
        rendering=False,
    )

    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow(["episode", "goal_reached", "episode_reward", "steps"])

    goal_window = []
    log_freq = max(1, n_episodes // 10)

    for ep in range(n_episodes):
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

        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([ep, int(goal_reached), f"{ep_reward:.4f}", steps])

        if (ep + 1) % log_freq == 0:
            goal_rate = 100.0 * sum(goal_window) / len(goal_window)
            print(f"    vanilla ep {ep+1:4d}/{n_episodes}  goal={goal_rate:.1f}%  eps={agent.epsilon:.3f}")

    agent.save(model_path)
    with open(os.path.join(cell_dir, "metadata.json"), 'w') as f:
        json.dump({
            "condition": "vanilla",
            "seed": seed,
            "n_episodes": n_episodes,
            "grid_size": grid_size,
            "max_steps": max_steps,
            "timestamp": datetime.now().isoformat(),
        }, f, indent=2)

    return model_path


def run_rarl(
    seed: int,
    output_dir: str,
    n_cycles: int,
    n_proto_eps: int,
    n_adv_eps: int,
    grid_size: int,
    max_steps: int,
    adv_act_prob: float = DEFAULT_ADV_ACT_PROB,
) -> str:
    """Run RARL alternating training for one seed."""
    cell_dir = os.path.join(output_dir, "rarl", f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    model_path     = os.path.join(cell_dir, "protagonist.pth")
    adv_model_path = os.path.join(cell_dir, "adversary.pth")
    log_path       = os.path.join(cell_dir, "train_log.csv")

    if os.path.exists(model_path):
        print(f"    [skip] {cell_dir} -- protagonist.pth exists")
        return model_path

    set_seeds(seed)

    raw_env = AdversarialGridWorld(
        grid_size=grid_size,
        max_steps_per_episode=max_steps,
        obstacle_probability=0.0,   # adversary DQN controls obstacle placement
        adversary_mode="heuristic",
        rendering=False,
    )
    env = RARLGridWorldWrapper(raw_env, adv_act_prob=adv_act_prob)

    protagonist = DQNAgent(obs_dim=13, action_dim=4, lr=1e-3, gamma=0.99, batch_size=64)
    adversary   = DQNAgent(obs_dim=13, action_dim=4, lr=1e-3, gamma=0.99, batch_size=64)

    config = RARLConfig(
        n_cycles=n_cycles,
        n_proto_episodes=n_proto_eps,
        n_adv_episodes=n_adv_eps,
        seed=seed,
        log_path=log_path,
        log_freq=max(1, n_proto_eps // 5),
    )

    print(f"    RARL seed={seed}: {n_cycles} cycles x ({n_proto_eps} proto + {n_adv_eps} adv) eps  adv_act_prob={adv_act_prob}")
    trainer = RARLTrainer(config)
    trainer.train(env, protagonist, adversary)

    protagonist.save(model_path)
    adversary.save(adv_model_path)

    total_proto_eps = n_cycles * n_proto_eps
    total_adv_eps   = n_cycles * n_adv_eps
    with open(os.path.join(cell_dir, "metadata.json"), 'w') as f:
        json.dump({
            "condition": "rarl",
            "seed": seed,
            "n_cycles": n_cycles,
            "n_proto_episodes": n_proto_eps,
            "n_adv_episodes": n_adv_eps,
            "total_protagonist_episodes": total_proto_eps,
            "total_adversary_episodes": total_adv_eps,
            "adv_act_prob": adv_act_prob,
            "grid_size": grid_size,
            "max_steps": max_steps,
            "timestamp": datetime.now().isoformat(),
        }, f, indent=2)

    return model_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="RARL baseline training in AGW")
    parser.add_argument("--seeds",      type=int, nargs='+', default=DEFAULT_SEEDS)
    parser.add_argument("--cycles",     type=int,            default=DEFAULT_CYCLES)
    parser.add_argument("--proto-eps",  type=int,            default=DEFAULT_PROTO_EPS)
    parser.add_argument("--adv-eps",    type=int,            default=DEFAULT_ADV_EPS)
    parser.add_argument("--grid-size",  type=int,            default=DEFAULT_GRID_SIZE)
    parser.add_argument("--max-steps",  type=int,            default=DEFAULT_MAX_STEPS)
    parser.add_argument("--adv-act-prob", type=float, default=DEFAULT_ADV_ACT_PROB,
                        help="Probability adversary places obstacle each step (default 0.15 matches heuristic)")
    parser.add_argument("--no-vanilla", action="store_true",
                        help="Skip vanilla DQN baseline")
    parser.add_argument("--output-dir", type=str,
                        default=os.path.join(_REPO_ROOT, "experiments", "sad_rl",
                                             "results", "rarl_" +
                                             datetime.now().strftime("%Y%m%d_%H%M%S")))
    parser.add_argument("--quick", action="store_true",
                        help="Quick test: 1 seed, 3 cycles, 10 eps each, grid=6")
    args = parser.parse_args()

    if args.quick:
        args.seeds        = [42]
        args.cycles       = 3
        args.proto_eps    = 10
        args.adv_eps      = 10
        args.grid_size    = 6

    total_proto_per_seed = args.cycles * args.proto_eps

    print(f"RARL AGW training")
    print(f"  seeds:          {args.seeds}")
    print(f"  cycles:         {args.cycles}")
    print(f"  proto eps/cycle:{args.proto_eps}")
    print(f"  adv eps/cycle:  {args.adv_eps}")
    print(f"  total proto eps:{total_proto_per_seed} per seed")
    print(f"  adv_act_prob:   {args.adv_act_prob}")
    print(f"  grid size:      {args.grid_size}x{args.grid_size}")
    print(f"  output:         {args.output_dir}")
    print()

    for i, seed in enumerate(args.seeds):
        print(f"[{i+1}/{len(args.seeds)}] seed={seed}")

        # --- Vanilla DQN baseline ---
        if not args.no_vanilla:
            print("  Running vanilla DQN baseline...")
            run_vanilla_baseline(
                seed=seed,
                output_dir=args.output_dir,
                n_episodes=total_proto_per_seed,
                grid_size=args.grid_size,
                max_steps=args.max_steps,
            )

        # --- RARL ---
        print("  Running RARL...")
        run_rarl(
            seed=seed,
            output_dir=args.output_dir,
            adv_act_prob=args.adv_act_prob,
            n_cycles=args.cycles,
            n_proto_eps=args.proto_eps,
            n_adv_eps=args.adv_eps,
            grid_size=args.grid_size,
            max_steps=args.max_steps,
        )

    print(f"\nDone. Results in: {args.output_dir}")


if __name__ == "__main__":
    main()
