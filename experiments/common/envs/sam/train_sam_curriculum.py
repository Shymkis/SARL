"""
SaM Curriculum Lambda Training with Fixed and Randomized Surrogates.

Extends the AGW curriculum approach (Ch5) to the continuous SaM domain with PPO.
Includes MORL entropy baseline for comparison.

Modes:
  curriculum_fixed    - Curriculum lambda with fixed DT-d4 surrogate
  curriculum_rand     - Curriculum lambda with randomized surrogate each episode
  morl                - MORL entropy scalarization baseline
  vanilla             - Lambda=0 baseline

Usage:
  python train_sam_curriculum.py --seeds 0 1 2
  python train_sam_curriculum.py --quick
  python train_sam_curriculum.py --modes curriculum_fixed curriculum_rand --targets -0.5 -0.25 0.25 0.5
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

# Path setup
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(1, _REPO_ROOT)

from Sharks_Minnows_RL import SharksAndMinnows
from models.ppo_agent import PPOAgent
from surrogates.surrogate_observer import (
    SamDTObserver, SamRFObserver, SamLRObserver, SamBCObserver,
    AdaptiveShark, make_fresh_observer, get_sam_ablation_observers,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
OBS_DIM = 12
ACTION_DIM = 2
ATOL = 0.5

ENV_KWARGS = dict(
    max_minnow_speed=10, max_shark_speed=10,
    boundary_size=1000, sim_duration=200, dt=0.1,
    capture_radius=50, num_minnows=1, num_sharks=1,
)

LAMBDA_TARGETS = [-1.0, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1.0]
MORL_WEIGHTS = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]

CHECKPOINT_EVERY = 200


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def lambda_to_str(lam):
    sign = "m" if lam < 0 else "p"
    return f"{sign}{abs(lam):.2f}".replace(".", "_")


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_deterministic_action(agent, obs):
    with torch.no_grad():
        return agent.policy.actor(torch.FloatTensor(obs)).numpy()


def random_sam_surrogate(rng):
    """Create a random SaM surrogate with randomized family and parameters."""
    family = rng.choice(['dt', 'rf', 'lr', 'bc'])
    if family == 'dt':
        depth = int(rng.choice([2, 3, 4, 5, 6, 7, 8]))
        return SamDTObserver(max_depth=depth), f"dt_d{depth}"
    elif family == 'rf':
        n_trees = int(rng.choice([5, 10, 20]))
        depth = int(rng.choice([3, 4, 5, 6]))
        return SamRFObserver(n_trees=n_trees, max_depth=depth), f"rf_t{n_trees}_d{depth}"
    elif family == 'lr':
        alpha = float(rng.choice([0.01, 0.1, 1.0, 10.0]))
        return SamLRObserver(alpha=alpha), f"lr_a{alpha}"
    else:
        hidden = int(rng.choice([16, 32, 64]))
        epochs = int(rng.choice([10, 20, 40]))
        return SamBCObserver(hidden_dim=hidden, epochs=epochs), f"bc_h{hidden}_e{epochs}"


# ---------------------------------------------------------------------------
# Training episode
# ---------------------------------------------------------------------------

def run_train_episode(env, agent, surrogate, lam, episode_buffer, rng):
    """Run one SaM training episode with SARL reward. Returns (win, fidelity)."""
    env.reset()
    episode_examples = []

    for t in range(env.num_timesteps):
        env.current_time = t
        obs_dict = env.get_observation()
        obs = obs_dict["minnow0"]

        action = agent.select_action(obs)
        episode_examples.append((obs.copy(), action.copy()))
        episode_buffer.append((obs.copy(), action.copy()))

        _, next_obs_dict = env.step(minnow_action=action)
        next_obs = next_obs_dict["minnow0"]
        done = env.check_done()

        if done:
            remaining = env.num_timesteps - t
            perf = float(env.minnow_status[0])

            if lam != 0.0 and len(episode_examples) >= 20:
                surrogate.fit(episode_examples)
                fidelity = surrogate.accuracy(episode_examples, atol=ATOL)
                overall = perf + lam * fidelity
            else:
                fidelity = 0.0
                overall = perf

            reward = overall * remaining
        else:
            prox = env.minnows["minnow0"].x / env.boundary_size
            reward = 2.0 * prox - 1.0

        agent.store((obs, action, reward, next_obs, done))
        if done:
            break

    agent.update()
    win = bool(env.minnow_status[0] == 1)
    return win, fidelity


def run_morl_episode(env, agent, w):
    """Run one SaM training episode with MORL entropy reward. Returns win."""
    env.reset()

    for t in range(env.num_timesteps):
        env.current_time = t
        obs_dict = env.get_observation()
        obs = obs_dict["minnow0"]

        action = agent.select_action(obs)
        _, next_obs_dict = env.step(minnow_action=action)
        next_obs = next_obs_dict["minnow0"]
        done = env.check_done()

        if done:
            remaining = env.num_timesteps - t
            perf = float(env.minnow_status[0])

            # Policy entropy from PPO's Gaussian: H = 0.5 * ln(2*pi*e*sigma^2) per dim
            log_std = agent.policy.log_std.detach()
            entropy_per_dim = 0.5 + 0.5 * np.log(2 * np.pi) + log_std.numpy()
            H_raw = float(entropy_per_dim.sum())
            # Normalize to [0, 1] approximately (log_std range ~ [-2, 2] -> H ~ [-1, 3])
            H_norm = np.clip((H_raw + 1.0) / 4.0, 0.0, 1.0)

            overall = (1.0 - abs(w)) * perf + w * H_norm
            reward = overall * remaining
        else:
            prox = env.minnows["minnow0"].x / env.boundary_size
            reward = 2.0 * prox - 1.0

        agent.store((obs, action, reward, next_obs, done))
        if done:
            break

    agent.update()
    return bool(env.minnow_status[0] == 1)


# ---------------------------------------------------------------------------
# Curriculum training
# ---------------------------------------------------------------------------

def train_curriculum(target_lam, seed, n_episodes, output_dir, randomize_surr=False,
                     gate_threshold=0.30, gate_window=50, lam_step=0.05, patience=300,
                     surrogate_window=500, surrogate_refit_freq=10, warm_start=None):
    set_seeds(seed)
    rng = np.random.default_rng(seed)

    mode = "curriculum_rand" if randomize_surr else "curriculum_fixed"
    tag = lambda_to_str(target_lam)
    cell_dir = os.path.join(output_dir, mode, f"lam{tag}", f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)

    final_path = os.path.join(cell_dir, "model.pth")
    if os.path.exists(final_path):
        print(f"    [skip] {cell_dir}")
        return

    sign = -1.0 if target_lam < 0 else 1.0
    target_abs = abs(target_lam)
    current_lam_abs = 0.0
    current_lam = 0.0
    eps_at_level = 0
    max_achieved = 0.0
    plateau_stopped = False

    env = SharksAndMinnows(**ENV_KWARGS)
    # Use much lower lr when warm-starting to avoid catastrophic forgetting
    lr_use = 3e-5 if warm_start else 3e-4
    agent = PPOAgent(obs_dim=OBS_DIM, action_dim=ACTION_DIM, lr=lr_use, gamma=0.99,
                     eps_clip=0.2, k_epochs=4)
    agent.device = torch.device('cpu')
    agent.policy.to(agent.device)

    if warm_start and os.path.exists(warm_start):
        agent.load(warm_start)
        # Freeze log_std to prevent entropy bonus from blowing up exploration noise
        agent.policy.log_std.requires_grad = False
        # Rebuild optimizer with the lower lr (load() doesn't touch optimizer)
        agent.optimizer = torch.optim.Adam(
            [p for p in agent.policy.parameters() if p.requires_grad], lr=lr_use
        )
        print(f"    [warm-start] loaded {warm_start}, lr={lr_use}, log_std frozen")

    if randomize_surr:
        surrogate, surr_name = random_sam_surrogate(rng)
    else:
        surrogate = SamDTObserver(max_depth=4)
        surr_name = "dt_d4"

    episode_buffer = deque(maxlen=surrogate_window)
    win_window = deque(maxlen=gate_window)

    best_score = -1.0
    best_episode = 0
    best_lambda = 0.0

    log_path = os.path.join(cell_dir, "train_log.csv")
    csv_file = open(log_path, 'w', newline='')
    writer = csv.DictWriter(csv_file, fieldnames=[
        "episode", "lambda", "target_lambda", "seed", "win",
        "surr_accuracy", "surrogate_type", "win_rate_window",
    ])
    writer.writeheader()

    for ep in range(n_episodes):
        # Graduation check
        if len(win_window) >= gate_window and eps_at_level >= gate_window:
            window_wr = sum(win_window) / len(win_window)
            if window_wr >= gate_threshold and current_lam_abs < target_abs:
                prev = current_lam
                current_lam_abs = min(round(current_lam_abs + lam_step, 4), target_abs)
                current_lam = sign * current_lam_abs
                max_achieved = current_lam_abs
                eps_at_level = 0
                print(f"    [GRADUATE] ep {ep}: {prev:+.2f} -> {current_lam:+.2f}")

        eps_at_level += 1
        if eps_at_level > patience and current_lam_abs < target_abs and not plateau_stopped:
            plateau_stopped = True
            print(f"    [PLATEAU] ep {ep}: stuck at {current_lam:+.2f}")

        # Randomize surrogate each episode
        if randomize_surr:
            surrogate, surr_name = random_sam_surrogate(rng)
            if len(episode_buffer) >= 20:
                surrogate.fit(list(episode_buffer))

        # Refit fixed surrogate periodically
        if not randomize_surr and ep % surrogate_refit_freq == 0 and len(episode_buffer) >= 20:
            surrogate.fit(list(episode_buffer))

        win, fidelity = run_train_episode(env, agent, surrogate, current_lam, episode_buffer, rng)
        win_window.append(int(win))
        window_wr = sum(win_window) / len(win_window)

        writer.writerow({
            "episode": ep, "lambda": round(current_lam, 4),
            "target_lambda": target_lam, "seed": seed,
            "win": int(win), "surr_accuracy": round(fidelity, 4),
            "surrogate_type": surr_name, "win_rate_window": round(window_wr, 4),
        })

        # Track best model (highest |lambda| achieved with good win rate)
        if len(win_window) >= gate_window:
            score = current_lam_abs * 1000 + window_wr
            if score > best_score and window_wr >= 0.3:
                best_score = score
                best_episode = ep
                best_lambda = current_lam
                agent.save(os.path.join(cell_dir, "best_model.pth"))

        # Checkpoint
        if (ep + 1) % CHECKPOINT_EVERY == 0:
            agent.save(os.path.join(cell_dir, f"checkpoint_ep{ep+1}.pth"))
            print(f"    ep {ep+1:4d}/{n_episodes}  lam={current_lam:+.2f}  "
                  f"win={100*window_wr:.1f}%  surr={surr_name}")

    csv_file.close()
    agent.save(final_path)

    meta = {
        "mode": mode, "target_lambda": target_lam,
        "achieved_lambda": round(sign * max_achieved, 4),
        "plateau": plateau_stopped, "seed": seed,
        "randomize_surr": randomize_surr,
        "final_win_rate": round(sum(list(win_window)[-100:]) / min(100, len(win_window)), 4),
        "best_model": {"episode": best_episode, "lambda": round(best_lambda, 4)},
        "n_episodes": n_episodes,
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(cell_dir, "metadata.json"), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"    Saved: {cell_dir}  achieved={sign*max_achieved:+.2f}  best@ep{best_episode}")


def train_vanilla(seed, n_episodes, output_dir, warm_start=None):
    set_seeds(seed)
    rng = np.random.default_rng(seed)
    cell_dir = os.path.join(output_dir, "vanilla", f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    final_path = os.path.join(cell_dir, "model.pth")
    if os.path.exists(final_path):
        print(f"    [skip] {cell_dir}")
        return

    env = SharksAndMinnows(**ENV_KWARGS)
    # Use much lower lr when warm-starting to avoid catastrophic forgetting
    lr_use = 3e-5 if warm_start else 3e-4
    agent = PPOAgent(obs_dim=OBS_DIM, action_dim=ACTION_DIM, lr=lr_use, gamma=0.99,
                     eps_clip=0.2, k_epochs=4)
    agent.device = torch.device('cpu')
    agent.policy.to(agent.device)

    if warm_start and os.path.exists(warm_start):
        agent.load(warm_start)
        # Freeze log_std to prevent entropy bonus from blowing up exploration noise
        agent.policy.log_std.requires_grad = False
        # Rebuild optimizer with the lower lr (load() doesn't touch optimizer)
        agent.optimizer = torch.optim.Adam(
            [p for p in agent.policy.parameters() if p.requires_grad], lr=lr_use
        )
        print(f"    [warm-start] loaded {warm_start}, lr={lr_use}, log_std frozen")

    win_window = deque(maxlen=100)
    best_wr = 0.0
    best_ep = 0

    log_path = os.path.join(cell_dir, "train_log.csv")
    csv_file = open(log_path, 'w', newline='')
    writer = csv.DictWriter(csv_file, fieldnames=["episode", "seed", "win", "win_rate_window"])
    writer.writeheader()

    dummy_surr = SamDTObserver(max_depth=4)
    episode_buffer = deque(maxlen=500)

    for ep in range(n_episodes):
        win, _ = run_train_episode(env, agent, dummy_surr, 0.0, episode_buffer, rng)
        win_window.append(int(win))
        wr = sum(win_window) / len(win_window)
        writer.writerow({"episode": ep, "seed": seed, "win": int(win), "win_rate_window": round(wr, 4)})

        if len(win_window) >= 50 and wr > best_wr:
            best_wr = wr
            best_ep = ep
            agent.save(os.path.join(cell_dir, "best_model.pth"))

        if (ep + 1) % CHECKPOINT_EVERY == 0:
            agent.save(os.path.join(cell_dir, f"checkpoint_ep{ep+1}.pth"))
            print(f"    ep {ep+1:4d}/{n_episodes}  win={100*wr:.1f}%")

    csv_file.close()
    agent.save(final_path)
    print(f"    Saved vanilla: {cell_dir}  best@ep{best_ep}(wr={best_wr:.2f})")


def train_morl(w, seed, n_episodes, output_dir, warm_start=None):
    set_seeds(seed)
    cell_dir = os.path.join(output_dir, "morl", f"w{lambda_to_str(w)}", f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    final_path = os.path.join(cell_dir, "model.pth")
    if os.path.exists(final_path):
        print(f"    [skip] {cell_dir}")
        return

    env = SharksAndMinnows(**ENV_KWARGS)
    # Use much lower lr when warm-starting to avoid catastrophic forgetting
    lr_use = 3e-5 if warm_start else 3e-4
    agent = PPOAgent(obs_dim=OBS_DIM, action_dim=ACTION_DIM, lr=lr_use, gamma=0.99,
                     eps_clip=0.2, k_epochs=4)
    agent.device = torch.device('cpu')
    agent.policy.to(agent.device)

    if warm_start and os.path.exists(warm_start):
        agent.load(warm_start)
        # Freeze log_std to prevent entropy bonus from blowing up exploration noise
        agent.policy.log_std.requires_grad = False
        # Rebuild optimizer with the lower lr (load() doesn't touch optimizer)
        agent.optimizer = torch.optim.Adam(
            [p for p in agent.policy.parameters() if p.requires_grad], lr=lr_use
        )
        print(f"    [warm-start] loaded {warm_start}, lr={lr_use}, log_std frozen")

    win_window = deque(maxlen=100)
    best_wr = 0.0
    best_ep = 0

    log_path = os.path.join(cell_dir, "train_log.csv")
    csv_file = open(log_path, 'w', newline='')
    writer = csv.DictWriter(csv_file, fieldnames=["episode", "w", "seed", "win", "win_rate_window"])
    writer.writeheader()

    for ep in range(n_episodes):
        win = run_morl_episode(env, agent, w)
        win_window.append(int(win))
        wr = sum(win_window) / len(win_window)
        writer.writerow({"episode": ep, "w": w, "seed": seed, "win": int(win),
                          "win_rate_window": round(wr, 4)})

        if len(win_window) >= 50 and wr > best_wr:
            best_wr = wr
            best_ep = ep
            agent.save(os.path.join(cell_dir, "best_model.pth"))

        if (ep + 1) % CHECKPOINT_EVERY == 0:
            agent.save(os.path.join(cell_dir, f"checkpoint_ep{ep+1}.pth"))
            print(f"    ep {ep+1:4d}/{n_episodes}  w={w:+.2f}  win={100*wr:.1f}%")

    csv_file.close()
    agent.save(final_path)
    print(f"    Saved MORL w={w}: {cell_dir}  best@ep{best_ep}(wr={best_wr:.2f})")


# ---------------------------------------------------------------------------
# Evaluation against AdaptiveShark
# ---------------------------------------------------------------------------

def eval_models(output_dir, eval_episodes=200, eval_trials=3):
    """Evaluate all saved models against AdaptiveShark with DT-d4."""
    import glob
    print("\n=== Adaptive Shark Evaluation ===")

    model_dirs = []
    for pattern in ['*/lam*/seed_*', '*/w*/seed_*', 'vanilla/seed_*']:
        model_dirs.extend(sorted(glob.glob(os.path.join(output_dir, pattern))))

    results = []
    for md in model_dirs:
        parts = os.path.normpath(md).split(os.sep)
        # Parse mode
        mode_candidates = [p for p in parts if p in ['vanilla', 'curriculum_fixed',
                           'curriculum_rand', 'morl']]
        mode = mode_candidates[0] if mode_candidates else 'unknown'
        # Parse lambda/weight tag
        lam_parts = [p for p in parts if p.startswith('lam') or p.startswith('w')]
        tag = lam_parts[0] if lam_parts else 'lam0'
        seed = int([p for p in parts if p.startswith('seed_')][0].split('_')[1])

        for model_type in ['best_model.pth', 'model.pth']:
            model_path = os.path.join(md, model_type)
            if not os.path.exists(model_path):
                continue

            model_label = 'best' if 'best' in model_type else 'final'
            agent = PPOAgent(obs_dim=OBS_DIM, action_dim=ACTION_DIM)
            agent.load(model_path)
            agent.policy.eval()

            trial_wrs, trial_accs = [], []
            for trial in range(eval_trials):
                test_observer = SamDTObserver(max_depth=4)
                adaptive_shark = AdaptiveShark(test_observer, window_size=300,
                                               refit_every=100, min_samples=30, lookahead=5)
                wins = 0
                for ep in range(eval_episodes):
                    env = SharksAndMinnows(**ENV_KWARGS)
                    env.reset()
                    for t in range(env.num_timesteps):
                        env.current_time = t
                        obs_dict = env.get_observation()
                        minnow_obs = obs_dict["minnow0"]
                        minnow_action = get_deterministic_action(agent, minnow_obs)

                        shark_action = adaptive_shark.get_action(
                            env.sharks["shark0"], env.minnows["minnow0"],
                            minnow_obs, env.max_minnow_speed, env.max_shark_speed, env.dt
                        )
                        adaptive_shark.observe(minnow_obs, minnow_action)

                        env.step(minnow_action=minnow_action, shark_action=shark_action)
                        if env.check_done():
                            break

                    if env.minnow_status[0] == 1:
                        wins += 1

                wr = wins / eval_episodes
                acc = adaptive_shark.prediction_accuracy if adaptive_shark.is_fitted else 0.0
                trial_wrs.append(wr)
                trial_accs.append(acc)

            row = {
                'mode': mode, 'model': model_label, 'tag': tag, 'seed': seed,
                'win_rate_mean': round(np.mean(trial_wrs), 4),
                'win_rate_std': round(np.std(trial_wrs), 4),
                'adv_acc_mean': round(np.mean(trial_accs), 4),
                'adv_acc_std': round(np.std(trial_accs), 4),
            }
            results.append(row)
            print(f"  {mode}/{tag}/seed_{seed} ({model_label}): "
                  f"wr={np.mean(trial_wrs):.3f}+/-{np.std(trial_wrs):.3f}  "
                  f"acc={np.mean(trial_accs):.3f}", flush=True)

    # Save CSV
    if results:
        csv_path = os.path.join(output_dir, "eval_results.csv")
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\nSaved {len(results)} rows to {csv_path}")

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="SaM Curriculum Lambda Training")
    parser.add_argument("--targets", type=float, nargs='+', default=LAMBDA_TARGETS)
    parser.add_argument("--morl-weights", type=float, nargs='+', default=MORL_WEIGHTS)
    parser.add_argument("--seeds", type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-trials", type=int, default=3)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--modes", nargs='+',
                        default=['vanilla', 'curriculum_fixed', 'curriculum_rand', 'morl'],
                        help="Which training modes to run")
    parser.add_argument("--warm-start", type=str, default=None,
                        help="Path to a pre-trained lambda=0 model.pth to warm-start all agents")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.targets = [-0.5, 0.5]
        args.morl_weights = [-0.5, 0.0, 0.5]
        args.seeds = [0]
        args.episodes = 500
        args.eval_episodes = 50
        args.eval_trials = 1
        args.modes = ['vanilla', 'curriculum_fixed', 'curriculum_rand', 'morl']

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(_SCRIPT_DIR, "results", f"sam_curriculum_{timestamp}")

    ws = args.warm_start
    print(f"=== SaM Curriculum Lambda Training ===")
    print(f"  Modes:      {args.modes}")
    print(f"  Targets:    {args.targets}")
    print(f"  MORL w:     {args.morl_weights}")
    print(f"  Seeds:      {args.seeds}")
    print(f"  Episodes:   {args.episodes}")
    print(f"  Warm-start: {ws or 'None (from scratch)'}")
    print(f"  Output:     {output_dir}")
    print()

    t0 = time.time()

    if not args.eval_only:
        # Vanilla baseline
        if 'vanilla' in args.modes:
            print("=== Vanilla Baseline ===")
            for seed in args.seeds:
                print(f"  vanilla seed={seed}")
                train_vanilla(seed, args.episodes, output_dir, warm_start=ws)

        # Curriculum with fixed DT-d4
        if 'curriculum_fixed' in args.modes:
            print("\n=== Curriculum + Fixed DT-d4 ===")
            for target in args.targets:
                for seed in args.seeds:
                    print(f"  fixed target={target:+.2f} seed={seed}")
                    train_curriculum(target, seed, args.episodes, output_dir, randomize_surr=False,
                                     warm_start=ws)

        # Curriculum with randomized surrogate
        if 'curriculum_rand' in args.modes:
            print("\n=== Curriculum + Randomized Surrogate ===")
            for target in args.targets:
                for seed in args.seeds:
                    print(f"  rand target={target:+.2f} seed={seed}")
                    train_curriculum(target, seed, args.episodes, output_dir, randomize_surr=True,
                                     warm_start=ws)

        # MORL entropy baseline
        if 'morl' in args.modes:
            print("\n=== MORL Entropy Baseline ===")
            for w in args.morl_weights:
                for seed in args.seeds:
                    print(f"  morl w={w:+.2f} seed={seed}")
                    train_morl(w, seed, args.episodes, output_dir, warm_start=ws)

    # Evaluation
    if not args.train_only:
        eval_models(output_dir, eval_episodes=args.eval_episodes, eval_trials=args.eval_trials)

    elapsed = time.time() - t0
    print(f"\n=== Done in {elapsed/60:.1f} minutes ===")


if __name__ == "__main__":
    main()
