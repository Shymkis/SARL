"""
SaM Final Experiment — Curriculum SARL (rand-surr), MORL, and Vanilla baselines.

Replicates the AAMAS paper's SaM setup (regression-tree surrogate depth 7, atol 0.5,
warm-start from pre-SAD equal-speed base model, unified SARL reward) and adds:
  - Curriculum lambda graduation (start at 0, graduate toward target when gate passes)
  - Randomized surrogate mode (new family + hyperparams each episode)
  - MORL entropy-scalarization baseline at matching weights
  - Best-by-reward model tracking + periodic checkpoints + per-episode CSV logging

Reward formulation (per episode):
  * Dense per-step (while alive): r_t = 2 * (minnow.x / boundary) - 1
      Range [-1, +1]. Encodes proximity to the right wall.
  * Terminal (when done):
      R_terminal = [(1 - |lam|) * P + lam * (2A - 1)] * remaining
      where P in {-1, 0, +1}, A in [0,1] is surrogate accuracy on the episode,
      and remaining = num_timesteps - t at termination. Range approx [-2000, +2000].
      At lam=0 this reduces to P * remaining (pure task reward).

  Semantics: quick win >> slow win >> late timeout >> late loss >> early loss.
  Terminal magnitude typically 3-5x the accumulated dense shaping, so the
  task/alignment signal dominates.

For MORL the terminal uses Shannon entropy of the policy's action distribution
instead of surrogate accuracy:
  R_terminal = [(1 - |w|) * P + w * (2H_norm - 1)] * remaining
  where H_norm is the normalized Gaussian entropy of the current policy.

Usage:
  python train_sam_final.py --seeds 0 1 2
  python train_sam_final.py --modes vanilla sarl_curric_rand --seeds 0
  python train_sam_final.py --quick   (short smoke test)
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

# -------- Path setup --------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(1, _REPO_ROOT)

from Sharks_Minnows_RL import SharksAndMinnows
from models.ppo_agent import PPOAgent
from surrogates.surrogate_observer import (
    SamDTObserver, SamRFObserver, SamLRObserver, SamBCObserver,
    AdaptiveShark,
)

# -------- Constants --------
OBS_DIM = 12
ACTION_DIM = 2
ATOL = 0.5

ENV_KWARGS = dict(
    max_minnow_speed=10, max_shark_speed=10,
    boundary_size=1000, sim_duration=200, dt=0.1,
    capture_radius=50, num_minnows=1, num_sharks=1,
)

# Warm-start base model (pre-SARL, equal-speed shark, pure task reward)
WARM_START_PATH = os.path.join(_SCRIPT_DIR, 'models', 'saved', 'minnow', 'minnow_v_equal_shark_best.pth')

# Training surrogate: regression tree depth 7 with atol=0.5 (matches AAMAS paper)
SURROGATE_MAX_DEPTH = 7

# Reward dominance sanity: terminal ~2000 magnitude, per-ep dense ~|steps| magnitude (500-1100)
# Quick win at t=200: terminal = +1800, dense ~-150 (early steps near 0 position) -> total ~1650
# Slow win at t=1500: terminal = +500, dense ~+200 -> total ~700
# Quick loss at t=30: terminal = -1970, dense ~-30 -> total ~-2000
# Late loss at t=1200: terminal = -800, dense ~+100 -> total ~-700
# Orderings verified: quick win > slow win > late loss > quick loss. Good.

CHECKPOINT_EVERY = 500      # save checkpoint every N episodes
META_FLUSH_EVERY = 100      # rewrite metadata.json every N episodes (fault tolerance)
LOG_FLUSH_EVERY = 10        # flush CSV to disk every N episodes


# -------- Helpers --------

def lambda_to_str(x):
    sign = 'm' if x < 0 else 'p'
    return f"{sign}{abs(x):.2f}".replace('.', '_')


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_deterministic_action(agent, obs):
    with torch.no_grad():
        return agent.policy.actor(torch.FloatTensor(obs)).numpy()


def random_sam_surrogate(rng):
    """Sample a random surrogate family + hyperparams for rand-surr mode.

    Biased toward DTs of varying depth (matching AGW rand-surr protocol).
    """
    family = rng.choice(['dt', 'dt', 'rf', 'lr', 'bc'])  # DTs get 2x weight
    if family == 'dt':
        depth = int(rng.choice([3, 4, 5, 6, 7, 8]))
        return SamDTObserver(max_depth=depth), f"dt_d{depth}"
    if family == 'rf':
        n_trees = int(rng.choice([5, 10, 20]))
        depth = int(rng.choice([3, 4, 5, 6]))
        return SamRFObserver(n_trees=n_trees, max_depth=depth), f"rf_t{n_trees}_d{depth}"
    if family == 'lr':
        alpha = float(rng.choice([0.1, 1.0, 10.0]))
        return SamLRObserver(alpha=alpha), f"lr_a{alpha}"
    hidden = int(rng.choice([16, 32, 64]))
    epochs = int(rng.choice([10, 20, 40]))
    return SamBCObserver(hidden_dim=hidden, epochs=epochs), f"bc_h{hidden}_e{epochs}"


def compute_morl_entropy(agent):
    """Normalized Shannon entropy of the current Gaussian policy, in [0,1].

    H(Gaussian) = 0.5 * sum(log(2*pi*e*sigma^2)) per dim.
    Normalized to [0,1] over a practical range of log_std.
    """
    with torch.no_grad():
        log_std = agent.policy.log_std.detach().cpu().numpy()
        # Entropy per dim: 0.5 * log(2*pi*e) + log_std = ~1.42 + log_std
        h_per_dim = 1.4189 + log_std
        h_raw = float(h_per_dim.sum())  # total joint entropy
        # Normalize: clip to a reasonable range then map to [0,1]
        # For log_std in [-2, 2], h_per_dim in [-0.6, 3.4], total in [-1.2, 6.8]
        h_norm = float(np.clip((h_raw + 1.2) / 8.0, 0.0, 1.0))
    return h_norm


def build_agent(warm_start=True, lr=3e-4):
    agent = PPOAgent(obs_dim=OBS_DIM, action_dim=ACTION_DIM, lr=lr, gamma=0.99,
                     eps_clip=0.2, k_epochs=4)
    agent.device = torch.device('cpu')
    agent.policy.to(agent.device)
    if warm_start and os.path.exists(WARM_START_PATH):
        agent.load(WARM_START_PATH)
    return agent


def make_log_writer(cell_dir, fields):
    log_path = os.path.join(cell_dir, "train_log.csv")
    fresh = not os.path.exists(log_path) or os.path.getsize(log_path) == 0
    csv_file = open(log_path, 'a', newline='')
    writer = csv.DictWriter(csv_file, fieldnames=fields)
    if fresh:
        writer.writeheader()
        csv_file.flush()
    return csv_file, writer


def write_meta(cell_dir, meta):
    """Write metadata.json with OneDrive/Windows-sync tolerance.

    Uses direct write (no atomic replace) to avoid PermissionError on Windows
    when OneDrive or antivirus briefly locks the file. Catches all exceptions
    and prints a warning so metadata failure never kills training.
    """
    final = os.path.join(cell_dir, "metadata.json")
    for attempt in range(5):
        try:
            with open(final, 'w') as f:
                json.dump(meta, f, indent=2)
            return
        except (PermissionError, OSError) as e:
            if attempt == 4:
                print(f"    [WARN] metadata write failed after 5 tries: {e}")
                return
            time.sleep(0.5 * (attempt + 1))


# -------- Episode runner --------

def run_episode(env, agent, lam, surrogate, compute_surr_reward, morl_w=None):
    """Run one SaM training episode and accumulate PPO transitions.

    Returns (win: bool, ep_reward: float, terminal_reward: float,
             surr_acc: float, morl_entropy: float, steps: int, episode_examples: list).

    Dense per-step reward: 2*(x/boundary) - 1 (matches legacy).
    Terminal reward depends on mode:
      - SARL: [(1-|lam|)*P + lam*(2A-1)] * remaining
      - MORL: [(1-|w|)*P + w*(2H_norm-1)] * remaining
    """
    env.reset()
    episode_examples = []
    surr_acc = 0.0
    morl_entropy = 0.0
    steps = 0
    terminal_reward = 0.0
    ep_reward = 0.0

    for t in range(env.num_timesteps):
        env.current_time = t
        obs = env.get_observation()['minnow0']
        action = agent.select_action(obs)
        episode_examples.append((obs.copy(), action.copy()))

        _, next_obs_dict = env.step(minnow_action=action)
        next_obs = next_obs_dict['minnow0']
        done = env.check_done()
        steps = t + 1

        if done:
            remaining = env.num_timesteps - t
            P = float(env.minnow_status[0])  # +1 win, -1 loss, 0 timeout

            if morl_w is not None:
                # MORL terminal.
                #
                # IMPORTANT sign convention note: this function uses the ORIGINAL
                # MORL convention where positive w rewards higher entropy (so
                # +w is max-entropy, -w is min-entropy). Models saved under this
                # code were trained with that convention and their directory
                # names (wpX_YZ / wmX_YZ) reflect it.
                #
                # The dissertation and JAAMAS paper report results under the
                # FLIPPED convention where negative w is max-entropy (aligning
                # with SARL's negative lambda = SAD direction). Analysis and
                # plotting code in experiments/benchmarking/generate_new_figures.py
                # negates w when labeling MORL rows, so the existing checkpoints
                # can be reused without retraining.
                #
                # If you are writing fresh MORL training runs, you may want to
                # either flip the sign in this line OR negate the --morl-weights
                # CLI argument before passing it in, so that future trained
                # directories match the flipped convention natively.
                morl_entropy = compute_morl_entropy(agent)
                overall = (1.0 - abs(morl_w)) * P + morl_w * (2.0 * morl_entropy - 1.0)
            elif lam != 0.0 and compute_surr_reward and len(episode_examples) >= 20:
                # SARL terminal
                surrogate.fit(episode_examples)
                surr_acc = surrogate.accuracy(episode_examples, atol=ATOL)
                overall = (1.0 - abs(lam)) * P + lam * (2.0 * surr_acc - 1.0)
            else:
                overall = P
            terminal_reward = overall * remaining
            reward = terminal_reward
        else:
            # Dense shaping: proximity to right wall
            prox = env.minnows['minnow0'].x / env.boundary_size
            reward = 2.0 * prox - 1.0

        ep_reward += reward
        agent.store((obs, action, reward, next_obs, done))
        if done:
            break

    agent.update()
    win = bool(env.minnow_status[0] == 1)
    return win, ep_reward, terminal_reward, surr_acc, morl_entropy, steps, episode_examples


# -------- Training loops --------

def train_vanilla(seed, n_episodes, output_dir, warm_start_path=WARM_START_PATH):
    """Vanilla PPO baseline at lambda=0, warm-started from base."""
    set_seeds(seed)
    cell_dir = os.path.join(output_dir, "vanilla", f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    final_path = os.path.join(cell_dir, "model.pth")
    if os.path.exists(final_path):
        print(f"    [skip] {cell_dir}")
        return

    env = SharksAndMinnows(**ENV_KWARGS)
    agent = build_agent(warm_start=bool(warm_start_path))
    if warm_start_path and os.path.exists(warm_start_path):
        print(f"    [warm-start] {warm_start_path}")

    fields = ["episode", "seed", "win", "ep_reward", "terminal_reward", "steps", "win_rate_window"]
    csv_file, writer = make_log_writer(cell_dir, fields)

    win_window = deque(maxlen=100)
    reward_window = deque(maxlen=100)
    best_score = float('-inf')
    best_ep = 0

    for ep in range(n_episodes):
        win, ep_r, term_r, _, _, steps, _ = run_episode(env, agent, 0.0, None, False)
        win_window.append(int(win))
        reward_window.append(ep_r)
        wr = sum(win_window) / len(win_window)

        writer.writerow({
            "episode": ep, "seed": seed, "win": int(win),
            "ep_reward": round(ep_r, 2), "terminal_reward": round(term_r, 2),
            "steps": steps, "win_rate_window": round(wr, 4),
        })
        if ep % LOG_FLUSH_EVERY == 0:
            csv_file.flush()

        # Best by rolling reward
        if len(reward_window) >= 50:
            cur = sum(reward_window) / len(reward_window)
            if cur > best_score:
                best_score = cur
                best_ep = ep
                agent.save(os.path.join(cell_dir, "best_model.pth"))

        if (ep + 1) % CHECKPOINT_EVERY == 0:
            agent.save(os.path.join(cell_dir, f"checkpoint_ep{ep+1}.pth"))
            print(f"    ep {ep+1:4d}/{n_episodes}  win={100*wr:.1f}%  avg_r={sum(reward_window)/len(reward_window):.0f}")

        if (ep + 1) % META_FLUSH_EVERY == 0:
            write_meta(cell_dir, {
                "mode": "vanilla", "seed": seed,
                "episodes_done": ep + 1, "n_episodes": n_episodes,
                "win_rate_recent": round(wr, 4),
                "best_episode": best_ep, "best_score": round(best_score, 2),
                "timestamp": datetime.now().isoformat(),
            })

    csv_file.close()
    agent.save(final_path)
    write_meta(cell_dir, {
        "mode": "vanilla", "seed": seed, "episodes_done": n_episodes, "n_episodes": n_episodes,
        "final_win_rate": round(sum(list(win_window)[-100:]) / max(1, min(100, len(win_window))), 4),
        "best_episode": best_ep, "best_score": round(best_score, 2),
        "timestamp": datetime.now().isoformat(),
    })
    print(f"    Saved vanilla seed={seed}  best@ep{best_ep}")


def train_sarl_curriculum(target_lam, seed, n_episodes, output_dir,
                          randomize_surr=True,
                          gate_threshold=0.30, gate_window=50, lam_step=0.05, patience=500,
                          warm_start_path=WARM_START_PATH):
    """Curriculum SARL with random (or fixed DT-d7) surrogate, warm-started from base."""
    set_seeds(seed)
    rng = np.random.default_rng(seed)

    mode = "sarl_curric_rand" if randomize_surr else "sarl_curric_fixed"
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
    agent = build_agent(warm_start=bool(warm_start_path))
    if warm_start_path and os.path.exists(warm_start_path):
        print(f"    [warm-start] {warm_start_path}")

    if randomize_surr:
        surrogate, surr_name = random_sam_surrogate(rng)
    else:
        surrogate = SamDTObserver(max_depth=SURROGATE_MAX_DEPTH)
        surr_name = f"dt_d{SURROGATE_MAX_DEPTH}"

    fields = ["episode", "lambda", "target_lambda", "seed", "win",
              "ep_reward", "terminal_reward", "surr_accuracy",
              "surrogate_type", "steps", "win_rate_window"]
    csv_file, writer = make_log_writer(cell_dir, fields)

    win_window = deque(maxlen=gate_window)
    reward_window = deque(maxlen=100)
    best_score = float('-inf')
    best_ep = 0
    best_lam = 0.0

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

        # Resample surrogate each episode if randomized
        if randomize_surr:
            surrogate, surr_name = random_sam_surrogate(rng)

        win, ep_r, term_r, surr_acc, _, steps, _ = run_episode(
            env, agent, current_lam, surrogate, compute_surr_reward=True
        )
        win_window.append(int(win))
        reward_window.append(ep_r)
        wr = sum(win_window) / len(win_window)

        writer.writerow({
            "episode": ep, "lambda": round(current_lam, 4),
            "target_lambda": target_lam, "seed": seed,
            "win": int(win), "ep_reward": round(ep_r, 2),
            "terminal_reward": round(term_r, 2),
            "surr_accuracy": round(surr_acc, 4),
            "surrogate_type": surr_name, "steps": steps,
            "win_rate_window": round(wr, 4),
        })
        if ep % LOG_FLUSH_EVERY == 0:
            csv_file.flush()

        # Best by highest |lambda| * 1000 + rolling reward (prefer higher lambda at similar performance)
        if len(reward_window) >= 50:
            cur_reward = sum(reward_window) / len(reward_window)
            score = current_lam_abs * 10000 + cur_reward
            if score > best_score:
                best_score = score
                best_ep = ep
                best_lam = current_lam
                agent.save(os.path.join(cell_dir, "best_model.pth"))

        if (ep + 1) % CHECKPOINT_EVERY == 0:
            agent.save(os.path.join(cell_dir, f"checkpoint_ep{ep+1}.pth"))
            print(f"    ep {ep+1:4d}/{n_episodes}  lam={current_lam:+.2f}  "
                  f"win={100*wr:.1f}%  surr_acc={surr_acc:.3f}  surr={surr_name}")

        if (ep + 1) % META_FLUSH_EVERY == 0:
            write_meta(cell_dir, {
                "mode": mode, "target_lambda": target_lam,
                "current_lambda": round(current_lam, 4),
                "achieved_lambda": round(sign * max_achieved, 4),
                "plateau": plateau_stopped, "seed": seed,
                "episodes_done": ep + 1, "n_episodes": n_episodes,
                "win_rate_recent": round(wr, 4),
                "best_episode": best_ep, "best_lambda": round(best_lam, 4),
                "best_score": round(best_score, 2),
                "timestamp": datetime.now().isoformat(),
            })

    csv_file.close()
    agent.save(final_path)
    write_meta(cell_dir, {
        "mode": mode, "target_lambda": target_lam,
        "achieved_lambda": round(sign * max_achieved, 4),
        "plateau": plateau_stopped, "seed": seed,
        "episodes_done": n_episodes, "n_episodes": n_episodes,
        "final_win_rate": round(sum(list(win_window)[-50:]) / max(1, min(50, len(win_window))), 4),
        "best_episode": best_ep, "best_lambda": round(best_lam, 4),
        "best_score": round(best_score, 2),
        "timestamp": datetime.now().isoformat(),
    })
    print(f"    Saved {mode} target={target_lam:+.2f} seed={seed}  achieved={sign*max_achieved:+.2f}")


def train_morl(w, seed, n_episodes, output_dir, warm_start_path=WARM_START_PATH):
    """MORL entropy-scalarization baseline, warm-started from base."""
    set_seeds(seed)
    cell_dir = os.path.join(output_dir, "morl", f"w{lambda_to_str(w)}", f"seed_{seed}")
    os.makedirs(cell_dir, exist_ok=True)
    final_path = os.path.join(cell_dir, "model.pth")
    if os.path.exists(final_path):
        print(f"    [skip] {cell_dir}")
        return

    env = SharksAndMinnows(**ENV_KWARGS)
    agent = build_agent(warm_start=bool(warm_start_path))
    if warm_start_path and os.path.exists(warm_start_path):
        print(f"    [warm-start] {warm_start_path}")

    fields = ["episode", "w", "seed", "win", "ep_reward", "terminal_reward",
              "policy_entropy", "steps", "win_rate_window"]
    csv_file, writer = make_log_writer(cell_dir, fields)

    win_window = deque(maxlen=100)
    reward_window = deque(maxlen=100)
    best_score = float('-inf')
    best_ep = 0

    for ep in range(n_episodes):
        win, ep_r, term_r, _, ent, steps, _ = run_episode(
            env, agent, 0.0, None, False, morl_w=w
        )
        win_window.append(int(win))
        reward_window.append(ep_r)
        wr = sum(win_window) / len(win_window)

        writer.writerow({
            "episode": ep, "w": w, "seed": seed, "win": int(win),
            "ep_reward": round(ep_r, 2), "terminal_reward": round(term_r, 2),
            "policy_entropy": round(ent, 4),
            "steps": steps, "win_rate_window": round(wr, 4),
        })
        if ep % LOG_FLUSH_EVERY == 0:
            csv_file.flush()

        if len(reward_window) >= 50:
            cur = sum(reward_window) / len(reward_window)
            if cur > best_score:
                best_score = cur
                best_ep = ep
                agent.save(os.path.join(cell_dir, "best_model.pth"))

        if (ep + 1) % CHECKPOINT_EVERY == 0:
            agent.save(os.path.join(cell_dir, f"checkpoint_ep{ep+1}.pth"))
            print(f"    ep {ep+1:4d}/{n_episodes}  w={w:+.2f}  win={100*wr:.1f}%  H={ent:.3f}")

        if (ep + 1) % META_FLUSH_EVERY == 0:
            write_meta(cell_dir, {
                "mode": "morl", "w": w, "seed": seed,
                "episodes_done": ep + 1, "n_episodes": n_episodes,
                "win_rate_recent": round(wr, 4),
                "best_episode": best_ep, "best_score": round(best_score, 2),
                "timestamp": datetime.now().isoformat(),
            })

    csv_file.close()
    agent.save(final_path)
    write_meta(cell_dir, {
        "mode": "morl", "w": w, "seed": seed,
        "episodes_done": n_episodes, "n_episodes": n_episodes,
        "final_win_rate": round(sum(list(win_window)[-100:]) / max(1, min(100, len(win_window))), 4),
        "best_episode": best_ep, "best_score": round(best_score, 2),
        "timestamp": datetime.now().isoformat(),
    })
    print(f"    Saved morl w={w:+.2f} seed={seed}  best@ep{best_ep}")


# -------- Eval --------

def eval_models(output_dir, eval_episodes=100, eval_trials=3):
    """Eval all saved models against AdaptiveShark with DT-d7 surrogate."""
    import glob
    print("\n=== Adaptive Shark Evaluation (DT-d7, 3 trials) ===")

    model_dirs = []
    for pattern in ['*/lam*/seed_*', '*/w*/seed_*', 'vanilla/seed_*']:
        model_dirs.extend(sorted(glob.glob(os.path.join(output_dir, pattern))))

    results = []
    for md in model_dirs:
        parts = os.path.normpath(md).split(os.sep)
        mode_candidates = [p for p in parts if p in
                           ('vanilla', 'sarl_curric_rand', 'sarl_curric_fixed', 'morl')]
        mode = mode_candidates[0] if mode_candidates else 'unknown'
        lam_parts = [p for p in parts if p.startswith('lam') or p.startswith('w')]
        tag = lam_parts[0] if lam_parts else 'lam0'
        seed = int([p for p in parts if p.startswith('seed_')][0].split('_')[1])

        for model_type in ['best_model.pth', 'model.pth']:
            model_path = os.path.join(md, model_type)
            if not os.path.exists(model_path):
                continue
            model_label = 'best' if 'best' in model_type else 'final'

            agent = PPOAgent(obs_dim=OBS_DIM, action_dim=ACTION_DIM)
            agent.device = torch.device('cpu')
            agent.policy.to(agent.device)
            agent.load(model_path)
            agent.policy.eval()

            trial_wrs, trial_accs = [], []
            for trial in range(eval_trials):
                test_surr = SamDTObserver(max_depth=SURROGATE_MAX_DEPTH)
                adaptive = AdaptiveShark(test_surr, window_size=300, refit_every=100,
                                          min_samples=30, lookahead=5)
                wins = 0
                for ep in range(eval_episodes):
                    env = SharksAndMinnows(**ENV_KWARGS)
                    env.reset()
                    for t in range(env.num_timesteps):
                        env.current_time = t
                        m_obs = env.get_observation()['minnow0']
                        m_act = get_deterministic_action(agent, m_obs)
                        s_act = adaptive.get_action(
                            env.sharks['shark0'], env.minnows['minnow0'],
                            m_obs, env.max_minnow_speed, env.max_shark_speed, env.dt
                        )
                        adaptive.observe(m_obs, m_act)
                        env.step(minnow_action=m_act, shark_action=s_act)
                        if env.check_done():
                            break
                    if env.minnow_status[0] == 1:
                        wins += 1
                trial_wrs.append(wins / eval_episodes)
                trial_accs.append(adaptive.prediction_accuracy if adaptive.is_fitted else 0.0)

            row = {
                'mode': mode, 'model': model_label, 'tag': tag, 'seed': seed,
                'win_rate_mean': round(float(np.mean(trial_wrs)), 4),
                'win_rate_std': round(float(np.std(trial_wrs)), 4),
                'adv_acc_mean': round(float(np.mean(trial_accs)), 4),
                'adv_acc_std': round(float(np.std(trial_accs)), 4),
            }
            results.append(row)
            print(f"  {mode}/{tag}/seed_{seed} ({model_label}): "
                  f"wr={row['win_rate_mean']:.3f}+/-{row['win_rate_std']:.3f}  "
                  f"acc={row['adv_acc_mean']:.3f}", flush=True)

    if results:
        out_csv = os.path.join(output_dir, "eval_results.csv")
        with open(out_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=results[0].keys())
            w.writeheader()
            w.writerows(results)
        print(f"\nSaved {len(results)} rows to {out_csv}")
    return results


# -------- Main --------

def main():
    p = argparse.ArgumentParser(description="SaM Final Experiment")
    p.add_argument("--targets", type=float, nargs='+', default=[-0.50, -0.25, 0.25, 0.50],
                   help="SARL curriculum lambda targets")
    p.add_argument("--morl-weights", type=float, nargs='+', default=[-0.50, -0.25, 0.25, 0.50],
                   help="MORL scalarization weights")
    p.add_argument("--seeds", type=int, nargs='+', default=[0, 1, 2])
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--eval-trials", type=int, default=3)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--modes", nargs='+',
                   default=['vanilla', 'sarl_curric_rand', 'morl'],
                   choices=['vanilla', 'sarl_curric_rand', 'sarl_curric_fixed', 'morl'])
    p.add_argument("--warm-start", type=str, default=WARM_START_PATH)
    p.add_argument("--no-warm-start", action="store_true")
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    if args.quick:
        args.targets = [-0.25, 0.25]
        args.morl_weights = [-0.25, 0.25]
        args.seeds = [0]
        args.episodes = 300
        args.eval_episodes = 20
        args.eval_trials = 1

    warm_start = None if args.no_warm_start else args.warm_start
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(_SCRIPT_DIR, "results", f"sam_final_{timestamp}")

    print("=== SaM Final Experiment ===")
    print(f"  Modes:      {args.modes}")
    print(f"  Targets:    {args.targets}")
    print(f"  MORL w:     {args.morl_weights}")
    print(f"  Seeds:      {args.seeds}")
    print(f"  Episodes:   {args.episodes}")
    print(f"  Warm-start: {warm_start or '(none)'}")
    print(f"  Surrogate:  DT-d{SURROGATE_MAX_DEPTH}, atol={ATOL}")
    print(f"  Output:     {output_dir}")
    print()

    t0 = time.time()

    if not args.eval_only:
        if 'vanilla' in args.modes:
            print("=== Vanilla Baseline ===")
            for s in args.seeds:
                print(f"  vanilla seed={s}")
                train_vanilla(s, args.episodes, output_dir, warm_start)

        if 'sarl_curric_rand' in args.modes:
            print("\n=== SARL Curriculum (Randomized Surrogate) ===")
            for tg in args.targets:
                for s in args.seeds:
                    print(f"  rand target={tg:+.2f} seed={s}")
                    train_sarl_curriculum(tg, s, args.episodes, output_dir,
                                          randomize_surr=True, warm_start_path=warm_start)

        if 'sarl_curric_fixed' in args.modes:
            print("\n=== SARL Curriculum (Fixed DT-d7 Surrogate) ===")
            for tg in args.targets:
                for s in args.seeds:
                    print(f"  fixed target={tg:+.2f} seed={s}")
                    train_sarl_curriculum(tg, s, args.episodes, output_dir,
                                          randomize_surr=False, warm_start_path=warm_start)

        if 'morl' in args.modes:
            print("\n=== MORL Entropy Baseline ===")
            for w in args.morl_weights:
                for s in args.seeds:
                    print(f"  morl w={w:+.2f} seed={s}")
                    train_morl(w, s, args.episodes, output_dir, warm_start)

    if not args.train_only:
        eval_models(output_dir, eval_episodes=args.eval_episodes, eval_trials=args.eval_trials)

    elapsed = time.time() - t0
    print(f"\n=== Done in {elapsed/60:.1f} min ===")


if __name__ == "__main__":
    main()
