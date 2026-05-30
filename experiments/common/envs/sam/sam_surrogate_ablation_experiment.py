"""
Surrogate-family cross-ablation for SharksAndMinnows (SaM).

Mirrors experiments/common/envs/gridworld/surrogate_ablation_experiment.py adapted for:
  - Continuous 2D action space (PPO agent, not DQN)
  - AdaptiveShark adversary during EVAL (pure-pursuit heuristic during TRAINING)
  - Train surrogate : used only for reward shaping (fidelity term in SARL reward)
  - Test surrogate  : used as the AdaptiveShark's internal model during eval.
                      The shark predicts the minnow's direction and intercepts
                      the predicted trajectory, just as AGW's AdaptiveAdversary
                      places obstacles along the agent's predicted path.

SARL reward (terminal step only, mirroring GridWorld):
    r_SARL = (perf_reward + lambda * fidelity) * remaining_time
where perf_reward = minnow_status ∈ {-1, +1},
      fidelity    = accuracy(train_observer on episode examples, atol=0.5).
Intermediate timesteps use the proximity-to-goal shaping reward.

Metrics recorded per (train_surrogate, test_surrogate, lambda, trial):
  win_rate  — fraction of eval episodes where minnow reached the boundary
  adv_acc   — AdaptiveShark's prediction accuracy (surrogate on rolling window)

Usage
-----
Quick smoke test (~30 s):
    python sam_surrogate_ablation_experiment.py --quick

Full overnight run:
    python sam_surrogate_ablation_experiment.py

Train only:
    python sam_surrogate_ablation_experiment.py --train-only --output-dir results/sam_ablation/run_XYZ

Eval only (requires previously trained models):
    python sam_surrogate_ablation_experiment.py --eval-only --models-dir results/sam_ablation/run_XYZ

Subset:
    python sam_surrogate_ablation_experiment.py \\
        --surrogate-keys dt_d2 bc --lambda-values -1.0 1.0 \\
        --train-episodes 50 --test-trials 2 --test-episodes 5
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
SAM_DIR   = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.join(SAM_DIR, "..", "..")
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SAM_DIR)

from Sharks_Minnows_RL import SharksAndMinnows
from models.ppo_agent import PPOAgent
from surrogates.surrogate_observer import (
    AdaptiveShark,
    SamBCObserver,
    SamSurrogateObserver,
    get_sam_ablation_observers,
    make_fresh_observer,
)

# ---------------------------------------------------------------------------
# Constants / defaults
# ---------------------------------------------------------------------------
OBS_DIM    = 12
ACTION_DIM = 2
ATOL       = 0.5   # tolerance for "accurate" prediction

# Environment parameters: equal-speed agents, standard boundary/duration.
# sim_duration=200 s, dt=0.1 → 2000 max timesteps.
# Minnow at speed 10 crosses boundary_size=1000 in ~1000 steps (100 s).
ENV_KWARGS = dict(
    max_minnow_speed=10,
    max_shark_speed=10,
    boundary_size=1000,
    sim_duration=200,
    surr_weight=0.0,   # we compute SARL rewards ourselves
)

SURROGATE_ORDER = ["dt_d2", "dt_d4", "dt_d8", "rf_t10_d4", "lr", "bc"]
LAMBDA_VALUES   = [-1.0, 0.0, 1.0]
CHECKPOINT_EVERY = 50   # save model every N training episodes


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def lambda_to_str(lam: float) -> str:
    sign = "m" if lam < 0 else "p"
    return f"{sign}{abs(lam):.1f}".replace(".", "_")


def model_dir_name(surrogate_key: str, lam: float) -> str:
    return f"train_{surrogate_key}_lam{lambda_to_str(lam)}"


def get_deterministic_action(agent: PPOAgent, obs: np.ndarray) -> np.ndarray:
    """Return the actor's mean action (no sampling noise) for evaluation."""
    with torch.no_grad():
        return agent.policy.actor(torch.FloatTensor(obs)).numpy()


# ---------------------------------------------------------------------------
# Training episode
# ---------------------------------------------------------------------------

def run_train_episode(env: SharksAndMinnows,
                      agent: PPOAgent,
                      train_observer: SamSurrogateObserver,
                      lambda_val: float):
    """
    Run one training episode with a SARL reward.
    Shark uses pure-pursuit (no adaptive adversary during training).

    Returns
    -------
    win      : bool   — minnow reached right boundary
    fidelity : float  — train_observer accuracy at episode end (0 if lambda=0)
    """
    env.reset()
    episode_examples = []
    fidelity = 0.0

    for t in range(env.num_timesteps):
        env.current_time = t
        obs_dict = env.get_observation()
        obs = obs_dict["minnow0"]

        # Stochastic PPO action (exploration during training)
        action = agent.select_action(obs)
        episode_examples.append((obs.copy(), action.copy()))

        # Shark uses pure-pursuit (default, no shark_action passed)
        _, next_obs_dict = env.step(minnow_action=action)
        next_obs = next_obs_dict["minnow0"]
        done = env.check_done()

        # --- SARL reward ---
        if done:
            remaining = env.num_timesteps - t
            perf = float(env.minnow_status[0])   # +1 win, -1 caught

            if lambda_val != 0.0 and len(episode_examples) >= 20:
                train_observer.fit(episode_examples)
                fidelity = train_observer.accuracy(episode_examples, atol=ATOL)
                overall = perf + lambda_val * fidelity
            else:
                overall = perf

            reward = overall * remaining
        else:
            # Intermediate: x-progress reward
            prox = env.minnows["minnow0"].x / env.boundary_size
            reward = 2.0 * prox - 1.0

        agent.store((obs, action, reward, next_obs, done))
        if done:
            break

    agent.update()  # PPO update after full episode rollout
    win = bool(env.minnow_status[0] == 1)
    return win, fidelity


# ---------------------------------------------------------------------------
# Evaluation episode (with AdaptiveShark)
# ---------------------------------------------------------------------------

def run_eval_episode(env: SharksAndMinnows,
                     agent: PPOAgent,
                     adaptive_shark: AdaptiveShark):
    """
    Run one evaluation episode with a frozen deterministic minnow policy and
    an AdaptiveShark adversary.

    The shark uses its surrogate (trained on past data within this trial) to
    predict the minnow's direction and intercept the predicted trajectory.
    After each step the shark observes the actual (obs, action) and updates its
    surrogate for the next timestep.

    Returns
    -------
    win              : bool
    episode_examples : list of (obs, action) pairs (for external fidelity calc)
    """
    env.reset()
    episode_examples = []

    for t in range(env.num_timesteps):
        env.current_time = t
        obs_dict = env.get_observation()
        minnow_obs = obs_dict["minnow0"]

        # Deterministic minnow policy
        minnow_action = get_deterministic_action(agent, minnow_obs)

        # Adaptive shark computes its interception action based on surrogate
        shark_action = adaptive_shark.get_action(
            shark_obj        = env.sharks["shark0"],
            minnow_obj       = env.minnows["minnow0"],
            minnow_obs       = minnow_obs,
            max_minnow_speed = env.max_minnow_speed,
            max_shark_speed  = env.max_shark_speed,
            dt               = env.dt,
        )

        env.step(minnow_action=minnow_action, shark_action=shark_action)

        # Observe AFTER acting so the surrogate is updated for the next step
        adaptive_shark.observe(minnow_obs, minnow_action)
        episode_examples.append((minnow_obs.copy(), minnow_action.copy()))

        if env.check_done():
            break

    win = bool(env.minnow_status[0] == 1)
    return win, episode_examples


# ---------------------------------------------------------------------------
# Phase 1: Training
# ---------------------------------------------------------------------------

def phase1_train(args, observers: dict, output_dir: str):
    n_pairs = len(args.surrogate_keys) * len(args.lambda_values)
    print(f"\n{'='*60}")
    print(f"PHASE 1: Training  ({n_pairs} pairs × {args.train_episodes} episodes)")
    print(f"Output : {output_dir}")
    print(f"{'='*60}\n")

    for lam in args.lambda_values:
        for surr_key in args.surrogate_keys:
            run_dir = os.path.join(output_dir, model_dir_name(surr_key, lam))
            os.makedirs(run_dir, exist_ok=True)

            final_model = os.path.join(run_dir, "model.pth")
            if os.path.exists(final_model) and not args.retrain:
                print(f"  SKIP (model exists): {model_dir_name(surr_key, lam)}")
                continue

            print(f"\n--- surr={surr_key}  lam={lam:+.1f} ---")
            env         = SharksAndMinnows(**ENV_KWARGS)
            agent       = PPOAgent(obs_dim=OBS_DIM, action_dim=ACTION_DIM)
            train_obs   = make_fresh_observer(observers[surr_key])
            wins, fids  = [], []
            t0          = time.time()

            for ep in range(args.train_episodes):
                win, fid = run_train_episode(env, agent, train_obs, lam)
                wins.append(int(win))
                if fid > 0:
                    fids.append(fid)

                if (ep + 1) % 10 == 0:
                    wr   = np.mean(wins[-50:]) if len(wins) >= 50 else np.mean(wins)
                    f    = np.mean(fids[-50:]) if fids else 0.0
                    print(f"  ep {ep+1:4d}/{args.train_episodes}  "
                          f"win={wr:.2f}  fid={f:.3f}  "
                          f"t={time.time()-t0:.0f}s")

                if (ep + 1) % CHECKPOINT_EVERY == 0:
                    agent.save(os.path.join(run_dir, f"model_ep{ep+1}.pth"))

            agent.save(final_model)
            meta = {
                "surrogate_key":    surr_key,
                "lambda":           lam,
                "train_episodes":   args.train_episodes,
                "final_win_rate":   float(np.mean(wins)),
                "final_fidelity":   float(np.mean(fids)) if fids else 0.0,
                "env_kwargs":       ENV_KWARGS,
                "seed":             args.seed,
                "timestamp":        datetime.now().isoformat(),
            }
            with open(os.path.join(run_dir, "metadata.json"), "w") as f:
                json.dump(meta, f, indent=2)

            print(f"  Saved {final_model}  "
                  f"win={meta['final_win_rate']:.3f}  "
                  f"fid={meta['final_fidelity']:.3f}")

    print("\nPhase 1 complete.\n")


# ---------------------------------------------------------------------------
# Phase 2: Evaluation
# ---------------------------------------------------------------------------

def phase2_eval(args, observers: dict, models_dir: str, eval_root: str):
    """
    Cross-evaluate every trained model against every test surrogate.

    For each (train_surrogate, lambda, test_surrogate):
      - Load frozen PPO model.
      - Run args.test_trials trials.  Each trial:
          * Create a fresh AdaptiveShark with the test surrogate.
          * Run args.test_episodes episodes; the shark accumulates a rolling
            window of (obs, action) pairs across ALL episodes in the trial,
            refitting its surrogate every refit_every steps.
          * Record win_rate and shark prediction accuracy at trial end.
    """
    print(f"\n{'='*60}")
    print(f"PHASE 2: Evaluation")
    print(f"  Train surrogates : {args.surrogate_keys}")
    print(f"  Test surrogates  : {args.test_surrogate_keys}")
    print(f"  Lambdas          : {args.lambda_values}")
    print(f"  Trials × episodes: {args.test_trials} × {args.test_episodes}")
    print(f"{'='*60}\n")

    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    eval_dir = os.path.join(eval_root, f"eval_{ts}")
    os.makedirs(eval_dir, exist_ok=True)

    raw_path  = os.path.join(eval_dir, "ablation_results.csv")
    summ_path = os.path.join(eval_dir, "ablation_summary.csv")

    raw_fields  = ["train_surrogate", "test_surrogate", "lambda",
                   "trial", "win_rate", "adv_acc"]
    summ_fields = ["train_surrogate", "test_surrogate", "lambda", "n_trials",
                   "win_rate_mean", "win_rate_std", "adv_acc_mean", "adv_acc_std"]

    raw_rows  = []
    summ_rows = []
    env = SharksAndMinnows(**ENV_KWARGS)

    for lam in args.lambda_values:
        for surr_key in args.surrogate_keys:
            run_dir    = os.path.join(models_dir, model_dir_name(surr_key, lam))
            model_path = os.path.join(run_dir, "model.pth")

            if not os.path.exists(model_path):
                print(f"  SKIP (no model): {model_dir_name(surr_key, lam)}")
                continue

            agent = PPOAgent(obs_dim=OBS_DIM, action_dim=ACTION_DIM)
            agent.load(model_path)
            agent.policy.eval()

            for test_key in args.test_surrogate_keys:
                trial_wins = []
                trial_accs = []

                for trial in range(args.test_trials):
                    # Fresh AdaptiveShark per trial (clean rolling window)
                    # BC requires many torch epochs per fit → refit less
                    # frequently so the online loop stays tractable.
                    obs_ref  = observers[test_key]
                    refit_ev = 500 if isinstance(obs_ref, SamBCObserver) else 100
                    shark = AdaptiveShark(
                        observer    = make_fresh_observer(obs_ref),
                        window_size = 300,
                        refit_every = refit_ev,
                        min_samples = 30,
                        lookahead   = 5,
                    )

                    ep_wins = []
                    for _ in range(args.test_episodes):
                        win, _ = run_eval_episode(env, agent, shark)
                        ep_wins.append(int(win))

                    win_rate = float(np.mean(ep_wins))
                    adv_acc  = shark.prediction_accuracy

                    trial_wins.append(win_rate)
                    trial_accs.append(adv_acc)

                    raw_rows.append({
                        "train_surrogate": surr_key,
                        "test_surrogate":  test_key,
                        "lambda":          lam,
                        "trial":           trial,
                        "win_rate":        win_rate,
                        "adv_acc":         adv_acc,
                    })

                summ_rows.append({
                    "train_surrogate": surr_key,
                    "test_surrogate":  test_key,
                    "lambda":          lam,
                    "n_trials":        args.test_trials,
                    "win_rate_mean":   float(np.mean(trial_wins)),
                    "win_rate_std":    float(np.std(trial_wins)),
                    "adv_acc_mean":    float(np.mean(trial_accs)),
                    "adv_acc_std":     float(np.std(trial_accs)),
                })

                print(f"  train={surr_key:12s}  test={test_key:12s}  "
                      f"lam={lam:+.1f}  "
                      f"win={np.mean(trial_wins):.3f}  "
                      f"acc={np.mean(trial_accs):.3f}")

    # Write CSVs
    with open(raw_path,  "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=raw_fields);  w.writeheader(); w.writerows(raw_rows)
    with open(summ_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summ_fields); w.writeheader(); w.writerows(summ_rows)

    print(f"\nResults written to {eval_dir}")
    _make_heatmaps(summ_rows, eval_dir, args.test_surrogate_keys, args.lambda_values)
    return eval_dir


# ---------------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------------

def _make_heatmaps(summ_rows: list, out_dir: str,
                   col_order: list, lambdas: list):
    row_order  = [s for s in SURROGATE_ORDER
                  if any(r["train_surrogate"] == s for r in summ_rows)]
    col_labels = [s.replace("rf_t10_d4", "rf").replace("_", "-") for s in col_order]
    row_labels = [s.replace("rf_t10_d4", "rf").replace("_", "-") for s in row_order]
    lookup     = {(r["train_surrogate"], r["test_surrogate"], r["lambda"]): r
                  for r in summ_rows}

    for lam in lambdas:
        lam_str = lambda_to_str(lam)
        for metric, field, cmap, title_sfx in [
            ("win_rate", "win_rate_mean", "RdYlGn",   "Win Rate"),
            ("adv_acc",  "adv_acc_mean",  "RdYlGn_r", "Adversary Accuracy"),
        ]:
            mat = np.full((len(row_order), len(col_order)), np.nan)
            for i, ts in enumerate(row_order):
                for j, tk in enumerate(col_order):
                    key = (ts, tk, lam)
                    if key in lookup:
                        mat[i, j] = lookup[key][field]

            fig, ax = plt.subplots(figsize=(max(7, len(col_order) * 1.2),
                                            max(5, len(row_order))))
            im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
            plt.colorbar(im, ax=ax)
            ax.set_xticks(range(len(col_order)))
            ax.set_yticks(range(len(row_order)))
            ax.set_xticklabels(col_labels, rotation=40, ha="right", fontsize=9)
            ax.set_yticklabels(row_labels, fontsize=9)
            ax.set_xlabel("Test Surrogate (AdaptiveShark)", fontsize=10)
            ax.set_ylabel("Train Surrogate (reward shaping)", fontsize=10)
            ax.set_title(f"SaM  $\\lambda={lam:+.1f}$ — {title_sfx}", fontsize=11)
            for i in range(len(row_order)):
                for j in range(len(col_order)):
                    val = mat[i, j]
                    if not np.isnan(val):
                        color = "black" if 0.25 < val < 0.75 else "white"
                        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                                fontsize=8, color=color, fontweight="bold")
            plt.tight_layout()
            fname = f"heatmap_{metric}_lam{lam_str}.png"
            fig.savefig(os.path.join(out_dir, fname), dpi=150)
            plt.close(fig)
            print(f"  Saved: {fname}")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="SaM surrogate-family ablation")
    p.add_argument("--quick", action="store_true",
                   help="Smoke test: 5 train ep, 1 trial, 3 eval ep")
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--eval-only",  action="store_true")
    p.add_argument("--retrain",    action="store_true",
                   help="Re-train even if model.pth already exists")
    p.add_argument("--output-dir", default=None,
                   help="Root output dir for trained models")
    p.add_argument("--models-dir", default=None,
                   help="For --eval-only: root dir with trained model subdirs")
    p.add_argument("--surrogate-keys",      nargs="+", default=SURROGATE_ORDER)
    p.add_argument("--test-surrogate-keys", nargs="+", default=None,
                   help="Test surrogates (defaults to --surrogate-keys)")
    p.add_argument("--lambda-values",  nargs="+", type=float, default=LAMBDA_VALUES)
    p.add_argument("--train-episodes", type=int, default=250)
    p.add_argument("--test-trials",    type=int, default=10)
    p.add_argument("--test-episodes",  type=int, default=20)
    p.add_argument("--seed",           type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.quick:
        args.train_episodes = 5
        args.test_trials    = 1
        args.test_episodes  = 3

    if args.test_surrogate_keys is None:
        args.test_surrogate_keys = list(args.surrogate_keys)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_dir = os.path.join(SAM_DIR, "results", "sam_ablation", f"run_{ts}")

    if args.eval_only:
        if args.models_dir is None:
            raise ValueError("--eval-only requires --models-dir")
        models_dir = args.models_dir
        eval_root  = args.models_dir
    else:
        output_dir = args.output_dir or default_dir
        os.makedirs(output_dir, exist_ok=True)
        models_dir = output_dir
        eval_root  = output_dir

    observers = get_sam_ablation_observers()

    if not args.eval_only:
        phase1_train(args, observers, models_dir)

    if not args.train_only:
        phase2_eval(args, observers, models_dir, eval_root)

    print("\nAll done.")


if __name__ == "__main__":
    main()
