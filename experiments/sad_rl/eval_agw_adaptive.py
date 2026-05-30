"""
Chapter 2: Adaptive Adversary Evaluation — Goal Rate Degradation Curves.

The central dissertation claim: a SARL SAD-trained agent maintains higher
task performance for longer than vanilla DQN or RARL when repeatedly tested
against the same adaptive adversary that is actively trying to model it.

Protocol:
    1. Freeze each trained policy (epsilon=0, no gradient updates).
    2. Run 200 evaluation episodes per condition per seed against a fresh
       AdaptiveAdversary that starts with no prior knowledge.
    3. The adversary observes (obs, action) pairs each step and refits its
       internal DT-d4 surrogate every 5 episodes.
    4. As the adversary's model improves, it places obstacles on the agent's
       predicted path more accurately — degrading the agent's goal rate.
    5. An external DT-d4 surrogate (refitted every 10 eps) independently
       measures surrogate accuracy as a modelability proxy.

Conditions evaluated (seeds 0, 1, 2 per condition):
    vanilla       — no adversary during training, no surrogate shaping
    sarl_lam0     — heuristic adversary during training, lam=0 (no shaping)
    sarl_lam_m25  — heuristic adversary + SAD shaping at lam=-0.25, dt_d4
    sarl_lam_m50  — heuristic adversary + SAD shaping at lam=-0.50, dt_d4
    rarl          — learned adversary (adv_act_prob=0.15), no surrogate shaping

Usage:
    python experiments/sad_rl/eval_agw_adaptive.py
    python experiments/sad_rl/eval_agw_adaptive.py --episodes 200 --seeds 0 1 2
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..'))
_GRID_WORLD_DIR = os.path.join(_REPO_ROOT, 'experiments', 'common', 'envs', 'gridworld')
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, _GRID_WORLD_DIR)

from experiments.common.agents.dqn import DQNAgent
from Grid_World import AdversarialGridWorld, AdaptiveAdversary
from surrogates.surrogate_observer import DTObserver, obs_to_dict, make_example

# ---------------------------------------------------------------------------
# Model registry — canonical trained policies for this comparison
# ---------------------------------------------------------------------------

def _multiseed_path(lam_dir, surr, seed):
    """Path to a model from the phase-1 multiseed AGW runs."""
    # Try the runs in order: 004828 has all 6 surrogates for lam=-0.25/-0.50,
    # 001135 has dt_d2/dt_d4 for lam=0/+0.25/+0.50/-0.25/-0.50.
    for run in ['multiseed_20260331_004828', 'multiseed_20260331_001135',
                'multiseed_20260331_231704']:
        p = os.path.join(_REPO_ROOT, 'experiments', 'benchmarking', 'results',
                         run, lam_dir, f'surr_{surr}', f'seed_{seed}', 'model.pth')
        if os.path.exists(p):
            return p
    return None


def _rarl_path(seed):
    return os.path.join(_REPO_ROOT, 'experiments', 'sad_rl', 'results',
                        'rarl_20260401_012523', 'rarl', f'seed_{seed}', 'protagonist.pth')


def _vanilla_path(seed):
    return os.path.join(_REPO_ROOT, 'experiments', 'sad_rl', 'results',
                        'rarl_20260401_012523', 'vanilla', f'seed_{seed}', 'model.pth')


# Condition definitions: (label, model_path_fn)
# model_path_fn takes seed -> str path
CONDITIONS = [
    ("vanilla",      _vanilla_path),
    ("sarl_lam0",    lambda s: _multiseed_path('lamp0_00', 'dt_d4', s)),
    ("sarl_lam_m25", lambda s: _multiseed_path('lamm0_25', 'dt_d4', s)),
    ("sarl_lam_m50", lambda s: _multiseed_path('lamm0_50', 'dt_d4', s)),
    ("rarl",         _rarl_path),
]

# ---------------------------------------------------------------------------
# Eval loop for one (condition, seed)
# ---------------------------------------------------------------------------

def eval_one(
    model_path: str,
    n_episodes: int,
    grid_size: int,
    max_steps: int,
    obstacle_prob: float,
    external_refit_freq: int,
    external_window: int,
) -> list:
    """
    Freeze the policy at model_path and run n_episodes against a fresh
    AdaptiveAdversary. Returns list of per-episode dicts.
    """
    agent = DQNAgent(obs_dim=13, action_dim=4)
    agent.load(model_path)
    agent.freeze()  # epsilon=0, greedy evaluation

    # Fresh adaptive adversary — starts with no knowledge of this policy
    adaptive_adv = AdaptiveAdversary(update_frequency=5)
    env = AdversarialGridWorld(
        grid_size=grid_size,
        max_steps_per_episode=max_steps,
        obstacle_probability=obstacle_prob,
        adversary_mode="adaptive",
        adaptive_adversary=adaptive_adv,
        rendering=False,
    )

    # External DT-d4 surrogate: independent measure of how modelable the agent is
    external_surr = DTObserver(max_depth=4)
    ext_buffer = []  # rolling list of examples

    results = []

    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        steps = 0

        while not done:
            action = agent.select_action(obs, greedy=True)
            ext_buffer.append(make_example(obs, action))
            obs, _, done, info = env.step(action)
            steps += 1

        # Trim external buffer to window
        if len(ext_buffer) > external_window:
            ext_buffer = ext_buffer[-external_window:]

        # Refit external surrogate periodically
        if ep % external_refit_freq == 0 and len(ext_buffer) >= 5:
            external_surr.fit(ext_buffer)

        surr_acc = external_surr.accuracy(ext_buffer) if external_surr.is_fitted() else 0.0
        goal_reached = bool(info.get('goal_reached', False))

        results.append({
            "episode": ep,
            "goal_reached": int(goal_reached),
            "surr_accuracy": round(surr_acc, 4),
            "steps": steps,
        })

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Adaptive adversary eval — degradation curves")
    parser.add_argument("--episodes",    type=int, default=200)
    parser.add_argument("--seeds",       type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument("--grid-size",   type=int, default=10)
    parser.add_argument("--max-steps",   type=int, default=100)
    parser.add_argument("--obstacle-prob", type=float, default=0.15)
    parser.add_argument("--refit-freq",  type=int, default=10,
                        help="External surrogate refit frequency (episodes)")
    parser.add_argument("--window",      type=int, default=500,
                        help="External surrogate rolling window size (steps)")
    parser.add_argument("--output-dir",  type=str,
                        default=os.path.join(_REPO_ROOT, 'experiments', 'sad_rl',
                                             'results', 'adaptive_eval_' +
                                             datetime.now().strftime('%Y%m%d_%H%M%S')))
    parser.add_argument("--curriculum-dir", type=str, default=None,
                        help="Path to a curriculum training output dir; auto-adds all "
                             "lam*/seed_*/model.pth as curriculum_<lam> conditions")
    parser.add_argument("--matched-dir", type=str, default=None,
                        help="Path to a matched-obstacle-prob training output dir "
                             "(Option B results); auto-adds lam*/surr_dt_d4/seed_*/model.pth "
                             "as matched_<lam> conditions")
    parser.add_argument("--audit-dir", type=str, default=None,
                        help="Path to a Ch6 audit training output dir; auto-adds all "
                             "lam*/surr_*/seed_*/model.pth as audit_<lam>_<surr> conditions")
    parser.add_argument("--skip-baselines", action="store_true",
                        help="Skip the hardcoded baseline CONDITIONS (vanilla/sarl/rarl) "
                             "and only eval auto-discovered models")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Build condition list: always start with the baseline CONDITIONS (unless skipped)
    conditions_to_run = [] if args.skip_baselines else list(CONDITIONS)

    # Auto-discover curriculum models (Option C)
    # Supports two layouts:
    #   old: {curriculum_dir}/lam{tag}/seed_{n}/model.pth         (dt_d4 only)
    #   new: {curriculum_dir}/lam{tag}/surr_{key}/seed_{n}/model.pth  (family sweep)
    if args.curriculum_dir and os.path.isdir(args.curriculum_dir):
        for lam_dir in sorted(os.listdir(args.curriculum_dir)):
            lam_path = os.path.join(args.curriculum_dir, lam_dir)
            if not (os.path.isdir(lam_path) and lam_dir.startswith("lam")):
                continue
            surr_subdirs = [d for d in sorted(os.listdir(lam_path))
                            if d.startswith("surr_") and os.path.isdir(os.path.join(lam_path, d))]
            if surr_subdirs:
                for surr_d in surr_subdirs:
                    surr_key = surr_d[len("surr_"):]
                    cond_name = f"curriculum_{lam_dir}_{surr_key}"
                    def _make_fn_new(base, ldir, sdir):
                        return lambda seed: os.path.join(base, ldir, sdir, f"seed_{seed}", "model.pth")
                    conditions_to_run.append((cond_name, _make_fn_new(args.curriculum_dir, lam_dir, surr_d)))
            else:
                cond_name = f"curriculum_{lam_dir}"
                def _make_fn_old(base, ldir):
                    return lambda seed: os.path.join(base, ldir, f"seed_{seed}", "model.pth")
                conditions_to_run.append((cond_name, _make_fn_old(args.curriculum_dir, lam_dir)))
        print(f"  + {sum(1 for n,_ in conditions_to_run if n.startswith('curriculum'))} curriculum conditions from {args.curriculum_dir}")

    # Auto-discover Option B matched-obstacle-prob models
    if args.matched_dir and os.path.isdir(args.matched_dir):
        for lam_dir in sorted(os.listdir(args.matched_dir)):
            lam_path = os.path.join(args.matched_dir, lam_dir, "surr_dt_d4")
            if not os.path.isdir(lam_path):
                continue
            cond_name = f"matched_{lam_dir}"
            def _make_matched_fn(base, ldir):
                return lambda seed: os.path.join(base, ldir, "surr_dt_d4", f"seed_{seed}", "model.pth")
            conditions_to_run.append((cond_name, _make_matched_fn(args.matched_dir, lam_dir)))
        print(f"  + {sum(1 for n,_ in conditions_to_run if n.startswith('matched'))} matched conditions from {args.matched_dir}")

    # Auto-discover Ch6 audit models: lam*/surr_*/seed_*/model.pth
    if args.audit_dir and os.path.isdir(args.audit_dir):
        n_before = len(conditions_to_run)
        for lam_dir in sorted(os.listdir(args.audit_dir)):
            lam_path = os.path.join(args.audit_dir, lam_dir)
            if not (os.path.isdir(lam_path) and lam_dir.startswith("lam")):
                continue
            for surr_d in sorted(os.listdir(lam_path)):
                if not (surr_d.startswith("surr_") and
                        os.path.isdir(os.path.join(lam_path, surr_d))):
                    continue
                surr_key = surr_d[len("surr_"):]
                cond_name = f"audit_{lam_dir}_{surr_key}"
                def _make_audit_fn(base, ldir, sdir):
                    return lambda seed: os.path.join(base, ldir, sdir, f"seed_{seed}", "model.pth")
                conditions_to_run.append((cond_name, _make_audit_fn(args.audit_dir, lam_dir, surr_d)))
        print(f"  + {len(conditions_to_run) - n_before} audit conditions from {args.audit_dir}")

    print("Adaptive adversary evaluation")
    print(f"  episodes/run: {args.episodes}")
    print(f"  seeds:        {args.seeds}")
    print(f"  obstacle_prob:{args.obstacle_prob}")
    print(f"  conditions:   {[n for n,_ in conditions_to_run]}")
    print(f"  output:       {args.output_dir}")
    print()

    # Master log: all episodes across all conditions and seeds
    master_path = os.path.join(args.output_dir, "all_results.csv")
    with open(master_path, 'w', newline='') as f:
        csv.DictWriter(f, fieldnames=["condition", "seed", "episode",
                                      "goal_reached", "surr_accuracy", "steps"]
                       ).writeheader()

    total = len(conditions_to_run) * len(args.seeds)
    run_n = 0

    for cond_name, model_path_fn in conditions_to_run:
        for seed in args.seeds:
            run_n += 1
            model_path = model_path_fn(seed)
            if model_path is None or not os.path.exists(model_path):
                print(f"  [{run_n}/{total}] {cond_name} seed={seed}: SKIP (model not found: {model_path})")
                continue

            print(f"  [{run_n}/{total}] {cond_name} seed={seed} ...", flush=True)
            rows = eval_one(
                model_path=model_path,
                n_episodes=args.episodes,
                grid_size=args.grid_size,
                max_steps=args.max_steps,
                obstacle_prob=args.obstacle_prob,
                external_refit_freq=args.refit_freq,
                external_window=args.window,
            )

            # Per-condition-seed log
            cell_dir = os.path.join(args.output_dir, cond_name, f"seed_{seed}")
            os.makedirs(cell_dir, exist_ok=True)
            cell_path = os.path.join(cell_dir, "eval_log.csv")
            with open(cell_path, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=["episode", "goal_reached",
                                                   "surr_accuracy", "steps"])
                w.writeheader()
                w.writerows(rows)

            # Append to master log
            with open(master_path, 'a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=["condition", "seed", "episode",
                                                   "goal_reached", "surr_accuracy", "steps"])
                for r in rows:
                    w.writerow({"condition": cond_name, "seed": seed, **r})

            # Quick summary
            last50_goal = 100.0 * sum(r['goal_reached'] for r in rows[-50:]) / 50
            first50_goal = 100.0 * sum(r['goal_reached'] for r in rows[:50]) / 50
            last_acc = rows[-1]['surr_accuracy']
            print(f"           first-50 goal={first50_goal:.1f}%  last-50 goal={last50_goal:.1f}%  final_surr_acc={last_acc:.3f}")

        # Save metadata
        meta = {
            "n_episodes": args.episodes,
            "seeds": args.seeds,
            "grid_size": args.grid_size,
            "max_steps": args.max_steps,
            "obstacle_prob": args.obstacle_prob,
            "external_refit_freq": args.refit_freq,
            "external_window": args.window,
            "adaptive_adversary_update_freq": 5,
            "timestamp": datetime.now().isoformat(),
        }
        with open(os.path.join(args.output_dir, "metadata.json"), 'w') as f:
            json.dump(meta, f, indent=2)

    print(f"\nDone. Results in: {args.output_dir}")
    print(f"Master log: {master_path}")


if __name__ == "__main__":
    main()
