"""
Sweep SARL lambda in AGW at a fixed matched goal cell, covering both SAD
(negative lambda) and SAT (positive lambda) sides. All six SARL models use
the same DT-d4 training surrogate and seed_0 from the ch6_audit sweep so
architecture and data are controlled; only lambda varies.

Usage:
    python experiments/benchmarking/preview_agw_lambda_range.py
    python experiments/benchmarking/preview_agw_lambda_range.py --n-rollouts 100
"""

import os
import sys
import argparse

import matplotlib.pyplot as plt
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", ".."))
sys.path.insert(0, _SCRIPT_DIR)

import generate_agw_entropy_trajectories as gen  # noqa: E402


AUDIT_DIR = os.path.join(
    _REPO_ROOT, "experiments", "benchmarking", "results",
    "ch6_audit_20260415_003551",
)

# Signed lambda -> tag on disk (lamm = lam-minus, lamp = lam-plus).
LAMBDA_TAGS = [
    (-0.75, "lamm0_75"),
    (-0.50, "lamm0_50"),
    (-0.25, "lamm0_25"),
    ( 0.00, "lamp0_00"),
    (+0.25, "lamp0_25"),
    (+0.50, "lamp0_50"),
    (+0.75, "lamp0_75"),
]

DEFAULT_CONFIGS = [
    # (goal_row, goal_col, tag)
    (9, 9, "goal9_9"),
    (7, 7, "goal7_7"),
    (5, 9, "goal5_9"),
    (9, 5, "goal9_5"),
]


def model_path_for(lam_tag):
    return os.path.join(AUDIT_DIR, lam_tag, "surr_dt_d4", "seed_0", "model.pth")


def build_figure(sarl_agents, goal, rep_seed, n_rollouts, seed_block_start, output):
    n = len(sarl_agents)
    fig, axes = plt.subplots(2, n, figsize=(4.0 * n, 9))

    rollout_seeds = list(range(seed_block_start, seed_block_start + n_rollouts))

    for i, (lam, agent) in enumerate(sarl_agents):
        paths, obs_lists, acts, outs = gen.collect_many(
            agent, rollout_seeds, epsilon=0.0, fixed_goal=goal,
        )
        H = gen.action_entropy(acts)
        goal_pct = 100.0 * float(np.mean(outs))

        gen.set_seeds(rep_seed)
        rep_path, rep_obs, _, rep_reached = gen.rollout(
            agent, env_seed=rep_seed, epsilon=0.0, fixed_goal=goal,
        )

        label = f"$\\lambda = {lam:+.2f}$" if lam != 0 else "Baseline"
        gen.plot_trajectory_panel(
            axes[0, i], rep_path, rep_obs, goal,
            title=f"{label} -- {'goal' if rep_reached else 'no goal'}",
        )
        gen.plot_heatmap_panel(
            axes[1, i], paths, goal,
            title=f"{label}: H={H:.2f}, goal {goal_pct:.0f}% ({n_rollouts} rollouts)",
            obstacle_lists=obs_lists,
        )
        print(f"    lambda={lam:+.2f}: H={H:.2f}, goal {goal_pct:.0f}%")

    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle(
        "AGW SARL lambda sweep (matched goal and adversary seed stream)\n"
        f"(10x10 grid, goal at {goal}; blue = agent density, red dots = "
        "adversary-block frequency)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="AGW SARL lambda-range sweep.")
    parser.add_argument("--n-rollouts", type=int, default=100)
    parser.add_argument("--rep-seed", type=int, default=17)
    parser.add_argument("--out-dir", type=str,
                        default=os.path.join("/tmp", "sarl_previews", "agw_lambda"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading SARL agents across lambda...")
    agents = []
    for lam, tag in LAMBDA_TAGS:
        p = model_path_for(tag)
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing model for lambda={lam}: {p}")
        agents.append((lam, gen.load_dqn(p)))
        print(f"  loaded lambda={lam:+.2f}")

    for i, (gr, gc, tag) in enumerate(DEFAULT_CONFIGS):
        fname = os.path.join(args.out_dir, f"agw_lambda_{tag}.png")
        seed_block = 2000 + i * args.n_rollouts * 2
        print(f"\n[{tag}] goal=({gr},{gc})")
        build_figure(
            agents, (gr, gc), rep_seed=args.rep_seed,
            n_rollouts=args.n_rollouts, seed_block_start=seed_block,
            output=fname,
        )
        print(f"  saved {fname}")


if __name__ == "__main__":
    main()
