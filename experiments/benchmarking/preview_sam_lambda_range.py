"""
Sweep SAD-RL lambda at a fixed matched SaM starting configuration so the full
behavioural range (baseline -> SAD-25 -> SAD-50 -> SAD-75) can be compared
side-by-side with identical shark behaviour.

Models come from the AAMAS-era checkpoints under experiments/common/envs/sam; only
the SAD side of the lambda axis is available (the paper used a single-sign
convention lambda in [0,1], mapped here to signed lambda in [-1, 0]).

Usage:
    python experiments/benchmarking/preview_sam_lambda_range.py
    python experiments/benchmarking/preview_sam_lambda_range.py --n-rollouts 40
"""

import os
import sys
import argparse

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", ".."))
_SAM_DIR = os.path.join(_REPO_ROOT, "envs", "SharksAndMinnows")
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, _SAM_DIR)

from generate_sam_matched_trajectories import (  # noqa: E402
    ENV_KWARGS, load_agent, run_episode,
    collect_trajectories, density_map,
    plot_panel_top, plot_panel_bottom, set_seeds,
)


MINNOW_DIR = os.path.join(_SAM_DIR, "models", "saved", "minnow")

# Signed lambda -> model path. Signed convention is the dissertation standard:
# negative lambda = SAD. The on-disk SAD_N suffix is the single-sign paper
# weight, so SAD_50 corresponds to signed -0.50.
LAMBDA_MODELS = [
    ( 0.00, os.path.join(MINNOW_DIR, "minnow_v_equal_shark_best.pth")),
    (-0.25, os.path.join(MINNOW_DIR, "minnow_v_equal_shark_SAD_25_overnight_best.pth")),
    (-0.50, os.path.join(MINNOW_DIR, "minnow_v_equal_shark_SAD_50_overnight_best.pth")),
    (-0.75, os.path.join(MINNOW_DIR, "minnow_v_equal_shark_SAD_75_overnight_best.pth")),
]

# Short list of matched starts to build per-start figures over the full lambda
# range. Each row is (minnow_y, shark_y, tag).
DEFAULT_STARTS = [
    (500, 300, "m500_s300_below"),
    (500, 420, "m500_s420_slightlyBelow"),
    (500, 200, "m500_s200_farBelow"),
    (500, 500, "m500_s500_aligned"),
    (500, 700, "m500_s700_above"),
]


def build_figure(agents_by_lambda, minnow_y, shark_y, n_rollouts, seed, output):
    boundary = ENV_KWARGS["boundary_size"]
    n = len(agents_by_lambda)
    fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 9))

    for i, (lam, agent) in enumerate(agents_by_lambda):
        # Representative stochastic rollout (jagged).
        set_seeds(seed)
        m_rep, s_rep, out_rep = run_episode(agent, minnow_y, shark_y, deterministic=False)
        m_trajs, s_trajs, outs = collect_trajectories(
            agent, minnow_y, shark_y,
            n_rollouts=n_rollouts, base_seed=seed + 100, deterministic=False,
        )
        goal_pct = 100.0 * float(np.mean(np.array(outs) == 1))
        m_density = density_map(m_trajs, boundary=boundary)
        s_density = density_map(s_trajs, boundary=boundary)

        label = f"$\\lambda = {lam:+.2f}$" if lam != 0 else "Baseline ($\\lambda = 0$)"
        plot_panel_top(
            axes[0, i], m_rep, s_rep, out_rep,
            title=f"{label} -- representative", boundary=boundary,
        )
        plot_panel_bottom(
            axes[1, i], m_density, boundary=boundary,
            title=f"{label}: goal {goal_pct:.0f}% ({n_rollouts} rollouts)",
            shark_density=s_density,
            minnow_start=(0, minnow_y),
            shark_start=(boundary, shark_y),
        )
        print(f"    lambda={lam:+.2f}: goal {goal_pct:.0f}%")

    minnow_patch = mpatches.Patch(color="blue", label="Minnow")
    shark_patch = mpatches.Patch(color="red", label="Shark")
    goal_patch = mpatches.Patch(color="gold", alpha=0.4, label="Goal boundary")
    axes[0, 0].legend(handles=[minnow_patch, shark_patch, goal_patch], loc="upper left")
    axes[1, 0].legend(loc="lower left", fontsize=8)

    fig.suptitle(
        "SaM lambda sweep (matched start): baseline -> SAD-25 -> SAD-50 -> SAD-75\n"
        f"(minnow y0={minnow_y}, shark y0={shark_y}; blue = minnow density, "
        "red = shark density)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="SaM lambda-range preview sweep.")
    parser.add_argument("--n-rollouts", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str,
                        default=os.path.join("/tmp", "sarl_previews", "sam_lambda"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading SaM models across lambda...")
    agents = []
    for lam, path in LAMBDA_MODELS:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing model for lambda={lam}: {path}")
        agents.append((lam, load_agent(path)))
        print(f"  loaded lambda={lam:+.2f}")

    for minnow_y, shark_y, tag in DEFAULT_STARTS:
        fname = os.path.join(args.out_dir, f"sam_lambda_{tag}.png")
        print(f"\n[{tag}] minnow_y={minnow_y} shark_y={shark_y}")
        build_figure(
            agents, minnow_y, shark_y,
            n_rollouts=args.n_rollouts, seed=args.seed, output=fname,
        )
        print(f"  saved {fname}")


if __name__ == "__main__":
    main()
