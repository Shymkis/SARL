"""
Generate several SaM matched-start variants so the most illustrative pairing
can be picked for the dissertation figure.

Reuses the core functions from generate_sam_matched_trajectories.py but loads
the two PPO minnows once and loops over a list of (minnow_y0, shark_y0)
configurations. Outputs a set of PNGs named after the starting pair.

Usage:
    python experiments/benchmarking/preview_sam_matched_variants.py
    python experiments/benchmarking/preview_sam_matched_variants.py --n-rollouts 20
"""

import os
import sys
import argparse

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)

from generate_sam_matched_trajectories import (  # noqa: E402
    BASELINE_MODEL, SAD50_MODEL, ENV_KWARGS,
    load_agent, run_episode, collect_trajectories,
    density_map, plot_panel_top, plot_panel_bottom, set_seeds,
)


# A small sweep of matched starts. Each row is (minnow_y0, shark_y0, tag).
# Picked to cover: aligned east (500,500), shark above (500,700), shark below
# (500,300), minnow low / shark mid (300,500), minnow high / shark mid
# (700,500), and the current dissertation pick (500,420).
DEFAULT_STARTS = [
    # (minnow_y, shark_y, seed_offset, tag)
    # --- Winning SAD configs (extra seeds to probe strategy clarity) ---
    (500, 300, 0, "m500_s300_below"),
    (500, 300, 7, "m500_s300_below_seed7"),
    (500, 300, 19, "m500_s300_below_seed19"),
    (500, 300, 42, "m500_s300_below_seed42"),
    (500, 200, 0, "m500_s200_farBelow"),
    (500, 200, 11, "m500_s200_farBelow_seed11"),
    (500, 200, 31, "m500_s200_farBelow_seed31"),
    (500, 150, 0, "m500_s150_veryFarBelow"),
    (500, 150, 13, "m500_s150_veryFarBelow_seed13"),
    (500, 250, 0, "m500_s250"),
    (500, 250, 9, "m500_s250_seed9"),
    (500, 350, 0, "m500_s350"),
    (500, 350, 5, "m500_s350_seed5"),
    (500, 420, 0, "m500_s420_slightlyBelow"),
    (500, 420, 7, "m500_s420_slightlyBelow_seed7"),
    # --- Different minnow start with shark below ---
    (600, 400, 0, "m600_s400_offset"),
    (600, 300, 0, "m600_s300_offset"),
    (400, 200, 0, "m400_s200"),
    (400, 200, 11, "m400_s200_seed11"),
    (700, 300, 0, "m700_s300_crossed"),
    (700, 300, 15, "m700_s300_crossed_seed15"),
    (700, 400, 0, "m700_s400"),
    # --- Reverse cases (SAD fails; baseline wins) ---
    (500, 700, 0, "m500_s700_above"),
    (500, 800, 0, "m500_s800_farAbove"),
    (500, 850, 0, "m500_s850_veryFarAbove"),
    (300, 700, 0, "m300_s700_crossedReverse"),
    # --- Null / both-fail cases ---
    (500, 500, 0, "m500_s500_aligned"),
    (500, 600, 0, "m500_s600_slightlyAbove"),
    (500, 150, 11, "m500_s150_veryFarBelow_seed11"),
]


def build_figure(
    baseline_agent,
    sad_agent,
    minnow_y: int,
    shark_y: int,
    n_rollouts: int,
    seed: int,
    output: str,
):
    boundary = ENV_KWARGS["boundary_size"]

    # Representative rollout -- stochastic PPO sampling (matches the AAMAS paper's
    # jagged trajectory look; the earlier deterministic-mean version washed out
    # the visible per-step stochasticity).
    set_seeds(seed)
    base_m, base_s, base_out = run_episode(baseline_agent, minnow_y, shark_y, False)
    set_seeds(seed)
    sad_m, sad_s, sad_out = run_episode(sad_agent, minnow_y, shark_y, False)

    # Stochastic rollout pools.
    base_trajs, base_sharks, base_outs = collect_trajectories(
        baseline_agent, minnow_y, shark_y,
        n_rollouts=n_rollouts, base_seed=seed + 100, deterministic=False,
    )
    sad_trajs, sad_sharks, sad_outs = collect_trajectories(
        sad_agent, minnow_y, shark_y,
        n_rollouts=n_rollouts, base_seed=seed + 100, deterministic=False,
    )
    base_goal = 100.0 * np.mean(np.array(base_outs) == 1)
    sad_goal = 100.0 * np.mean(np.array(sad_outs) == 1)
    base_density = density_map(base_trajs, boundary=boundary)
    sad_density = density_map(sad_trajs, boundary=boundary)
    base_shark_density = density_map(base_sharks, boundary=boundary)
    sad_shark_density = density_map(sad_sharks, boundary=boundary)

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    plot_panel_top(
        axes[0, 0], base_m, base_s, base_out,
        title=r"Baseline ($\lambda=0$) -- representative",
        boundary=boundary,
    )
    plot_panel_top(
        axes[0, 1], sad_m, sad_s, sad_out,
        title=r"SAD-RL ($\lambda=-0.5$) -- representative",
        boundary=boundary,
    )
    minnow_start = (0, minnow_y)
    shark_start = (boundary, shark_y)
    plot_panel_bottom(
        axes[1, 0], base_density, boundary=boundary,
        title=(rf"Baseline ($\lambda=0$): {n_rollouts}-rollout density"
               f" (goal {base_goal:.0f}%)"),
        shark_density=base_shark_density,
        minnow_start=minnow_start, shark_start=shark_start,
    )
    plot_panel_bottom(
        axes[1, 1], sad_density, boundary=boundary,
        title=(rf"SAD-RL ($\lambda=-0.5$): {n_rollouts}-rollout density"
               f" (goal {sad_goal:.0f}%)"),
        shark_density=sad_shark_density,
        minnow_start=minnow_start, shark_start=shark_start,
    )
    minnow_patch = mpatches.Patch(color="blue", label="Minnow")
    shark_patch = mpatches.Patch(color="red", label="Shark")
    goal_patch = mpatches.Patch(color="gold", alpha=0.4, label="Goal boundary")
    axes[0, 0].legend(handles=[minnow_patch, shark_patch, goal_patch], loc="upper left")
    axes[1, 0].legend(loc="lower left", fontsize=8)

    fig.suptitle(
        "Matched-start Sharks and Minnows: baseline vs. SAD-RL minnow\n"
        f"(minnow y0={minnow_y}, shark y0={shark_y}, equal-speed pure-pursuit shark)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return base_goal, sad_goal


def main():
    parser = argparse.ArgumentParser(description="SaM matched-start preview sweep.")
    parser.add_argument("--n-rollouts", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str,
                        default=os.path.join("/tmp", "sarl_previews", "sam"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading models...")
    baseline_agent = load_agent(BASELINE_MODEL)
    sad_agent = load_agent(SAD50_MODEL)

    print(f"Writing previews to {args.out_dir}")
    print(f"Starts: {len(DEFAULT_STARTS)}, n_rollouts per panel: {args.n_rollouts}")
    rows = []
    for minnow_y, shark_y, seed_offset, tag in DEFAULT_STARTS:
        fname = os.path.join(args.out_dir, f"sam_matched_{tag}.png")
        this_seed = args.seed + seed_offset
        print(f"  [{tag}] minnow_y={minnow_y} shark_y={shark_y} seed={this_seed}")
        base_goal, sad_goal = build_figure(
            baseline_agent, sad_agent, minnow_y, shark_y,
            n_rollouts=args.n_rollouts, seed=this_seed, output=fname,
        )
        print(f"    baseline goal {base_goal:.0f}%, SAD goal {sad_goal:.0f}%")
        rows.append((tag, minnow_y, shark_y, base_goal, sad_goal, fname))

    print("\nSummary (tag, m_y, s_y, baseline goal %, SAD goal %, file):")
    for r in rows:
        print("  " + "\t".join(str(x) for x in r))


if __name__ == "__main__":
    main()
