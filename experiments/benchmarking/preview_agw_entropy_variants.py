"""
Generate several AGW matched-start variants (different fixed goal cells and
representative rollout seeds) so the most illustrative one can be picked.

Reuses the functions from generate_agw_entropy_trajectories.py and loops over
a short list of goal cells. For each goal cell a fresh epsilon calibration
is run against the vanilla agent -- the calibrated epsilon varies slightly
across goal cells because the action distribution depends on where the goal
sits.

Usage:
    python experiments/benchmarking/preview_agw_entropy_variants.py
    python experiments/benchmarking/preview_agw_entropy_variants.py --n-rollouts 30
"""

import os
import sys
import argparse

import matplotlib.pyplot as plt
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)

import generate_agw_entropy_trajectories as gen  # noqa: E402


# Each row is (goal_row, goal_col, rep_seed, tag).
# Covers several goal cells -- short diagonals (5,5), long diagonals ((7,7),
# (8,8), (9,9)), off-diagonal corners ((3,9), (5,9), (9,3), (9,5)), plus
# two alternate rep seeds for the current committed config to show seed spread.
DEFAULT_CONFIGS = [
    (7, 7, 17, "goal7_7_seed17"),
    (7, 7, 29, "goal7_7_seed29"),
    (7, 7, 53, "goal7_7_seed53"),
    (8, 8, 17, "goal8_8_seed17"),
    (9, 9, 17, "goal9_9_seed17"),
    (9, 9, 29, "goal9_9_seed29"),
    (5, 5, 23, "goal5_5_seed23"),
    (6, 6, 23, "goal6_6_seed23"),
    (3, 9, 21, "goal3_9_seed21"),
    (4, 9, 21, "goal4_9_seed21"),
    (5, 9, 17, "goal5_9_seed17"),
    (6, 9, 21, "goal6_9_seed21"),
    (9, 3, 21, "goal9_3_seed21"),
    (9, 4, 21, "goal9_4_seed21"),
    (9, 5, 17, "goal9_5_seed17"),
    (9, 6, 21, "goal9_6_seed21"),
    (7, 4, 23, "goal7_4_seed23"),
    (4, 7, 23, "goal4_7_seed23"),
]


def build_one(
    sarl, vanilla, morl,
    fixed_goal, rep_seed: int,
    n_rollouts: int, seed_block_start: int,
    output: str,
):
    goal = tuple(fixed_goal)
    rollout_seeds = list(range(seed_block_start, seed_block_start + n_rollouts))

    sarl_paths, sarl_obs, sarl_acts, sarl_out = gen.collect_many(
        sarl, rollout_seeds, epsilon=0.0, fixed_goal=goal
    )
    target_H = gen.action_entropy(sarl_acts)
    sarl_goal = 100.0 * float(np.mean(sarl_out))

    eps_star, _eps_log = gen.calibrate_epsilon_for_entropy(
        vanilla, rollout_seeds, target_entropy=target_H, fixed_goal=goal,
    )
    vanilla_paths, vanilla_obs, vanilla_acts, vanilla_out = gen.collect_many(
        vanilla, rollout_seeds, epsilon=eps_star, fixed_goal=goal,
    )
    vanilla_H = gen.action_entropy(vanilla_acts)
    vanilla_goal = 100.0 * float(np.mean(vanilla_out))

    morl_paths, morl_obs, morl_acts, morl_out = gen.collect_many(
        morl, rollout_seeds, epsilon=0.0, fixed_goal=goal,
    )
    morl_H = gen.action_entropy(morl_acts)
    morl_goal = 100.0 * float(np.mean(morl_out))

    gen.set_seeds(rep_seed)
    s_p, s_o, _, s_reached = gen.rollout(
        sarl, env_seed=rep_seed, epsilon=0.0, fixed_goal=goal
    )
    v_p, v_o, _, v_reached = gen.rollout(
        vanilla, env_seed=rep_seed, epsilon=eps_star, fixed_goal=goal
    )
    m_p, m_o, _, m_reached = gen.rollout(
        morl, env_seed=rep_seed, epsilon=0.0, fixed_goal=goal
    )

    def tag(reached):
        return "goal" if reached else "no goal"

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    gen.plot_trajectory_panel(
        axes[0, 0], s_p, s_o, goal,
        title=f"SARL SAD ($\\lambda=-0.5$) -- {tag(s_reached)}",
    )
    gen.plot_trajectory_panel(
        axes[0, 1], v_p, v_o, goal,
        title=(
            f"Entropy-matched vanilla ($\\lambda=0$, $\\epsilon={eps_star:.2f}$)"
            f" -- {tag(v_reached)}"
        ),
    )
    gen.plot_trajectory_panel(
        axes[0, 2], m_p, m_o, goal,
        title=f"MORL max-entropy ($w=-0.5$) -- {tag(m_reached)}",
    )
    gen.plot_heatmap_panel(
        axes[1, 0], sarl_paths, goal,
        title=(f"SARL SAD: H={target_H:.2f} nats, "
               f"goal {sarl_goal:.0f}% ({n_rollouts} rollouts)"),
        obstacle_lists=sarl_obs,
    )
    gen.plot_heatmap_panel(
        axes[1, 1], vanilla_paths, goal,
        title=(f"Entropy-matched vanilla: H={vanilla_H:.2f} nats, "
               f"goal {vanilla_goal:.0f}%"),
        obstacle_lists=vanilla_obs,
    )
    gen.plot_heatmap_panel(
        axes[1, 2], morl_paths, goal,
        title=(f"MORL max-entropy: H={morl_H:.2f} nats, "
               f"goal {morl_goal:.0f}%"),
        obstacle_lists=morl_obs,
    )
    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle(
        "AGW matched-start trajectories at SAD weight $-0.5$: same entropy, different modelability\n"
        f"(goal at {goal}, rep seed {rep_seed}; blue = agent density, red = adversary-block density)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return target_H, eps_star, vanilla_H, morl_H, sarl_goal, vanilla_goal, morl_goal


def main():
    parser = argparse.ArgumentParser(description="AGW entropy-trajectory preview sweep.")
    parser.add_argument("--n-rollouts", type=int, default=40)
    parser.add_argument("--out-dir", type=str,
                        default=os.path.join("/tmp", "sarl_previews", "agw"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading models...")
    sarl = gen.load_dqn(gen.SARL_SAD_MODEL)
    vanilla = gen.load_dqn(gen.VANILLA_MODEL)
    morl = gen.load_dqn(gen.MORL_MODEL)

    print(f"Writing previews to {args.out_dir}")
    print(f"Configs: {len(DEFAULT_CONFIGS)}, n_rollouts per panel: {args.n_rollouts}")
    rows = []
    for i, (gr, gc, rep_seed, tag) in enumerate(DEFAULT_CONFIGS):
        fname = os.path.join(args.out_dir, f"agw_entropy_{tag}.png")
        seed_block = 1000 + i * args.n_rollouts * 2  # unique seeds per config
        print(f"  [{tag}] goal=({gr},{gc}), rep_seed={rep_seed}")
        result = build_one(
            sarl, vanilla, morl,
            fixed_goal=(gr, gc), rep_seed=rep_seed,
            n_rollouts=args.n_rollouts, seed_block_start=seed_block,
            output=fname,
        )
        target_H, eps_star, vH, mH, sG, vG, mG = result
        print(
            f"    H: sarl={target_H:.2f}, vanilla={vH:.2f} (eps*={eps_star:.2f}),"
            f" morl={mH:.2f}; goal %: sarl={sG:.0f}, vanilla={vG:.0f}, morl={mG:.0f}"
        )
        rows.append((tag, (gr, gc), rep_seed, eps_star, target_H, vH, mH, sG, vG, mG, fname))

    print("\nSummary:")
    print("tag\tgoal\trep_seed\teps*\tsarl_H\tvan_H\tmorl_H\tsarl%\tvan%\tmorl%\tfile")
    for r in rows:
        print("\t".join(str(x) for x in r))


if __name__ == "__main__":
    main()
