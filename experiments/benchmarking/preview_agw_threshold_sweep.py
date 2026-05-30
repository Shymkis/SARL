"""
Regenerate a single AGW entropy-trajectory figure at several adversary-block
marker thresholds so the cleanest one can be picked for the committed figure.
Holds goal, rep_seed, and rollout count fixed; only the marker-display
threshold varies.

Usage:
    python experiments/benchmarking/preview_agw_threshold_sweep.py
"""

import os
import sys
import argparse

import matplotlib.pyplot as plt
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)

import generate_agw_entropy_trajectories as gen  # noqa: E402


def make_heatmap_with_threshold(threshold_frac: float):
    """Return a plot_heatmap_panel callable that uses the given threshold."""

    def plot_heatmap(ax, paths, goal, title, obstacle_lists=None):
        GRID_SIZE = gen.GRID_SIZE
        agent_H = np.zeros((GRID_SIZE, GRID_SIZE))
        for p in paths:
            for r, c in p:
                if 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE:
                    agent_H[r, c] += 1
        ax.set_facecolor("#1b1b26")
        agent_L = np.log1p(agent_H)
        if agent_L.max() > 0:
            agent_masked = np.ma.masked_where(agent_L == 0, agent_L)
            ax.imshow(
                agent_masked, cmap="Blues", origin="upper", aspect="equal",
                vmin=0, vmax=agent_L.max(), alpha=0.9, interpolation="nearest",
            )
        if obstacle_lists is not None and len(obstacle_lists) > 0:
            adv_H = np.zeros((GRID_SIZE, GRID_SIZE))
            for obs_list in obstacle_lists:
                for (r, c) in obs_list:
                    if 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE:
                        adv_H[r, c] += 1
            max_adv = adv_H.max()
            if max_adv > 0:
                threshold = max(1, threshold_frac * max_adv)
                mask = adv_H >= threshold
                rs, cs = np.nonzero(mask)
                counts = adv_H[rs, cs]
                sizes = 60 + 360 * (counts / max_adv) ** 1.6
                ax.scatter(
                    cs, rs, s=sizes, c="crimson",
                    alpha=0.85, edgecolors="white", linewidths=0.7, zorder=3,
                )
        ax.set_xticks(range(GRID_SIZE))
        ax.set_yticks(range(GRID_SIZE))
        ax.grid(False)
        ax.add_patch(plt.Rectangle(
            (goal[1] - 0.5, goal[0] - 0.5), 1, 1,
            fill=False, edgecolor="gold", lw=2, zorder=4,
        ))
        ax.plot(0, 0, "o", color="deepskyblue", ms=10,
                markeredgecolor="white", markeredgewidth=1.2, zorder=4)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("col")
        ax.set_ylabel("row")

    return plot_heatmap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--goal-row", type=int, default=9)
    parser.add_argument("--goal-col", type=int, default=9)
    parser.add_argument("--rep-seed", type=int, default=29)
    parser.add_argument("--n-rollouts", type=int, default=100)
    parser.add_argument("--thresholds", type=float, nargs="+",
                        default=[0.10, 0.20, 0.33, 0.50])
    parser.add_argument("--out-dir", type=str,
                        default=os.path.join("/tmp", "sarl_previews", "agw_thresholds"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    goal = (args.goal_row, args.goal_col)
    rollout_seeds = list(range(1000, 1000 + args.n_rollouts))

    print("Loading three AGW agents...")
    sarl = gen.load_dqn(gen.SARL_SAD_MODEL)
    vanilla = gen.load_dqn(gen.VANILLA_MODEL)
    morl = gen.load_dqn(gen.MORL_MODEL)

    print(f"Running rollouts at goal={goal}, {args.n_rollouts} rollouts per condition...")
    sarl_paths, sarl_obs, sarl_acts, sarl_out = gen.collect_many(
        sarl, rollout_seeds, epsilon=0.0, fixed_goal=goal,
    )
    target_H = gen.action_entropy(sarl_acts)
    print(f"  SARL H={target_H:.2f}, goal={100*np.mean(sarl_out):.0f}%")

    eps_star, _ = gen.calibrate_epsilon_for_entropy(
        vanilla, rollout_seeds, target_entropy=target_H, fixed_goal=goal,
    )
    vanilla_paths, vanilla_obs, vanilla_acts, vanilla_out = gen.collect_many(
        vanilla, rollout_seeds, epsilon=eps_star, fixed_goal=goal,
    )
    vanilla_H = gen.action_entropy(vanilla_acts)
    print(f"  vanilla (eps={eps_star:.2f}) H={vanilla_H:.2f}, goal={100*np.mean(vanilla_out):.0f}%")

    morl_paths, morl_obs, morl_acts, morl_out = gen.collect_many(
        morl, rollout_seeds, epsilon=0.0, fixed_goal=goal,
    )
    morl_H = gen.action_entropy(morl_acts)
    print(f"  MORL H={morl_H:.2f}, goal={100*np.mean(morl_out):.0f}%")

    gen.set_seeds(args.rep_seed)
    sarl_p_rep, sarl_o_rep, _, sarl_reached = gen.rollout(
        sarl, env_seed=args.rep_seed, epsilon=0.0, fixed_goal=goal,
    )
    vanilla_p_rep, vanilla_o_rep, _, vanilla_reached = gen.rollout(
        vanilla, env_seed=args.rep_seed, epsilon=eps_star, fixed_goal=goal,
    )
    morl_p_rep, morl_o_rep, _, morl_reached = gen.rollout(
        morl, env_seed=args.rep_seed, epsilon=0.0, fixed_goal=goal,
    )

    def tag(r): return "goal" if r else "no goal"

    for thresh in args.thresholds:
        heatmap_fn = make_heatmap_with_threshold(thresh)

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        gen.plot_trajectory_panel(
            axes[0, 0], sarl_p_rep, sarl_o_rep, goal,
            title=f"SARL SAD ($\\lambda=-0.5$) -- {tag(sarl_reached)}",
        )
        gen.plot_trajectory_panel(
            axes[0, 1], vanilla_p_rep, vanilla_o_rep, goal,
            title=(
                f"Entropy-matched vanilla ($\\lambda=0$, $\\epsilon={eps_star:.2f}$)"
                f" -- {tag(vanilla_reached)}"
            ),
        )
        gen.plot_trajectory_panel(
            axes[0, 2], morl_p_rep, morl_o_rep, goal,
            title=f"MORL max-entropy ($w=-0.5$) -- {tag(morl_reached)}",
        )
        heatmap_fn(
            axes[1, 0], sarl_paths, goal,
            title=(f"SARL SAD: H={target_H:.2f} nats, "
                   f"goal {100*np.mean(sarl_out):.0f}% ({args.n_rollouts} rollouts)"),
            obstacle_lists=sarl_obs,
        )
        heatmap_fn(
            axes[1, 1], vanilla_paths, goal,
            title=(f"Entropy-matched vanilla: H={vanilla_H:.2f} nats, "
                   f"goal {100*np.mean(vanilla_out):.0f}%"),
            obstacle_lists=vanilla_obs,
        )
        heatmap_fn(
            axes[1, 2], morl_paths, goal,
            title=(f"MORL max-entropy: H={morl_H:.2f} nats, "
                   f"goal {100*np.mean(morl_out):.0f}%"),
            obstacle_lists=morl_obs,
        )
        axes[0, 0].legend(loc="upper right", fontsize=8)
        fig.suptitle(
            "AGW matched-start trajectories at SAD weight $-0.5$: same entropy, different modelability\n"
            f"(10x10 grid, goal at {goal}, rep seed {args.rep_seed}; "
            f"red-circle threshold = {int(thresh*100)}% of max-block count)",
            fontsize=12,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        out = os.path.join(args.out_dir, f"agw_entropy_thresh_{int(thresh*100):02d}.png")
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"  saved {out}")


if __name__ == "__main__":
    main()
