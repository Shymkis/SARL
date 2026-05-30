"""
Generate a matched-start AGW trajectory comparison figure for the Ch4 advisor
TODO (chapter4/Chapter4.tex line 122).

Compares three agents at the matched SAD weight lambda = w = -0.5:

  (i)   SARL SAD: DQN trained with lambda = -0.5, DT-d4 surrogate. Model from
        ch6_audit sweep (benchmarking/results/ch6_audit_20260415_003551).

  (ii)  Entropy-matched vanilla: a lambda = 0 DQN (same audit sweep), sampled
        epsilon-greedily with epsilon calibrated so its *action-distribution*
        Shannon entropy (measured over the matched-start rollouts) matches
        the SARL SAD agent's argmax action distribution. This is the AGW
        analog of the AAMAS "Gaussian-noise-injected vanilla" control.

  (iii) MORL max-entropy: a DQN trained with R_MORL = (1-|w|) P + w * H_norm
        at w = -0.5 (per experiments/sarl_unified/train_agw_morl.py).

All three policies are evaluated from the SAME starting configuration (agent
at (0,0), identical goal cell, identical random-state seed for the adversary's
obstacle stream) to isolate behavioral differences. The figure contains:

  - Top row: one representative (deterministic, rep_seed) trajectory per
    condition, with the fixed goal and any obstacles that were placed.

  - Bottom row: visitation heatmap over args.n_rollouts matched-start episodes
    per condition. Each rollout re-seeds the adversary with a different
    deterministic seed but leaves the goal fixed. This shows the trajectory
    distribution around the matched start.

Usage:
    python experiments/benchmarking/generate_agw_entropy_trajectories.py
"""

import os
import sys
import argparse
import random

import numpy as np
import matplotlib.pyplot as plt
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", ".."))
_GRID_DIR = os.path.join(_REPO_ROOT, "envs", "GridWorld")
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, _GRID_DIR)

from models.dqn_agent import DQNAgent  # noqa: E402
from Grid_World import AdversarialGridWorld, AdaptiveAdversary  # noqa: E402


SARL_SAD_MODEL = os.path.join(
    _REPO_ROOT, "experiments", "benchmarking", "results",
    "ch6_audit_20260415_003551", "lamm0_50", "surr_dt_d4", "seed_0", "model.pth",
)
VANILLA_MODEL = os.path.join(
    _REPO_ROOT, "experiments", "benchmarking", "results",
    "ch6_audit_20260415_003551", "lamp0_00", "surr_dt_d4", "seed_0", "model.pth",
)
MORL_MODEL = os.path.join(
    _REPO_ROOT, "experiments", "sarl_unified", "results",
    "morl_negative_fixed", "wm0_50", "seed_0", "model.pth",
)

DEFAULT_OUTPUT = os.path.join(
    _REPO_ROOT, "dissertation", "chapter4", "images",
    "agw_sarl_vs_entropy_trajectories.png",
)

GRID_SIZE = 10
MAX_STEPS = 100
OBSTACLE_PROB = 0.15
# The committed figure uses the far-corner goal (9,9) so the full grid diagonal
# is exercised and the diffuse-vs-concentrated SARL-vs-vanilla distinction is
# visible across the whole plot.
FIXED_GOAL = (9, 9)

# Action labels for plotting.
ACTION_ARROW = {0: "up", 1: "down", 2: "left", 3: "right"}


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_dqn(path: str) -> DQNAgent:
    agent = DQNAgent(obs_dim=13, action_dim=4)
    agent.load(path)
    agent.epsilon = 0.0  # greedy eval by default
    return agent


def rollout(
    agent: DQNAgent,
    env_seed: int,
    epsilon: float = 0.0,
    fixed_goal=None,
):
    """Run one AGW episode from (0,0) -> fixed goal, return path, obstacles, outcome."""
    # Default-argument binding gotcha: we must dereference FIXED_GOAL at call
    # time so that callers who reassign the module constant (e.g. the preview
    # driver) actually get the overridden goal cell.
    if fixed_goal is None:
        fixed_goal = FIXED_GOAL
    set_seeds(env_seed)
    env = AdversarialGridWorld(
        grid_size=GRID_SIZE,
        max_steps_per_episode=MAX_STEPS,
        obstacle_probability=OBSTACLE_PROB,
        agent=agent,
        surr_weight=0.0,
        rendering=False,
        adversary_mode="heuristic",
        adaptive_adversary=AdaptiveAdversary(),
        train_surrogate_observer=None,
    )
    env.reset()
    # Override the random goal with a fixed cell so every rollout uses the
    # same spatial target. We also clear any path history that may have
    # carried across constructions.
    env.grid[env.goal_pos[0], env.goal_pos[1]] = 0
    env.goal_pos = np.array(fixed_goal)
    env.grid[env.goal_pos[0], env.goal_pos[1]] = 2
    env.agent_path_history = []

    prev_epsilon = agent.epsilon
    agent.epsilon = epsilon
    actions = []
    path = [env.agent_pos.copy()]
    try:
        obs = env.get_observation()
        for _ in range(MAX_STEPS):
            action = agent.select_action(obs)
            actions.append(int(action))
            obs, _reward, done, info = env.step(action)
            path.append(env.agent_pos.copy())
            if done:
                break
    finally:
        agent.epsilon = prev_epsilon

    obstacles = list(env.obstacles)
    goal_reached = info.get("goal_reached", False) if actions else False
    return np.array(path), obstacles, actions, bool(goal_reached)


def collect_many(agent, seeds, epsilon=0.0, fixed_goal=None):
    paths, obstacles, all_actions, outcomes = [], [], [], []
    for s in seeds:
        p, obs, acts, reached = rollout(
            agent, env_seed=s, epsilon=epsilon, fixed_goal=fixed_goal
        )
        paths.append(p)
        obstacles.append(obs)
        all_actions.extend(acts)
        outcomes.append(int(reached))
    return paths, obstacles, all_actions, outcomes


def calibrate_epsilon_for_entropy(
    agent,
    seeds,
    target_entropy: float,
    epsilon_grid=None,
    n_actions: int = 4,
    fixed_goal=None,
):
    """Sweep epsilon-greedy values for `agent` until action-distribution entropy
    over the matched-start rollouts matches `target_entropy`. Returns the
    calibrated epsilon plus per-epsilon measurements for diagnostic logging."""
    if epsilon_grid is None:
        epsilon_grid = np.linspace(0.0, 0.8, 17)
    log = []
    for eps in epsilon_grid:
        _, _, acts, _ = collect_many(agent, seeds, epsilon=float(eps), fixed_goal=fixed_goal)
        H = action_entropy(acts, n_actions=n_actions)
        log.append((float(eps), H))
    best = min(log, key=lambda row: abs(row[1] - target_entropy))
    return best[0], log


def action_entropy(actions, n_actions: int = 4, base: str = "nats") -> float:
    """Shannon entropy of the discrete action-frequency distribution."""
    if len(actions) == 0:
        return 0.0
    counts = np.bincount(actions, minlength=n_actions).astype(float)
    p = counts / counts.sum()
    nz = p[p > 0]
    H = -np.sum(nz * np.log(nz))
    if base == "bits":
        H = H / np.log(2)
    return float(H)


def plot_trajectory_panel(ax, path, obstacles, goal, title):
    ax.set_xlim(-0.5, GRID_SIZE - 0.5)
    ax.set_ylim(GRID_SIZE - 0.5, -0.5)  # flip y so (0,0) is top-left
    ax.set_aspect("equal")
    ax.set_xticks(range(GRID_SIZE))
    ax.set_yticks(range(GRID_SIZE))
    ax.grid(True, color="lightgray", lw=0.5)
    for (r, c) in obstacles:
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="red", alpha=0.35))
    ax.add_patch(
        plt.Rectangle(
            (goal[1] - 0.5, goal[0] - 0.5), 1, 1, color="gold", alpha=0.7, label="Goal"
        )
    )
    xs = path[:, 1]
    ys = path[:, 0]
    ax.plot(xs, ys, "b-o", lw=2, ms=4, label="Agent path")
    ax.plot(xs[0], ys[0], "go", ms=10, label="Start")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("col")
    ax.set_ylabel("row")


def plot_heatmap_panel(ax, paths, goal, title, obstacle_lists=None):
    """Agent visitation density (blue fill) with optional adversary-block
    frequency (red circles sized by count). The two layers share cells without
    colour mixing — the circles sit on top of the blue cells and encode
    adversary attention discretely."""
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
            agent_masked,
            cmap="Blues",
            origin="upper",
            aspect="equal",
            vmin=0,
            vmax=agent_L.max(),
            alpha=0.9,
            interpolation="nearest",
        )
    if obstacle_lists is not None and len(obstacle_lists) > 0:
        adv_H = np.zeros((GRID_SIZE, GRID_SIZE))
        for obs_list in obstacle_lists:
            for (r, c) in obs_list:
                if 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE:
                    adv_H[r, c] += 1
        max_adv = adv_H.max()
        if max_adv > 0:
            # Hide low-count noise: only draw cells that received at least
            # 33% of the maximum block count. Keeps the marker field focused
            # on where the adversary's attention clusters most strongly.
            threshold = max(2, 0.33 * max_adv)
            mask = adv_H >= threshold
            rs, cs = np.nonzero(mask)
            counts = adv_H[rs, cs]
            # Size scales quadratically to emphasize the heaviest-blocked cells.
            sizes = 60 + 360 * (counts / max_adv) ** 1.6
            ax.scatter(
                cs, rs, s=sizes, c="crimson",
                alpha=0.85, edgecolors="white", linewidths=0.7,
                zorder=3,
            )
    ax.set_xticks(range(GRID_SIZE))
    ax.set_yticks(range(GRID_SIZE))
    ax.grid(False)
    ax.add_patch(
        plt.Rectangle(
            (goal[1] - 0.5, goal[0] - 0.5), 1, 1,
            fill=False, edgecolor="gold", lw=2, zorder=4,
        )
    )
    ax.plot(0, 0, "o", color="deepskyblue", ms=10,
            markeredgecolor="white", markeredgewidth=1.2, zorder=4)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("col")
    ax.set_ylabel("row")


def main():
    parser = argparse.ArgumentParser(
        description="Generate AGW matched-start trajectory figure "
                    "(SARL SAD vs. entropy-matched vanilla vs. MORL max-entropy)."
    )
    parser.add_argument("--n-rollouts", type=int, default=100,
                        help="Number of matched-start rollouts per condition for the heatmap.")
    parser.add_argument("--rep-seed", type=int, default=29,
                        help="Seed for the representative (top-row) rollout.")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    for tag, path in [
        ("sarl-sad", SARL_SAD_MODEL),
        ("vanilla", VANILLA_MODEL),
        ("morl", MORL_MODEL),
    ]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {tag} model: {path}")

    print(f"Loading SARL SAD (lambda=-0.5, DT-d4): {SARL_SAD_MODEL}")
    sarl = load_dqn(SARL_SAD_MODEL)
    print(f"Loading vanilla (lambda=0): {VANILLA_MODEL}")
    vanilla = load_dqn(VANILLA_MODEL)
    print(f"Loading MORL (w=-0.5):     {MORL_MODEL}")
    morl = load_dqn(MORL_MODEL)

    rollout_seeds = list(range(1000, 1000 + args.n_rollouts))
    goal = FIXED_GOAL

    # 1. SARL SAD argmax rollouts -> measure target action-distribution entropy.
    sarl_paths, sarl_obs, sarl_acts, sarl_out = collect_many(
        sarl, rollout_seeds, epsilon=0.0, fixed_goal=goal
    )
    target_H = action_entropy(sarl_acts)
    print(
        f"\nSARL SAD action-distribution entropy: {target_H:.3f} nats "
        f"(max {np.log(4):.3f})"
    )
    print(f"SARL SAD goal-reach rate: {100.0 * np.mean(sarl_out):.1f}%")

    # 2. Calibrate vanilla epsilon-greedy to match target_H.
    print("\nCalibrating vanilla epsilon-greedy to match SARL action entropy...")
    eps_star, eps_log = calibrate_epsilon_for_entropy(
        vanilla, rollout_seeds, target_entropy=target_H, fixed_goal=goal
    )
    print(f"  Chosen epsilon* = {eps_star:.3f}")
    for eps, H in eps_log:
        marker = " <--" if eps == eps_star else ""
        print(f"    epsilon={eps:.2f} -> H={H:.3f}{marker}")

    vanilla_paths, vanilla_obs, vanilla_acts, vanilla_out = collect_many(
        vanilla, rollout_seeds, epsilon=eps_star, fixed_goal=goal
    )
    vanilla_H = action_entropy(vanilla_acts)
    print(
        f"Entropy-matched vanilla H: {vanilla_H:.3f} nats, "
        f"goal rate {100.0 * np.mean(vanilla_out):.1f}%"
    )

    # 3. MORL max-entropy argmax rollouts.
    morl_paths, morl_obs, morl_acts, morl_out = collect_many(
        morl, rollout_seeds, epsilon=0.0, fixed_goal=goal
    )
    morl_H = action_entropy(morl_acts)
    print(
        f"MORL max-entropy H: {morl_H:.3f} nats, "
        f"goal rate {100.0 * np.mean(morl_out):.1f}%"
    )

    set_seeds(args.rep_seed)
    sarl_p_rep, sarl_o_rep, _, sarl_reached = rollout(
        sarl, env_seed=args.rep_seed, epsilon=0.0, fixed_goal=goal
    )
    vanilla_p_rep, vanilla_o_rep, _, vanilla_reached = rollout(
        vanilla, env_seed=args.rep_seed, epsilon=eps_star, fixed_goal=goal
    )
    morl_p_rep, morl_o_rep, _, morl_reached = rollout(
        morl, env_seed=args.rep_seed, epsilon=0.0, fixed_goal=goal
    )

    def outcome_tag(reached):
        return "goal" if reached else "no goal"

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    plot_trajectory_panel(
        axes[0, 0], sarl_p_rep, sarl_o_rep, goal,
        title=f"SARL SAD ($\\lambda=-0.5$) -- {outcome_tag(sarl_reached)}",
    )
    plot_trajectory_panel(
        axes[0, 1], vanilla_p_rep, vanilla_o_rep, goal,
        title=(
            f"Entropy-matched vanilla ($\\lambda=0$, $\\epsilon={eps_star:.2f}$)"
            f" -- {outcome_tag(vanilla_reached)}"
        ),
    )
    plot_trajectory_panel(
        axes[0, 2], morl_p_rep, morl_o_rep, goal,
        title=f"MORL max-entropy ($w=-0.5$) -- {outcome_tag(morl_reached)}",
    )

    sarl_goal_pct = 100.0 * np.mean(sarl_out)
    van_goal_pct = 100.0 * np.mean(vanilla_out)
    morl_goal_pct = 100.0 * np.mean(morl_out)
    plot_heatmap_panel(
        axes[1, 0], sarl_paths, goal,
        title=(
            f"SARL SAD: H={target_H:.2f} nats, "
            f"goal {sarl_goal_pct:.0f}% ({args.n_rollouts} rollouts)"
        ),
        obstacle_lists=sarl_obs,
    )
    plot_heatmap_panel(
        axes[1, 1], vanilla_paths, goal,
        title=(
            f"Entropy-matched vanilla: H={vanilla_H:.2f} nats, "
            f"goal {van_goal_pct:.0f}%"
        ),
        obstacle_lists=vanilla_obs,
    )
    plot_heatmap_panel(
        axes[1, 2], morl_paths, goal,
        title=(
            f"MORL max-entropy: H={morl_H:.2f} nats, "
            f"goal {morl_goal_pct:.0f}%"
        ),
        obstacle_lists=morl_obs,
    )

    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle(
        "AGW matched-start trajectories at SAD weight $-0.5$: same entropy, different modelability\n"
        f"(10x10 grid, goal at {goal}; blue = agent density, red = adversary-block density)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(args.output, dpi=150)
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
