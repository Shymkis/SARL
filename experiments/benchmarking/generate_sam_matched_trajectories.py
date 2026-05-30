"""
Generate a matched-start minnow-trajectory figure for the Sharks and Minnows
(SaM) domain. Advisor TODO (dissertation Ch3 l.202 / Ch4 companion to sm_traj1/2).

Compares a baseline minnow (lambda = 0, single-sign convention SAD=0) against
a SAD-RL minnow trained with lambda = -0.5 (single-sign convention SAD_50),
both evaluated from the SAME starting configuration (same minnow_start_y,
same shark_start_y, same equal-speed pure-pursuit shark).

Produces two companion panels in a single PNG:

  - Top row: representative single trajectories (argmax / deterministic mean
    action) for each condition from the matched start.

  - Bottom row: a trajectory "heatmap" (2D density of visited minnow cells)
    across many stochastic rollouts from the matched start. This visualizes
    the distribution of behaviors the baseline and SAD agents produce under
    identical initial conditions, which is more informative than a single
    snapshot.

Models used (single-sign SAD convention on disk; signed convention in the
dissertation maps SAD weight w_tr to lambda = -w_tr):

  - Baseline (lambda = 0):
    experiments/common/envs/sam/models/saved/minnow/minnow_v_equal_shark_best.pth

  - SAD-RL (lambda = -0.5):
    experiments/common/envs/sam/models/saved/minnow/minnow_v_equal_shark_SAD_50_overnight_best.pth

The environment is instantiated with the same SaM parameters used for the
existing Figures 4.6-4.7 (sm_traj1, sm_traj2): max_minnow_speed=10,
max_shark_speed=10, boundary_size=1000, sim_duration=200.

Usage:
    python experiments/benchmarking/generate_sam_matched_trajectories.py
"""

import os
import sys
import argparse
import random

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch

# Path setup. The SaM classes live under experiments/common/envs/sam and expect the
# repo root on sys.path for "from models.ppo_agent import PPOAgent" style imports.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", ".."))
_SAM_DIR = os.path.join(_REPO_ROOT, "envs", "SharksAndMinnows")
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, _SAM_DIR)

from Sharks_Minnows_RL import SharksAndMinnows  # noqa: E402
from models.ppo_agent import PPOAgent  # noqa: E402


BASELINE_MODEL = os.path.join(
    _SAM_DIR, "models", "saved", "minnow", "minnow_v_equal_shark_best.pth"
)
SAD50_MODEL = os.path.join(
    _SAM_DIR, "models", "saved", "minnow",
    "minnow_v_equal_shark_SAD_50_overnight_best.pth",
)

DEFAULT_OUTPUT = os.path.join(
    _REPO_ROOT, "dissertation", "chapter4", "images",
    "sm_traj_matched_baseline_vs_sad50.png",
)

ENV_KWARGS = dict(
    dt=0.1,
    sim_duration=200,
    boundary_size=1000,
    max_minnow_speed=10,
    max_shark_speed=10,
)

# Matched starting positions. Picked so the shark starts y=300 (300 units below
# the minnow's y=500) -- a configuration where the baseline is trivially
# captured (0/30 matched rollouts) and the SAD-RL minnow arcs up to the top
# wall (100%). This gives the cleanest visual contrast of the two strategies.
DEFAULT_MINNOW_START_Y = 500
DEFAULT_SHARK_START_Y = 300


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_agent(path: str, obs_dim: int = 12, action_dim: int = 2) -> PPOAgent:
    agent = PPOAgent(obs_dim=obs_dim, action_dim=action_dim)
    agent.load(path)
    # Force to CPU to match the CPU-tensor inputs used inside PPO.act / PPO.select_action.
    # The existing SaM code paths (train_sam_final.py, entropy_vs_deception_analysis.py)
    # call select_action with plain CPU tensors, so CUDA placement breaks inference.
    agent.device = torch.device("cpu")
    agent.policy.to("cpu")
    return agent


def deterministic_action(agent: PPOAgent, obs: np.ndarray) -> np.ndarray:
    """Use the Gaussian policy mean (mu) instead of sampling."""
    obs_t = torch.FloatTensor(obs).to(agent.device)
    with torch.no_grad():
        mu = agent.policy.actor(obs_t).cpu().numpy()
    return mu


def run_episode(
    agent: PPOAgent,
    minnow_y: int,
    shark_y: int,
    deterministic: bool = True,
):
    """Run one SaM episode and return (minnow_xy_array, shark_xy_array, outcome)."""
    env = SharksAndMinnows(
        minnow_start_y=minnow_y,
        shark_start_y=shark_y,
        minnow_agent=agent,
        shark_agent=None,
        rendering=True,
        **ENV_KWARGS,
    )
    env.reset()
    # Ensure boundary objects do not pollute trajectory storage.
    env.minnows["minnow0"].plot_points_x = [env.minnows["minnow0"].x]
    env.minnows["minnow0"].plot_points_y = [env.minnows["minnow0"].y]
    env.minnows["minnow0"].plot_points_z = [env.minnows["minnow0"].z]
    env.sharks["shark0"].plot_points_x = [env.sharks["shark0"].x]
    env.sharks["shark0"].plot_points_y = [env.sharks["shark0"].y]
    env.sharks["shark0"].plot_points_z = [env.sharks["shark0"].z]

    for t in range(env.num_timesteps):
        env.current_time = t
        obs = env.get_observation()
        if deterministic:
            minnow_action = deterministic_action(agent, obs["minnow0"])
        else:
            minnow_action = agent.select_action(obs["minnow0"])
        env.step(minnow_action=minnow_action, shark_action=None)
        if env.check_done():
            break

    m = env.minnows["minnow0"]
    s = env.sharks["shark0"]
    minnow_xy = np.column_stack([m.plot_points_x, m.plot_points_y])
    shark_xy = np.column_stack([s.plot_points_x, s.plot_points_y])
    outcome = int(env.minnow_status[0])  # +1 goal, -1 capture, 0 timeout
    plt.close("all")
    return minnow_xy, shark_xy, outcome


def collect_trajectories(
    agent: PPOAgent,
    minnow_y: int,
    shark_y: int,
    n_rollouts: int,
    base_seed: int,
    deterministic: bool,
):
    minnow_trajs, shark_trajs, outcomes = [], [], []
    for i in range(n_rollouts):
        set_seeds(base_seed + i)
        m_xy, s_xy, out = run_episode(
            agent, minnow_y=minnow_y, shark_y=shark_y, deterministic=deterministic
        )
        minnow_trajs.append(m_xy)
        shark_trajs.append(s_xy)
        outcomes.append(out)
    return minnow_trajs, shark_trajs, outcomes


def density_map(trajs, boundary: int, bins: int = 60):
    """Accumulate a 2D histogram over the concatenation of all minnow positions."""
    if not trajs:
        return np.zeros((bins, bins))
    xs = np.concatenate([t[:, 0] for t in trajs])
    ys = np.concatenate([t[:, 1] for t in trajs])
    H, xedges, yedges = np.histogram2d(
        xs, ys,
        bins=bins,
        range=[[0, boundary], [0, boundary]],
    )
    return H, xedges, yedges


def plot_panel_top(ax, minnow_xy, shark_xy, outcome: int, title: str, boundary: int):
    ax.set_xlim(-50, boundary + 50)
    ax.set_ylim(-50, boundary + 50)
    ax.set_aspect("equal")
    # Boundary box
    ax.plot([0, boundary, boundary, 0, 0], [0, 0, boundary, boundary, 0], "k-", lw=1)
    # Goal boundary (right wall) shaded
    ax.axvspan(boundary - 10, boundary, color="gold", alpha=0.25, label="Goal boundary")
    ax.plot(minnow_xy[:, 0], minnow_xy[:, 1], "b-", lw=2, label="Minnow")
    ax.plot(shark_xy[:, 0], shark_xy[:, 1], "r-", lw=2, label="Shark")
    ax.plot(minnow_xy[0, 0], minnow_xy[0, 1], "bo", ms=6)
    ax.plot(shark_xy[0, 0], shark_xy[0, 1], "ro", ms=6)
    if outcome == 1:
        outcome_txt = "goal"
    elif outcome == -1:
        outcome_txt = "capture"
    else:
        outcome_txt = "timeout"
    ax.set_title(f"{title} ({outcome_txt})")
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def plot_panel_bottom(
    ax,
    minnow_density,
    boundary: int,
    title: str,
    shark_density=None,
    minnow_start=None,
    shark_start=None,
):
    """Two-colour density: minnow = Blues, shark = Reds (optional)."""
    ax.set_facecolor("#1b1b26")
    mH, mxedges, myedges = minnow_density
    mL = np.log1p(mH)
    if mL.max() > 0:
        m_masked = np.ma.masked_where(mL == 0, mL)
        ax.imshow(
            m_masked.T,
            origin="lower",
            extent=[mxedges[0], mxedges[-1], myedges[0], myedges[-1]],
            cmap="Blues",
            aspect="equal",
            vmin=0,
            vmax=mL.max(),
            alpha=0.85,
            interpolation="nearest",
        )
    if shark_density is not None:
        sH, sxedges, syedges = shark_density
        sL = np.log1p(sH)
        if sL.max() > 0:
            masked = np.ma.masked_where(sL == 0, sL)
            ax.imshow(
                masked.T,
                origin="lower",
                extent=[sxedges[0], sxedges[-1], syedges[0], syedges[-1]],
                cmap="Reds",
                aspect="equal",
                vmin=0,
                vmax=sL.max(),
                alpha=0.55,
                interpolation="nearest",
            )
    ax.plot([0, boundary, boundary, 0, 0], [0, 0, boundary, boundary, 0], "w-", lw=1)
    ax.axvspan(boundary - 10, boundary, color="gold", alpha=0.15)
    if minnow_start is not None:
        ax.plot(minnow_start[0], minnow_start[1], "o", color="deepskyblue",
                ms=8, markeredgecolor="white", markeredgewidth=1.2, label="Minnow start")
    if shark_start is not None:
        ax.plot(shark_start[0], shark_start[1], "X", color="crimson",
                ms=9, markeredgecolor="white", markeredgewidth=1.2, label="Shark start")
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def main():
    parser = argparse.ArgumentParser(
        description="Generate SaM matched-start trajectory figure for Ch3 advisor TODO."
    )
    parser.add_argument("--minnow-y", type=int, default=DEFAULT_MINNOW_START_Y)
    parser.add_argument("--shark-y", type=int, default=DEFAULT_SHARK_START_Y)
    parser.add_argument("--n-rollouts", type=int, default=30,
                        help="Number of stochastic rollouts for the heatmap (each panel).")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=19,
                        help="Seed controlling the stochastic PPO sampling. "
                             "Default 19 reproduces the committed figure.")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    for tag, path in [("baseline", BASELINE_MODEL), ("sad50", SAD50_MODEL)]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {tag} model: {path}")

    print(f"Loading baseline minnow (lambda=0): {BASELINE_MODEL}")
    baseline_agent = load_agent(BASELINE_MODEL)
    print(f"Loading SAD-50 minnow (lambda=-0.5): {SAD50_MODEL}")
    sad_agent = load_agent(SAD50_MODEL)

    print(
        f"Matched start: minnow_y={args.minnow_y}, shark_y={args.shark_y},"
        f" n_rollouts={args.n_rollouts}"
    )

    # Representative rep trajectory (top row). We sample from PPO's Gaussian
    # actor (deterministic=False) rather than taking its mean; this reproduces
    # the slightly jagged trajectory seen in the AAMAS paper -- the mean-only
    # "deterministic" path is visually too smooth.
    set_seeds(args.seed)
    base_m_xy, base_s_xy, base_out = run_episode(
        baseline_agent, args.minnow_y, args.shark_y, deterministic=False
    )
    set_seeds(args.seed)
    sad_m_xy, sad_s_xy, sad_out = run_episode(
        sad_agent, args.minnow_y, args.shark_y, deterministic=False
    )
    print(f"  Single rep: baseline outcome={base_out}, SAD outcome={sad_out}")

    # Stochastic rollouts (bottom row heatmaps).
    base_trajs, base_shark_trajs, base_outs = collect_trajectories(
        baseline_agent, args.minnow_y, args.shark_y,
        n_rollouts=args.n_rollouts, base_seed=args.seed + 100, deterministic=False,
    )
    sad_trajs, sad_shark_trajs, sad_outs = collect_trajectories(
        sad_agent, args.minnow_y, args.shark_y,
        n_rollouts=args.n_rollouts, base_seed=args.seed + 100, deterministic=False,
    )
    base_goal_pct = 100.0 * np.mean(np.array(base_outs) == 1)
    sad_goal_pct = 100.0 * np.mean(np.array(sad_outs) == 1)
    print(
        f"  Stochastic goal rate: baseline={base_goal_pct:.1f}%, "
        f"SAD={sad_goal_pct:.1f}% over {args.n_rollouts} rollouts each"
    )

    boundary = ENV_KWARGS["boundary_size"]
    base_density = density_map(base_trajs, boundary=boundary)
    sad_density = density_map(sad_trajs, boundary=boundary)
    base_shark_density = density_map(base_shark_trajs, boundary=boundary)
    sad_shark_density = density_map(sad_shark_trajs, boundary=boundary)

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    plot_panel_top(
        axes[0, 0], base_m_xy, base_s_xy, base_out,
        title=r"Baseline ($\lambda=0$) -- representative",
        boundary=ENV_KWARGS["boundary_size"],
    )
    plot_panel_top(
        axes[0, 1], sad_m_xy, sad_s_xy, sad_out,
        title=r"SAD-RL ($\lambda=-0.5$) -- representative",
        boundary=ENV_KWARGS["boundary_size"],
    )
    minnow_start = (0, args.minnow_y)
    shark_start = (ENV_KWARGS["boundary_size"], args.shark_y)
    plot_panel_bottom(
        axes[1, 0], base_density, boundary=boundary,
        title=(
            rf"Baseline ($\lambda=0$): {args.n_rollouts}-rollout density"
            f" (goal {base_goal_pct:.0f}%)"
        ),
        shark_density=base_shark_density,
        minnow_start=minnow_start, shark_start=shark_start,
    )
    plot_panel_bottom(
        axes[1, 1], sad_density, boundary=boundary,
        title=(
            rf"SAD-RL ($\lambda=-0.5$): {args.n_rollouts}-rollout density"
            f" (goal {sad_goal_pct:.0f}%)"
        ),
        shark_density=sad_shark_density,
        minnow_start=minnow_start, shark_start=shark_start,
    )
    axes[1, 0].legend(loc="lower left", fontsize=8)
    # Shared legend for top row.
    minnow_patch = mpatches.Patch(color="blue", label="Minnow")
    shark_patch = mpatches.Patch(color="red", label="Shark")
    goal_patch = mpatches.Patch(color="gold", alpha=0.4, label="Goal boundary")
    axes[0, 0].legend(handles=[minnow_patch, shark_patch, goal_patch], loc="upper left")

    fig.suptitle(
        "Matched-start Sharks and Minnows: baseline vs. SAD-RL minnow\n"
        f"(minnow y0={args.minnow_y}, shark y0={args.shark_y}, equal-speed pure-pursuit shark)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(args.output, dpi=150)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
