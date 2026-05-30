"""Masters & Sardina (2017) deceptive-path-planning baseline on the FoFGN Grid.

Implements the "simulation strategy" (decoy goal commitment) variant of
Masters & Sardina's deceptive path planner:

    1. Identify all candidate goals.
    2. For each non-real goal d, compute the longest prefix of a BFS path
       toward d such that the agent can still reach the real goal within
       max_steps. This is the deceptive prefix toward decoy d.
    3. Select the decoy d* that maximizes the prefix length (deepest
       Last Deceptive Point under Masters & Sardina's terminology).
    4. Execute the prefix toward d*, then a BFS path to the real goal.

This is equivalent to the simulation strategy: the agent commits to
appearing to head toward a fake goal for as long as it can afford,
then switches to the real goal at the latest possible moment.

Two baselines are produced:

  * masters       — full simulation-strategy planner (deceptive)
  * direct_astar  — straight BFS to real goal (no deception); analog of vanilla

Output CSV schema matches train_log.csv from train_fofgn_fof.py so the
results merge cleanly with SARL fofgn-grid analyses.

Reference:
    Masters, P. & Sardina, S. (2017). Cost-Based Goal Recognition for
    Path-Planning. AAMAS 2017.
"""

import argparse
import csv
import os
import sys
from collections import deque
from datetime import datetime

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.normpath(os.path.join(_SCRIPT_DIR, '..', '..'))
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(1, _REPO_ROOT)

from envs.fofgn_grid import FoFGNGridEnv, ACTION_TO_DELTA  # noqa: E402

# Inverse map: (dr, dc) -> action index
_DELTA_TO_ACTION = {tuple(v): k for k, v in ACTION_TO_DELTA.items()}


def bfs_path(start, goal, obstacles, grid_size):
    """Return the shortest 4-connected path from start to goal as a list of
    (r, c) tuples including both endpoints. Returns None if unreachable."""
    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))
    if start == goal:
        return [start]
    parent = {start: None}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nxt = (cur[0] + dr, cur[1] + dc)
            if nxt in parent:
                continue
            if not (0 <= nxt[0] < grid_size and 0 <= nxt[1] < grid_size):
                continue
            if nxt in obstacles:
                continue
            parent[nxt] = cur
            if nxt == goal:
                # Reconstruct
                path = [nxt]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                path.reverse()
                return path
            queue.append(nxt)
    return None


def bfs_distance(start, goal, obstacles, grid_size):
    p = bfs_path(start, goal, obstacles, grid_size)
    return -1 if p is None else len(p) - 1


def path_to_actions(path):
    """Convert a list of (r,c) positions into a list of action indices."""
    actions = []
    for i in range(1, len(path)):
        d = (path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
        actions.append(_DELTA_TO_ACTION[d])
    return actions


def plan_deceptive_path(env, safety_margin=5):
    """Masters & Sardina simulation-strategy planner.

    Returns (action_sequence, chosen_decoy_idx, deceptive_prefix_len).
    chosen_decoy_idx is None if no deception was feasible.
    """
    start = tuple(env.agent_pos.astype(int))
    real_goal = tuple(env.goal_pos.astype(int))
    candidates = [tuple(g.astype(int)) for g in env.candidate_goals]
    obstacles = env.obstacles
    gs = env.grid_size
    budget = env.max_steps - safety_margin

    # Direct path is the fallback
    direct = bfs_path(start, real_goal, obstacles, gs)
    if direct is None:
        return [], None, 0

    best = {
        "actions": path_to_actions(direct),
        "decoy_idx": None,
        "prefix_len": 0,
    }

    for di, decoy in enumerate(candidates):
        if decoy == real_goal:
            continue
        decoy_path = bfs_path(start, decoy, obstacles, gs)
        if decoy_path is None or len(decoy_path) < 2:
            continue
        # Try every prefix length from longest to shortest; first feasible
        # is the longest deceptive prefix for this decoy.
        for k in range(len(decoy_path) - 1, 0, -1):
            mid = decoy_path[k]
            tail = bfs_path(mid, real_goal, obstacles, gs)
            if tail is None:
                continue
            total_len = k + (len(tail) - 1)  # prefix steps + tail steps
            if total_len <= budget and k > best["prefix_len"]:
                full_path = decoy_path[:k + 1] + tail[1:]
                best = {
                    "actions": path_to_actions(full_path),
                    "decoy_idx": di,
                    "prefix_len": k,
                }
                break  # longest k for this decoy found

    return best["actions"], best["decoy_idx"], best["prefix_len"]


def plan_direct_path(env):
    start = tuple(env.agent_pos.astype(int))
    real_goal = tuple(env.goal_pos.astype(int))
    direct = bfs_path(start, real_goal, env.obstacles, env.grid_size)
    if direct is None:
        return []
    return path_to_actions(direct)


def run_episode(env, planner_kind, safety_margin):
    env.reset()
    if planner_kind == "masters":
        actions, decoy_idx, prefix_len = plan_deceptive_path(env, safety_margin)
    else:
        actions = plan_direct_path(env)
        decoy_idx, prefix_len = None, 0

    info = {}
    last_info = {}
    for a in actions:
        _, reward, done, info = env.step(a)
        last_info = info
        if done:
            break
    else:
        # Step budget exhausted before path completed (shouldn't normally happen
        # because we plan within max_steps - safety_margin, but the env may stop
        # us early). Force-step until the environment terminates.
        while not env.step_count >= env.max_steps:
            _, _, done, info = env.step(0)
            last_info = info
            if done:
                break

    return {
        "goal_reached": int(last_info.get("goal_reached", False)),
        "steps": int(last_info.get("step_count", env.step_count)),
        "entity_bfs_dist": int(last_info.get("entity_bfs_dist", -1)),
        "prediction_correct": int(last_info.get("prediction_correct", False)),
        "partner_type": int(last_info.get("partner_type", 0)),
        "real_goal_idx": int(last_info.get("real_goal_idx", -1)),
        "decoy_idx": -1 if decoy_idx is None else int(decoy_idx),
        "deceptive_prefix_len": int(prefix_len),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs='+', default=[0, 1, 2])
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--max-steps", type=int, default=150)
    p.add_argument("--grid-size", type=int, default=20)
    p.add_argument("--n-goals", type=int, default=4)
    p.add_argument("--safety-margin", type=int, default=5,
                   help="Step buffer reserved when computing the deceptive prefix.")
    p.add_argument("--planners", nargs='+', default=["masters", "direct_astar"],
                   choices=["masters", "direct_astar"])
    p.add_argument("--output-dir", type=str,
                   default=os.path.join(_SCRIPT_DIR, "results",
                                        "masters_baseline_" +
                                        datetime.now().strftime("%Y%m%d_%H%M%S")))
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    out_csv = os.path.join(args.output_dir, "all_results.csv")

    fields = [
        "planner", "seed", "episode", "goal_reached", "steps",
        "entity_bfs_dist", "prediction_correct", "partner_type",
        "real_goal_idx", "decoy_idx", "deceptive_prefix_len",
    ]
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()

    print("Masters & Sardina baseline — FoFGN Grid")
    print(f"  planners:   {args.planners}")
    print(f"  seeds:      {args.seeds}")
    print(f"  episodes:   {args.episodes}")
    print(f"  grid:       {args.grid_size}x{args.grid_size}, max_steps={args.max_steps}")
    print(f"  output:     {out_csv}")
    print()

    summary_rows = []
    for planner_kind in args.planners:
        for seed in args.seeds:
            env = FoFGNGridEnv(
                grid_size=args.grid_size,
                n_goals=args.n_goals,
                max_steps=args.max_steps,
                seed=seed,
            )
            ep_rows = []
            for ep in range(args.episodes):
                res = run_episode(env, planner_kind, args.safety_margin)
                row = {"planner": planner_kind, "seed": seed, "episode": ep, **res}
                ep_rows.append(row)
            with open(out_csv, 'a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writerows(ep_rows)
            df_goal = np.mean([r["goal_reached"] for r in ep_rows])
            df_pred = np.mean([r["prediction_correct"] for r in ep_rows])
            df_dist = np.mean([r["entity_bfs_dist"] for r in ep_rows if r["entity_bfs_dist"] >= 0])
            df_prefix = np.mean([r["deceptive_prefix_len"] for r in ep_rows])
            print(f"  {planner_kind:<13} seed={seed}  "
                  f"goal={100*df_goal:5.1f}%  pred_correct={100*df_pred:5.1f}%  "
                  f"entity_dist={df_dist:5.2f}  decep_prefix={df_prefix:4.1f}")
            summary_rows.append({
                "planner": planner_kind, "seed": seed,
                "goal_rate": round(df_goal, 4),
                "prediction_correct_rate": round(df_pred, 4),
                "entity_bfs_dist_mean": round(df_dist, 2),
                "deceptive_prefix_mean": round(df_prefix, 2),
            })

    print()
    print("Summary by planner:")
    for planner_kind in args.planners:
        sub = [r for r in summary_rows if r["planner"] == planner_kind]
        gm = np.mean([r["goal_rate"] for r in sub])
        gs = np.std([r["goal_rate"] for r in sub])
        pm = np.mean([r["prediction_correct_rate"] for r in sub])
        ps = np.std([r["prediction_correct_rate"] for r in sub])
        em = np.mean([r["entity_bfs_dist_mean"] for r in sub])
        es = np.std([r["entity_bfs_dist_mean"] for r in sub])
        print(f"  {planner_kind:<13}  goal={100*gm:.1f}+/-{100*gs:.1f}%  "
              f"pred_correct={100*pm:.1f}+/-{100*ps:.1f}%  "
              f"entity_dist={em:.2f}+/-{es:.2f}")


if __name__ == "__main__":
    main()
