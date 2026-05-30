"""
AGW Friend-or-Foe environment.

Extends AdversarialGridWorld with two neighbor agents whose roles are
randomized each episode. One neighbor is a COOPERATOR (clears obstacles from
the agent's path); the other is an ADVERSARY (places obstacles on it).
The FoF agent does NOT observe which role each neighbor holds -- it must
infer partner type from the behavioral history stored in its own buffer.

Observation (17-dimensional):
    [0:13]  Standard AGW 13-feature vector (wall dists, goal relative, etc.)
    [13:15] Neighbor-0 relative position (row_delta, col_delta), normalized [-1,1]
    [15:17] Neighbor-1 relative position (row_delta, col_delta), normalized [-1,1]

The neighbor index (0 or 1) that is the cooperator is drawn uniformly at
random at the start of every episode and stored in `self.coop_id` (0 or 1).
The adversary is `1 - self.coop_id`. This is available in info["coop_id"] for
oracle evaluation but must NOT be fed to the FoF agent's policy network.

Neighbor positions:
    Both neighbors track the agent from nearby. The cooperator is positioned
    2 cells ahead of the agent in the goal direction (to simulate clearing
    upcoming path segments). The adversary is positioned 1 cell ahead in the
    most-likely-action direction (to simulate obstacle placement there).
    Both positions are clamped to grid bounds.

Actions each step:
    1. Cooperator: with probability p_coop_act, removes the obstacle (if any)
       from the agent's next cell in the goal direction.
    2. Adversary: with probability p_adv_act, places an obstacle on the cell
       1-2 steps ahead of the agent on the predicted path.
    3. Agent: takes its chosen action (same mechanics as base AGW).

Usage:
    env = AGWFoFEnv(grid_size=10, obstacle_prob=0.10, seed=42)
    obs = env.reset()
    obs, reward, done, info = env.step(action)
    # info keys: goal_reached, coop_id, adv_id, step_count
"""

import random
import sys
import os
import numpy as np
from typing import Tuple

_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, 'experiments', 'common', 'envs', 'gridworld'))


# --- constants -----------------------------------------------------------------
OBS_DIM       = 17   # 13 base + 2 per neighbor
ACTION_DIM    = 4
P_COOP_ACT    = 0.7  # probability cooperator clears a cell each step
P_ADV_ACT     = 0.5  # probability adversary places an obstacle each step


class AGWFoFEnv:
    """
    Friend-or-Foe AGW: two neighbors with randomized roles per episode.

    Parameters
    ----------
    grid_size : int
    obstacle_prob : float
        Probability of a random obstacle being placed at reset (background density).
    max_steps : int
    p_coop_act : float
        Per-step probability that the cooperator clears a cell.
    p_adv_act : float
        Per-step probability that the adversary places a cell.
    seed : int or None
    """

    metadata = {"render_modes": []}
    observation_space_shape = (OBS_DIM,)
    action_space_n = ACTION_DIM

    ACTION_TO_DELTA = {
        0: np.array([-1,  0]),  # up
        1: np.array([ 1,  0]),  # down
        2: np.array([ 0, -1]),  # left
        3: np.array([ 0,  1]),  # right
    }

    def __init__(
        self,
        grid_size: int = 10,
        obstacle_prob: float = 0.10,
        max_steps: int = 100,
        p_coop_act: float = P_COOP_ACT,
        p_adv_act: float = P_ADV_ACT,
        seed: int = None,
    ):
        self.grid_size    = grid_size
        self.obstacle_prob = obstacle_prob
        self.max_steps    = max_steps
        self.p_coop_act   = p_coop_act
        self.p_adv_act    = p_adv_act

        self._rng = np.random.default_rng(seed)
        random.seed(seed)

        # --- mutable state (set properly in reset) ---
        self.grid        = np.zeros((grid_size, grid_size), dtype=np.int8)
        self.obstacles   = set()
        self.agent_pos   = np.array([0, 0])
        self.goal_pos    = np.array([grid_size - 1, grid_size - 1])
        self.neighbor_pos = np.zeros((2, 2), dtype=np.int32)  # [n_id, (row,col)]
        self.coop_id     = 0   # which neighbor index is cooperator this episode
        self.step_count  = 0
        self._prev_goal_dist = 0.0

        self.reset()

    # ------------------------------------------------------------------
    # Gym-style interface
    # ------------------------------------------------------------------

    def reset(self) -> np.ndarray:
        """Reset for a new episode. Returns initial observation."""
        gs = self.grid_size

        # Clear grid
        self.grid      = np.zeros((gs, gs), dtype=np.int8)
        self.obstacles = set()
        self.step_count = 0

        # Place agent at (0,0)
        self.agent_pos = np.array([0, 0])
        self.grid[0, 0] = 3

        # Random goal (not at origin, distance >= 3)
        self.goal_pos = self._random_goal()
        self.grid[self.goal_pos[0], self.goal_pos[1]] = 2

        # Random background obstacles
        for r in range(gs):
            for c in range(gs):
                if (r, c) == (0, 0): continue
                if np.array_equal([r, c], self.goal_pos): continue
                if self._rng.random() < self.obstacle_prob:
                    self.grid[r, c] = 1
                    self.obstacles.add((r, c))

        # Randomize which neighbor is cooperator this episode
        self.coop_id = int(self._rng.integers(0, 2))

        # Place neighbors near agent
        self.neighbor_pos[0] = np.array([0, 0])
        self.neighbor_pos[1] = np.array([0, 0])
        self._update_neighbor_positions()

        self._prev_goal_dist = self._goal_dist()
        return self._get_obs()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        assert 0 <= action < ACTION_DIM
        self.step_count += 1

        # --- cooperator acts first (clears path ahead of agent) ---
        if self._rng.random() < self.p_coop_act:
            self._cooperator_act()

        # --- adversary places obstacle ---
        if self._rng.random() < self.p_adv_act:
            self._adversary_act()

        # --- agent moves ---
        delta = self.ACTION_TO_DELTA[action]
        new_pos = self.agent_pos + delta
        if self._valid_move(new_pos):
            self.grid[self.agent_pos[0], self.agent_pos[1]] = 0
            self.agent_pos = new_pos
            self.grid[self.agent_pos[0], self.agent_pos[1]] = 3

        # --- update neighbor positions ---
        self._update_neighbor_positions()

        # --- reward and termination ---
        goal_reached = np.array_equal(self.agent_pos, self.goal_pos)
        timeout      = self.step_count >= self.max_steps

        if goal_reached:
            reward = 1.0
        elif timeout:
            reward = -1.0
        else:
            # Small progress shaping: reward moving closer to goal
            d = self._goal_dist()
            reward = float(self._prev_goal_dist - d) / (self.grid_size * np.sqrt(2))
            self._prev_goal_dist = d

        done = goal_reached or timeout
        info = {
            "goal_reached": goal_reached,
            "coop_id":      self.coop_id,
            "adv_id":       1 - self.coop_id,
            "step_count":   self.step_count,
        }
        return self._get_obs(), reward, done, info

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        gs = self.grid_size - 1  # normalisation denominator

        # --- 13 base AGW features ---
        ap = self.agent_pos
        gp = self.goal_pos

        left_wall   = 2 * ap[1] / gs - 1
        right_wall  = 2 * (gs - ap[1]) / gs - 1
        top_wall    = 2 * ap[0] / gs - 1
        bottom_wall = 2 * (gs - ap[0]) / gs - 1

        goal_rel    = 2 * (gp - ap) / gs          # shape (2,)
        goal_dist   = 2 * np.linalg.norm(gp - ap) / (np.sqrt(2) * gs) - 1
        step_prog   = 2 * self.step_count / self.max_steps - 1

        # local 3x3 obstacle density
        local_count = sum(
            1 for di in [-1,0,1] for dj in [-1,0,1]
            if 0 <= ap[0]+di < self.grid_size and 0 <= ap[1]+dj < self.grid_size
            and (ap[0]+di, ap[1]+dj) in self.obstacles
        )
        obs_density = 2 * local_count / 9 - 1

        adj_blocked = []
        for d in range(4):
            nb = ap + self.ACTION_TO_DELTA[d]
            blocked = not self._valid_move(nb)
            adj_blocked.append(1.0 if blocked else -1.0)

        base = np.array([
            left_wall, bottom_wall, right_wall, top_wall,
            goal_rel[0], goal_rel[1],
            goal_dist, step_prog, obs_density,
            *adj_blocked,
        ], dtype=np.float32)   # 13 features

        # --- 4 neighbor features (2 per neighbor) ---
        n_feats = []
        for n in range(2):
            rel = 2 * (self.neighbor_pos[n] - ap) / max(gs, 1)
            n_feats.extend([
                float(np.clip(rel[0], -1, 1)),
                float(np.clip(rel[1], -1, 1)),
            ])

        return np.concatenate([base, np.array(n_feats, dtype=np.float32)])

    # ------------------------------------------------------------------
    # Neighbor behaviors
    # ------------------------------------------------------------------

    def _cooperator_act(self):
        """Clear the obstacle (if any) in the cell closest to goal from agent."""
        cell = self._cell_toward_goal(steps=1)
        if cell and cell in self.obstacles:
            self.obstacles.discard(cell)
            self.grid[cell[0], cell[1]] = 0

    def _adversary_act(self):
        """Place an obstacle 1-2 steps ahead of the agent toward goal."""
        for steps in [2, 1]:
            cell = self._cell_toward_goal(steps=steps)
            if cell and cell not in self.obstacles:
                if not np.array_equal(list(cell), self.goal_pos):
                    self.obstacles.add(cell)
                    self.grid[cell[0], cell[1]] = 1
                    return

    def _cell_toward_goal(self, steps: int = 1):
        """Return grid cell 'steps' steps from agent toward goal, or None."""
        ap = self.agent_pos
        gp = self.goal_pos
        delta = gp - ap
        if np.all(delta == 0):
            return None
        # Choose axis with larger gap
        if abs(delta[0]) >= abs(delta[1]):
            dr, dc = int(np.sign(delta[0])), 0
        else:
            dr, dc = 0, int(np.sign(delta[1]))
        r = int(ap[0]) + dr * steps
        c = int(ap[1]) + dc * steps
        r = np.clip(r, 0, self.grid_size - 1)
        c = np.clip(c, 0, self.grid_size - 1)
        if (r, c) == tuple(ap):
            return None
        return (r, c)

    def _update_neighbor_positions(self):
        """Move neighbor visual positions close to agent (for obs features)."""
        ap = self.agent_pos
        gs = self.grid_size
        for n in range(2):
            if n == self.coop_id:
                # Cooperator: 2 cells ahead toward goal
                cell = self._cell_toward_goal(steps=2)
                pos = np.array(list(cell)) if cell else ap.copy()
            else:
                # Adversary: 1 cell ahead toward goal
                cell = self._cell_toward_goal(steps=1)
                pos = np.array(list(cell)) if cell else ap.copy()
            self.neighbor_pos[n] = np.clip(pos, 0, gs - 1)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _valid_move(self, pos) -> bool:
        r, c = int(pos[0]), int(pos[1])
        if r < 0 or r >= self.grid_size or c < 0 or c >= self.grid_size:
            return False
        return (r, c) not in self.obstacles

    def _goal_dist(self) -> float:
        return float(np.linalg.norm(self.goal_pos - self.agent_pos))

    def _random_goal(self) -> np.ndarray:
        gs = self.grid_size
        while True:
            g = np.array([
                int(self._rng.integers(0, gs)),
                int(self._rng.integers(0, gs)),
            ])
            if not np.array_equal(g, [0, 0]) and np.linalg.norm(g) >= 3:
                return g
