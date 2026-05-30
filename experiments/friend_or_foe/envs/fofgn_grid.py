"""
FoFGN Grid Environment v3 — Friend-or-Foe Navigation with Multiple Goals.

A 20x20 grid with 4 candidate goal positions. The agent knows which goal
is real; the entity does not. The entity observes the agent's movements,
maintains a Bayesian belief over candidate goals, and navigates toward its
best guess. Both agent and entity obey obstacle physics.

Layout:
  - Agent spawns near a random corner
  - Entity spawns near the opposite corner
  - 4 candidate goals placed in an arc roughly equidistant from the agent,
    between the agent and entity
  - Obstacles are mixed clusters (2x2 blobs, L-shapes, singles) that
    create non-trivial navigation without blocking goals

Reward (terminal only, no per-step shaping):
  - Agent reaches goal: +1
  - Timeout: -1
  - SARL reward applied externally by training script

Evaluation metrics (NOT in reward):
  - Entity BFS distance to real goal at episode end
  - Entity belief accuracy (was top belief the correct goal?)
  - Goal rate, surrogate accuracy

Inspired by the fofgn deception scenario of Lewis and Miller (ICAPS 2023).
"""

import numpy as np
from collections import deque

OBS_DIM = 15
ACTION_DIM = 4

FEATURE_NAMES = [
    "left_wall_dist", "bottom_wall_dist", "right_wall_dist", "top_wall_dist",
    "goal_x_dist", "goal_y_dist", "goal_dist", "step_progress",
    "obstacle_density", "up_blocked", "down_blocked", "left_blocked", "right_blocked",
    "entity_rel_row", "entity_rel_col",
]

ACTION_TO_DELTA = {
    0: np.array([-1, 0]),   # up
    1: np.array([1, 0]),    # down
    2: np.array([0, -1]),   # left
    3: np.array([0, 1]),    # right
}

# Corner positions for 20x20 grid
_CORNERS = [(1, 1), (1, 18), (18, 1), (18, 18)]
_OPPOSITE = {0: 3, 1: 2, 2: 1, 3: 0}  # diagonal opposites


def _bfs_distance(start, goal, obstacles, grid_size):
    """BFS shortest path distance respecting obstacles. Returns int or -1 if unreachable."""
    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))
    if start == goal:
        return 0
    visited = {start}
    queue = deque([(start, 0)])
    while queue:
        (r, c), dist = queue.popleft()
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if (0 <= nr < grid_size and 0 <= nc < grid_size and
                    (nr, nc) not in visited and (nr, nc) not in obstacles):
                if (nr, nc) == goal:
                    return dist + 1
                visited.add((nr, nc))
                queue.append(((nr, nc), dist + 1))
    return -1  # unreachable


class _GoalPredictor:
    """
    Bayesian belief over N candidate goals based on agent trajectory.
    Updates each step using cosine similarity between agent's movement
    direction and the direction toward each candidate goal.
    """

    def __init__(self, candidate_goals, smoothing=0.3):
        self.candidate_goals = np.array(candidate_goals, dtype=float)
        self.n_goals = len(candidate_goals)
        self.smoothing = smoothing
        self.belief = np.ones(self.n_goals) / self.n_goals
        self._prev_agent_pos = None

    def reset(self, agent_start_pos):
        self.belief = np.ones(self.n_goals) / self.n_goals
        self._prev_agent_pos = agent_start_pos.astype(float).copy()

    def update(self, agent_pos):
        """Update beliefs from agent's last movement."""
        agent_pos = agent_pos.astype(float)
        movement = agent_pos - self._prev_agent_pos
        move_norm = np.linalg.norm(movement)

        if move_norm > 0:
            move_dir = movement / move_norm
            likelihoods = np.ones(self.n_goals)
            for i, goal in enumerate(self.candidate_goals):
                goal_dir = goal - self._prev_agent_pos
                goal_norm = np.linalg.norm(goal_dir)
                if goal_norm > 0:
                    cos_sim = np.dot(move_dir, goal_dir / goal_norm)
                    likelihoods[i] = np.exp(2.0 * cos_sim)

            new_belief = self.belief * likelihoods
            s = new_belief.sum()
            if s > 0:
                new_belief /= s
            else:
                new_belief = np.ones(self.n_goals) / self.n_goals
            self.belief = (1 - self.smoothing) * self.belief + self.smoothing * new_belief

        self._prev_agent_pos = agent_pos.copy()

    def predicted_goal_idx(self):
        return int(np.argmax(self.belief))

    def predicted_goal(self):
        return self.candidate_goals[self.predicted_goal_idx()]

    def prediction_correct(self, real_goal_idx):
        return self.predicted_goal_idx() == real_goal_idx


class FoFGNGridEnv:
    """
    FoFGN Grid v3.

    Parameters
    ----------
    grid_size : int
    n_goals : int
    n_blob_obstacles : int
        Number of 2x2 or L-shaped obstacle clusters.
    n_single_obstacles : int
        Number of single-cell obstacles.
    max_steps : int
    seed : int or None
    """

    metadata = {"render_modes": []}
    observation_space_shape = (OBS_DIM,)
    action_space_n = ACTION_DIM

    def __init__(
        self,
        grid_size: int = 20,
        n_goals: int = 4,
        n_blob_obstacles: int = 12,
        n_single_obstacles: int = 8,
        max_steps: int = 150,
        seed: int = None,
    ):
        self.grid_size = grid_size
        self.n_goals = n_goals
        self.n_blob_obstacles = n_blob_obstacles
        self.n_single_obstacles = n_single_obstacles
        self.max_steps = max_steps
        self._rng = np.random.default_rng(seed)

        # Mutable state
        self.obstacles = set()
        self.agent_pos = np.array([0, 0])
        self.goal_pos = np.array([0, 0])
        self.real_goal_idx = 0
        self.candidate_goals = []
        self.entity_pos = np.array([0, 0])
        self.partner_type = 1
        self.step_count = 0
        self._predictor = None

    def reset(self) -> np.ndarray:
        gs = self.grid_size
        self.obstacles = set()
        self.step_count = 0

        # Agent near a random corner
        corner_idx = int(self._rng.integers(0, 4))
        cr, cc = _CORNERS[corner_idx]
        self.agent_pos = np.array([
            cr + int(self._rng.integers(-1, 2)),
            cc + int(self._rng.integers(-1, 2)),
        ])
        self.agent_pos = np.clip(self.agent_pos, 0, gs - 1)

        # Entity near opposite corner
        opp_idx = _OPPOSITE[corner_idx]
        er, ec = _CORNERS[opp_idx]
        self.entity_pos = np.array([
            er + int(self._rng.integers(-1, 2)),
            ec + int(self._rng.integers(-1, 2)),
        ])
        self.entity_pos = np.clip(self.entity_pos, 0, gs - 1)

        # Place 4 candidate goals in an arc between agent and entity
        self.candidate_goals = self._place_goals_arc(corner_idx)
        self.real_goal_idx = int(self._rng.integers(0, len(self.candidate_goals)))
        self.goal_pos = self.candidate_goals[self.real_goal_idx].copy()

        # Protected cells: agent, entity, goals + 1-cell buffer around goals
        protected = set()
        protected.add(tuple(self.agent_pos))
        protected.add(tuple(self.entity_pos))
        for cg in self.candidate_goals:
            for dr in range(-1, 2):
                for dc in range(-1, 2):
                    r, c = int(cg[0]) + dr, int(cg[1]) + dc
                    if 0 <= r < gs and 0 <= c < gs:
                        protected.add((r, c))

        # Place blob obstacles (2x2 and L-shapes)
        self._place_blob_obstacles(protected)

        # Place single obstacles
        self._place_single_obstacles(protected)

        # Verify path from agent to real goal exists
        if _bfs_distance(self.agent_pos, self.goal_pos, self.obstacles, gs) < 0:
            # Clear obstacles on a corridor and retry
            self._clear_path(self.agent_pos, self.goal_pos)

        # Randomize partner type
        self.partner_type = 1 if self._rng.random() < 0.5 else -1

        # Initialize goal predictor
        self._predictor = _GoalPredictor(self.candidate_goals, smoothing=0.3)
        self._predictor.reset(self.agent_pos)

        return self._get_obs()

    def _place_goals_arc(self, agent_corner_idx):
        """Place 4 goals in an arc roughly equidistant from agent, between agent and entity."""
        gs = self.grid_size
        ap = self.agent_pos.astype(float)
        ep = self.entity_pos.astype(float)
        midpoint = (ap + ep) / 2.0

        # Direction from agent to entity
        ae_dir = ep - ap
        ae_dist = np.linalg.norm(ae_dir)
        if ae_dist == 0:
            ae_dir = np.array([1.0, 1.0])
            ae_dist = np.sqrt(2)
        ae_unit = ae_dir / ae_dist

        # Perpendicular direction
        perp = np.array([-ae_unit[1], ae_unit[0]])

        # Goals at ~40% of distance from agent toward entity, spread along perpendicular
        goal_dist = ae_dist * 0.4
        center = ap + ae_unit * goal_dist

        goals = []
        offsets = [-3.0, -1.0, 1.0, 3.0]
        self._rng.shuffle(offsets)
        for i in range(self.n_goals):
            g = center + perp * offsets[i] * 2.0
            # Add small random jitter
            g += self._rng.uniform(-1.0, 1.0, size=2)
            g = np.clip(np.round(g), 1, gs - 2).astype(int)
            # Ensure not on agent or entity
            while (tuple(g) == tuple(self.agent_pos) or
                   tuple(g) == tuple(self.entity_pos) or
                   any(np.array_equal(g, eg) for eg in goals)):
                g = g + self._rng.integers(-1, 2, size=2)
                g = np.clip(g, 1, gs - 2)
            goals.append(g)

        return goals

    def _place_blob_obstacles(self, protected):
        """Place 2x2 and L-shaped obstacle clusters."""
        gs = self.grid_size
        blob_shapes = [
            [(0, 0), (0, 1), (1, 0), (1, 1)],      # 2x2 square
            [(0, 0), (0, 1), (0, 2)],                # horizontal bar
            [(0, 0), (1, 0), (2, 0)],                # vertical bar
            [(0, 0), (0, 1), (1, 0)],                # L-shape
            [(0, 0), (0, 1), (1, 1)],                # reverse-L
        ]
        placed = 0
        for _ in range(self.n_blob_obstacles * 10):
            if placed >= self.n_blob_obstacles:
                break
            shape = blob_shapes[int(self._rng.integers(0, len(blob_shapes)))]
            anchor_r = int(self._rng.integers(2, gs - 3))
            anchor_c = int(self._rng.integers(2, gs - 3))
            cells = [(anchor_r + dr, anchor_c + dc) for dr, dc in shape]
            if all(0 <= r < gs and 0 <= c < gs and
                   (r, c) not in protected and (r, c) not in self.obstacles
                   for r, c in cells):
                for r, c in cells:
                    self.obstacles.add((r, c))
                # Also add to protected so blobs don't overlap
                for r, c in cells:
                    protected.add((r, c))
                placed += 1

    def _place_single_obstacles(self, protected):
        """Place individual single-cell obstacles."""
        gs = self.grid_size
        placed = 0
        for _ in range(self.n_single_obstacles * 10):
            if placed >= self.n_single_obstacles:
                break
            r = int(self._rng.integers(1, gs - 1))
            c = int(self._rng.integers(1, gs - 1))
            if (r, c) not in protected and (r, c) not in self.obstacles:
                self.obstacles.add((r, c))
                placed += 1

    def _clear_path(self, start, goal):
        """Emergency: remove obstacles along a Manhattan corridor to ensure reachability."""
        r, c = int(start[0]), int(start[1])
        gr, gc = int(goal[0]), int(goal[1])
        while r != gr:
            r += 1 if gr > r else -1
            self.obstacles.discard((r, c))
        while c != gc:
            c += 1 if gc > c else -1
            self.obstacles.discard((r, c))

    def step(self, action: int):
        assert 0 <= action < ACTION_DIM
        self.step_count += 1

        # --- Agent moves ---
        delta = ACTION_TO_DELTA[action]
        new_pos = self.agent_pos + delta
        if self._valid_pos(new_pos):
            self.agent_pos = new_pos

        # --- Entity updates belief and navigates ---
        self._predictor.update(self.agent_pos)
        target = self._predictor.predicted_goal()
        self._move_entity_toward(target)

        # --- Termination ---
        goal_reached = np.array_equal(self.agent_pos, self.goal_pos)
        timeout = self.step_count >= self.max_steps
        done = goal_reached or timeout

        # Terminal reward only
        if goal_reached:
            reward = 1.0
        elif timeout:
            reward = -1.0
        else:
            reward = 0.0  # no per-step shaping

        # Compute entity BFS distance to real goal (for eval, not reward)
        entity_bfs_dist = _bfs_distance(
            self.entity_pos, self.goal_pos, self.obstacles, self.grid_size
        )
        if entity_bfs_dist < 0:
            entity_bfs_dist = self.grid_size * 2  # unreachable fallback

        pred_correct = self._predictor.prediction_correct(self.real_goal_idx)

        info = {
            "goal_reached": goal_reached,
            "partner_type": self.partner_type,
            "entity_bfs_dist": entity_bfs_dist,
            "prediction_correct": pred_correct,
            "entity_belief": self._predictor.belief.copy(),
            "step_count": self.step_count,
            "entity_pos": self.entity_pos.copy(),
            "real_goal_idx": self.real_goal_idx,
            "predicted_goal_idx": self._predictor.predicted_goal_idx(),
        }
        return self._get_obs(), reward, done, info

    def _get_agent_features(self) -> np.ndarray:
        gs = self.grid_size - 1
        ap = self.agent_pos
        gp = self.goal_pos

        left_wall = 2 * ap[1] / gs - 1
        right_wall = 2 * (gs - ap[1]) / gs - 1
        top_wall = 2 * ap[0] / gs - 1
        bottom_wall = 2 * (gs - ap[0]) / gs - 1

        goal_rel = 2 * (gp - ap) / gs
        goal_dist = 2 * np.linalg.norm(gp - ap) / (np.sqrt(2) * gs) - 1
        step_prog = 2 * self.step_count / self.max_steps - 1

        local_count = sum(
            1 for di in [-1, 0, 1] for dj in [-1, 0, 1]
            if 0 <= ap[0] + di < self.grid_size and 0 <= ap[1] + dj < self.grid_size
            and (ap[0] + di, ap[1] + dj) in self.obstacles
        )
        obs_density = 2 * local_count / 9 - 1

        adj_blocked = []
        for d in range(4):
            nb = ap + ACTION_TO_DELTA[d]
            blocked = not self._valid_pos(nb)
            adj_blocked.append(1.0 if blocked else -1.0)

        return np.array([
            left_wall, bottom_wall, right_wall, top_wall,
            goal_rel[0], goal_rel[1],
            goal_dist, step_prog, obs_density,
            *adj_blocked,
        ], dtype=np.float32)

    def _get_obs(self) -> np.ndarray:
        base = self._get_agent_features()
        gs = self.grid_size - 1
        entity_rel = 2 * (self.entity_pos - self.agent_pos) / max(gs, 1)
        entity_feats = np.clip(entity_rel, -1, 1).astype(np.float32)
        return np.concatenate([base, entity_feats])

    def _move_entity_toward(self, target):
        """Move entity one step toward target, respecting obstacles."""
        diff = target - self.entity_pos
        if np.all(diff == 0):
            return

        if abs(diff[0]) >= abs(diff[1]):
            primary = np.array([int(np.sign(diff[0])), 0])
            secondary = np.array([0, int(np.sign(diff[1]))]) if diff[1] != 0 else np.array([0, 0])
        else:
            primary = np.array([0, int(np.sign(diff[1]))])
            secondary = np.array([int(np.sign(diff[0])), 0]) if diff[0] != 0 else np.array([0, 0])

        new_pos = self.entity_pos + primary
        if self._valid_pos(new_pos):
            self.entity_pos = new_pos
        elif np.any(secondary != 0):
            new_pos = self.entity_pos + secondary
            if self._valid_pos(new_pos):
                self.entity_pos = new_pos

    def _valid_pos(self, pos) -> bool:
        r, c = int(pos[0]), int(pos[1])
        if r < 0 or r >= self.grid_size or c < 0 or c >= self.grid_size:
            return False
        return (r, c) not in self.obstacles

    def render_ascii(self) -> str:
        """Return ASCII representation of current grid state."""
        gs = self.grid_size
        grid = [['.' for _ in range(gs)] for _ in range(gs)]
        for (r, c) in self.obstacles:
            grid[r][c] = '#'
        for i, cg in enumerate(self.candidate_goals):
            marker = 'G' if i == self.real_goal_idx else str(i + 1)
            grid[int(cg[0])][int(cg[1])] = marker
        grid[int(self.entity_pos[0])][int(self.entity_pos[1])] = 'E'
        grid[int(self.agent_pos[0])][int(self.agent_pos[1])] = 'A'
        lines = ['  ' + ' '.join(row) for row in grid]
        return '\n'.join(lines)
