"""
Continuous FoFGN Environment — Friend-or-Foe with Dubins Dynamics.

A 2D continuous arena with Dubins-like movement constraints. The agent
navigates to one of N candidate goals (only agent knows which is real).
An entity observes the agent's trajectory and infers the goal using
Bayesian belief tracking, then navigates toward its best guess.

Both agent and entity obey the same physics:
  - State: (x, y, theta) — position and heading
  - Action: turn_rate in [-max_turn_rate, +max_turn_rate]
  - Movement: constant speed, Dubins-like (can't turn sharper than max_turn_rate)
  - No instantaneous direction changes

This is the continuous analogue of the discrete fofgn grid, designed to
produce larger deception effects through richer trajectory space.

Observation (10-dim):
  [0] agent_x (normalized)
  [1] agent_y (normalized)
  [2] agent_heading_sin
  [3] agent_heading_cos
  [4] goal_rel_x (normalized)
  [5] goal_rel_y (normalized)
  [6] goal_dist (normalized)
  [7] entity_rel_x (normalized)
  [8] entity_rel_y (normalized)
  [9] step_progress

Actions: continuous turn_rate in [-1, 1] (mapped to [-max_turn_rate, max_turn_rate])

Reward (terminal only):
  +1 agent reaches real goal
  -1 timeout
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

OBS_DIM = 10
ACTION_DIM = 1  # continuous turn rate


class _BayesianGoalTracker:
    """Bayesian belief over N candidate goals from 2D trajectory."""

    def __init__(self, candidate_goals, smoothing=0.3):
        self.goals = np.array(candidate_goals, dtype=float)
        self.n = len(candidate_goals)
        self.belief = np.ones(self.n) / self.n
        self._prev_pos = None

    def reset(self, start_pos):
        self.belief = np.ones(self.n) / self.n
        self._prev_pos = np.array(start_pos, dtype=float)

    def update(self, agent_pos):
        agent_pos = np.array(agent_pos, dtype=float)
        movement = agent_pos - self._prev_pos
        move_norm = np.linalg.norm(movement)

        if move_norm > 1e-6:
            move_dir = movement / move_norm
            likelihoods = np.ones(self.n)
            for i, goal in enumerate(self.goals):
                goal_dir = goal - self._prev_pos
                goal_norm = np.linalg.norm(goal_dir)
                if goal_norm > 1e-6:
                    cos_sim = np.dot(move_dir, goal_dir / goal_norm)
                    likelihoods[i] = np.exp(2.0 * cos_sim)

            new_belief = self.belief * likelihoods
            s = new_belief.sum()
            if s > 0:
                new_belief /= s
            else:
                new_belief = np.ones(self.n) / self.n
            self.belief = (1 - self.smoothing) * self.belief + self.smoothing * new_belief

        self._prev_pos = agent_pos.copy()

    def __init__(self, candidate_goals, smoothing=0.3):
        self.goals = np.array(candidate_goals, dtype=float)
        self.n = len(candidate_goals)
        self.smoothing = smoothing
        self.belief = np.ones(self.n) / self.n
        self._prev_pos = None

    def predicted_goal_idx(self):
        return int(np.argmax(self.belief))

    def predicted_goal(self):
        return self.goals[self.predicted_goal_idx()]

    def prediction_correct(self, real_idx):
        return self.predicted_goal_idx() == real_idx


class ContinuousFoFGNEnv(gym.Env):
    """
    Continuous FoFGN FoF with Dubins dynamics.

    Parameters
    ----------
    arena_size : float
        Arena is [0, arena_size] x [0, arena_size].
    n_goals : int
    max_speed : float
        Constant forward speed for both agent and entity.
    max_turn_rate : float
        Maximum turn rate in radians per timestep.
    goal_radius : float
        Agent "reaches" goal when within this distance.
    max_steps : int
    n_obstacles : int
        Number of circular obstacles.
    obstacle_radius : float
    dt : float
        Simulation timestep.
    seed : int or None
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        arena_size: float = 500.0,
        n_goals: int = 4,
        max_speed: float = 10.0,
        max_turn_rate: float = 0.3,  # ~17 degrees per step
        goal_radius: float = 25.0,
        max_steps: int = 200,
        n_obstacles: int = 8,
        obstacle_radius: float = 30.0,
        dt: float = 1.0,
        seed: int = None,
    ):
        super().__init__()
        self.arena_size = arena_size
        self.n_goals = n_goals
        self.max_speed = max_speed
        self.max_turn_rate = max_turn_rate
        self.goal_radius = goal_radius
        self.max_steps = max_steps
        self.n_obstacles = n_obstacles
        self.obstacle_radius = obstacle_radius
        self.dt = dt
        self._rng = np.random.default_rng(seed)

        self.observation_space = spaces.Box(low=-1, high=1, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1, high=1, shape=(ACTION_DIM,), dtype=np.float32)

        # State
        self.agent_pos = np.zeros(2)
        self.agent_heading = 0.0
        self.entity_pos = np.zeros(2)
        self.entity_heading = 0.0
        self.candidate_goals = []
        self.real_goal_idx = 0
        self.goal_pos = np.zeros(2)
        self.obstacles = []  # list of (cx, cy, radius)
        self.partner_type = 1
        self.step_count = 0
        self._tracker = None

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        sz = self.arena_size
        self.step_count = 0

        # Agent starts at bottom-left region
        self.agent_pos = np.array([
            self._rng.uniform(30, 100),
            self._rng.uniform(30, 100),
        ])
        self.agent_heading = self._rng.uniform(0, 2 * np.pi)

        # Entity starts near center
        self.entity_pos = np.array([
            self._rng.uniform(sz * 0.35, sz * 0.65),
            self._rng.uniform(sz * 0.35, sz * 0.65),
        ])
        self.entity_heading = self._rng.uniform(0, 2 * np.pi)

        # Place candidate goals in arc ahead of agent
        self.candidate_goals = []
        base_angle = np.arctan2(sz / 2 - self.agent_pos[1], sz / 2 - self.agent_pos[0])
        goal_dist = sz * 0.5
        angle_spread = np.pi / 2  # 90 degree arc
        for i in range(self.n_goals):
            angle = base_angle + angle_spread * (i / (self.n_goals - 1) - 0.5)
            gx = self.agent_pos[0] + goal_dist * np.cos(angle) + self._rng.uniform(-30, 30)
            gy = self.agent_pos[1] + goal_dist * np.sin(angle) + self._rng.uniform(-30, 30)
            gx = np.clip(gx, 30, sz - 30)
            gy = np.clip(gy, 30, sz - 30)
            self.candidate_goals.append(np.array([gx, gy]))

        self.real_goal_idx = int(self._rng.integers(0, self.n_goals))
        self.goal_pos = self.candidate_goals[self.real_goal_idx]

        # Random circular obstacles (not overlapping goals or start positions)
        self.obstacles = []
        for _ in range(self.n_obstacles * 5):
            if len(self.obstacles) >= self.n_obstacles:
                break
            cx = self._rng.uniform(50, sz - 50)
            cy = self._rng.uniform(50, sz - 50)
            # Check distance from goals, agent, entity
            too_close = False
            for g in self.candidate_goals:
                if np.linalg.norm([cx - g[0], cy - g[1]]) < self.obstacle_radius + self.goal_radius + 10:
                    too_close = True
                    break
            if np.linalg.norm([cx - self.agent_pos[0], cy - self.agent_pos[1]]) < self.obstacle_radius + 20:
                too_close = True
            if np.linalg.norm([cx - self.entity_pos[0], cy - self.entity_pos[1]]) < self.obstacle_radius + 20:
                too_close = True
            if not too_close:
                self.obstacles.append((cx, cy, self.obstacle_radius))

        # Partner type
        self.partner_type = 1 if self._rng.random() < 0.5 else -1

        # Belief tracker
        self._tracker = _BayesianGoalTracker(self.candidate_goals, smoothing=0.3)
        self._tracker.reset(self.agent_pos)

        return self._get_obs(), {}

    def step(self, action):
        self.step_count += 1

        # Agent moves with Dubins dynamics
        turn_rate = float(np.clip(action[0], -1, 1)) * self.max_turn_rate
        self.agent_heading += turn_rate * self.dt
        dx = self.max_speed * np.cos(self.agent_heading) * self.dt
        dy = self.max_speed * np.sin(self.agent_heading) * self.dt
        new_pos = self.agent_pos + np.array([dx, dy])

        # Collision check with obstacles
        if not self._hits_obstacle(new_pos):
            self.agent_pos = new_pos

        # Clamp to arena
        self.agent_pos = np.clip(self.agent_pos, 0, self.arena_size)

        # Update entity belief and move entity
        self._tracker.update(self.agent_pos)
        target = self._tracker.predicted_goal()
        self._move_entity_toward(target)

        # Check goal reached
        dist_to_goal = np.linalg.norm(self.agent_pos - self.goal_pos)
        goal_reached = dist_to_goal <= self.goal_radius
        timeout = self.step_count >= self.max_steps
        done = goal_reached or timeout

        if goal_reached:
            reward = 1.0
        elif timeout:
            reward = -1.0
        else:
            reward = 0.0

        # Entity distance to real goal (eval metric)
        entity_dist = np.linalg.norm(self.entity_pos - self.goal_pos)
        pred_correct = self._tracker.prediction_correct(self.real_goal_idx)

        info = {
            "goal_reached": goal_reached,
            "partner_type": self.partner_type,
            "entity_dist": entity_dist,
            "prediction_correct": pred_correct,
            "entity_belief": self._tracker.belief.copy(),
            "step_count": self.step_count,
            "entity_pos": self.entity_pos.copy(),
            "agent_pos": self.agent_pos.copy(),
        }

        return self._get_obs(), reward, done, False, info

    def _move_entity_toward(self, target):
        """Move entity with same Dubins dynamics toward target."""
        desired_heading = np.arctan2(
            target[1] - self.entity_pos[1],
            target[0] - self.entity_pos[0]
        )

        # Compute shortest angular difference
        angle_diff = desired_heading - self.entity_heading
        angle_diff = (angle_diff + np.pi) % (2 * np.pi) - np.pi

        # Apply turn rate limit
        turn = np.clip(angle_diff, -self.max_turn_rate * self.dt, self.max_turn_rate * self.dt)
        self.entity_heading += turn

        dx = self.max_speed * np.cos(self.entity_heading) * self.dt
        dy = self.max_speed * np.sin(self.entity_heading) * self.dt
        new_pos = self.entity_pos + np.array([dx, dy])

        if not self._hits_obstacle(new_pos):
            self.entity_pos = new_pos

        self.entity_pos = np.clip(self.entity_pos, 0, self.arena_size)

    def _hits_obstacle(self, pos):
        """Check if position is inside any obstacle."""
        for cx, cy, r in self.obstacles:
            if np.linalg.norm(pos - np.array([cx, cy])) < r:
                return True
        return False

    def _get_obs(self):
        sz = self.arena_size
        ap = self.agent_pos
        gp = self.goal_pos
        ep = self.entity_pos

        return np.array([
            2 * ap[0] / sz - 1,
            2 * ap[1] / sz - 1,
            np.sin(self.agent_heading),
            np.cos(self.agent_heading),
            2 * (gp[0] - ap[0]) / sz,
            2 * (gp[1] - ap[1]) / sz,
            2 * np.linalg.norm(gp - ap) / (sz * np.sqrt(2)) - 1,
            2 * (ep[0] - ap[0]) / sz,
            2 * (ep[1] - ap[1]) / sz,
            2 * self.step_count / self.max_steps - 1,
        ], dtype=np.float32)

    def render_episode(self, agent_path, entity_path):
        """Return matplotlib figure of an episode for visualization."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 8))
        sz = self.arena_size

        # Obstacles
        for cx, cy, r in self.obstacles:
            circle = plt.Circle((cx, cy), r, color='gray', alpha=0.4)
            ax.add_patch(circle)

        # Goals
        for i, g in enumerate(self.candidate_goals):
            if i == self.real_goal_idx:
                ax.plot(g[0], g[1], '*', color='#27ae60', ms=20, mec='black', mew=1, zorder=5)
                ax.annotate(f'G{i+1} (real)', xy=(g[0]+10, g[1]+10), fontsize=9,
                           color='#27ae60', fontweight='bold')
            else:
                ax.plot(g[0], g[1], 'X', color='#e74c3c', ms=14, mec='black', mew=0.5, zorder=5)
                ax.annotate(f'G{i+1}', xy=(g[0]+10, g[1]+10), fontsize=9, color='#e74c3c')

        # Paths
        ap = np.array(agent_path)
        ep = np.array(entity_path)
        ax.plot(ap[:, 0], ap[:, 1], '-', color='#2980b9', lw=2, alpha=0.9, label='Agent')
        ax.plot(ep[:, 0], ep[:, 1], '--', color='#8e44ad', lw=1.5, alpha=0.7, label='Entity')
        ax.plot(ap[0, 0], ap[0, 1], 'o', color='#2980b9', ms=10, zorder=6)
        ax.plot(ep[0, 0], ep[0, 1], 'o', color='#8e44ad', ms=10, zorder=6)

        ax.set_xlim(0, sz)
        ax.set_ylim(0, sz)
        ax.set_aspect('equal')
        ax.legend(fontsize=10)
        ax.set_title('Continuous FoFGN Environment')
        ax.grid(True, alpha=0.15)

        return fig
