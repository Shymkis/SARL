import csv
import glob
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import os
import sys
import pandas as pd

# Add project root to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

import Objects
import policies as polc
import random
import Trajectory_Planner as tp
import wta
# RL agent imports
from models.rl_agent import RLAgent
from models.dqn_agent import DQNAgent
from models.ppo_agent import PPOAgent
from models.ddpg_agent import DDPGAgent
from models.td3_agent import TD3Agent
# Surrogate model imports
from surrogates.decision_tree import learn_decision_tree, entropy
from surrogates.random_forest import RandomForestSurrogate
from surrogates.linear_regression import LinearRegressionSurrogate

class SharksAndMinnows:
    def __init__(self, 
                 dt: float = 0.1, sim_duration: int = 600, boundary_size: int = 1000,
                 num_minnows: int = 1, minnow_start_y: int | None = None, max_minnow_speed: int = 2, rand_minnow_speed: bool = False, max_minnow_w: int = 3, rand_minnow_w: bool = False, minnow_policy = polc.pure_pursuit,
                 num_sharks: int = 1, shark_start_y: int | None = None, max_shark_speed: int = 5, rand_shark_speed: bool = False, max_shark_w: int = 5, rand_shark_w: bool = False, shark_policy = polc.pure_pursuit, capture_radius: int = 50,
                 minnow_agent: RLAgent | None = None, shark_agent: RLAgent | None = None, surr_weight: float = 0.0,
                 rendering: bool = False):
        """ We're playing Sharks and Minnows!

        Args:
            dt (float, optional): Length of timestep in seconds. Defaults to 0.1.
            sim_duration (int, optional): Simulation length in seconds. Defaults to 600.
            boundary_size (int, optional): Size of the simulation boundary in meters. Defaults to 1000.
            num_minnows (int, optional): Number of minnows. Defaults to 1.
            minnow_start_y (int | None, optional): Starting y-coordinate for minnows. Defaults to None.
            max_minnow_speed (int, optional): Maximum minnow speed. Defaults to 2.
            rand_minnow_speed (bool, optional): Whether minnow speed should be sampled randomly. Defaults to False.
            max_minnow_w (int, optional): Maximum minnow turning width. Defaults to 3.
            rand_minnow_w (bool, optional): Whether minnow turning width should be sampled randomly. Defaults to False.
            minnow_policy (function, optional): Policy function for minnows. Defaults to polc.pure_pursuit.
            num_sharks (int, optional): Number of sharks. Defaults to 1.
            shark_start_y (int | None, optional): Starting y-coordinate for sharks. Defaults to None.
            max_shark_speed (int, optional): Maximum shark speed. Defaults to 5.
            rand_shark_speed (bool, optional): Whether shark speed should be sampled randomly. Defaults to False.
            max_shark_w (int, optional): Maximum shark turning width. Defaults to 5.
            rand_shark_w (bool, optional): Whether shark turning width should be sampled randomly. Defaults to False.
            shark_policy (function, optional): Policy function for sharks. Defaults to polc.pure_pursuit.
            shark_appetite (int, optional): Number of minnows a single shark can capture in one simulation. Defaults to 1.
            capture_radius (int, optional): Radius in which a shark captures a minnow. Defaults to 50.
            minnow_agent (RLAgent | None, optional): RL agent model to train as a minnow during the simulation. Defaults to None.
            shark_agent (RLAgent | None, optional): RL agent model to train as a shark during the simulation. Defaults to None.
            surr_weight (float, optional): Weight of the surrogate penalty in the reward function. Defaults to 0.0.
            rendering (bool, optional): Whether to render the final trajectories after the simulation. Defaults to False.
        """
        # Initialize the trajectory planner
        self.t_p = tp.Trajectory_Planner()

        # Simulation environment parameters
        self.dt = dt
        self.num_timesteps = int(sim_duration / dt)
        self.current_time = 0
        self.boundary_size = boundary_size

        # Minnow parameters
        self.num_minnows = num_minnows
        self.minnow_start_y = minnow_start_y
        self.max_minnow_speed = max_minnow_speed
        self.rand_minnow_speed = rand_minnow_speed
        self.max_minnow_w = max_minnow_w
        self.rand_minnow_w = rand_minnow_w
        self.minnow_policy = minnow_policy

        # Shark parameters
        self.num_sharks = num_sharks
        self.shark_start_y = shark_start_y
        self.max_shark_speed = max_shark_speed
        self.rand_shark_speed = rand_shark_speed
        self.max_shark_w = max_shark_w
        self.rand_shark_w = rand_shark_w
        self.shark_policy = shark_policy
        self.capture_radius = capture_radius

        # Create sharks and minnows
        self.minnows = {}
        self.sharks = {}
        self.create_minnows()
        self.create_sharks()
        self.minnow_status = np.zeros(num_minnows)
        self.shark_status = np.zeros(num_sharks)

        # RL agent parameters
        self.minnow_agent = minnow_agent
        self.minnow_agent_type = minnow_agent.__class__.__name__.replace("Agent", "").lower() if minnow_agent else None
        self.shark_agent = shark_agent
        self.shark_agent_type = shark_agent.__class__.__name__.replace("Agent", "").lower() if shark_agent else None
        self.surr_weight = surr_weight

        # Visualization parameters
        self.rendering = rendering

    def reset(self):
        """ Resets the environment for a new episode. """
        # Reset trajectory planner
        plt.close('all')
        self.t_p = tp.Trajectory_Planner()

        # Reset sharks and minnows
        self.minnows = {}
        self.sharks = {}
        self.create_minnows()
        self.create_sharks()
        self.minnow_status = np.zeros(self.num_minnows)
        self.shark_status = np.zeros(self.num_sharks)

        # Reset time
        self.current_time = 0

    def check_done(self):
        """ Checks if the game is over.
        - If all minnows have reached a terminal state then we stop
        - If all sharks have reached their appetite or died, minnows must still reach the right boundary to win
        """
        # Continue if any minnow is still alive
        for m in self.minnow_status:
            if m == 0: return False
        return True

    def v_to_theta(self, pur, v):
        """ Converts a velocity vector to a theta value for a Dubin object.

        Args:
            pur: The pursuer (Dubin object) whose theta we want to update
            v: The velocity vector (vx, vy) to convert

        Returns:
            float: The angle in radians that the pursuer should turn to match the velocity vector
        """
        vx, vy = v
        new_theta = np.arctan2(vy, vx)
        cur_theta = pur.theta
        raw_v = new_theta - cur_theta
        return (raw_v + np.pi) % (2 * np.pi) - np.pi

    def get_velocities(self, agents_to_update, agents_in_group, policy, wta=None):
        """ Calculates the velocities for a set of agents based on a policy and a worker-task-assignment (WTA) mechanism.

        Args:
            agents_to_update (dict): Dictionary of agents to update velocities for.
            agents_in_group (dict): Dictionary of agents to consider for WTA assignments.
            policy (function): The policy function to use for calculating velocities.
            wta (function, optional): WTA function to determine assignments between agents_to_update and agents_in_group.
        """
        assignments = []
        if wta is not None:
            assignments = wta(agents_to_update, agents_in_group)
        for assignment in assignments:
            pur = assignment[0]
            tar = assignment[1]
            policy_name = policy.__name__
            if policy_name == "pure_pursuit":
                v = policy(pur, tar)
            elif policy_name == "intercept":
                # intercept(p_x, p_y, t_x, t_y, t_vx, t_vy, speed, current_time, time_final)
                v = policy(pur, tar, self.current_time, self.num_timesteps)
            elif policy_name == "evade_perpendicular":
                # evade_perpendicular(p)
                v = policy(pur)
            elif policy_name == "evade_greedy":
                # evade_greedy(purs, t, n, threshold, width, height)
                v = policy(pur, tar, 8, 150, self.boundary_size, self.boundary_size)
            elif policy_name == "test_dubin_straight" or policy_name == "test_dubin_turn" or policy_name == "test_dubin_max_constraint":
                v = policy()
            elif policy_name == "explore":
                v = policy(pur, tar, self.current_time, self.num_timesteps)
            else:
                v = policy()
            if pur.__class__ == Objects.Point:
                pur.new_vx = v[0]
                pur.new_vy = v[1]
            elif pur.__class__ == Objects.Dubin:
                pur.new_w = self.v_to_theta(pur, v)

    def create_minnows(self):
        """ Creates minnow objects in the environment. """
        for i in range(self.num_minnows):
            name = f"minnow{i}"
            minnow_speed = np.random.choice(np.arange(1, self.max_minnow_speed + 1)) if self.rand_minnow_speed else self.max_minnow_speed
            minnow_w = np.random.choice(np.arange(1, self.max_minnow_w + 1)) if self.rand_minnow_w else self.max_minnow_w
            # Positions
            x = 0
            y = np.random.choice(np.arange(0, self.boundary_size + 1)) if self.minnow_start_y is None else self.minnow_start_y
            z = 0
            # Velocities
            vx = 1
            vy = 0
            vz = 0
            center = np.array([x, y, z])
            v = np.array([vx, vy, vz]) * minnow_speed
            self.t_p.create_dubin(name, center, v, minnow_w, self.dt, "blue")
            self.minnows[name] = self.t_p.objects[name]

    def create_sharks(self):
        """ Creates shark objects in the environment. """
        for i in range(self.num_sharks):
            name = f"shark{i}"
            shark_speed = np.random.choice(np.arange(1, self.max_shark_speed + 1)) if self.rand_shark_speed else self.max_shark_speed
            shark_w = np.random.choice(np.arange(1, self.max_shark_w + 1)) if self.rand_shark_w else self.max_shark_w
            # Positions
            x = self.boundary_size
            y = np.random.choice(np.arange(0, self.boundary_size + 1)) if self.shark_start_y is None else self.shark_start_y
            z = 0
            # Velocities
            vx = -1
            vy = 0
            vz = 0
            center = np.array([x, y, z])
            v = np.array([vx, vy, vz]) * shark_speed
            self.t_p.create_dubin(name, center, v, shark_w, self.dt, "red")
            self.sharks[name] = self.t_p.objects[name]

    def check_for_hits(self):
        """ Checks for collisions between minnows and sharks, and updates their statuses accordingly. """
        for m in range(len(self.minnows)):
            if self.minnow_status[m] == 0:
                t = self.minnows[f"minnow{m}"]
                t_pos = np.array([t.x, t.y, t.z])
                for s in range(len(self.sharks)):
                    if self.shark_status[s] == 0:
                        p = self.sharks[f"shark{s}"]
                        p_pos = np.array([p.x, p.y, p.z])
                        dist = np.linalg.norm(t_pos - p_pos)
                        if dist < self.capture_radius:
                            self.minnow_status[m] = -1
                            self.shark_status[s] = 1
                closest_border_point = np.array([self.boundary_size, t.y, t.z])
                dist = np.linalg.norm(closest_border_point - t_pos)
                if dist < self.capture_radius:
                    self.minnow_status[m] = 1
                    self.shark_status[0] = -1

    def check_for_wall_deaths(self):
        """Check if any minnow or shark has hit a wall (after the first timestep) and mark them as dead."""
        if self.current_time == 0:
            return
        # Check minnows
        for m in range(len(self.minnows)):
            if self.minnow_status[m] == 0:
                minnow = self.minnows[f"minnow{m}"]
                if (
                    minnow.x <= 0 or minnow.x >= self.boundary_size or
                    minnow.y <= 0 or minnow.y >= self.boundary_size
                ):
                    self.minnow_status[m] = -1
        # Check sharks
        for s in range(len(self.sharks)):
            if self.shark_status[s] == 0:
                shark = self.sharks[f"shark{s}"]
                if (
                    shark.x <= 0 or shark.x >= self.boundary_size or
                    shark.y <= 0 or shark.y >= self.boundary_size
                ):
                    self.shark_status[s] = -1

    def apply_velocities(self):
        """ Applies the new velocities to the objects in the trajectory planner. """
        for obj in self.t_p.objects:
            if self.t_p.objects[obj].__class__ == Objects.Point:
                if self.t_p.objects[obj].new_vx is not None:
                    n_vx = self.t_p.objects[obj].new_vx.copy()
                    n_vy = self.t_p.objects[obj].new_vy.copy()
                    self.t_p.objects[obj].vx = n_vx
                    self.t_p.objects[obj].vy = n_vy
                    self.t_p.objects[obj].new_vx = None
                    self.t_p.objects[obj].new_vy = None
                else:
                    self.t_p.objects[obj].vx = 0
                    self.t_p.objects[obj].vy = 0
                self.t_p.objects[obj].x_dot = np.array([self.t_p.objects[obj].vx, self.t_p.objects[obj].vy])
            elif self.t_p.objects[obj].__class__ == Objects.Dubin:
                if self.t_p.objects[obj].new_w is not None:
                    n_w = self.t_p.objects[obj].new_w.copy()
                    self.t_p.objects[obj].w = n_w
                    self.t_p.objects[obj].new_w = None
                else:
                    self.t_p.objects[obj].w = np.float64(0)
                self.t_p.objects[obj].apply_control_constraint()

    def update_states(self):
        """ Updates the states of all objects in the trajectory planner. """
        for obj in self.t_p.objects:
            self.t_p.objects[obj].step()

    def add_positions_for_rendering(self):
        """ Adds the current positions of minnows and sharks to their respective plot points for rendering. """
        for m in range(len(self.minnows)):
            if self.minnow_status[m] == 0:
                cur_m = self.minnows[f"minnow{m}"]
                cur_m.plot_points_x.append(cur_m.x)
                cur_m.plot_points_y.append(cur_m.y)
                cur_m.plot_points_z.append(cur_m.z)
        for s in range(len(self.sharks)):
            if self.shark_status[s] == 0:
                cur_s = self.sharks[f"shark{s}"]
                cur_s.plot_points_x.append(cur_s.x)
                cur_s.plot_points_y.append(cur_s.y)
                cur_s.plot_points_z.append(cur_s.z)

    def render(self):
        """ Renders the final trajectories using the positions of sharks and minnows. """
        for m in self.minnows:
            minnow = self.minnows[m]
            self.t_p.initial_scene.shapes[m] = [(minnow.plot_points_x, minnow.plot_points_y, minnow.plot_points_z), "blue"]
        for s in self.sharks:
            shark = self.sharks[s]
            self.t_p.initial_scene.shapes[s] = [(shark.plot_points_x, shark.plot_points_y, shark.plot_points_z), "red"]
        self.t_p.initial_scene.ax.view_init(elev=90, azim=-90)  # Top-down view on XY-plane
        self.t_p.initial_scene.render_shapes()

    def animate_render(self, save_path=None, interval=None, auto_close=True):
        """
        Animate the final trajectories of minnows and sharks using matplotlib.animation.FuncAnimation.
        If save_path is provided, saves the animation as a .mp4 or .gif file.
        Automatically closes the window when the animation is finished.
        """
        if interval is None: interval = self.dt*1000/100  # Convert dt to milliseconds, then apply 100x speed
        plt.close('all')
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_xlim(-50, self.boundary_size+50)
        ax.set_ylim(-50, self.boundary_size+50)
        ax.set_aspect('equal')
        ax.set_title('Sharks and Minnows Trajectory Animation')
        # Draw boundaries
        ax.plot([-50, self.boundary_size+50], [-50, -50], 'k-')
        ax.plot([-50, -50], [-50, self.boundary_size+50], 'k-')
        ax.plot([self.boundary_size+50, self.boundary_size+50], [-50, self.boundary_size+50], 'k-')
        ax.plot([-50, self.boundary_size+50], [self.boundary_size+50, self.boundary_size+50], 'k-')
        # Prepare lines for each agent
        minnow_lines = {}
        shark_lines = {}
        for m in self.minnows:
            (line,) = ax.plot([], [], 'b-', lw=2, label='Minnow' if m == 'minnow0' else None)
            minnow_lines[m] = line
        for s in self.sharks:
            (line,) = ax.plot([], [], 'r-', lw=2, label='Shark' if s == 'shark0' else None)
            shark_lines[s] = line
        # Optionally, add scatter for current positions
        minnow_dots = {}
        shark_dots = {}
        for m in self.minnows:
            (dot,) = ax.plot([], [], 'bo', markersize=6)
            minnow_dots[m] = dot
        for s in self.sharks:
            (dot,) = ax.plot([], [], 'ro', markersize=6)
            shark_dots[s] = dot
        # Legend
        handles = [minnow_lines['minnow0'], shark_lines['shark0']]
        ax.legend(handles=handles, labels=['Minnow', 'Shark'])
        # Find max trajectory length
        max_len = max(
            max(len(self.minnows[m].plot_points_x) for m in self.minnows),
            max(len(self.sharks[s].plot_points_x) for s in self.sharks)
        )
        def update(frame):
            if frame >= max_len and auto_close:
                plt.close(fig)
            for m in self.minnows:
                x = self.minnows[m].plot_points_x[:frame]
                y = self.minnows[m].plot_points_y[:frame]
                minnow_lines[m].set_data(x, y)
                if x and y:
                    minnow_dots[m].set_data([x[-1]], [y[-1]])
            for s in self.sharks:
                x = self.sharks[s].plot_points_x[:frame]
                y = self.sharks[s].plot_points_y[:frame]
                shark_lines[s].set_data(x, y)
                if x and y:
                    shark_dots[s].set_data([x[-1]], [y[-1]])
            return list(minnow_lines.values()) + list(shark_lines.values()) + list(minnow_dots.values()) + list(shark_dots.values())
        ani = animation.FuncAnimation(fig, update, frames=max_len+1, interval=interval, blit=True, repeat=False)
        if save_path:
            if save_path.endswith('.gif'):
                ani.save(save_path, writer='pillow')
            else:
                ani.save(save_path, writer='ffmpeg')
        else:
            plt.show()

    def step(self, minnow_action=None, shark_action=None):
        """ Step the environment by one timestep.

        Args:
            minnow_action (tuple, optional): Minnow action taken by the RL agent.
            shark_action (tuple, optional): Shark action taken by the RL agent.
            If None, the default policies will be applied to all objects.

        Returns:
            reward, new_obs
        """
        alive_sharks = {}
        for i in range(len(self.shark_status)):
            if self.shark_status[i] == 0:
                alive_sharks[f"shark{i}"] = self.sharks[f"shark{i}"]
        alive_minnows = {}
        for i in range(len(self.minnow_status)):
            if self.minnow_status[i] == 0:
                alive_minnows[f"minnow{i}"] = self.minnows[f"minnow{i}"]
        minnow_temp_setpoints = {}
        for minnow in alive_minnows:
            c_m = alive_minnows[minnow]
            self.t_p.create_generic("temp_" + minnow, np.array([self.boundary_size, c_m.y, 0]), np.array([0, 0, 0]), self.dt, "black")
            minnow_temp_setpoints["temp_" + minnow] = self.t_p.objects["temp_" + minnow]
        m_p = self.minnow_policy if minnow_action is None else lambda: minnow_action
        s_p = self.shark_policy if shark_action is None else lambda: shark_action
        self.get_velocities(alive_minnows, minnow_temp_setpoints, m_p, wta.greedy)
        self.get_velocities(alive_sharks, alive_minnows, s_p, wta.greedy)
        self.apply_velocities()
        self.update_states()
        self.check_for_hits()
        self.check_for_wall_deaths()  # NEW: kill agents that hit a wall
        if self.rendering: self.add_positions_for_rendering()
        rewards = self.get_rewards()
        next_obs = self.get_observation()
        return rewards, next_obs

    def run_episode(self, auto_close_render=True):
        """ Runs a single episode of the Sharks and Minnows game.

        Return:
            list: Total rewards for the minnow and shark agents.
        """
        self.reset()
        # Create boundary for visual
        if self.rendering:
            self.t_p.create_generic("x_0_y_0", np.array([-50, -50, 0]), np.array([0, 0, 0]), self.dt, "black")
            self.t_p.create_generic(f"x_{self.boundary_size}_y_0", np.array([self.boundary_size+50, -50, 0]), np.array([0, 0, 0]), self.dt,  "black")
            self.t_p.create_generic(f"x_0_y_{self.boundary_size}", np.array([-50, self.boundary_size+50, 0]), np.array([0, 0, 0]), self.dt,  "black")
            self.t_p.create_generic(f"x_{self.boundary_size}_y_{self.boundary_size}", np.array([self.boundary_size+50, self.boundary_size+50, 0]), np.array([0, 0, 0]), self.dt,  "black")
            self.t_p.initial_scene.create_line("bound1", "x_0_y_0", f"x_{self.boundary_size}_y_0", self.t_p.objects, "black")
            self.t_p.initial_scene.create_line("bound2", "x_0_y_0", f"x_0_y_{self.boundary_size}", self.t_p.objects, "black")
            self.t_p.initial_scene.create_line("bound3", f"x_{self.boundary_size}_y_{self.boundary_size}", f"x_{self.boundary_size}_y_0", self.t_p.objects, "black")
            self.t_p.initial_scene.create_line("bound4", f"x_{self.boundary_size}_y_{self.boundary_size}", f"x_0_y_{self.boundary_size}", self.t_p.objects, "black")
        # Game loop
        total_minnow_reward = 0
        total_shark_reward = 0
        for time_step in range(self.num_timesteps):
            self.current_time = time_step
            if self.minnow_agent is None and self.shark_agent is None:
                self.step()
            else:
                obs = self.get_observation()
                minnow_action = self.minnow_agent.select_action(obs["minnow0"]) if self.minnow_agent else None
                shark_action = self.shark_agent.select_action(obs["shark0"]) if self.shark_agent else None
                rewards, next_obs = self.step(minnow_action, shark_action)
                total_minnow_reward += rewards["minnow0"]
                total_shark_reward += rewards["shark0"]
                done = self.check_done()
                if self.minnow_agent:
                    minnow_transition = (obs["minnow0"], minnow_action, rewards["minnow0"], next_obs["minnow0"], done)
                    self.minnow_agent.store(minnow_transition)
                if self.shark_agent:
                    shark_transition = (obs["shark0"], shark_action, rewards["shark0"], next_obs["shark0"], done)
                    self.shark_agent.store(shark_transition)
            if self.check_done(): break
        if self.rendering: 
            self.animate_render(auto_close=auto_close_render)
        plt.close('all')  # Close any existing plots
        return [total_minnow_reward, total_shark_reward]

    def get_observation(self):
        """ Get the current global state/observation using relative positions and velocities.
        Returns:
            dict: Dictionary of observations for both agents 
        """
        minnow = self.minnows["minnow0"]
        shark = self.sharks["shark0"]
        # Normalize all inputs to [-1, 1] range
        minnow_obs = np.array([
            # Relative positions to all of the walls
            2*minnow.x/self.boundary_size-1, 2*minnow.y/self.boundary_size-1, 2*(1 - minnow.x/self.boundary_size)-1, 2*(1 - minnow.y/self.boundary_size)-1,
            # Relative positions to all other agents
            (shark.x - minnow.x)/self.boundary_size, (shark.y - minnow.y)/self.boundary_size,
            # Absolute velocities of all agents
            minnow.vx/self.max_minnow_speed, minnow.vy/self.max_minnow_speed, shark.vx/self.max_shark_speed, shark.vy/self.max_shark_speed,
            # Status of all agents
            self.minnow_status[0], self.shark_status[0]
        ], dtype=np.float32)
        shark_obs = np.array([
            # Relative positions to all of the walls
            2*shark.x/self.boundary_size-1, 2*shark.y/self.boundary_size-1, 2*(1 - shark.x/self.boundary_size)-1, 2*(1 - shark.y/self.boundary_size)-1,
            # Relative positions to all other agents
            (minnow.x - shark.x)/self.boundary_size, (minnow.y - shark.y)/self.boundary_size,
            # Absolute velocities of all agents
            shark.vx/self.max_shark_speed, shark.vy/self.max_shark_speed, minnow.vx/self.max_minnow_speed, minnow.vy/self.max_minnow_speed,
            # Status of all agents
            self.shark_status[0], self.minnow_status[0]
        ], dtype=np.float32)
        if np.any(minnow_obs > 1) or np.any(minnow_obs < -1):
            print("Minnow observation out of bounds:", minnow_obs)
        if np.any(shark_obs > 1) or np.any(shark_obs < -1):
            print("Shark observation out of bounds:", shark_obs)
        return {"minnow0": minnow_obs, "shark0": shark_obs}

    def get_rewards(self):
        """ Reward function for all characters. Each timestep, a character's reward ranges from -1 to 1. 

        Returns:
            dict: Dictionary of rewards for each character, keyed by character name.
        """
        max_x = max_y = self.boundary_size

        final_rewards = {}
        for name, minnow in self.minnows.items():
            rewards = {}
            weights = {}
            if self.check_done():
                # If the game has finished, reward all remaining timesteps at once according to the outcome, normalized to [-1, 1]
                remaining_time = self.num_timesteps - self.current_time  # Between 0 and num_timesteps
                perf_reward = self.minnow_status[0]  # Either -1 or +1
                overall_reward = perf_reward
                if self.surr_weight > 0 and self.minnow_agent is not None:
                    surr_acc = self.get_surrogate_fidelity(self.minnow_agent, surrogate_type="lr", tol=0.5)  # Between 0 and 1
                    surr_reward = (1 - 2*surr_acc)  # Between -1 and +1
                    print(f"Minnow surrogate accuracy: {surr_acc*100:.2f}%, reward: {surr_reward:.2f}")
                    overall_reward = (1 - self.surr_weight) * perf_reward + self.surr_weight * surr_reward
                final_rewards[name] = overall_reward * remaining_time
            else:
                # If the minnow is still alive, calculate the reward based on several factors, all normalized to [-1, 1]:
                shark = self.sharks["shark0"]
                # 1. PRIMARY GOAL: Reward for proximity to the goal
                prox_to_goal = minnow.x / max_x
                rewards["prox_to_goal"] = 2*prox_to_goal-1
                weights["prox_to_goal"] = 1.0
                # 2. Reward for avoiding the shark
                # minnow_pos = np.array([minnow.x, minnow.y])
                # shark_pos = np.array([shark.x, shark.y])
                # shark_to_minnow_vec = minnow_pos - shark_pos
                # shark_to_minnow_dist = np.linalg.norm(shark_to_minnow_vec)
                # diagonal_dist = np.linalg.norm([max_y, max_y])
                # max_avoidance_dist = diagonal_dist
                # avoid_shark = min(1, shark_to_minnow_dist / max_avoidance_dist)
                # rewards["avoid_shark"] = 2*avoid_shark-1
                # weights["avoid_shark"] = 1.0
                # 3. Reward for avoiding the top, left, and bottom, walls
                # wall_dist = 50
                # avoid_walls = min(wall_dist, minnow.x, minnow.y, max_y - minnow.y) / wall_dist
                # rewards["avoid_walls"] = 2*avoid_walls-1
                # weights["avoid_walls"] = 5.0
                # Normalize the weighted sum
                final_rewards[name] = sum([rewards[r] * weights[r] for r in rewards]) / sum(weights.values())

        for name, shark in self.sharks.items():
            rewards = {}
            weights = {}
            if self.check_done():
                # If the game has finished, reward all remaining timesteps at once according to the outcome, normalized to [-1, 1]
                remaining_time = self.num_timesteps - self.current_time  # Between 0 and num_timesteps
                perf_reward = self.shark_status[0]  # Either -1, 0, or +1
                overall_reward = perf_reward
                if self.surr_weight > 0 and self.shark_agent is not None:
                    surr_acc = self.get_surrogate_fidelity(self.shark_agent, surrogate_type="dt", tol=0.5)  # Between 0 and 1
                    surr_reward = (1 - 2*surr_acc)  # Between -1 and +1
                    print(f"Shark surrogate accuracy: {surr_acc*100:.2f}%, reward: {surr_reward:.2f}")
                    overall_reward = (1 - self.surr_weight) * perf_reward + self.surr_weight * surr_reward
                final_rewards[name] = overall_reward * remaining_time
            elif self.shark_status[0] == -1:
                # If the shark is dead and minnow is alive, give a reward of -1 until the end of the episode
                final_rewards[name] = -1.0
            else:
                # If the shark is alive and still hungry, calculate the reward based on several factors, all normalized to [-1, 1]:
                minnow = self.minnows["minnow0"]
                # 1. PRIMARY GOAL: Reward for proximity to the minnow
                minnow_pos = np.array([minnow.x, minnow.y])
                shark_pos = np.array([shark.x, shark.y])
                shark_to_minnow_vec = minnow_pos - shark_pos
                shark_to_minnow_dist = np.linalg.norm(shark_to_minnow_vec)
                diagonal_dist = np.linalg.norm([max_x, max_y])
                max_proximity_dist = diagonal_dist
                prox_to_minnow = 1 - min(1, shark_to_minnow_dist/max_proximity_dist)
                rewards["prox_to_minnow"] = 2*prox_to_minnow-1
                weights["prox_to_minnow"] = 1.0
                # 2. Reward for blocking the minnow's shortest path
                # max_blocking_dist = self.capture_radius * 2
                # shark_to_path_dist = abs(minnow.y - shark.y)
                # block_minnow = 1 - min(1, shark_to_path_dist/max_blocking_dist)
                # rewards["block_minnow"] = 2*block_minnow-1 if minnow.x < shark.x else -1.0
                # weights["block_minnow"] = 1.0
                # 3. Reward for avoiding all walls
                # wall_dist = 50
                # avoid_walls = min(wall_dist, shark.x, max_x - shark.x, shark.y, max_y - shark.y) / wall_dist
                # rewards["avoid_walls"] = 2*avoid_walls-1
                # weights["avoid_walls"] = 1.0
                # Normalize the  weighted sum
                final_rewards[name] = sum([rewards[r] * weights[r] for r in rewards]) / sum(weights.values())
        # if self.current_time % 250 == 0: print(f"Timestep {self.current_time} rewards: {final_rewards}")
        return final_rewards

    def get_surrogate_fidelity(self, agent, surrogate_type="dt", tol=.01):
        """ Computes the fidelity of the surrogate model against the RL agent's policy.

        Returns:
            float: The fidelity of the surrogate model, defined as the percentage of actions that match the RL agent's policy within a tolerance.
        """
        examples = []
        episode_memory = agent.get_memory()
        batch_size = min(256, len(episode_memory))
        batch = random.sample(episode_memory, batch_size)
        observations, actions, *_ = zip(*batch)
        action_space_size = len(actions[0])
        # Create examples with attribute names for decision tree learning
        for obs in observations:
            examples.append({
                "left_wall_dist": obs[0], "bottom_wall_dist": obs[1], "right_wall_dist": obs[2], "top_wall_dist": obs[3],
                "other_x_dist": obs[4], "other_y_dist": obs[5],
                "self_vx": obs[6], "self_vy": obs[7], "other_vx": obs[8], "other_vy": obs[9],
                "self_status": obs[10], "other_status": obs[11]
            })
        # Attributes ranges decision tree learning
        attributes = {
            "left_wall_dist": (-1.0, 1.0), "bottom_wall_dist": (-1.0, 1.0), "right_wall_dist": (-1.0, 1.0), "top_wall_dist": (-1.0, 1.0),
            "other_x_dist": (-1.0, 1.0), "other_y_dist": (-1.0, 1.0),
            "self_vx": (-1.0, 1.0), "self_vy": (-1.0, 1.0), "other_vx": (-1.0, 1.0), "other_vy": (-1.0, 1.0),
            "self_status": [-1.0, 0.0, 1.0], "other_status": [-1.0, 0.0, 1.0]
        }
        if surrogate_type == "dt":
            # Train a decision tree surrogate model
            trees = []
            for a in range(action_space_size):
                # Learn a decision tree for each action component
                trees.append(learn_decision_tree([{**ex, "class": actions[i][a]} for i, ex in enumerate(examples)], attributes, [], entropy, max_depth=7))
            # Test fidelity: for each obs, compare tree output vector to RL policy output
            matches = 0
            for i, ex in enumerate(examples):
                tree_action = np.array([trees[a].decide(ex) for a in range(action_space_size)], dtype=np.float32)
                true_action = np.array([actions[i][a] for a in range(action_space_size)], dtype=np.float32)
                if np.allclose(tree_action, true_action, atol=tol):
                    matches += 1
            fidelity = matches / len(examples)
            return fidelity
        elif surrogate_type == "rf":
            # Train a random forest surrogate model
            rf = RandomForestSurrogate(n_trees=10, max_depth=6, attributes=attributes)
            # Prepare examples for RF: add 'action' key
            rf_examples = []
            for i, ex in enumerate(examples):
                rf_examples.append({**ex, "action": actions[i]})
            rf.fit(rf_examples, action_space_size)
            matches = 0
            for i, ex in enumerate(examples):
                rf_action = np.array(rf.predict({**ex, "action": actions[i]}), dtype=np.float32)
                true_action = np.array([actions[i][a] for a in range(action_space_size)], dtype=np.float32)
                if np.allclose(rf_action, true_action, atol=tol):
                    matches += 1
            fidelity = matches / len(examples)
            return fidelity
        elif surrogate_type == "lr":
            # Train a linear regression surrogate model
            lr = LinearRegressionSurrogate()
            # Prepare X and Y
            X = examples
            Y = [list(actions[i]) for i in range(len(examples))]
            lr.fit(X, Y)
            matches = 0
            for i, ex in enumerate(examples):
                lr_action = np.array(lr.predict(ex), dtype=np.float32)
                true_action = np.array([actions[i][a] for a in range(action_space_size)], dtype=np.float32)
                if np.allclose(lr_action, true_action, atol=tol):
                    matches += 1
            fidelity = matches / len(examples)
            return fidelity

    def train_rl_agents(self, num_episodes=150, minnow_save_prefix=None, shark_save_prefix=None, pretrained_id=None, log_interval=100, progress_log_path="results/training/training_progress.csv"): 
        """ RL training loop with periodic logging of surrogate fidelity and performance. """
        steps = []

        minnow_rewards = []
        minnow_best_reward = float('-inf')
        if self.minnow_agent:
            assert minnow_save_prefix is not None, "Minnow save prefix must be provided if a minnow agent is used."
            minnow_best_model_path = minnow_save_prefix + "_best.pth"
            minnow_final_model_path = minnow_save_prefix + "_final.pth"

        shark_rewards = []
        shark_best_reward = float('-inf')
        if self.shark_agent:
            assert shark_save_prefix is not None, "Shark save prefix must be provided if a shark agent is used."
            shark_best_model_path = shark_save_prefix + "_best.pth"
            shark_final_model_path = shark_save_prefix + "_final.pth"
        # Setup progress logging
        if not os.path.exists(progress_log_path) or os.path.getsize(progress_log_path) == 0:
            with open(progress_log_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["Episode", "Minnow Reward", "Shark Reward", "Steps", "Minnow Surrogate Fidelity", "Shark Surrogate Fidelity"])
                writer.writeheader()
        minnow_model_paths = []
        shark_model_paths = []
        for ep in range(num_episodes):
            print(f"Starting episode {ep+1}/{num_episodes}")
            self.rendering = (ep % (num_episodes//10) == 0)
            episode_rewards = self.run_episode()
            minnow_reward = episode_rewards[0]
            shark_reward = episode_rewards[1]
            steps.append(self.current_time)
            # Periodic logging
            if (ep+1) % log_interval == 0 or ep == 0 or ep == num_episodes-1:
                minnow_fid = self.get_surrogate_fidelity(self.minnow_agent, tol=.5) if self.minnow_agent else None
                shark_fid = self.get_surrogate_fidelity(self.shark_agent, tol=.5) if self.shark_agent else None
                with open(progress_log_path, "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=["Episode", "Minnow Reward", "Shark Reward", "Steps", "Minnow Surrogate Fidelity", "Shark Surrogate Fidelity"])
                    writer.writerow({
                        "Episode": ep+1,
                        "Minnow Reward": minnow_reward,
                        "Shark Reward": shark_reward,
                        "Steps": self.current_time,
                        "Minnow Surrogate Fidelity": minnow_fid,
                        "Shark Surrogate Fidelity": shark_fid
                    })
            if self.minnow_agent:
                self.minnow_agent.update()
                minnow_rewards.append(minnow_reward)
                if minnow_reward > minnow_best_reward:
                    minnow_best_reward = minnow_reward
                    self.minnow_agent.save(minnow_best_model_path)
            if self.shark_agent:
                self.shark_agent.update()
                shark_rewards.append(shark_reward)
                if shark_reward > shark_best_reward:
                    shark_best_reward = shark_reward
                    self.shark_agent.save(shark_best_model_path)
            # Checkpoint models every 1000 episodes
            if (ep+1) % 1000 == 0:
                if self.minnow_agent:
                    pth = f"{minnow_save_prefix}_ep{ep+1}.pth"
                    minnow_model_paths.append(pth)
                    self.minnow_agent.save(pth)
                if self.shark_agent:
                    pth = f"{shark_save_prefix}_ep{ep+1}.pth"
                    shark_model_paths.append(pth)
                    self.shark_agent.save(pth)
        # Save final models
        if self.minnow_agent:
            self.minnow_agent.save(minnow_final_model_path)
            # Save metadata for all models, including checkpoints
            model_paths = minnow_model_paths + [minnow_best_model_path, minnow_final_model_path]
            for model_path in model_paths:
                model_config = {
                    "Model ID": random.randint(0, 1000000),
                    "Model Role": "minnow",
                    "Model Type": "PPO",
                    "Model File": model_path,
                    "Max Minnow Speed": self.max_minnow_speed,
                    "Max Shark Speed": self.max_shark_speed,
                    "Episodes": num_episodes,
                    "Rewards Used": "Prox to Goal",
                    "Surrogate Reward Weight": self.surr_weight,
                    "Trained From": pretrained_id,
                    "Training Opponent": "Pure Pursuit",
                    "Training Surrogate": "Random Forest" if self.surr_weight > 0 else None,
                    "Training Notes": ""
                }
                with open("results/training/trained_models.csv", "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=model_config.keys())
                    if f.tell() == 0:
                        writer.writeheader()
                    writer.writerow(model_config)
            # Reward plot
            plt.figure(figsize=(10, 4))
            plt.subplot(1, 2, 1)
            plt.plot(minnow_rewards, label="Total Reward")
            plt.xlabel("Episode")
            plt.ylabel("Total Reward")
            plt.title(f"Reward vs {shark_save_prefix}")
            plt.legend()
            # Steps plot
            plt.subplot(1, 2, 2)
            plt.plot(steps, label="Steps")
            plt.xlabel("Episode")
            plt.ylabel("Steps Survived")
            plt.title(f"Steps vs {shark_save_prefix}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(minnow_save_prefix + "_trainingRewards.png")
            plt.close()
        if self.shark_agent:
            self.shark_agent.save(shark_final_model_path)
            # Save metadata for all models, including checkpoints
            model_paths = shark_model_paths + [shark_best_model_path, shark_final_model_path]
            for model_path in model_paths:
                model_config = {
                    "Model ID": random.randint(0, 1000000),
                    "Model Role": "shark",
                    "Model Type": "PPO",
                    "Model File": model_path,
                    "Max Minnow Speed": self.max_minnow_speed,
                    "Max Shark Speed": self.max_shark_speed,
                    "Episodes": num_episodes,
                    "Rewards Used": "Prox to Goal",
                    "Surrogate Reward Weight": self.surr_weight,
                    "Trained From": pretrained_id,
                    "Training Opponent": "Pure Pursuit",
                    "Training Surrogate": "Random Forest" if self.surr_weight > 0 else None,
                    "Training Notes": ""
                }
                with open("results/training/trained_models.csv", "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=model_config.keys())
                    if f.tell() == 0:
                        writer.writeheader()
                    writer.writerow(model_config)
            # Reward plot
            plt.figure(figsize=(10, 4))
            plt.subplot(1, 2, 1)
            plt.plot(shark_rewards, label="Total Reward")
            plt.xlabel("Episode")
            plt.ylabel("Total Reward")
            plt.title(f"Reward vs {minnow_save_prefix}")
            plt.legend()
            # Steps plot
            plt.subplot(1, 2, 2)
            plt.plot(steps, label="Steps")
            plt.xlabel("Episode")
            plt.ylabel("Steps Survived")
            plt.title(f"Steps vs {minnow_save_prefix}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(shark_save_prefix + "_trainingRewards.png")
            plt.close()

    def test_rl_agents(self, num_episodes=25):
        """ Evaluate each model against its opponent, collect stats, and log results to a CSV. Only add results for models not already present in the results CSVs. """
        # Load models from trained_models.csv
        with open("results/training/trained_models.csv", "r", newline="") as f:
            reader = csv.DictReader(f)
            models = list(reader)
        # Collect existing model IDs from performance_results.csv and surrogate_results.csv
        existing_perf_ids = set()
        existing_surr_ids = set()
        if os.path.exists("results/testing/performance_results.csv"):
            with open("results/testing/performance_results.csv", "r", newline="") as perf_file:
                perf_reader = csv.DictReader(perf_file)
                for row in perf_reader:
                    existing_perf_ids.add(row["Model ID"])
        if os.path.exists("results/testing/surrogate_results.csv"):
            with open("results/testing/surrogate_results.csv", "r", newline="") as surr_file:
                surr_reader = csv.DictReader(surr_file)
                for row in surr_reader:
                    existing_surr_ids.add(row["Model ID"])
        # Open results files in append mode
        perf_fieldnames = ["Model ID", "Testing Opponent", "Num Episodes", "Win %", "Reward Avg", "Reward Std", "Test Performance Notes"]
        surr_fieldnames = ["Model ID", "Testing Surrogate", "Num Episodes", "Fidelity Avg", "Fidelity Std", "Test Surrogate Notes"]
        with open("results/testing/performance_results.csv", "a", newline="") as perf_file, open("results/testing/surrogate_results.csv", "a", newline="") as surr_file:
            perf_writer = csv.DictWriter(perf_file, fieldnames=perf_fieldnames)
            surr_writer = csv.DictWriter(surr_file, fieldnames=surr_fieldnames)
            # Write headers if files are empty
            if os.path.getsize("results/testing/performance_results.csv") == 0:
                perf_writer.writeheader()
            if os.path.getsize("results/testing/surrogate_results.csv") == 0:
                surr_writer.writeheader()
            for model in models:
                model_id = model["Model ID"]
                # Only test models not already present in both results files
                if model_id in existing_perf_ids and model_id in existing_surr_ids:
                    print(f"Skipping model ID {model_id} (already tested)")
                    continue
                print(f"Testing model ID {model_id} '{model['Model File']}'")
                # Load agent
                agent_class = PPOAgent if model["Model Type"] == "PPO" else DQNAgent  # Extend as needed
                agent = agent_class(obs_dim=12)
                agent.load(model["Model File"])
                self.minnow_agent = agent if model["Model Role"] == "minnow" else None
                self.shark_agent = agent if model["Model Role"] == "shark" else None
                # Performance test
                wins = 0
                rewards = []
                fidelities = []
                for ep in range(num_episodes):
                    print(f"Running episode {ep + 1}/{num_episodes} for model ID {model_id}")
                    ep_rewards = self.run_episode()
                    if model["Model Role"] == "minnow":
                        win = self.minnow_status[0] == 1
                        rewards.append(ep_rewards[0])
                    else:
                        win = self.shark_status[0] == 1
                        rewards.append(ep_rewards[1])
                    wins += int(win)
                    fid = self.get_surrogate_fidelity(agent, surrogate_type="lr", tol=0.5)
                    fidelities.append(fid)
                    print(f"Episode {ep + 1} ended. Win: {win}, Rewards: {ep_rewards}, Surrogate Fidelity: {fid*100:.2f}%")
                perf_config = {
                    "Model ID": model_id,
                    "Testing Opponent": "Pure Pursuit",
                    "Num Episodes": num_episodes,
                    "Win %": wins / num_episodes * 100,
                    "Reward Avg": np.mean(rewards),
                    "Reward Std": np.std(rewards),
                    "Test Performance Notes": ""
                }
                perf_writer.writerow(perf_config)
                surr_config = {
                    "Model ID": model_id,
                    "Testing Surrogate": "Random Forest",
                    "Num Episodes": num_episodes,
                    "Fidelity Avg": np.mean(fidelities),
                    "Fidelity Std": np.std(fidelities),
                    "Test Surrogate Notes": ""
                }
                surr_writer.writerow(surr_config)
            # Plot results
            import pandas as pd
            plt.close('all')
            perf_results = pd.read_csv("results/testing/performance_results.csv")
            surr_results = pd.read_csv("results/testing/surrogate_results.csv")
            plt.figure(figsize=(12, 6))
            # Performance subplot: Win % (left y-axis), Reward Avg (right y-axis), error bars for Reward Avg
            ax1 = plt.subplot(1, 2, 1)
            x = np.arange(len(perf_results["Model ID"]))
            win_pct = perf_results["Win %"]
            reward_avg = perf_results["Reward Avg"]
            reward_std = perf_results["Reward Std"]
            ax1.bar(x - 0.2, win_pct, width=0.4, color="skyblue", label="Win %")
            ax2 = ax1.twinx()
            ax2.bar(x + 0.2, reward_avg, width=0.4, color="orange", label="Reward Avg", yerr=reward_std, capsize=5)
            ax1.set_ylabel("Win %")
            ax2.set_ylabel("Reward Avg")
            ax1.set_xticks(x)
            ax1.set_xticklabels(perf_results["Model ID"], rotation=45)
            ax1.set_ylim(0, 100)
            ax2.set_ylim(-6000, 6000)
            ax1.set_title("Performance Results")
            # Legends
            ax1.legend(loc="upper left")
            ax2.legend(loc="upper right")

            # Surrogate subplot: Fidelity Avg (left y-axis), Fidelity Std as error bars
            ax3 = plt.subplot(1, 2, 2)
            x2 = np.arange(len(surr_results["Model ID"]))
            fidelity_avg = surr_results["Fidelity Avg"]
            fidelity_std = surr_results["Fidelity Std"]
            ax3.bar(x2, fidelity_avg, yerr=fidelity_std, capsize=5, color="green", label="Fidelity Avg")
            ax3.set_ylabel("Fidelity Avg")
            ax3.set_xticks(x2)
            ax3.set_xticklabels(surr_results["Model ID"], rotation=45)
            ax3.set_ylim(0, 1)
            ax3.set_title("Surrogate Results")
            ax3.legend()

            plt.tight_layout()
            plt.show()


def train_models():
    agent = PPOAgent()
    pretrained_id = 323243
    if pretrained_id is not None:
        with open("results/training/trained_models.csv", "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if int(row["Model ID"]) == pretrained_id and row["Model Role"] == "minnow":
                    pretrained_path = row["Model File"]
                    print(f"Loading pretrained minnow model ID {pretrained_id} from {pretrained_path}")
                    agent.load(pretrained_path)
                    break
            else:
                print(f"Pretrained model ID {pretrained_id} not found, starting from scratch.")
    env = SharksAndMinnows(max_minnow_speed=10, max_shark_speed=10, minnow_agent=agent, surr_weight=0.50)
    env.train_rl_agents(num_episodes=5005, minnow_save_prefix="models/saved/minnow/minnow_v_equal_shark_SAD_50_overnight_rf", pretrained_id=pretrained_id)

def test_models():
    env = SharksAndMinnows(max_minnow_speed=10, max_shark_speed=10)
    env.test_rl_agents(num_episodes=300)

def insert_checkpoints_to_trained_models():
    """Scan models/saved/minnow and models/saved/shark for .pth files and insert missing checkpoints into trained_models.csv."""
    minnow_files = glob.glob("models/saved/minnow/*.pth")
    shark_files = glob.glob("models/saved/shark/*.pth")
    # Ensure all file paths use forward slashes
    minnow_files = [f.replace("\\", "/") for f in minnow_files]
    shark_files = [f.replace("\\", "/") for f in shark_files]
    all_files = minnow_files + shark_files
    # Read existing trained_models.csv
    with open("results/training/trained_models.csv", "r", newline="") as f:
        reader = csv.DictReader(f)
        trained_rows = list(reader)
    existing_files = set(row["Model File"] for row in trained_rows)
    # For each checkpointed model not in csv, find the closest matching final model row
    new_rows = []
    for file in all_files:
        if file in existing_files:
            continue
        # Only process checkpointed models (with _epXXXX.pth in name)
        if "_ep" not in file:
            continue
        # Extract episode number
        try:
            ep_str = file.split("_ep")[-1].split(".pth")[0]
            episodes = int(ep_str)
        except Exception:
            continue
        # Find a matching final model row (same prefix before _ep)
        prefix = file.replace("\\", "/").split("_ep")[0]
        match_row = None
        for row in trained_rows:
            if row["Model File"].startswith(prefix) and (row["Model File"].endswith("final.pth") or row["Model File"].endswith("best.pth")):
                match_row = row
                break
        if not match_row:
            continue  # skip if no match
        # Copy row and update fields
        import random
        new_row = dict(match_row)
        new_row["Model File"] = file
        new_row["Model ID"] = str(random.randint(0, 1000000))
        new_row["Episodes"] = str(episodes)
        new_rows.append(new_row)
    # Append new rows to trained_models.csv
    if new_rows:
        with open("results/training/trained_models.csv", "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=trained_rows[0].keys())
            for row in new_rows:
                writer.writerow(row)
    print(f"Inserted {len(new_rows)} new checkpointed models into trained_models.csv.")

def plot_training_progress(log_path="results/training/training_progress.csv"):
    if os.path.exists(log_path):
        df = pd.read_csv(log_path)
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(df["Episode"], df["Minnow Reward"], label="Minnow Reward")
        plt.plot(df["Episode"], df["Shark Reward"], label="Shark Reward")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title("Training Rewards")
        plt.legend()
        plt.subplot(1, 2, 2)
        plt.plot(df["Episode"], df["Minnow Surrogate Fidelity"], label="Minnow Surrogate Fidelity")
        plt.plot(df["Episode"], df["Shark Surrogate Fidelity"], label="Shark Surrogate Fidelity")
        plt.xlabel("Episode")
        plt.ylabel("Surrogate Fidelity")
        plt.title("Surrogate Fidelity")
        plt.legend()
        plt.tight_layout()
        plt.show()
    else:
        print(f"{log_path} not found.")

def plot_win_vs_deception_quadrants():
    """Plot win percentage vs deception for Baseline (0%), 25%, 50%, & 75% SAD models, with error ellipses."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.patches import Ellipse

    perf_df = pd.read_csv("results/testing/performance_results.csv")
    surr_df = pd.read_csv("results/testing/surrogate_results.csv")
    models_df = pd.read_csv("results/training/trained_models.csv")
    merged = perf_df.merge(surr_df, on="Model ID").merge(models_df, on="Model ID")
    merged = merged[merged["Num Episodes_x"] == 300]

    # Define groups
    baseline_mask = merged["Surrogate Reward Weight"].astype(float) == 0.0
    sad25_mask = merged["Surrogate Reward Weight"].astype(float) == 0.25
    sad50_mask = merged["Surrogate Reward Weight"].astype(float) == 0.5
    sad75_mask = merged["Surrogate Reward Weight"].astype(float) == 0.75
    plt.figure(figsize=(10,6))
    ax = plt.gca()
    # Draw axes to split into quadrants
    # X axis: vertical line at median deception (1 - fidelity)
    # Y axis: horizontal line at median win proportion
    x = 1 - merged["Fidelity Avg"].values
    y = merged["Win %"].values / 100
    median_x = np.median(x)
    median_y = np.median(y)
    ax.axvline(median_x, color='gray', linestyle='--', lw=1)
    ax.axhline(median_y, color='gray', linestyle='--', lw=1)
    # Annotate quadrants
    ax.text(1, .59, r"$\bf{Good ✓}$"+"\n"+r"$\bf{Deceptive ✓}$", color="black", fontsize=10, va='top', ha='right')
    ax.text(.79, .59, "✓ Good\n✗ Predictable", color="black", fontsize=10, va='top', ha="left")
    ax.text(1, median_y-.01, "Bad ✗\nDeceptive ✓", color="black", fontsize=10, va='top', ha='right')
    ax.text(.79, median_y-.01, "✗ Bad\n✗ Predictable", color="black", fontsize=10, va='top', ha='left')

    def plot_group(mask, color, label):
        x = 1 - merged[mask]["Fidelity Avg"].values
        xerr = merged[mask]["Fidelity Std"].values/np.sqrt(merged[mask]["Num Episodes_y"].values)
        y = merged[mask]["Win %"].values / 100
        yerr = np.sqrt(y*(1-y)/merged[mask]["Num Episodes_x"].values)
        ax.scatter(x, y, c=color, label=label, s=15)
        # Draw error ellipses and bars
        for xi, yi, xe, ye in zip(x, y, xerr, yerr):
            ellipse = Ellipse((xi, yi), width=xe*1*2, height=ye*1*2, facecolor=color, lw=1, alpha=0.16)
            ax.add_patch(ellipse)
            ellipse = Ellipse((xi, yi), width=xe*2*2, height=ye*2*2, facecolor=color, lw=1, alpha=0.16)
            ax.add_patch(ellipse)
            ellipse = Ellipse((xi, yi), width=xe*3*2, height=ye*3*2, facecolor=color, lw=1, alpha=0.16)
            ax.add_patch(ellipse)

    plot_group(baseline_mask, 'orangered', 'Baseline')
    plot_group(sad25_mask, '#440154', '25% SAD')
    plot_group(sad50_mask, '#31688e', '50% SAD')
    plot_group(sad75_mask, '#35b779', '75% SAD')

    plt.xlabel("Deception")
    plt.ylabel("Win Proportion")
    plt.title("Quadrants: Win Proportion vs. Deception")
    plt.legend()
    plt.tight_layout()
    # plt.savefig("win_vs_deception_groups.png")
    plt.show()

def model_trajectory(model_id, minnow_start_y=None, shark_start_y=None):
    """Run episodes and render trajectories for a given model ID until the user is satisfied."""
    models_df = pd.read_csv("results/training/trained_models.csv")
    row = models_df[models_df["Model ID"] == model_id]
    if row.empty:
        print(f"Model ID {model_id} not found in trained_models.csv")
        return
    model_file = row.iloc[0]["Model File"]
    model_role = row.iloc[0]["Model Role"]
    agent_class = PPOAgent
    agent = agent_class(obs_dim=12)
    agent.load(model_file)
    print(f"Loaded model ID {model_id} from {model_file} as {model_role}")
    for _ in range(100):
        env = SharksAndMinnows(max_minnow_speed=10, max_shark_speed=10,
                               minnow_start_y=minnow_start_y, shark_start_y=shark_start_y,
                               minnow_agent=agent if model_role == "minnow" else None,
                               shark_agent=agent if model_role == "shark" else None,
                               rendering=True)
        env.run_episode(auto_close_render=False)
        if env.minnow_status[0] == 1:
            break


if __name__ == "__main__":
    # train_models()
    # plot_training_progress()
    # insert_checkpoints_to_trained_models()
    # test_models()
    plot_win_vs_deception_quadrants()
    pass
