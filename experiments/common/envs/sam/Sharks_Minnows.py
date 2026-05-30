import numpy as np
import Objects
import policies as polc
import Trajectory_Planner as tp
import wta


class SharksAndMinnows:
    """
    We're playing Sharks and Minnows!

    This will only test one wave of M minnows trying to reach a boundary without being tagged by N Sharks
    If a shark eats a minnow, the minnow is removed from the game and the shark may be allowed to continue eating

    When spawning sharks/minnows we pass in
    - How many of each we want
    - T/F whether we want them to have random speed or a default
    - T/F whether we want them to have a random angle deviation (maneauverability)
    """
    def __init__(self, t_p: tp.Trajectory_Planner, num_minnows=1, num_sharks=1, max_minnow_speed=2, max_shark_speed=5, max_minnow_w=3, max_shark_w=5, shark_appetite=1, capture_radius=50, dt=.1, sim_duration=2000):
        self.t_p = t_p
        self.num_minnows = num_minnows
        self.num_sharks = num_sharks
        self.max_minnow_speed = max_minnow_speed
        self.max_shark_speed = max_shark_speed
        self.max_minnow_w = max_minnow_w
        self.max_shark_w = max_shark_w
        self.shark_appetite = shark_appetite
        self.sim_duration = sim_duration
        self.capture_radius = capture_radius
        self.minnows = {}
        self.sharks = {}
        self.minnow_status = np.zeros(num_minnows)
        self.shark_status = np.zeros(num_sharks)
        self.dt = dt
        self.num_timesteps = int(sim_duration / dt)
        self.current_time = 0
    
    def check_done(self):
        """
        Checks if a minnow hasn't reached a terminal state
        If all minnows have reached a terminal state then we stop
        If all sharks have reached their appetite then we stop
        """
        # Stop if all minnows are done (not 0)
        if np.all(self.minnow_status != 0):
            return True
        # Stop if all sharks are full
        if np.all(self.shark_status >= self.shark_appetite):
            return True
        return False

    def v_to_theta(self, pur, v):
        vx, vy = v
        new_theta = np.arctan2(vy, vx)
        cur_theta = pur.theta
        raw_v = new_theta - cur_theta
        return (raw_v + np.pi) % (2 * np.pi) - np.pi

    def get_velocities(self, agents_to_update, agents_in_group, policy, wta=None):
        """
        This is a bit complicated so I'm going to break it down
        - The agents in agents_to_update are who will recieve a velocity update
        - The agents in agents_in_group are anything the wta needs to take into consideration
        - The policy is the policy that will be used to update each agent's velocity
        - The wta will determine assignments between agents in agents_to_update and agents_in_group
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
                if pur.__class__ == Objects.Dubin: v = self.v_to_theta(pur, v)
            elif policy_name == "intercept":
                # intercept(p_x, p_y, t_x, t_y, t_vx, t_vy, speed, current_time, time_final)
                v = policy(pur, tar, self.current_time, self.num_timesteps)
                if pur.__class__ == Objects.Dubin: v = self.v_to_theta(pur, v)
            elif policy_name == "evade_greedy":
                # evade_greedy(t, purs, n, threshold, width, height)
                v = policy(pur, tar, 8, 150, 1000, 1000)
                if pur.__class__ == Objects.Dubin: v = self.v_to_theta(pur, v)
            elif policy_name == "test_dubin_straight" or policy_name == "test_dubin_turn" or policy_name == "test_dubin_max_constraint":
                v = policy()
                pass
            elif policy_name == "explore":
                v = policy(pur, tar, self.current_time, self.num_timesteps)
                pass
            if pur.__class__ == Objects.Point:
                pur.new_vx = v[0]
                pur.new_vy = v[1]
            elif pur.__class__ == Objects.Dubin:
                pur.new_w = v
                pass

    def create_minnows(self, random_speed=False, random_w=False):
        for i in range(self.num_minnows):
            if random_speed:
                minnow_speed = np.random.choice(np.arange(1, self.max_minnow_speed + 1))
            else:
                minnow_speed = self.max_minnow_speed
            if random_w:
                minnow_w = np.random.choice(np.arange(1, self.max_minnow_w + 1))
            else:
                minnow_w = self.max_minnow_w
            name = f"minnow{i}"
            # Positions
            x = 0
            y = np.random.choice(np.arange(0, 1000 + 1))
            z = 0
            # Velocities
            vx = 1
            vy = 0
            vz = 0
            center = np.array([x, y, z])
            v = np.array([vx, vy, vz]) * minnow_speed
            self.t_p.create_dubin(name, center, v, minnow_w, self.dt, "red")
            self.minnows[name] = self.t_p.objects[name]

    def create_sharks(self, random_speed=False, random_w=False):
        for i in range(self.num_sharks):
            if random_speed:
                shark_speed = np.random.choice(np.arange(1, self.max_shark_speed + 1))
            else:
                shark_speed = self.max_shark_speed
            if random_w:
                shark_w = np.random.choice(np.arange(1, self.max_shark_w + 1))
            else:
                shark_w = self.max_shark_w
            name = f"shark{i}"
            # Positions
            x = 1000
            y = np.random.choice(np.arange(0, 1000 + 1))
            z = 0
            # Velocities
            vx = -1
            vy = 0
            vz = 0
            center = np.array([x, y, z])
            v = np.array([vx, vy, vz]) * shark_speed
            self.t_p.create_dubin(name, center, v, shark_w, self.dt, "blue")
            self.sharks[name] = self.t_p.objects[name]

    def check_for_hits(self):
        for m in range(len(self.minnows)):
            if self.minnow_status[m] == 0:
                t = self.minnows[f"minnow{m}"]
                t_pos = np.array([t.x, t.y, t.z])
                for s in range(len(self.sharks)):
                    p = self.sharks[f"shark{s}"]
                    p_pos = np.array([p.x, p.y, p.z])
                    dist = np.linalg.norm(t_pos - p_pos)
                    if dist < self.capture_radius:
                        self.minnow_status[m] = -1
                        self.shark_status[s] += 1
                closest_border_point = np.array([1000, t.y, t.z])
                dist = np.linalg.norm(closest_border_point - t_pos)
                if dist < self.capture_radius:
                    self.minnow_status[m] = 1

    def apply_velocities(self):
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
        for obj in self.t_p.objects:
            self.t_p.objects[obj].step()

    def add_positions_for_rendering(self):
        for m in range(len(self.minnows)):
            if self.minnow_status[m] == 0:
                cur_m = self.minnows[f"minnow{m}"]
                cur_m.plot_points_x.append(cur_m.x)
                cur_m.plot_points_y.append(cur_m.y)
                cur_m.plot_points_z.append(cur_m.z)
        for s in range(len(self.sharks)):
            if self.shark_status[s] < self.shark_appetite:
                cur_s = self.sharks[f"shark{s}"]
                cur_s.plot_points_x.append(cur_s.x)
                cur_s.plot_points_y.append(cur_s.y)
                cur_s.plot_points_z.append(cur_s.z)

    def render(self):
        for m in self.minnows:
            minnow = self.minnows[m]
            self.t_p.initial_scene.shapes[m] = [(minnow.plot_points_x, minnow.plot_points_y, minnow.plot_points_z), "red"]
        for s in self.sharks:
            shark = self.sharks[s]
            self.t_p.initial_scene.shapes[s] = [(shark.plot_points_x, shark.plot_points_y, shark.plot_points_z), "blue"]
        self.t_p.initial_scene.ax.view_init(elev=90, azim=-90)  # Top-down view on XY-plane
        self.t_p.initial_scene.render_shapes()

    def run(self, printing=False, rendering=False):
        # Create sharks and minnows
        self.create_minnows(random_speed=True)
        self.create_sharks(random_speed=True)
        # Create boundary for visual
        if rendering:
            self.t_p.create_generic("x_0_y_0", np.array([-50, -50, 0]), np.array([0, 0, 0]), self.dt, "black")
            self.t_p.create_generic("x_1000_y_0", np.array([1050, -50, 0]), np.array([0, 0, 0]), self.dt,  "black")
            self.t_p.create_generic("x_0_y_1000", np.array([-50, 1050, 0]), np.array([0, 0, 0]), self.dt,  "black")
            self.t_p.create_generic("x_1000_y_1000", np.array([1050, 1050, 0]), np.array([0, 0, 0]), self.dt,  "black")
            self.t_p.initial_scene.create_line("bound1", "x_0_y_0", "x_1000_y_0", self.t_p.objects, "black")
            self.t_p.initial_scene.create_line("bound2", "x_0_y_0", "x_0_y_1000", self.t_p.objects, "black")
            self.t_p.initial_scene.create_line("bound3", "x_1000_y_1000", "x_1000_y_0", self.t_p.objects, "black")
            self.t_p.initial_scene.create_line("bound4", "x_1000_y_1000", "x_0_y_1000", self.t_p.objects, "black")
        # Game loop
        for time_step in range(self.num_timesteps):
            if printing and time_step % 100 == 0: print(time_step)
            self.current_time = time_step
            hungry_sharks = {}
            for i in range(len(self.shark_status)):
                if self.shark_status[i] < self.shark_appetite:
                    hungry_sharks[f"shark{i}"] = self.sharks[f"shark{i}"]
            alive_minnows = {}
            for i in range(len(self.minnow_status)):
                if self.minnow_status[i] == 0:
                    alive_minnows[f"minnow{i}"] = self.minnows[f"minnow{i}"]
            minnow_temp_setpoints = {}
            for minnow in alive_minnows:
                c_m = alive_minnows[minnow]
                self.t_p.create_generic("temp_" + minnow, np.array([1000, c_m.y, 0]), np.array([0, 0, 0]), self.dt, "black")
                minnow_temp_setpoints["temp_" + minnow] = self.t_p.objects["temp_" + minnow]
            if time_step % 100 == 0:
                if printing:
                    if "minnow0" in alive_minnows:
                        m0 = alive_minnows["minnow0"]
                        print(f"Initial pos: ({m0.x:.2f}, {m0.y:.2f})")
                        print(f"Initial vel: ({m0.vx:.2f}, {m0.vy:.2f})")
                    else:
                        print("Minnow 0 is dead.")
            self.get_velocities(hungry_sharks, alive_minnows, polc.pure_pursuit, wta.greedy)
            self.get_velocities(alive_minnows, minnow_temp_setpoints, polc.pure_pursuit, wta.greedy)
            self.apply_velocities()
            self.update_states()
            self.check_for_hits()
            if rendering: self.add_positions_for_rendering()
            is_done = self.check_done()
            if is_done: break
            if printing and time_step % 100 == 0: print()
        if rendering: self.render()

def main(num_episodes=20, printing=False, rendering=False):
    for e in range(num_episodes):
        print(f"Episode {e + 1}/{num_episodes}")
        sharks_and_minnows = SharksAndMinnows(
            t_p=tp.Trajectory_Planner(),
            num_minnows=5,
            num_sharks=2,
            shark_appetite=1,
            max_minnow_speed=1,
            max_shark_speed=5
        )
        sharks_and_minnows.run(printing=printing, rendering=rendering)

if __name__ == "__main__":
    main(num_episodes=2, rendering=True)