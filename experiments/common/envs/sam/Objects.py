import numpy as np

class Box:
    # Autopilot info

    def __init__(self, x, y, z, length, width, height) -> None:
        self.value = 2

        self.vx = 0
        self.vy = 0
        self.vz = 0
        self.roll_rate = 0
        self.pitch_rate = 0
        self.yaw_rate = 0
        self.roll = 0
        self.pitch = 0
        self.yaw = 0
        self.x = x
        self.y = y
        self.z = z
        self.length = length
        self.width = width
        self.height = height
        self.centroid = np.array([self.x + self.length/2, self.y + self.width/2, self.z + self.height/2])

        # y_f = np.array([tar.x, tar.y + tar.width/2, tar.z + tar.height/2])
        self.sides = {}

        self.sides["front"] = np.array([self.x + self.length/2, self.y, self.z + self.height/2])

        self.sides["back"] = np.array([self.x + self.length/2, self.y + self.width, self.z + self.height/2])

        self.sides["top"] = np.array([self.x + self.length/2, self.y + self.width/2, self.z + self.height])

        self.sides["bottom"] = np.array([self.x + self.length/2, self.y + self.width/2, self.z])

        self.sides["stage_left"] = np.array([self.x, self.y + self.width/2, self.z + self.height/2])

        self.sides["stage_right"] = np.array([self.x + self.length, self.y + self.width/2, self.z + self.height/2])

        self.sides["air"] = np.array([self.x + self.length/2, self.y + self.width/2, self.z + self.height + 20])

        self.dof = 6

    def find_touch_point(self, last_point, direction):
        box_min = np.array([self.x, self.y, self.z])
        box_max = np.array([self.x + self.length, self.y + self.length, self.z + self.length])

        direction[direction == 0] = 1e-8

        t_min = (box_min - last_point)/direction
        t_max = (box_max - last_point)/direction

        t_enter = np.maximum.reduce(np.minimum(t_min, t_max))
        t_exit = np.minimum.reduce(np.maximum(t_min, t_max))

        if t_enter > t_exit or t_exit < 0:
            return None, None

        intersection = last_point + t_enter * direction
        return intersection

    def check_touching(self, point):
        truth = True

        for element in point:
            if not element:
                truth = False
                break

        if truth:
            between_x = False
            between_y = False
            between_z = False

            left_x = False
            right_x = False
            left_y = False
            right_y = False
            left_z = False
            right_z = False

            if 0 < point[0] - self.x:
                left_x = True

            if 0 < (self.x + self.length) - point[0]:
                right_x = True

            if 0 < point[1] - self.y:
                left_y = True

            if 0 < (self.y + self.length) - point[1]:
                right_y = True

            if 0 < point[2] - self.z:
                left_z = True

            if 0 < (self.z + self.length) - point[2]:
                right_z = True

            if left_x and right_x:
                between_x = True

            if left_y and right_y:
                between_y = True

            if left_z and right_z:
                between_z = True

            if between_x and between_z and point[1] == self.y:
                return np.array([0, 1, 0])
            elif between_x and between_z and point[1] == self.y + self.width:
                return np.array([0, -1, 0])

            elif between_y and between_z  and point[0] == self.x:
                return np.array([1, 0, 0])
            elif between_y and between_z  and point[0] == self.x + self.length:
                return np.array([-1, 0, 0])

            elif between_x and between_y and point[2] == self.z:
                return np.array([0, 0, 1])
            elif between_x and between_y and point[2] == self.z + self.height:
                return np.array([0, 0, -1])

            elif np.array_equal(point, self.sides["air"]):
                return np.array([0, 0, -1])
        else:
            return None

    def find_impact_angle(self, point_n_1, point_n):
        direction = point_n - point_n_1

        surface_point = self.find_touch_point(point_n, direction)

        touch_status = self.check_touching(surface_point)
        if touch_status is not None:
            normal_vector = touch_status


            mag_direction = np.linalg.norm(direction)
            mag_normal = np.linalg.norm(normal_vector)
            angle =  np.degrees(np.arccos(np.dot(direction, normal_vector)/(mag_direction * mag_normal)))
            return angle

        elif direction[0] < 0 or direction[0] > 1000 or direction[1] < 0 or direction[1] > 1000 or direction[2] < 0 or direction[2] > 1000:
            return None

class Point:
    def __init__(self, x, y, z, vx, vy, vz, dt) -> None:
        self.x_k = np.array([x, y], dtype=np.float64)
        self.x_dot = np.array([vx, vy])

        self.x = x
        self.y = y
        self.z = z

        self.vx = np.float64(vx)
        self.vy = np.float64(vy)
        self.vz = np.float64(vz)

        self.xyz = self.x_k.copy()
        self.vxyz = self.x_dot.copy()

        self.new_vx = None
        self.new_vy = None


        self.set_wall_limits = 1000
        self.dt = np.float64(dt)
        self.closest_dist = float("inf")

        self.plot_points_x = []
        self.plot_points_y = []
        self.plot_points_z = []

    def clip_values(self):
        if self.x < 0:
            self.x = 0
        if self.set_wall_limits <= self.x:
            self.x = self.set_wall_limits
        if self.y < 0:
            self.y = 0
        if self.set_wall_limits <= self.y:
            self.y = self.set_wall_limits
        if self.z < 0:
            self.z = 0
        if self.set_wall_limits <= self.z:
            self.z = self.set_wall_limits

    def reset(self):
        self.x = self.xyz[0]
        self.y = self.xyz[1]
        self.z = self.xyz[2]
        self.vx = self.vxyz[0]
        self.vy = self.vxyz[1]
        self.vz = self.vxyz[2]

        self.x_k = np.array([self.x, self.y])
        self.x_dot = np.array([self.vx, self.vy])

        self.set_wall_limits = 1000

        self.closest_dist = float("inf")

        self.plot_points_x = []
        self.plot_points_y = []
        self.plot_points_z = []

    def step(self):
        self.x_k = self.x_k + self.x_dot * self.dt
        self.x = self.x_k[0]
        self.y = self.x_k[1]
        self.clip_values()

class Dubin(Point):
    # def __init__(self, x, y, z, vx, vy, vz, w_max, dt) -> None:
    def __init__(self, x, y, z, vx, vy, vz, r_min, dt) -> None:
        super().__init__(x, y, z, vx, vy, vz, dt)

        self.theta = np.arctan2(vy, vx)
        self.w = np.float64(0)
        # self.w_max = np.float64(w_max)

        self.q = np.array([x, y, self.theta])
        self.q_dot = None
        self.v_mag = np.sqrt(vx**2 + vy **2 + vz ** 2)

        self.w_max = self.v_mag/r_min

        self.new_w = None

    def clip_values(self):
        if self.x < 0:
            self.x = 0
        if self.set_wall_limits <= self.x:
            self.x = self.set_wall_limits
        if self.y < 0:
            self.y = 0
        if self.set_wall_limits <= self.y:
            self.y = self.set_wall_limits
        if self.z < 0:
            self.z = 0
        if self.set_wall_limits <= self.z:
            self.z = self.set_wall_limits

    def apply_control_constraint(self):
        self.w = np.clip(self.w, -self.w_max, self.w_max)

    def reset(self):
        self.x = self.xyz[0]
        self.y = self.xyz[1]
        self.z = self.xyz[2]
        self.vx = self.vxyz[0]
        self.vy = self.vxyz[1]
        self.vz = self.vxyz[2]

        self.set_wall_limits = 1000

        self.closest_dist = float("inf")

        self.plot_points_x = []
        self.plot_points_y = []
        self.plot_points_z = []

    def step(self):

        self.theta += self.w * self.dt
        self.vx = self.v_mag * np.cos(self.theta)
        self.vy = self.v_mag * np.sin(self.theta)
        self.q_dot = np.array([self.vx, self.vy])

        self.x_k += self.q_dot * self.dt
        self.x = self.x_k[0]
        self.y = self.x_k[1]

        self.clip_values()