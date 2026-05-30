import numpy as np
import background.calc as c
import datetime

def pure_pursuit(p, t):
    p = np.array([p.x, p.y])
    t = np.array([t.x, t.y])

    diff = t - p
    unit_vector = diff/np.linalg.norm(diff)

    return unit_vector

def test_maneuverablility(p, max_angle):
    def rotation2D(vector, angle):
        angle = np.deg2rad(angle)
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                            [np.sin(angle), np.cos(angle)]])

        rotated_vector = rotation @ vector
        return rotated_vector

    return rotation2D(np.array([p.vx, p.vy]), max_angle)

def intercept(p, t, current_time, time_final):
    x_p = np.array([p.x, p.y])
    x_t = np.array([t.x, t.y])
    x_dot_p = np.array([p.vx, p.vy])
    x_dot_t = np.array([t.vx, t.vy])
    p_v_mag = np.linalg.norm(x_dot_p)
    t_v_mag = np.linalg.norm(x_dot_t)

    for remaining_time in range(time_final - current_time):
        # Assuming the velocity won't change along trajectory
        new_x_t = x_t + x_dot_t * remaining_time

        # Confine to the borders of the box
        x_t_clipped = np.clip(new_x_t, 0, 1000)

        dist = np.linalg.norm(x_t_clipped - x_p)
        x_dot_p = (x_t_clipped - x_p)/dist

        new_x_p = x_p + x_dot_p * remaining_time

        new_dist = np.linalg.norm(x_t_clipped - new_x_p)

        if new_dist < p_v_mag + t_v_mag:
            return x_dot_p

    return pure_pursuit(p, t)

def evade_perpendicular(p):
    vx = -p.vy
    vy = p.vx
    return vx, vy

def evade_greedy(purs, t, n, threshold, width, height):
    # Goal minimize distance to walls
    # maximize distance to pursuers
    now = datetime.datetime.now()

    x_t = np.array([t.x, t.y])
    x_dot_t = np.array([t.vx, t.vy])
    t_v_mag = np.linalg.norm(x_dot_t)

    ps = []

    for pursuer in purs:
        x_p = np.array([pursuer.x, pursuer.y])
        d = np.linalg.norm(x_t - x_p)
        if d <= threshold:
            ps.append(pursuer)

    def generate_n_directions(v_x, v_y):
        # v_new, y_new = c.individual_unit_velocity(v_x, v_y)
        vectors = {0: [v_x, v_y]}

        angle = 360 / n

        for i in range(1, n):
            v_new, y_new = c.rotation2D([vectors[i - 1][0], vectors[i - 1][1]], angle, 0, 0)
            vectors[i] = [v_new, y_new]

        for i in range(len(vectors)):
            vx_new, vy_new = c.individual_unit_velocity(vectors[i][0], vectors[i][1])
            vectors[i][0] = vx_new
            vectors[i][1] = vy_new

        return vectors

    def calc_reward(x_start, y_start, v_x, v_y, magnitude):
        # TODO: Add SGD to rewards
        wx = 1
        wy = 1
        wd = 2
        reward = 0

        x_start = x_start + v_x * magnitude  # new x
        y_start = y_start + v_y * magnitude  # new y

        distance_reward = 0
        for p in ps:
            p_x = p.x + p.vx * magnitude
            p_y = p.y + p.vy * magnitude

            d = (500 - c.euclidean_distance(x_start, y_start, p_x, p_y))  # closeness reward

            distance_reward += d

        x_reward = abs(x_start - (width / 2))  # LR reward
        y_reward = abs(y_start - (height / 2))  # UD reward

        reward += wy * x_reward + wx * y_reward + wd * distance_reward  # total

        return reward


    directions = generate_n_directions(t.x, t.y)

    new_vx, new_vy = c.rotation2D([t.vx, t.vy], 360 / n, 0, 0)

    test_direct = generate_n_directions(new_vx, new_vy)

    # goal is to minimize reward

    current_velocities = {}

    for i in range(len(test_direct)):
        if i == len(test_direct) - 1:
            current_velocities[i] = (len(test_direct) - 1, 0, calc_reward(t.x, t.y, test_direct[i][0], test_direct[i][1], t_v_mag),
                                     (test_direct[i][0], test_direct[i][1]))
        else:
            current_velocities[i] = (i, i + 1, calc_reward(t.x, t.y, test_direct[i][0], test_direct[i][1], t_v_mag),
                                     (test_direct[i][0], test_direct[i][1]))

    min_value = min(current_velocities, key=lambda k: current_velocities[k][2])

    initial_direction = current_velocities[min_value]

    right_vector = directions[initial_direction[0]]
    left_vector = directions[initial_direction[1]]

    best_reward = initial_direction[2]
    best_direction = initial_direction[3]

    flag = True
    while flag:
        angle = c.dot(left_vector[0], left_vector[1], right_vector[0], right_vector[1]) / 2
        rotate_vx, rotate_vy = c.rotation2D([right_vector[0], right_vector[1]], angle, 0, 0)
        rotate_vx_left, rotate_vy_left = c.rotation2D([rotate_vx, rotate_vy], -angle / 2, 0, 0)
        rotate_vx_right, rotate_vy_right = c.rotation2D([rotate_vx, rotate_vy], angle / 2, 0, 0)

        current_reward_vec = {(rotate_vx_left, rotate_vy_left): (
            left_vector, [rotate_vx, rotate_vy], calc_reward(t.x, t.y, rotate_vx_left, rotate_vy_left, t_v_mag),
            (rotate_vx_left, rotate_vy_left)),
            (rotate_vx_right, rotate_vy_right): ([rotate_vx, rotate_vy], right_vector,
                                                 calc_reward(t.x, t.y, rotate_vx_right, rotate_vy_right, t_v_mag),
                                                 (rotate_vx_left, rotate_vy_left))}

        new_reward = min(current_reward_vec, key=lambda b: current_reward_vec[b][2])

        if current_reward_vec[new_reward][2] < best_reward:
            best_reward = current_reward_vec[new_reward][2]
            best_direction = current_reward_vec[new_reward][3]
            left_vector = current_reward_vec[new_reward][0]
            right_vector = current_reward_vec[new_reward][1]
        else:
            then = datetime.datetime.now()
            diff = then - now

            # print(diff.total_seconds())
            return np.array([best_direction[0], best_direction[1]])

def test_dubin_straight():
    return np.float64(0)

def test_dubin_turn_right():
    return np.float64(-0.003)

def test_dubin_turn_left():
    return np.float64(0.003)

def test_dubin_max_constraint():
    return np.float64(-6)

def explore(purs, tars, current_time, time_final):
    """
    So how this is supposed to work:
    A dubin arc if not already formally defined is the subarc of a circle reachable by a dubin object by time t
    So what were going to do is find if two circles intersect iteratively and then check if its a valid
    intersection of dubin arcs

    Specifically we are interested in the endpoints intersecting not if the circles intersect...
    """

    potential_points = {}
    for p in purs:
        for t in tars:
            x_p = np.array([p.x, p.y])
            x_t = np.array([t.x, t.y])
            x_dot_p = np.array([p.vx, p.vy])
            x_dot_t = np.array([t.vx, t.vy])
            p_v_mag = np.linalg.norm(x_dot_p)
            t_v_mag = np.linalg.norm(x_dot_t)

            v_mag = p_v_mag + t_v_mag
            dist = np.linalg.norm(x_p - x_t)
            min_time = dist / v_mag

            if min_time < time_final - current_time:

                for remaining_time in range(min_time, time_final - current_time):
                    # Compute distances between circles
                    # TODO WEEWOO!!! We may need to multiply by dt
                    r1 = p_v_mag * remaining_time
                    r2 = t_v_mag * remaining_time

                    if dist < r1 + r2:
                        pass