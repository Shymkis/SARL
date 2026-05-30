import numpy as np
import matplotlib.pyplot as plt
import math
import background.calc as c

from Probability_Field import detection_rate
import pandas as pd

def check_for_collisions(point, threats):
        total_threat = None
        threats_at_point = []

        for threat in threats:
            if "radar" in threat:
                position = threats[threat][0]
                radius = threats[threat][1]
                max_prob = threats[threat][2]

                dist_from_center = c.euclidean_distance_3d(position[0], point[0], position[1], point[1], position[2], point[2])

                if dist_from_center <= radius:
                    if total_threat is None:
                        total_threat =  1 - detection_rate(max_prob, radius, dist_from_center)
                    else:
                        total_threat *=  1 - detection_rate(max_prob, radius, dist_from_center)
                    
                    threats_at_point.append((threat, dist_from_center))
                    
        
        sorted(threats_at_point, key=lambda x: x[1])

        if total_threat is None:
            return (0, None)
        else:
            p_detected = 1 - total_threat
            return (p_detected, threats_at_point[0][0])

def projection_t2g(p, t):
    x_p = np.array([p.x, p.y, p.z])
    x_t = np.array([t.x, t.y + t.width/2, t.z + t.height/2])
    v_p = np.array([p.vx, p.vy, p.vz])
    v_t = np.array([t.vx, t.vy, t.vz])
    
    # Vx, Vy, Vz = v_p / np.linalg.norm(v_p)
    
    # up = np.array([0, 0, 1])

    # yaw = np.arctan2(Vy, Vx)
    # pitch = np.arctan2(-Vz, np.sqrt(Vx**2 + Vy ** 2))

    # right = np.cross(up, v_p)
    # right /= np.linalg.norm(right)

    # body_up = np.cross(v_p, right)
    # body_up /= np.linalg.norm(body_up)

    # roll = np.arctan2(np.dot(body_up, right), np.dot(body_up, up))

    # rotation = NED2B(roll, pitch, yaw)

    los = x_t - x_p
    # los_body = rotation @ los
    distance = np.linalg.norm(los)
    
    if distance == 0:
        return 0.0
    
    #        B  -  A
    v_rel = v_t - v_p
    # v_rel = v_p - v_t
    
    los_unit = los/distance

    proj = np.dot(v_rel, los_unit)*los_unit

    v_mag = np.linalg.norm(proj)
    
    
    estimate_t2g = distance/v_mag

    

    return estimate_t2g

def orient(line1, line2, P):
    normal = np.cross(line1, line2)

    determinant = np.dot(normal, P)
    if determinant < 0:
        return -1
    elif determinant > 0:
        return 1
    else:
        0
    
class graph_scene:
    def __init__(self):
        # Create figure and 3D axis
        self.fig = plt.figure(figsize=(20, 20))
        self.ax = self.fig.add_subplot(111, projection='3d')

        # Set Size
        self.ax.set_xlim([0, 20000])
        self.ax.set_ylim([0, 20000])
        self.ax.set_zlim([0, 20000])
        

        # Labels
        self.ax.set_xlabel('X Axis')
        self.ax.set_ylabel('Y Axis')
        self.ax.set_zlabel('Z Axis')
        self.ax.set_title('3D Surface Plot')

        self.shapes = {}

    def create_sphere(self, name, center, radius=10, color="black"):
        x_center = center[0]
        y_center = center[1]
        z_center = center[2]

        # Generate grid points
        x_vals = np.arange(x_center - radius, x_center + radius + 1)
        y_vals = np.arange(y_center - radius, y_center + radius + 1)
        z_vals = np.arange(z_center - radius, z_center + radius + 1)

        # Create empty arrays for sphere points
        x, y, z = [], [], []
        plot_x, plot_y, plot_z = [], [], []

        # Iterate through grid and apply sphere equation
        for i in x_vals:
            for j in y_vals:
                for k in z_vals:
                    if (i - x_center) ** 2 + (j - y_center) ** 2 + (k - z_center) ** 2 <= radius ** 2:
                        x.append(i)
                        y.append(j)
                        z.append(k)
                        if 0.9999*(radius ** 2) <= (i - x_center) ** 2 + (j - y_center) ** 2 + (k - z_center) ** 2:
                            plot_x.append(i)
                            plot_y.append(j)
                            plot_z.append(k)

        self.shapes[name] = [(x, y, z), (plot_x, plot_y, plot_z), color]

    def create_better_sphere(self, name, center, radius=10, color="black"):
        """
        def rotation_x(theta):
            return np.array([
                [1,0,0],
                [0, np.cos(theta), -np.sin(theta)],
                [0, np.sin(theta), np.cos(theta)]
            ])
        
        def rotation_y(theta):
            return np.array([
                [np.cos(theta),0,np.sin(theta)],
                [0, 1, 0],
                [-np.sin(theta), 0, np.cos(theta)]
            ])
        """

        vectors = []
        
        n = int(radius/4)
        
        delta_theta = 2 * np.pi / n

        for k in range(n):
            rotated_x = c.rotation_x(k * delta_theta) @ np.array([0,0,1])
            for m in range(n):
                rotated_xy = c.rotation_y(m * delta_theta) @ rotated_x
                vectors.append(rotated_xy)
        

        vectors = np.array(vectors) * radius
        vectors = center + vectors
        
        x = np.array([])
        y = np.array([])
        z = np.array([])

        for vector in vectors:
            x = np.append(x, vector[0])
            y = np.append(y, vector[1])
            z = np.append(z, vector[2])
        
        self.shapes[name] = [(x, y, z), color]

    def create_rectangle(self, name, blc, length, width, height, color="black"):
        x_center = blc[0]
        y_center = blc[1]
        z_center = blc[2]

        # Generate grid points
        x_vals = np.arange(x_center, x_center + length + 1)
        y_vals = np.arange(y_center, y_center + width + 1)
        z_vals = np.arange(z_center, z_center + height + 1)

        # Create empty arrays for sphere points
        plot_x, plot_y, plot_z = [], [], []

        # Iterate through grid and apply sphere equation
        for i in x_vals:
            for j in y_vals:
                for k in z_vals:
                    if len(x_vals) <= 10 and len(y_vals) <= 10 and len(z_vals) <= 10 and (i == x_center or i == x_center + length or j == y_center or j == y_center + width or k == z_center or k == z_center + height):
                        plot_x.append(i)
                        plot_y.append(j)
                        plot_z.append(k)
                    elif (i == x_center or i == x_center + length or j == y_center or j == y_center + width or k == z_center or k == z_center + height) and (i % 10 == 0 and j % 10 == 0 and k % 10 == 0):
                        plot_x.append(i)
                        plot_y.append(j)
                        plot_z.append(k)

       
        # self.shapes[name] = [(x, y, z), (plot_x, plot_y, plot_z), color]
        self.shapes[name] = [(plot_x, plot_y, plot_z), color]

    def create_line(self, name, pursuer, target, objs, color="black"):
        pur = objs[pursuer]
        tar = objs[target]

        A = np.array([pur.x, pur.y, pur.z])
        B = np.array([tar.x, tar.y, tar.z])

        # Compute distance between A and B
        dist = np.linalg.norm(B - A)

        # Compute number of steps
        num_points = int(dist) + 1  # Ensure at least two points
        plot_points = None
        
        if num_points > 10:
            plot_points = math.ceil(num_points*0.1)
        else:
            plot_points = num_points

        x_vals = np.round(np.linspace(A[0], B[0], num_points)).astype(int)
        y_vals = np.round(np.linspace(A[1], B[1], num_points)).astype(int)
        z_vals = np.round(np.linspace(A[2], B[2], num_points)).astype(int)
        plot_x = np.round(np.linspace(A[0], B[0], plot_points)).astype(int)
        plot_y = np.round(np.linspace(A[1], B[1], plot_points)).astype(int)
        plot_z = np.round(np.linspace(A[2], B[2], plot_points)).astype(int)

        params = {
            "vert_angle" : None,
            "horz_angle" : None,
            "vf" : None,
            "n" : None,
            "total_time" : None
        }

        # self.shapes[name] = [(x_vals, y_vals, z_vals), (plot_x, plot_y, plot_z), color, pursuer, target]
        self.shapes[name] = [(plot_x, plot_y, plot_z), color, pursuer, target, params]

    def create_matthew_trajectory(self, name, pursuer, target, pf, objs, color="black"):
        pur = objs[pursuer]
        tar = objs[target]
        
        start = np.array([pur.x, pur.y, pur.z])

        x_tar, y_tar, z_tar, l_tar, w_tar, h_tar = tar.x, tar.y, tar.z, tar.length, tar.width, tar.height
        
        end = np.array([(x_tar + l_tar)/2, y_tar, (tar.z + h_tar)/2])

        points_along_matthew_trajectory = [start, end]

        i = 0
        while i < len(points_along_matthew_trajectory)-1:

            A_point = points_along_matthew_trajectory[i]
            B_point = points_along_matthew_trajectory[i+1]

            dist = np.linalg.norm(B_point - A_point)

            num_points = int(dist) + 1
            x_vals = np.round(np.linspace(A_point[0], B_point[0], num_points)).astype(int)
            y_vals = np.round(np.linspace(A_point[1], B_point[1], num_points)).astype(int)
            z_vals = np.round(np.linspace(A_point[2], B_point[2], num_points)).astype(int)

            flag = True
            j = 0
            while j < num_points and flag:
                if (x_vals[j], y_vals[j], z_vals[j]) in pf:
                    points = pf[(x_vals[j], y_vals[j], z_vals[j])][0]

                    highest_point = 0
                    cur_point = None

                    for point in points:
                        high = objs[point].center[2] + objs[point].radius
                        if highest_point < high:
                            highest_point = high
                            cur_point = point
                        
                    direction = B_point - A_point
                    
                    x_c = objs[cur_point].center
                    r = objs[cur_point].radius

                    A = direction[0] ** 2 + direction[1] ** 2 + direction[2] ** 2
                    B = 2 * ((x_vals[j] - x_c[0]) * direction[0] + (y_vals[j] - x_c[1]) * direction[1] + (z_vals[j] - x_c[2]) * direction[2])
                    # C = (x_vals[j] - x_c[0]) ** 2 + (x_vals[j] - x_c[0]) ** 2 + (x_vals[j] - x_c[0]) ** 2 - r ** 2
                    C = (x_vals[j] - x_c[0]) ** 2 + (y_vals[j] - x_c[1]) ** 2 + (z_vals[j] - x_c[2]) ** 2 - r ** 2

                    discriminant = B**2 - (4*A*C)

                    if discriminant >= 0:
                        root1 = (-B + math.sqrt(discriminant))/(2*A)
                        root2 = (-B - math.sqrt(discriminant))/(2*A)
                        root = max(root1, root2)
                    else: 
                        break
                    
                    other_side = np.array([x_vals[j] + root * direction[0], y_vals[j] + root * direction[1], z_vals[j] + root * direction[2]])
                    
                    midpoint = ((np.array([x_vals[j], y_vals[j], z_vals[j]]) + other_side) / 2).astype(int)
                    
                    for k in range(1000):
                        test_point = np.copy(midpoint)
                        test_point[2] += k
                        if tuple(test_point) not in pf:
                            test_point[2] += 0
                            midpoint = tuple(test_point)
                            i +=1
                            points_along_matthew_trajectory.insert(i, midpoint)
                            flag = False
                            break
                
                j += 1
            
            if flag:
                i += 1

        union_x_vals = np.array([])
        union_y_vals = np.array([])
        union_z_vals = np.array([])
        union_plot_x_vals = np.array([])
        union_ploy_y_vals = np.array([])
        union_plot_z_vals = np.array([])

        for j in range(len(points_along_matthew_trajectory) - 1):
            if not isinstance(points_along_matthew_trajectory[j], np.ndarray):
                A = np.array(points_along_matthew_trajectory[j])
            else:
                A = points_along_matthew_trajectory[j]
            
            if not isinstance(points_along_matthew_trajectory[j + 1], np.ndarray):
                B = np.array(points_along_matthew_trajectory[j + 1])
            else:
                B = points_along_matthew_trajectory[j + 1]
            
            # Compute distance between A and B
            dist = np.linalg.norm(B - A)

            # Compute number of steps
            num_points = int(dist) + 1  # Ensure at least two points
            plot_points = None
            
            if num_points > 10:
                plot_points = math.ceil(num_points*0.1)
            else:
                plot_points = num_points

            x_vals = np.round(np.linspace(A[0], B[0], num_points)).astype(int)
            y_vals = np.round(np.linspace(A[1], B[1], num_points)).astype(int)
            z_vals = np.round(np.linspace(A[2], B[2], num_points)).astype(int)
            plot_x = np.round(np.linspace(A[0], B[0], plot_points)).astype(int)
            plot_y = np.round(np.linspace(A[1], B[1], plot_points)).astype(int)
            plot_z = np.round(np.linspace(A[2], B[2], plot_points)).astype(int)

            union_x_vals = np.append(union_x_vals, x_vals)
            union_y_vals = np.append(union_y_vals, y_vals)
            union_z_vals = np.append(union_z_vals, z_vals)
            union_plot_x_vals = np.append(union_plot_x_vals, plot_x)
            union_ploy_y_vals = np.append(union_ploy_y_vals, plot_y)
            union_plot_z_vals = np.append(union_plot_z_vals, plot_z)

        # self.shapes[name] = [(union_x_vals, union_y_vals, union_z_vals), (union_plot_x_vals, union_ploy_y_vals, union_plot_z_vals), color, pursuer, target]
        self.shapes[name] = [(union_plot_x_vals, union_ploy_y_vals, union_plot_z_vals), color, pursuer, target]

    def create_matthew_trajectory_2(self, name, pursuer, target, threats, objs, color="black"):
        pur = objs[pursuer]
        tar = objs[target]
        
        start = np.array([pur.x, pur.y, pur.z])
        x_tar, y_tar, z_tar, l_tar, w_tar, h_tar = tar.x, tar.y, tar.z, tar.length, tar.width, tar.height
        
        end = np.array([x_tar + l_tar/2, y_tar, z_tar + h_tar/2])

        points_along_matthew_trajectory = [start, end]

        i = 0
        while i < len(points_along_matthew_trajectory)-1:

            A_point = points_along_matthew_trajectory[i]
            B_point = points_along_matthew_trajectory[i+1]

            dist = np.linalg.norm(B_point - A_point)

            num_points = int(dist) + 1
            x_vals = np.round(np.linspace(A_point[0], B_point[0], num_points)).astype(int)
            y_vals = np.round(np.linspace(A_point[1], B_point[1], num_points)).astype(int)
            z_vals = np.round(np.linspace(A_point[2], B_point[2], num_points)).astype(int)

            flag = True
            j = 0
            while j < num_points and flag:
                prob_of_success, closest_threat = check_for_collisions((x_vals[j], y_vals[j], z_vals[j]), threats)

                if closest_threat is not None:
                    direction = B_point - A_point
                    
                    x_c = objs[closest_threat].center
                    r = objs[closest_threat].radius

                    A = direction[0] ** 2 + direction[1] ** 2 + direction[2] ** 2
                    B = 2 * ((x_vals[j] - x_c[0]) * direction[0] + (y_vals[j] - x_c[1]) * direction[1] + (z_vals[j] - x_c[2]) * direction[2])
                    C = (x_vals[j] - x_c[0]) ** 2 + (y_vals[j] - x_c[1]) ** 2 + (z_vals[j] - x_c[2]) ** 2 - r ** 2

                    discriminant = B**2 - (4*A*C)

                    if discriminant >= 0:
                        root1 = (-B + math.sqrt(discriminant))/(2*A)
                        root2 = (-B - math.sqrt(discriminant))/(2*A)
                        root = max(root1, root2)
                    else: 
                        break
                    
                    other_side = np.array([x_vals[j] + root * direction[0], y_vals[j] + root * direction[1], z_vals[j] + root * direction[2]])
                    
                    midpoint = ((np.array([x_vals[j], y_vals[j], z_vals[j]]) + other_side) / 2).astype(int)
                    
                    highest_z = math.sqrt(r**2 - (((x_c[0] -midpoint[0])**2 + (x_c[1] - midpoint[1])**2))) + x_c[2]
                    if midpoint[2] < x_c[2]:
                        highest_z += x_c[2] - midpoint[2]
                    
                    high_point = np.array([midpoint[0], midpoint[1], highest_z + 0.5])
                    points_along_matthew_trajectory.insert(i+1, high_point)
                    flag = False
                    
                j += 1
            
            if not flag or j == num_points:
                i += 1

        union_x_vals = np.array([])
        union_y_vals = np.array([])
        union_z_vals = np.array([])
        union_plot_x_vals = np.array([])
        union_ploy_y_vals = np.array([])
        union_plot_z_vals = np.array([])

        for j in range(len(points_along_matthew_trajectory) - 1):
            if not isinstance(points_along_matthew_trajectory[j], np.ndarray):
                A = np.array(points_along_matthew_trajectory[j])
            else:
                A = points_along_matthew_trajectory[j]
            
            if not isinstance(points_along_matthew_trajectory[j + 1], np.ndarray):
                B = np.array(points_along_matthew_trajectory[j + 1])
            else:
                B = points_along_matthew_trajectory[j + 1]
            
            # Compute distance between A and B
            dist = np.linalg.norm(B - A)

            # Compute number of steps
            num_points = int(dist) + 1  # Ensure at least two points
            plot_points = None
            
            if num_points > 10:
                plot_points = math.ceil(num_points*0.1)
            else:
                plot_points = num_points

            x_vals = np.round(np.linspace(A[0], B[0], num_points)).astype(int)
            y_vals = np.round(np.linspace(A[1], B[1], num_points)).astype(int)
            z_vals = np.round(np.linspace(A[2], B[2], num_points)).astype(int)
            plot_x = np.round(np.linspace(A[0], B[0], plot_points)).astype(int)
            plot_y = np.round(np.linspace(A[1], B[1], plot_points)).astype(int)
            plot_z = np.round(np.linspace(A[2], B[2], plot_points)).astype(int)

            union_x_vals = np.append(union_x_vals, x_vals)
            union_y_vals = np.append(union_y_vals, y_vals)
            union_z_vals = np.append(union_z_vals, z_vals)
            union_plot_x_vals = np.append(union_plot_x_vals, plot_x)
            union_ploy_y_vals = np.append(union_ploy_y_vals, plot_y)
            union_plot_z_vals = np.append(union_plot_z_vals, plot_z)

        # self.shapes[name] = [(union_x_vals, union_y_vals, union_z_vals), (union_plot_x_vals, union_ploy_y_vals, union_plot_z_vals), color, pursuer, target]
        params = {
            "vert_angle" : None,
            "horz_angle" : None,
            "vf" : None,
            "n" : None,
            "total_time" : None
        }
        self.shapes[name] = [(union_plot_x_vals, union_ploy_y_vals, union_plot_z_vals), color, pursuer, target, params]
    
    def render_shapes(self):
        min_x = float("inf")
        max_x = 0
        min_y = float("inf")
        max_y = 0
        min_z = float("inf")
        max_z = 0

        for key in self.shapes:
            shape_positions = self.shapes[key][0]
            shape_color = self.shapes[key][1]

            x = shape_positions[0]
            y = shape_positions[1]
            z = shape_positions[2]

            x_val_min = min(x)
            y_val_min = min(y)
            z_val_min = min(z)
            x_val_max = max(x)
            y_val_max = max(y)
            z_val_max = max(z)

            min_x = max(min(min_x, x_val_min), 0)
            min_y = max(min(min_y, y_val_min), 0)
            min_z = max(min(min_z, z_val_min), 0)
            max_x = min(max(max_x, x_val_max), 20000)
            max_y = min(max(max_y, y_val_max), 20000)
            max_z = min(max(max_z, z_val_max), 20000)

            if "minnow" in key or "shark" in key:
                x = x[::20]
                y = y[::20]
                z = z[::20]
            

            self.ax.scatter(x, y, z, color=shape_color)
        
        # Set Size
        min_val = min(min_x, min_y, min_z)
        max_val = max(max_x, max_y, max_z)

        self.ax.set_xlim([min_x - 1000, max_x + 1000])
        self.ax.set_ylim([min_y - 1000, max_y + 1000])
        self.ax.set_zlim([min_z - 1000, max_z + 1000])
        self.ax.set_box_aspect([ub - lb for lb, ub in (getattr(self.ax, f'get_{a}lim')() for a in 'xyz')])

        plt.show()
        