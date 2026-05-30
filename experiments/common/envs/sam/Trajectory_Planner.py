import Graph_Scene as gs
import Probability_Field as pf
import background.calc as c
import math
import Objects as o
import numpy as np
from scipy.optimize import linear_sum_assignment
import pandas as pd
import pickle

def mach2meter(v):
    return np.float64(v * 343)

def generate_cone(v, degrees, v_mag):
    angle = np.deg2rad(degrees)
    angle_neg = np.deg2rad(-degrees)
    
    r_y = c.rotation_y(angle)
    r_z = c.rotation_z(angle)

    r_y_neg = c.rotation_y(angle_neg)
    r_z_neg = c.rotation_z(angle_neg)
    
    Vx, Vy, Vz = v
    theta = np.arctan2(Vy,Vx)
    phi = np.arctan2(Vz, np.sqrt(Vx**2 + Vy**2))
    R_Cart2Body = c.NED2B(phi, theta)
    R_Body2Cart = np.transpose(R_Cart2Body)
    
    Body_v = R_Cart2Body @ v
    dir2 = r_y @ Body_v
    dir3 = r_y_neg @ Body_v
    dir4 = r_z @ Body_v
    dir5 = r_z_neg @ Body_v
    
    v = v * v_mag
    dir2 = (R_Body2Cart @ dir2) * v_mag
    dir3 = (R_Body2Cart @ dir3) * v_mag
    dir4 = (R_Body2Cart @ dir4) * v_mag
    dir5 = (R_Body2Cart @ dir5) * v_mag
    
    cone = {"0" : v,
     "up" : dir2,
     "down" : dir3,
     "left" : dir4,
     "right" : dir5}
    
    return cone

def generate_positions_on_sphere(center, min_z, max_z, radius):
    zero_to_two_pi = np.linspace(0, 2 * np.pi, 361)
    
    up = np.array([0,0,1])

    min_angle = (np.pi/2) - np.arcsin(max_z/radius)
    max_angle = (np.pi/2) - np.arcsin(min_z/radius)

    angles = np.linspace(min_angle, max_angle, 11)
    
    points = []

    for phi in angles:
        r_y = c.rotation_y(phi)
        for theta in zero_to_two_pi:
            r_z = c.rotation_z(theta)
            point = (r_z @ r_y @ up) * radius
            points.append(point + center)
    
    return np.array(points)
          
def get_points_on_circle(center, z, radius, num_points, distribution="random", angles=None):
    if angles is None:
        if distribution == "random":
            angles = np.random.uniform(0, 2 * np.pi, num_points)
            angles = np.sort(angles)
            pass
        else:
            # Generate num_points equally spaced angles from 0 up to (but not including) 2*pi
            angles = np.linspace(0, 2 * np.pi, num_points, endpoint=False)

    up = np.array([0, 0, 1])
    angle = (np.pi / 2) - np.arcsin(z / radius)
    points = []
    r_y = c.rotation_y(angle)
    for theta in angles:
        r_z = c.rotation_z(theta)
        point = (r_z @ r_y @ up) * radius
        points.append(point + center)

    return np.array(points), angles

def load_pickle_file(file):
    try:
        with open(file, 'rb') as file:
            data = pickle.load(file)
            return data
    except FileNotFoundError:
        print(f"Error: File not found: {file}")
        return None
    except Exception as e:
        print(f"An error occurred: {e}")
        return None

def estimate_tgo(x_p, v_p, x_t, v_t):
        los = x_t - x_p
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

def STOA(agents, target, STOA_sides):
    
    side_to_num = {"front" : 0,
                            "back" : 1,
                            "top" : 2,
                            "bottom" : 3,
                            "stage_left" : 4,
                            "stage_right" : 5,
                            "air" : 6}
    
    model_time = load_pickle_file("random_forest_model_time_100_estimators_RMSE_118.77.pkl")

    STOA_data_holder = {}
    
    """
    Holds the min and max STOA times per side per agent
    """
    
    for side in STOA_sides:
        
        STOA_data_holder[side] = {}
        STOA_data_holder[side]["min_STOA"] = []
        STOA_data_holder[side]["max_STOA"] = []
    
    
    for agent in agents:
        p_x = agent.x
        p_y = agent.y
        p_z = agent.z

        p_vx = agent.vx
        p_vy = agent.vy
        p_vz = agent.vz

        agent_data_holder = {}
        
        """
        Holds the min and max STOA times per agent to later get added
        """
    
        for side in STOA_sides:
            
            agent_data_holder[side] = {}
            agent_data_holder[side]["min_" + side + "_time"] = None
            agent_data_holder[side]["max_" + side + "_time"] = None

            x_p = np.array([p_x, p_y, p_z])
            v_p = np.array([p_vx, p_vy, p_vz])
            x_t = target.sides[side]
            v_t = np.array([target.vx, target.vy, target.vz])
            
            est_t = estimate_tgo(x_p, v_p, x_t, v_t)
            
            for n in np.linspace(0, 5, 11):
               
                pred_time = model_time.predict(np.array([n, p_x, p_y, p_z, p_vx, p_vy, p_vz, est_t, side_to_num[side]]).reshape(1, -1))

                if agent_data_holder[side]["min_" + side + "_time"] is None:
                    agent_data_holder[side]["min_" + side + "_time"] = pred_time
                else:
                    agent_data_holder[side]["min_" + side + "_time"] = min(agent_data_holder[side]["min_" + side + "_time"], pred_time)

                if agent_data_holder[side]["max_" + side + "_time"] is None:
                    agent_data_holder[side]["max_" + side + "_time"] = pred_time
                else:
                    agent_data_holder[side]["max_" + side + "_time"] = max(agent_data_holder[side]["max_" + side + "_time"], pred_time)

            STOA_data_holder[side]["min_STOA"].append(agent_data_holder[side]["min_" + side + "_time"])
            STOA_data_holder[side]["max_STOA"].append(agent_data_holder[side]["max_" + side + "_time"])
    
    all_max_min_stoas = []
    all_min_max_stoas = []
    
    for side in STOA_sides:
        all_max_min_stoas.append(max(STOA_data_holder[side]["min_STOA"]))
        all_min_max_stoas.append(min(STOA_data_holder[side]["max_STOA"]))
    

    min_STOA = max(all_max_min_stoas)
    max_STOA = min(all_min_max_stoas)

    return min_STOA, max_STOA

class Trajectory_Planner:
    def __init__(self):
        self.initial_scene = gs.graph_scene()
        self.p_f = pf.Probability_field()
        self.shapes = self.initial_scene.shapes
        self.objects = {}
        self.traj_type = ["custom", "line"]
        
        self.point_clusters = 0
    
    def calculate_p_trajectory(self, trajectory):
        x = trajectory[0]
        y = trajectory[1]
        z = trajectory[2]
        
        prob_integral = 0
        for i in range(len(x)-1):
            point_interpolated = np.array([(x[i] + x[i+1])/2, (y[i] + y[i+1])/2, (z[i] + z[i+1])/2])
            total_threat_at_point, threat_name = gs.check_for_collisions(point_interpolated, self.p_f.threats)
            
            d = c.euclidean_distance_3d(x[i], x[i+1], y[i], y[i+1], z[i], z[i+1])
            
            if d == 0:
                d = 0.001

            prob_integral += total_threat_at_point * d
        
        return math.e**(-prob_integral)

    def J(self, pursuer, target, trajectory):
        pur = self.objects[pursuer]
        tar = self.objects[target]
        x = trajectory[0]
        y = trajectory[1]
        z = trajectory[2]

        total_value = (pur.value - tar.value)*1000000
        
        len_s = 0
        for i in range(len(x) - 1):
            len_s += c.euclidean_distance_3d(x[i], x[i+1], y[i], y[i+1], z[i], z[i+1])
        
        return total_value/(len_s**2)

    def get_p_for_trajectories(self):
        columns = ["pursuer", "target", "type of trajectory", "probability of success",  "cost", "E[T]", "final_conditions"]

        df = pd.DataFrame(columns=columns)

        for shape in self.shapes:
            for traj_type in self.traj_type:
                if traj_type in shape:

                    p_success = self.calculate_p_trajectory(self.shapes[shape][0])
                    cost = self.J(self.shapes[shape][2], self.shapes[shape][3], self.shapes[shape][0])
                    E = p_success * cost
                    new_row = {"pursuer" : self.shapes[shape][2],
                               "target" : self.shapes[shape][3],
                               "type of trajectory" : traj_type,
                               "probability of success" : p_success,
                               "cost" : cost,
                               "E[T]" :  E,
                               "final_conditions" : self.shapes[shape][4]}
                    df.loc[shape] = new_row

        # print()      
        print(df[["pursuer", "target", "type of trajectory", "probability of success", "cost", "E[T]"]])
        return df.to_dict("index")
    
    def expected_values_target_assign(self):
        trag_probs = self.get_p_for_trajectories()

        pursuers = []
        targets = []
        p_t_dict = {}

        for traj in trag_probs:
            if trag_probs[traj]["pursuer"] not in pursuers:
                pursuers.append(trag_probs[traj]["pursuer"])
            
            if trag_probs[traj]["target"] not in targets:
                targets.append(trag_probs[traj]["target"])
            

            if trag_probs[traj]["pursuer"] + "_" + trag_probs[traj]["target"] in p_t_dict:
                if p_t_dict[trag_probs[traj]["pursuer"] + "_" + trag_probs[traj]["target"]][0] < trag_probs[traj]["probability of success"]:
                    p_t_dict[trag_probs[traj]["pursuer"] + "_" + trag_probs[traj]["target"]] = (trag_probs[traj]["probability of success"], trag_probs[traj]["type of trajectory"], trag_probs[traj]["final_conditions"])
            else:
                p_t_dict[trag_probs[traj]["pursuer"] + "_" + trag_probs[traj]["target"]] = (trag_probs[traj]["probability of success"], trag_probs[traj]["type of trajectory"], trag_probs[traj]["final_conditions"])
        
        cost_matrix = []

        for pur in pursuers:
            row = []
            for tar in targets:
                if pur + "_" + tar in p_t_dict:
                    row.append(p_t_dict[pur + "_" + tar][0])
                else:
                    row.append(0)
            
            cost_matrix.append(row)
        
        cost_matrix = np.array(cost_matrix)
        scp_assignment = linear_sum_assignment(cost_matrix)

        p_index = scp_assignment[0]
        t_index = scp_assignment[1]
        pursuers_list = list(pursuers)
        targets_list = list(targets)

        p_index_as_obj = []
        t_index_as_obj = []

        for i in range(len(p_index)):
            p_index_as_obj.append(pursuers_list[p_index[i]])

        for i in range(len(t_index)):
            t_index_as_obj.append(targets_list[t_index[i]])
        
        for zip1, zip2 in list(zip(p_index_as_obj, t_index_as_obj)):
            trajectory_type = p_t_dict[zip1 + "_" + zip2][1]
            
            self.shapes[trajectory_type + "_" + zip1 + "_" + zip2][1] = "gold"
            
    def create_radar(self, name, max_prob, center, radar_size, color):
        self.initial_scene.create_better_sphere(name, center, radar_size, color)
        self.objects[name] = o.Radar(max_prob, center, radar_size, color)
        self.p_f.faster_add_radar(name, center, radar_size, max_prob)
        
    def create_box(self, name, blc, length, width, height, color):
        self.initial_scene.create_rectangle(name, blc, length, width, height, color)
        self.objects[name] = o.Box(blc[0], blc[1], blc[2], length, width, height)

    def create_point_mass(self, name, center, velocities, dt):
        self.objects[name] = o.Point(center[0], center[1], center[2], velocities[0], velocities[1], velocities[2], dt)
    
    def create_generic(self, name, center, velocities, dt, color="black"):
        self.objects[name] = o.Point(center[0], center[1], center[2], velocities[0], velocities[1], velocities[2], dt)
        self.initial_scene.create_rectangle(name, center, 5, 5, 5, color)
    
    def create_dubin(self, name, center, velocities, w_max, dt, color="black"):
        self.objects[name] = o.Dubin(center[0], center[1], center[2], velocities[0], velocities[1], velocities[2], w_max, dt)
        self.initial_scene.create_rectangle(name, center, 5, 5, 5, color)
        
    def create_cluster(self, number_of_agents, type, inital_position, distance_apart, velocity, box_size=20):
        self.point_clusters += 1

        if type == "points":
        
            for i in range(number_of_agents):
                self.create_point_mass("point" + "_" + str(self.point_clusters) + "_" + str(i), inital_position + i * distance_apart, velocity)
                self.initial_scene.create_rectangle("rect_" + str(self.point_clusters) + "_" + str(i), inital_position + (i * distance_apart), box_size, box_size, box_size, "blue")
                              
    def create_matthew_trajectory(self, name, pursuer, target, color="black"):
        self.initial_scene.create_matthew_trajectory_2(name, pursuer, target, self.p_f.threats, self.objects, color)

    def plan_matthew_trajectories(self, pursuers, targets, color="black"):
        for pur in pursuers:
            for tar in targets:
                self.create_matthew_trajectory("custom_" + str(pur) + "_" + str(tar), pur, tar, color)

    def get_results(self):
        columns = ["pursuer", "target", "type of trajectory", "intended AOI", "actual AOI", "value"]

        df = pd.DataFrame(columns=columns)

        for shape in self.shapes:
            for traj_type in self.traj_type:
                if traj_type in shape:
                    n_f = len(self.shapes[shape][0][0]) - 1
                    
                    x_n = self.shapes[shape][0][0][n_f]
                    y_n = self.shapes[shape][0][1][n_f]
                    z_n = self.shapes[shape][0][2][n_f]
                    x_n_1 = self.shapes[shape][0][0][n_f-1]
                    y_n_1 = self.shapes[shape][0][1][n_f-1]
                    z_n_1 = self.shapes[shape][0][2][n_f-1]

                    p_n = np.array([x_n, y_n, z_n])
                    p_n_1 = np.array([x_n_1, y_n_1, z_n_1])

                    new_row = {"pursuer" : self.shapes[shape][2],
                               "target" : self.shapes[shape][3],
                               "type of trajectory" : traj_type,
                               "intended AOI" : 0,
                               "actual AOI" : self.objects[self.shapes[shape][3]].find_impact_angle(p_n_1, p_n),
                               "value" : 0}
                    df.loc[shape] = new_row

        print()      
        print(df)
        return df.to_dict("index")

def main():
    # Render shapes
    ans = input("Pick a scenario - ex: 1, 2, 3... (12 Scenarios total): ")
    # Initialize Trajectory Planner

    trajectory_planner = Trajectory_Planner()
    trajectory_planner.expected_values_target_assign()
    trajectory_planner.get_results()
    trajectory_planner.initial_scene.render_shapes()


if __name__ == "__main__":
    main()