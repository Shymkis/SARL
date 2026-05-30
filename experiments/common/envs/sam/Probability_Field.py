import background.calc as c

def detection_rate(max_rate, detection_radius, dist_from_center):
    """
    if 1 <= dist_from_center <= detection_radius:
        return (max_rate / (dist_from_center ** 2)) * math.e ** (dist_from_center / detection_radius)
    elif 0 <= dist_from_center < 1:
        return max_rate
    else:
        return 0
    """
    if detection_radius < dist_from_center:
        return 0 
    else:
        return max_rate * (1 - (dist_from_center/detection_radius))

class Probability_field:
    def __init__(self):
        self.field = {}
        self.threats = {}

    def add_radar(self, name, values, max_detection_rate, position, radius):
        
        x = values[0]
        y = values[1]
        z = values[2]
        radar_x = position[0]
        radar_y = position[1]
        radar_z = position[2]

        for i in range(len(values[0])):
            dist_from_center = c.euclidean_distance_3d(radar_x, x[i], radar_y, y[i], radar_z, z[i])
            lam_d = detection_rate(max_detection_rate, radius, dist_from_center)

            if (x[i], y[i], z[i]) in self.field:
                # self.field[(x[i], y[i], z[i])] = max(self.field[(x[i], y[i], z[i])], lam_d)
                self.field[(x[i], y[i], z[i])][0].append(name)
            else:
                # self.field[(x[i], y[i], z[i])] = lam_d
                self.field[(x[i], y[i], z[i])] = [[name], 1]    
        # print()
    
    def faster_add_radar(self, name, position, radius, max_detection_rate):
        self.threats[name] = [position, radius, max_detection_rate]
        
    