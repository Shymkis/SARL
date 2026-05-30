import numpy as np
import background.calc as c

class communication_network:
    def __init__(self, agents, threshold) -> None:
        self.symm_adj_matrix = {}
        
        # keys_list = list(agents.keys())
        for agent1 in agents:
            for agent2 in agents:
                a1 = agents[agent1]
                a2 = agents[agent2]
                if c.d(a1.x, a2.x, a1.y, a2.y, a1.z, a2.z) <= threshold:
                    self.add((a1, a2), 1)

    def add(self, key, value):
        self.symm_adj_matrix[key] = value
    
    def get_consensus_bids(self, agent):
        collected_bids = np.zeros((1, len(agent.y_i)))

        for key in self.symm_adj_matrix:
            if key[0] == agent and self.symm_adj_matrix[key] == 1:
                collected_bids = np.vstack([collected_bids, key[1].y_i])

        winning_bids = np.max(collected_bids, axis=0)
        
        return winning_bids