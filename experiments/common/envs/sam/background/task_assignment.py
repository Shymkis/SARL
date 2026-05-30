import random
import numpy as np
import background.communication_network as cn
import background.calc
import math
from scipy.optimize import linear_sum_assignment

"""
This will house various target selection algorithms

Implemented
- Random Selection

To Do
- Auction Consensus
"""

def random_selection(pursuers, targets):
    """
    assignments = ts.random_selection(no_target_pur, not_targeted_targets)

    pursuers -> no_target_pur
    targets -> not_targeted_targets
    alive_pursuers -> pursuers
    alive_targets -> targets


    We will randomly assign a pursuer to a target

    If |Targets| < |Pursuers|
    Then we will assign multiple pursuers to a single target
    """
    def chunk(arr, size):
        for i in range(0, len(arr), size):
            yield arr[i: i + size]

    no_target_pur = []
    not_targeted_targets = []

    for p in pursuers:
        if not pursuers[p].has_target:
            no_target_pur.append(pursuers[p])
    
    for t in targets:
        if not targets[t].been_targeted:
            not_targeted_targets.append(targets[t])

    # Get the number of pursuers in chunks of size target
    pursuer_array = list(range(len(no_target_pur)))

    random.shuffle(pursuer_array)

    if len(pursuer_array) == 0 or len(not_targeted_targets) == 0:
        return []
    
    chunks = chunk(pursuer_array, len(not_targeted_targets))
    
    assignments_as_numbers = []

    # Assign each pursuer to a target
    for pursuer_arr in chunks:
        target_array = list(range(len(not_targeted_targets)))
        random.shuffle(target_array)
        for i in range(len(pursuer_arr)):
            assignments_as_numbers.append((pursuer_arr[i], target_array[i]))

    assignments = []

    for val in assignments_as_numbers:
        assignments.append((no_target_pur[val[0]], not_targeted_targets[val[1]]))


    for assignment in assignments:
            p = assignment[0]
            t = assignment[1]

            p.has_target = t
            t.been_targeted = p
    
    return assignments



def CBAA(agents, tasks, threshold):
    """
        x - Agent i's task list:
        - x_ij = 1 if agent i is assigned task j
        - x_ij = 0 otherwise

        y - Winning bid list
    """

    def create_bids(agent, tasks, max_d):
        bids = []
        
        for task in tasks:
            a = agents[agent].wrap_states()
            t = tasks[task].wrap_states()
            
            dist = calc.d(a[9], t[9], a[10], t[10], a[11], t[11])
            
            bids.append((1 - (dist/max_d))*100)

        return bids

    def ind(bid, current_best_bid):
        if bid >= current_best_bid:
            return 1
        else:
            return 0
    
    # Auction Phase
    
    def phase1():
        for agent in agents:
            sum_x = 0

            # Check to see if agent has been assigned a task
            for j in range(len(tasks)):
                sum_x += agents[agent].x_i[j]
            
            # If the sum == 0 then it has not been assigned
            if sum_x == 0:
                
                flag = False
                h_j= np.array([])

                # Find which tasks the current agent performs better
                for j in range(len(tasks)):
                    indicator = ind(agents[agent].c_i[j], agents[agent].y_i[j])

                    if indicator == 1:
                        flag = True
                
                    h_j = np.append(h_j, indicator * agents[agent].c_i[j])
                
                if flag:
                    # Find the highest value task to assign
                    agents[agent].J_i = np.argmax(h_j)

                    # Assign highest value task
                    agents[agent].x_i[agents[agent].J_i] = 1
                    agents[agent].y_i[agents[agent].J_i] = agents[agent].c_i[agents[agent].J_i]


    # Consensus Process
    
    def phase2():
        for agent in agents:
            # Get best bids from neighbors
            old_y_i = agents[agent].y_i.copy()
            agents[agent].y_i = G_t.get_consensus_bids(agents[agent])

            # Check if we've been beat by another agent
            best = agents[agent].J_i # Best task (j)

            if old_y_i[best] < agents[agent].y_i[best]:
                agents[agent].x_i[best] = 0

    def check_done():
        flag = True

        # Make sure we haven't assigned more tasks than the agent can handle
        for agent in agents:
            under_max = 0
            for j in range(len(tasks)):
                under_max += agents[agent].x_i[j]

            if under_max > 1:
                flag = False

        # Make sure each task is assigned to one agent
        for j in range(len(tasks)):
            unique = 0
            for agent in agents:
                unique += agents[agent].x_i[j]

            if unique > 1:
                flag = False

        # We make sure all tasks are assigned
        total = 0
        for agent in agents:
            for j in range(len(tasks)):
                total += agents[agent].x_i[j]

        if total != len(agents) or total != len(tasks):
            flag = False
        
        return flag
    
    # Initalize
    max_distance = 0
    for agent in agents:
            for task in tasks:
                a = agents[agent].wrap_states()
                t = tasks[task].wrap_states()
                
                dist = calc.d(a[9], t[9], a[10], t[10], a[11], t[11])
                if max_distance < dist:
                    max_distance = dist

    for agent in agents:
        agents[agent].x_i = np.zeros(len(tasks))
        agents[agent].y_i = np.zeros(len(tasks))
        agents[agent].c_i = create_bids(agent, tasks, max_distance)

    G_t = cn.communication_network(agents, threshold)

    while not check_done():
        phase1()

        
        print("=================== lists after Phase 1 ===================")
        print()
        print("X vals")
        for agent in agents:
            print(agent + ":", agents[agent].x_i)
        
        print()
        print("Y vals")
        for agent in agents:
            print(agent + ":", agents[agent].y_i)
        print()
        
        
        phase2()
        
        
        print("=================== lists after Phase 2 ===================")
        print()
        print("X vals")
        for agent in agents:
            print(agent + ":", agents[agent].x_i)
        
        print()
        print("Y vals")
        print()
        for agent in agents:
            print(agent + ":", agents[agent].y_i)
        print()
        print("===========================================================")
        
    
    # Assign pairings
    targets = list(tasks.keys())
    for agent in agents:
        agents[agent].has_target = tasks[targets[np.argmax(agents[agent].x_i)]]
        tasks[targets[np.argmax(agents[agent].x_i)]].been_targeted = agents[agent]

def greedy_selection(agents, tasks):
    agents_copy = agents.copy()
    tasks_copy = tasks.copy()

    assignments = []
    while len(agents_copy) > 0 and len(tasks_copy) > 0:
        min_distance = float("inf")
        current_agent = None
        current_task = None

        for agent in agents_copy:
                for task in tasks_copy:
                    a = agents_copy[agent].wrap_states()
                    t = tasks_copy[task].wrap_states()
                    
                    dist = calc.d(a[9], t[9], a[10], t[10], a[11], t[11])
                    if  dist < min_distance:
                        min_distance = dist
                        current_agent = agent
                        current_task = task
        
        del agents_copy[current_agent]
        del tasks_copy[current_task]

        assignments.append([agents[current_agent], tasks[current_task]])

    for assignment in assignments:
        p = assignment[0]
        t = assignment[1]

        p.has_target = t
        t.been_targeted = p
    

def hungarian_selection(agents, tasks):

    agent_keys = list(agents.keys())
    task_keys = list(tasks.keys())

    cost_matrix = None

    for agent in agents:
            row = np.array([])
            for task in tasks:
                a = agents[agent].wrap_states()
                t = tasks[task].wrap_states()
                
                dist = calc.d(a[9], t[9], a[10], t[10], a[11], t[11])
                row = np.append(row, dist)
            
            if cost_matrix is None:
                cost_matrix = row
            else:
                cost_matrix = np.vstack((cost_matrix, row))
    
    scp_assignment = linear_sum_assignment(cost_matrix)
    
    for i in range(min(len(agent_keys), len(task_keys))):
        agents[agent_keys[scp_assignment[0][i]]].has_target = tasks[task_keys[scp_assignment[1][i]]]
        tasks[task_keys[scp_assignment[1][i]]].been_targeted = agents[agent_keys[scp_assignment[0][i]]]
    print()

def hs_value_aware(agents, tasks, check_for_invalid_assignment=False):

    agent_keys = list(agents.keys())
    task_keys = list(tasks.keys())

    cost_matrix = None

    for agent in agents:
            row = np.array([])
            for task in tasks:
                dmg = agents[agent].max_damage
                tar_hp = tasks[task].hp
                net = dmg - tar_hp
                
                row = np.append(row, net)
            
            if cost_matrix is None:
                cost_matrix = row
            else:
                cost_matrix = np.vstack((cost_matrix, row))
    
    scp_assignment = linear_sum_assignment(cost_matrix)
    
    for i in range(min(len(agent_keys), len(task_keys))):
        agents[agent_keys[scp_assignment[0][i]]].has_target = tasks[task_keys[scp_assignment[1][i]]]
        tasks[task_keys[scp_assignment[1][i]]].been_targeted = agents[agent_keys[scp_assignment[0][i]]]
    
    if check_for_invalid_assignment:
        return np.any(np.all(cost_matrix < 0, axis=0))
    else:
        return True

def matthew_assignment(agents, tasks, check_for_invalid_assignment=False):

    agent_keys = list(agents.keys())
    task_keys = list(tasks.keys())

    agent_dmg = []
    task_hp = []
    
    for agent in agents:
        agent_dmg.append((agent, agents[agent].max_damage))

    for task in tasks:
        task_hp.append((task, tasks[task].hp))

    # O(2nlog(n)) => O(nlog(n))
    agent_dmg = sorted(agent_dmg, key=lambda x: x[1], reverse=True)
    task_hp = sorted(task_hp, key=lambda x: x[1], reverse=True)
    
    
    assignments = []

    #(O(n))
    for i in range(len(agent_dmg)):
        assignments.append((agent_dmg[i][0], task_hp[i%len(task_hp)][0]))

    if check_for_invalid_assignment:

        # Can hit all targets
        if len(agents) < len(tasks):
            return True
        
        # Valid assignments
        for i in range(len(assignments)):
            a0 = assignments[i][0]
            a1 = assignments[i][1]
            
            if agents[a0].max_damage - tasks[a1].hp < 0:
                return True
            else:
                agents[a0].has_target = tasks[a1]
                tasks[a1].been_targeted = agents[a0]
    else:
        for i in range(len(assignments)):
            a0 = assignments[i][0]
            a1 = assignments[i][1]
            
            
            agents[a0].has_target = tasks[a1]
            tasks[a1].been_targeted = agents[a0]
        
        return False
    

def kyle_greedy(N_w, Target_values, P_k):
    

    N_t = len(Target_values)
    
    Total_value = sum(Target_values)
    
    assignments = []
    counter_arr = [0 for _ in range(len(Target_values))]
    
    for _ in range(N_w):
        best_delta_E = 0 
        best_target = None
        best_counter = None

        for j in range(N_t):
            test_counter = []
            test_E = 0
            
            for val in range(N_t):
                if j == val:
                    test_counter.append(counter_arr[val] + 1)
                else:
                    test_counter.append(counter_arr[val])
                
                p_not_kill = 1 - P_k[val]
                p_total = p_not_kill ** (test_counter[val])
                    
                test_E += p_total * Target_values[val]
            
            delta_E = Total_value - test_E

            if  best_delta_E < delta_E:
                best_delta_E = delta_E
                best_counter = test_counter
                best_target = j
        
        assignments.append(best_target)
        counter_arr = best_counter
        Total_value -= best_delta_E
        print(assignments)

"""
N_w = 8

Target_values = [5, 3, 2]
P_k = [0.2, 0.5, 0.7]
kyle_greedy(N_w, Target_values, P_k)
"""
