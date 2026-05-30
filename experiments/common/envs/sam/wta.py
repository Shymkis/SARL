import numpy as np

def greedy(workers, tasks):
    workers_copy = workers.copy()
    tasks_copy = tasks.copy()

    assignments = []
    while len(workers_copy) > 0 and len(tasks_copy) > 0:
        min_distance = float("inf")
        current_worker = None
        current_assignment = None

        for worker in workers_copy:
                for assignment in tasks_copy:
                    w = workers_copy[worker]
                    t = tasks_copy[assignment]

                    w_pos = np.array([w.x, w.y, w.z])
                    t_pos = np.array([t.x, t.y, t.z])

                    dist = np.linalg.norm(t_pos - w_pos)

                    if  dist < min_distance:
                        min_distance = dist
                        current_worker = worker
                        current_assignment = assignment

        del workers_copy[current_worker]
        del tasks_copy[current_assignment]

        assignments.append([workers[current_worker], tasks[current_assignment]])

    return assignments

def evasion_assignment(workers, assignments):
    workers_copy = list(workers.copy().values())
    assignments_copy = list(assignments.copy().values())

    assignments = []

    for worker in workers_copy:
        assignments.append([worker, assignments_copy])

    return assignments