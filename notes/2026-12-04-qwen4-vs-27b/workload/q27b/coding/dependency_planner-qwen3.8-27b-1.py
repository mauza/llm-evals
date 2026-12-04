import heapq


def plan(tasks):
    indegree = {}
    dependents = {task: [] for task in tasks}

    for task, prereqs in tasks.items():
        if prereqs is None:
            unique_prereqs = set()
        else:
            unique_prereqs = set(prereqs)

        for prereq in unique_prereqs:
            if prereq not in tasks:
                raise ValueError(f"Unknown prerequisite {prereq!r} for task {task!r}")

        indegree[task] = len(unique_prereqs)
        for prereq in unique_prereqs:
            dependents[prereq].append(task)

    ready = [task for task, count in indegree.items() if count == 0]
    heapq.heapify(ready)

    order = []
    while ready:
        task = heapq.heappop(ready)
        order.append(task)

        for dependent in dependents[task]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(ready, dependent)

    if len(order) != len(tasks):
        raise ValueError("Cycle detected in task prerequisites")

    return order
