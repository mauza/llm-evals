import heapq


def plan(tasks):
    """Return a topological order, choosing the lexicographically smallest ready task."""
    dependents = {task: [] for task in tasks}
    indegree = {}

    for task, prerequisites in tasks.items():
        indegree[task] = len(prerequisites)
        for prerequisite in prerequisites:
            if prerequisite not in tasks:
                raise ValueError(f"Unknown prerequisite: {prerequisite!r}")
            dependents[prerequisite].append(task)

    ready = [task for task, degree in indegree.items() if degree == 0]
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
        raise ValueError("Task graph contains a cycle")

    return order
