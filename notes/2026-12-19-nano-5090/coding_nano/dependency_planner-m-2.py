import heapq


def plan(tasks, completed=()):
    """Return a topological order of the incomplete tasks."""
    completed_set = set(completed)

    if not completed_set.issubset(tasks):
        raise ValueError("Completed task names must exist in tasks")

    prerequisites = {}
    for task, task_prerequisites in tasks.items():
        unique_prerequisites = set(task_prerequisites)
        if any(prerequisite not in tasks for prerequisite in unique_prerequisites):
            raise ValueError("Unknown prerequisite")
        prerequisites[task] = unique_prerequisites

    remaining = set(tasks) - completed_set
    indegree = {task: 0 for task in remaining}
    dependents = {task: [] for task in remaining}

    for task in remaining:
        for prerequisite in prerequisites[task]:
            if prerequisite in completed_set:
                continue
            indegree[task] += 1
            dependents[prerequisite].append(task)

    ready = [task for task in remaining if indegree[task] == 0]
    heapq.heapify(ready)
    order = []

    while ready:
        task = heapq.heappop(ready)
        order.append(task)

        for dependent in dependents[task]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(ready, dependent)

    if len(order) != len(remaining):
        raise ValueError("Task graph contains a cycle")

    return order
