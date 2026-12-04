import heapq


def plan(tasks, completed=()):
    if completed is None:
        completed = ()

    completed_set = set(completed)

    for name in completed_set:
        if name not in tasks:
            raise ValueError(f"Unknown completed task {name!r}")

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

        if task in completed_set:
            continue

        count = 0
        for prereq in unique_prereqs:
            if prereq not in completed_set:
                count += 1
                dependents[prereq].append(task)

        indegree[task] = count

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

    expected = len(tasks) - len(completed_set)
    if len(order) != expected:
        raise ValueError("Cycle detected in task prerequisites")

    return order
