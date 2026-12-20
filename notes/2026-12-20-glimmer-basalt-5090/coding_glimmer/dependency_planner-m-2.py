import heapq


def plan(tasks, completed=()):
    if completed is None:
        completed_set = set()
    elif isinstance(completed, str):
        completed_set = {completed}
    else:
        completed_set = set(completed)

    for name in completed_set:
        if name not in tasks:
            raise ValueError(f"Unknown completed task: {name!r}")

    for name, prereqs in tasks.items():
        for prereq in prereqs:
            if prereq not in tasks:
                raise ValueError(
                    f"Unknown prerequisite: {prereq!r} for task {name!r}"
                )

    remaining = {name for name in tasks if name not in completed_set}

    indegree = {}
    dependents = {name: [] for name in remaining}

    for name in remaining:
        unique_prereqs = set(tasks[name])
        remaining_prereqs = [p for p in unique_prereqs if p in remaining]
        indegree[name] = len(remaining_prereqs)
        for prereq in remaining_prereqs:
            dependents[prereq].append(name)

    heap = [name for name, degree in indegree.items() if degree == 0]
    heapq.heapify(heap)

    result = []
    while heap:
        name = heapq.heappop(heap)
        result.append(name)
        for dependent in dependents[name]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(heap, dependent)

    if len(result) != len(remaining):
        raise ValueError("Cycle detected in task dependencies")

    return result
