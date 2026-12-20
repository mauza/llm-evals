import heapq


def plan(tasks):
    indegree = {}
    dependents = {name: [] for name in tasks}

    for name, prereqs in tasks.items():
        unique_prereqs = set(prereqs)
        for prereq in unique_prereqs:
            if prereq not in tasks:
                raise ValueError(
                    f"Unknown prerequisite: {prereq!r} for task {name!r}"
                )
        indegree[name] = len(unique_prereqs)
        for prereq in unique_prereqs:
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

    if len(result) != len(tasks):
        raise ValueError("Cycle detected in task dependencies")

    return result
