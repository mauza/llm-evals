import heapq


def plan(tasks, completed=(), targets=None):
    def _to_set(value):
        if value is None:
            return set()
        if isinstance(value, str):
            return {value}
        return set(value)

    completed_set = _to_set(completed)

    for name in completed_set:
        if name not in tasks:
            raise ValueError(f"Unknown completed task: {name!r}")

    targets_set = None
    if targets is not None:
        targets_set = _to_set(targets)
        for name in targets_set:
            if name not in tasks:
                raise ValueError(f"Unknown target: {name!r}")

    # Validate unknown prerequisites throughout tasks, even outside
    # the selected closure.
    for name, prereqs in tasks.items():
        for prereq in prereqs:
            if prereq not in tasks:
                raise ValueError(
                    f"Unknown prerequisite: {prereq!r} for task {name!r}"
                )

    if targets_set is not None and len(targets_set) == 0:
        return []

    if targets_set is None:
        selected = {name for name in tasks if name not in completed_set}
    else:
        selected = set()
        stack = [name for name in targets_set if name not in completed_set]
        while stack:
            current = stack.pop()
            if current in selected or current in completed_set:
                continue
            selected.add(current)
            for prereq in set(tasks[current]):
                if prereq not in completed_set and prereq not in selected:
                    stack.append(prereq)

    indegree = {}
    dependents = {name: [] for name in selected}

    for name in selected:
        relevant_prereqs = [
            prereq for prereq in set(tasks[name]) if prereq in selected
        ]
        indegree[name] = len(relevant_prereqs)
        for prereq in relevant_prereqs:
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

    if len(result) != len(selected):
        raise ValueError("Cycle detected in task dependencies")

    return result
