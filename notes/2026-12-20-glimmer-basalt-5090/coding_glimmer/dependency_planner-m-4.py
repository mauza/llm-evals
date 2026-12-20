import heapq


def _as_set(value):
    if value is None:
        return set()
    if isinstance(value, str):
        return {value}
    return set(value)


def _selected_tasks(tasks, completed, targets):
    completed_set = _as_set(completed)

    for name in completed_set:
        if name not in tasks:
            raise ValueError(f"Unknown completed task: {name!r}")

    targets_set = None
    if targets is not None:
        targets_set = _as_set(targets)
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

    if targets_set is not None and not targets_set:
        return set()

    if targets_set is None:
        return {name for name in tasks if name not in completed_set}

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
    return selected


def _build_graph(tasks, selected):
    indegree = {}
    dependents = {name: [] for name in selected}
    for name in selected:
        relevant = [prereq for prereq in set(tasks[name]) if prereq in selected]
        indegree[name] = len(relevant)
        for prereq in relevant:
            dependents[prereq].append(name)
    return indegree, dependents


def plan(tasks, completed=(), targets=None):
    selected = _selected_tasks(tasks, completed, targets)
    if not selected:
        return []

    indegree, dependents = _build_graph(tasks, selected)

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


def waves(tasks, completed=(), targets=None):
    selected = _selected_tasks(tasks, completed, targets)
    if not selected:
        return []

    indegree, dependents = _build_graph(tasks, selected)

    ready = sorted(name for name, degree in indegree.items() if degree == 0)
    result = []
    while ready:
        result.append(ready)
        next_ready = []
        for name in ready:
            for dependent in dependents[name]:
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    next_ready.append(dependent)
        next_ready.sort()
        ready = next_ready

    if sum(len(wave) for wave in result) != len(selected):
        raise ValueError("Cycle detected in task dependencies")

    return result
