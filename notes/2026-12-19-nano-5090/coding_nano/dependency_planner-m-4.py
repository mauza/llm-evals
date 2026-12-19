import heapq


def _prepare(tasks, completed, targets):
    completed_set = set(completed)
    if not completed_set.issubset(tasks):
        raise ValueError("Unknown completed task")

    prerequisites = {}
    for task, deps in tasks.items():
        unique_deps = set(deps)
        if not unique_deps.issubset(tasks):
            raise ValueError("Unknown prerequisite")
        prerequisites[task] = unique_deps

    if targets is None:
        requested = None
    else:
        requested = set(targets)
        if not requested.issubset(tasks):
            raise ValueError("Unknown target")

    unfinished = set(tasks) - completed_set

    if requested is None:
        selected = set(unfinished)
    else:
        selected = set()
        stack = [task for task in requested if task in unfinished]

        while stack:
            task = stack.pop()
            if task in selected:
                continue
            selected.add(task)

            for prerequisite in prerequisites[task]:
                if prerequisite in unfinished and prerequisite not in selected:
                    stack.append(prerequisite)

    indegree = {task: 0 for task in selected}
    dependents = {task: [] for task in selected}

    for task in selected:
        for prerequisite in prerequisites[task] & selected:
            indegree[task] += 1
            dependents[prerequisite].append(task)

    return selected, indegree, dependents


def plan(tasks, completed=(), targets=None):
    """Return a topological order of the selected unfinished tasks."""
    selected, indegree, dependents = _prepare(tasks, completed, targets)

    ready = [task for task in selected if indegree[task] == 0]
    heapq.heapify(ready)
    order = []

    while ready:
        task = heapq.heappop(ready)
        order.append(task)

        for dependent in dependents[task]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(ready, dependent)

    if len(order) != len(selected):
        raise ValueError("Task graph contains a cycle")

    return order


def waves(tasks, completed=(), targets=None):
    """Return sorted parallel execution waves of the selected tasks."""
    selected, indegree, dependents = _prepare(tasks, completed, targets)

    ready = {task for task in selected if indegree[task] == 0}
    result = []
    processed = 0

    while ready:
        wave = sorted(ready)
        result.append(wave)
        processed += len(wave)
        next_ready = set()

        for task in wave:
            for dependent in dependents[task]:
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    next_ready.add(dependent)

        ready = next_ready

    if processed != len(selected):
        raise ValueError("Task graph contains a cycle")

    return result
