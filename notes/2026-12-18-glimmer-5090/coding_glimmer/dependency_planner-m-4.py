from __future__ import annotations

import heapq


def _as_name_set(value):
    if value is None:
        return set()
    if isinstance(value, str):
        return {value}
    return set(value)


def _select(tasks, completed, targets):
    """Validate inputs and return (selected, unique_prereqs).

    Validation of unknown prerequisites is performed throughout
    ``tasks``. Completed tasks are excluded and traversal stops
    at them. Cycles are not checked here; they are detected only
    within the selected closure by the callers.
    """
    completed_set = _as_name_set(completed)

    for name in completed_set:
        if name not in tasks:
            raise ValueError(f"Unknown completed task {name!r}")

    unique_prereqs: dict[str, set[str]] = {}
    for name, prereqs in tasks.items():
        if isinstance(prereqs, str):
            uniq = {prereqs}
        else:
            uniq = set(prereqs)
        for prereq in uniq:
            if prereq not in tasks:
                raise ValueError(
                    f"Unknown prerequisite {prereq!r} for task {name!r}"
                )
        unique_prereqs[name] = uniq

    if targets is None:
        selected = {name for name in tasks if name not in completed_set}
    else:
        target_set = _as_name_set(targets)
        for name in target_set:
            if name not in tasks:
                raise ValueError(f"Unknown target {name!r}")
        if not target_set:
            return set(), unique_prereqs

        selected = set()
        stack = [name for name in target_set if name not in completed_set]
        while stack:
            node = stack.pop()
            if node in selected:
                continue
            selected.add(node)
            for prereq in unique_prereqs[node]:
                if prereq in completed_set or prereq in selected:
                    continue
                stack.append(prereq)

    return selected, unique_prereqs


def _build_graph(selected, unique_prereqs):
    indegree: dict[str, int] = {}
    dependents: dict[str, list[str]] = {name: [] for name in selected}
    for name in selected:
        count = 0
        for prereq in unique_prereqs[name]:
            if prereq in selected:
                count += 1
                dependents[prereq].append(name)
        indegree[name] = count
    return indegree, dependents


def plan(tasks, completed=(), targets=None):
    """Return a topological order of the selected unfinished tasks.

    At each step, the lexicographically smallest currently ready
    task is chosen. Completed tasks are already satisfied, do not
    appear in the output, and do not need their own prerequisites
    to be satisfied. Duplicate prerequisites count once.

    If ``targets`` is None, all unfinished tasks are selected.
    Otherwise only the requested targets and their transitive
    unfinished prerequisites are selected. Empty targets returns [].

    Raises ValueError for unknown prerequisites (validated
    throughout ``tasks``), unknown completed tasks, unknown
    targets, or cycles within the selected closure. Does not
    mutate the inputs.
    """
    selected, unique_prereqs = _select(tasks, completed, targets)
    if not selected:
        return []

    indegree, dependents = _build_graph(selected, unique_prereqs)

    heap = [name for name, degree in indegree.items() if degree == 0]
    heapq.heapify(heap)

    result: list[str] = []
    while heap:
        node = heapq.heappop(heap)
        result.append(node)
        for dependent in dependents[node]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(heap, dependent)

    if len(result) != len(selected):
        raise ValueError("Cycle detected in task prerequisites")

    return result


def waves(tasks, completed=(), targets=None):
    """Return sorted parallel execution waves for selected tasks.

    Each wave contains all tasks ready at its START, sorted
    lexicographically; tasks newly enabled by a wave go in the
    next wave. Validation, completed, closure, and cycle rules
    are the same as for :func:`plan`. Does not mutate the inputs.
    """
    selected, unique_prereqs = _select(tasks, completed, targets)
    if not selected:
        return []

    indegree, dependents = _build_graph(selected, unique_prereqs)

    current = sorted(name for name, degree in indegree.items() if degree == 0)
    result: list[list[str]] = []
    processed = 0

    while current:
        result.append(current)
        processed += len(current)
        next_wave: list[str] = []
        for node in current:
            for dependent in dependents[node]:
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    next_wave.append(dependent)
        next_wave.sort()
        current = next_wave

    if processed != len(selected):
        raise ValueError("Cycle detected in task prerequisites")

    return result
