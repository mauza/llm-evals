from __future__ import annotations

import heapq


def plan(tasks, completed=(), targets=None):
    """Return a topological order of selected unfinished tasks.

    At each step, the lexicographically smallest currently ready
    task (all selected prerequisites already emitted) is chosen.

    Completed tasks are already satisfied, do not appear in the
    output, and do not need their own prerequisites to be satisfied.
    Duplicate prerequisites count once.

    If ``targets`` is None, all unfinished tasks are selected.
    Otherwise only the requested targets and their transitive
    unfinished prerequisites are selected; traversal stops at
    completed tasks. Empty targets returns [].

    Raises ValueError for unknown prerequisites (validated
    throughout ``tasks``), unknown completed tasks, unknown
    targets, or cycles within the selected closure. Cycles
    outside the selected closure are ignored. Does not mutate
    the inputs.
    """
    # Normalize completed without mutating the input.
    if completed is None:
        completed_set = set()
    elif isinstance(completed, str):
        completed_set = {completed}
    else:
        completed_set = set(completed)

    for name in completed_set:
        if name not in tasks:
            raise ValueError(f"Unknown completed task {name!r}")

    # Validate unknown prerequisites throughout tasks and
    # deduplicate prerequisites without mutating input lists.
    unique_prereqs: dict[str, set[str]] = {}
    for name, prereqs in tasks.items():
        uniq = set(prereqs)
        for prereq in uniq:
            if prereq not in tasks:
                raise ValueError(
                    f"Unknown prerequisite {prereq!r} for task {name!r}"
                )
        unique_prereqs[name] = uniq

    # Determine the selected closure.
    if targets is None:
        selected = {name for name in tasks if name not in completed_set}
    else:
        if isinstance(targets, str):
            target_set = {targets}
        else:
            target_set = set(targets)

        for name in target_set:
            if name not in tasks:
                raise ValueError(f"Unknown target {name!r}")

        if not target_set:
            return []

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

    # Topological sort of the selected tasks only.
    indegree: dict[str, int] = {}
    dependents: dict[str, list[str]] = {name: [] for name in selected}

    for name in selected:
        count = 0
        for prereq in unique_prereqs[name]:
            if prereq in selected:
                count += 1
                dependents[prereq].append(name)
        indegree[name] = count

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
