from __future__ import annotations

import heapq


def plan(tasks, completed=()):
    """Return a topological order of the non-completed tasks.

    At each step, the lexicographically smallest currently ready
    task (all non-completed prerequisites already emitted) is chosen.

    Completed tasks are already satisfied, do not appear in the
    output, and do not need their own prerequisites to be satisfied.
    Duplicate prerequisites count once.

    Raises ValueError for unknown prerequisites, unknown completed
    tasks, or cycles among non-completed tasks. Does not mutate
    the inputs.
    """
    if completed is None:
        completed_set = set()
    elif isinstance(completed, str):
        completed_set = {completed}
    else:
        completed_set = set(completed)

    for name in completed_set:
        if name not in tasks:
            raise ValueError(f"Unknown completed task {name!r}")

    # Validate all prerequisites and deduplicate them without
    # mutating the input lists.
    unique_prereqs: dict[str, set[str]] = {}
    for name, prereqs in tasks.items():
        uniq = set(prereqs)
        for prereq in uniq:
            if prereq not in tasks:
                raise ValueError(
                    f"Unknown prerequisite {prereq!r} for task {name!r}"
                )
        unique_prereqs[name] = uniq

    remaining = [name for name in tasks if name not in completed_set]

    indegree: dict[str, int] = {}
    dependents: dict[str, list[str]] = {name: [] for name in remaining}

    for name in remaining:
        count = 0
        for prereq in unique_prereqs[name]:
            if prereq in completed_set:
                continue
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

    if len(result) != len(remaining):
        raise ValueError("Cycle detected in task prerequisites")

    return result
