from __future__ import annotations

import heapq


def plan(tasks: dict[str, list[str]]) -> list[str]:
    """Return a topological order of tasks.

    At each step, the lexicographically smallest currently ready
    task (all prerequisites already emitted) is chosen.

    Raises ValueError for unknown prerequisites or cycles.
    Does not mutate the input.
    """
    indegree: dict[str, int] = {}
    dependents: dict[str, list[str]] = {name: [] for name in tasks}

    for name, prereqs in tasks.items():
        # Deduplicate prerequisites without mutating the input list.
        unique_prereqs = set(prereqs)
        for prereq in unique_prereqs:
            if prereq not in tasks:
                raise ValueError(
                    f"Unknown prerequisite {prereq!r} for task {name!r}"
                )
        indegree[name] = len(unique_prereqs)
        for prereq in unique_prereqs:
            dependents[prereq].append(name)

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

    if len(result) != len(tasks):
        raise ValueError("Cycle detected in task prerequisites")

    return result
