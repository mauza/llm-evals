"""Topological planning over task dependencies.

``plan(tasks)`` takes a mapping of ``task-name -> list of prerequisite names``
and returns a topological ordering of the task names.  Whenever several tasks
are ready (all of their prerequisites already emitted), the lexicographically
smallest one is chosen, so the result is deterministic and reproducible.
"""

from __future__ import annotations

import heapq
from typing import Dict, List, Mapping, Sequence

__all__ = ["plan"]


def plan(tasks: Mapping[str, Sequence[str]]) -> List[str]:
    """Return a topological order of ``tasks``.

    Args:
        tasks: Mapping of task name to the sequence of prerequisite names that
            must come before it.  The mapping and its lists are only read,
            never modified.

    Returns:
        A list of every task name, ordered so that each task appears after all
        of its prerequisites.  Ties are broken lexicographically (smallest
        ready task first).

    Raises:
        ValueError: If a prerequisite is not a known task name, or if the
            dependency graph contains a cycle.
    """
    if not tasks:
        return []

    # Reverse adjacency (prerequisite -> dependents) and in-degree counts.
    # Both structures are built fresh so the caller's data is untouched.
    dependents: Dict[str, List[str]] = {name: [] for name in tasks}
    indegree: Dict[str, int] = {name: 0 for name in tasks}

    for name, prereqs in tasks.items():
        seen = set()
        for prereq in prereqs:
            if prereq not in tasks:
                raise ValueError(
                    "unknown prerequisite %r for task %r" % (prereq, name)
                )
            if prereq in seen:
                # Duplicate prerequisite: count it only once.
                continue
            seen.add(prereq)
            dependents[prereq].append(name)
            indegree[name] += 1

    # Min-heap of currently ready tasks -> lexicographically smallest first.
    ready = [name for name, degree in indegree.items() if degree == 0]
    heapq.heapify(ready)

    order: List[str] = []
    while ready:
        name = heapq.heappop(ready)
        order.append(name)
        for dependent in dependents[name]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(ready, dependent)

    if len(order) != len(tasks):
        remaining = sorted(set(tasks) - set(order))
        raise ValueError("cycle detected among tasks: %s" % ", ".join(remaining))

    return order

