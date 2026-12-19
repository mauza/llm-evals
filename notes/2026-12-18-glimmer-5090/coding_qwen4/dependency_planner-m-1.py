"""Topological planning utilities.

Provides :func:`plan`, which turns a mapping of tasks to their prerequisites
into a deterministic execution order.
"""

from __future__ import annotations

import heapq
from typing import Any, Dict, Hashable, List, Mapping, Sequence

__all__ = ["plan"]


def plan(tasks: Mapping[Hashable, Sequence[Hashable]]) -> List[Hashable]:
    """Return a topological order of ``tasks``.

    ``tasks`` maps a task name to the list of prerequisite names that must be
    completed before it.  The result is built greedily: at every step the
    lexicographically smallest task whose prerequisites are all satisfied is
    chosen.

    Args:
        tasks: Mapping of task name -> iterable of prerequisite names.  The
            mapping and its values are never mutated.

    Returns:
        A new list containing every task exactly once, in a valid execution
        order.

    Raises:
        ValueError: If ``tasks`` is not a mapping, if a prerequisite is not a
            known task, or if the dependency graph contains a cycle.
    """
    if not isinstance(tasks, Mapping):
        raise ValueError("tasks must be a mapping of task name to prerequisites")

    # Normalise into fresh structures so the caller's data is untouched.
    prerequisites: Dict[Hashable, List[Hashable]] = {}
    for task, deps in tasks.items():
        if isinstance(deps, (str, bytes)) or not hasattr(deps, "__iter__"):
            raise ValueError(
                "prerequisites for task %r must be an iterable of names" % (task,)
            )
        unique: List[Hashable] = []
        seen = set()
        for dep in deps:
            if dep not in seen:
                seen.add(dep)
                unique.append(dep)
        prerequisites[task] = unique

    # Every prerequisite must refer to a known task.
    for task, deps in prerequisites.items():
        for dep in deps:
            if dep not in prerequisites:
                raise ValueError(
                    "unknown prerequisite %r for task %r" % (dep, task)
                )

    # Reverse adjacency (prerequisite -> tasks waiting on it) and in-degrees.
    dependents: Dict[Hashable, List[Hashable]] = {task: [] for task in prerequisites}
    remaining: Dict[Hashable, int] = {task: 0 for task in prerequisites}
    for task, deps in prerequisites.items():
        remaining[task] = len(deps)
        for dep in deps:
            dependents[dep].append(task)

    ready: List[Hashable] = [task for task, count in remaining.items() if count == 0]
    heapq.heapify(ready)

    order: List[Hashable] = []
    while ready:
        task = heapq.heappop(ready)
        order.append(task)
        for nxt in dependents[task]:
            remaining[nxt] -= 1
            if remaining[nxt] == 0:
                heapq.heappush(ready, nxt)

    if len(order) != len(prerequisites):
        raise ValueError("cycle detected in task dependencies")

    return order

