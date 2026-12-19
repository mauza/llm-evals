"""Topological planning utilities.

Provides :func:`plan`, which turns a mapping of tasks to their prerequisites
into a deterministic execution order, optionally skipping tasks that have
already been completed.
"""

from __future__ import annotations

import heapq
from typing import Dict, Hashable, Iterable, List, Mapping, Sequence

__all__ = ["plan"]


def plan(
    tasks: Mapping[Hashable, Sequence[Hashable]],
    completed: Iterable[Hashable] = (),
) -> List[Hashable]:
    """Return a topological order of the not-yet-completed ``tasks``.

    ``tasks`` maps a task name to the list of prerequisite names that must be
    completed before it.  ``completed`` names tasks that are already satisfied
    by an external source; they are treated as done, never appear in the
    result, and their own prerequisites are irrelevant.

    The result is built greedily: at every step the lexicographically smallest
    task whose remaining prerequisites are all satisfied is chosen.  Duplicate
    prerequisites are counted only once.

    Args:
        tasks: Mapping of task name -> iterable of prerequisite names.  The
            mapping and its values are never mutated.
        completed: Iterable of task names that are already satisfied.  Every
            name must be a known task.

    Returns:
        A new list containing every task that is not in ``completed``, exactly
        once each, in a valid execution order.

    Raises:
        ValueError: If ``tasks`` is not a mapping, if a prerequisite or a
            completed name is not a known task, or if the dependencies of the
            remaining tasks contain a cycle.
    """
    if not isinstance(tasks, Mapping):
        raise ValueError("tasks must be a mapping of task name to prerequisites")

    # Normalise into fresh structures so the caller's data is untouched and
    # duplicate prerequisites are collapsed to a single dependency.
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

    if completed is None or not hasattr(completed, "__iter__"):
        raise ValueError("completed must be an iterable of task names")

    completed_set = set()
    for name in completed:
        if name not in prerequisites:
            raise ValueError("unknown completed task %r" % (name,))
        completed_set.add(name)

    # Only unfinished tasks take part in the ordering.
    remaining = [task for task in prerequisites if task not in completed_set]

    # Reverse adjacency (prerequisite -> tasks waiting on it) and in-degrees,
    # ignoring prerequisites that are already satisfied.
    dependents: Dict[Hashable, List[Hashable]] = {task: [] for task in remaining}
    indegree: Dict[Hashable, int] = {}
    for task in remaining:
        deps = [dep for dep in prerequisites[task] if dep not in completed_set]
        indegree[task] = len(deps)
        for dep in deps:
            dependents[dep].append(task)

    ready: List[Hashable] = [task for task in remaining if indegree[task] == 0]
    heapq.heapify(ready)

    order: List[Hashable] = []
    while ready:
        task = heapq.heappop(ready)
        order.append(task)
        for nxt in dependents[task]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(ready, nxt)

    if len(order) != len(remaining):
        raise ValueError("cycle detected in task dependencies")

    return order

