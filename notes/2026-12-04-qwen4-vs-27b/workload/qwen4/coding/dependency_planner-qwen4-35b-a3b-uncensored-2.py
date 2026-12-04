"""Topological planning over task dependencies.

``plan(tasks, completed=())`` takes a mapping of ``task-name -> list of
prerequisite names`` plus an optional collection of already-completed task
names, and returns a topological ordering of the *remaining* tasks.  Whenever
several tasks are ready (all of their outstanding prerequisites already
emitted), the lexicographically smallest one is chosen, so the result is
deterministic and reproducible.
"""

from __future__ import annotations

import heapq
from typing import Dict, Iterable, List, Mapping, Sequence

__all__ = ["plan"]


def plan(tasks: Mapping[str, Sequence[str]], completed: Iterable[str] = ()) -> List[str]:
    """Return a topological order of the not-yet-completed tasks.

    Args:
        tasks: Mapping of task name to the sequence of prerequisite names that
            must come before it.  The mapping and its lists are only read,
            never modified.  Duplicate prerequisites are counted once.
        completed: Names of tasks that are already satisfied.  They are
            omitted from the result and treated as satisfied wherever they
            appear as a prerequisite.  Their own prerequisites need not be
            completed -- they are externally satisfied.

    Returns:
        A list of the task names that are not completed, ordered so that each
        task appears after all of its outstanding prerequisites.  Ties are
        broken lexicographically (smallest ready task first).

    Raises:
        ValueError: If a completed name is not a known task, if a prerequisite
            is not a known task name, or if the dependency graph of the
            remaining tasks contains a cycle.
    """
    if tasks is None:
        tasks = {}

    completed_set = set(completed)

    # Completed names must refer to known tasks.
    for name in completed:
        if name not in tasks:
            raise ValueError("completed task %r is not a known task" % (name,))

    # Tasks that still have to be scheduled.
    remaining = [name for name in tasks if name not in completed_set]

    # Reverse adjacency (prerequisite -> dependents) and in-degree counts,
    # built fresh so the caller's data is untouched.  Prerequisites that are
    # already completed are simply skipped: they are satisfied.
    dependents: Dict[str, List[str]] = {name: [] for name in remaining}
    indegree: Dict[str, int] = {name: 0 for name in remaining}

    for name in remaining:
        seen = set()
        for prereq in tasks[name]:
            if prereq not in tasks:
                raise ValueError(
                    "unknown prerequisite %r for task %r" % (prereq, name)
                )
            if prereq in seen or prereq in completed_set:
                # Duplicate prerequisite, or already satisfied: ignore.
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

    if len(order) != len(remaining):
        remaining_set = set(remaining) - set(order)
        raise ValueError(
            "cycle detected among tasks: %s" % ", ".join(sorted(remaining_set))
        )

    return order

