"""Topological planning utilities.

This module provides :func:`plan`, which converts a mapping of tasks to their
prerequisites into a valid execution order.
"""

import heapq

__all__ = ["plan"]


def plan(tasks):
    """Return a topological order of ``tasks``.

    ``tasks`` maps a task name to the list of task names that must be
    completed before it (its prerequisites).  The result is built greedily:
    at every step the lexicographically smallest task whose prerequisites
    have all been scheduled is chosen.

    Args:
        tasks: dict mapping task name -> list of prerequisite names.

    Returns:
        list: task names in a valid order (prerequisites come first).

    Raises:
        ValueError: if ``tasks`` is not a mapping, if a prerequisite is not a
            known task, or if the prerequisites contain a cycle.

    The input mapping is never mutated.
    """
    if not isinstance(tasks, dict):
        raise ValueError("tasks must be a dict of task -> prerequisites")

    known = set(tasks)

    # Validate that every prerequisite refers to a known task.
    for task, prereqs in tasks.items():
        if isinstance(prereqs, str):
            raise ValueError(
                "prerequisites for %r must be a list, got a string" % (task,)
            )
        for prereq in prereqs:
            if prereq not in known:
                raise ValueError(
                    "unknown prerequisite %r for task %r" % (prereq, task)
                )

    # Build the dependency graph (task -> tasks that depend on it).
    dependents = {task: [] for task in tasks}
    remaining = {task: 0 for task in tasks}

    for task, prereqs in tasks.items():
        seen = set()
        for prereq in prereqs:
            if prereq in seen:
                continue  # ignore duplicate prerequisite entries
            seen.add(prereq)
            remaining[task] += 1
            dependents[prereq].append(task)

    # Start with every task that has no outstanding prerequisites.
    ready = [task for task in tasks if remaining[task] == 0]
    heapq.heapify(ready)

    order = []
    while ready:
        task = heapq.heappop(ready)
        order.append(task)
        for dependent in dependents[task]:
            remaining[dependent] -= 1
            if remaining[dependent] == 0:
                heapq.heappush(ready, dependent)

    if len(order) != len(tasks):
        raise ValueError("prerequisites contain a cycle")

    return order
