"""Topological planning utilities.

This module provides :func:`plan`, which converts a mapping of tasks to their
prerequisites into a valid execution order, optionally skipping tasks that are
already completed.
"""

import heapq

__all__ = ["plan"]


def plan(tasks, completed=()):
    """Return a topological order of the not-yet-completed ``tasks``.

    ``tasks`` maps a task name to the list of task names that must be
    completed before it (its prerequisites).  The result is built greedily:
    at every step the lexicographically smallest task whose prerequisites
    have all been scheduled is chosen.

    ``completed`` names tasks that are already satisfied.  Such tasks are
    treated as externally done: they never appear in the returned order, they
    count as satisfied prerequisites for their dependents, and their own
    prerequisites are irrelevant.

    Args:
        tasks: dict mapping task name -> list of prerequisite names.
        completed: iterable of task names that are already done.  Every name
            must be a key of ``tasks``.

    Returns:
        list: names of the pending tasks in a valid order (each task appears
        after all of its pending prerequisites).

    Raises:
        ValueError: if ``tasks`` is not a mapping, if a prerequisite is not a
            known task, if a completed name is not a known task, or if the
            pending prerequisites contain a cycle.

    Neither ``tasks`` nor ``completed`` is mutated.
    """
    if not isinstance(tasks, dict):
        raise ValueError("tasks must be a dict of task -> prerequisites")

    if isinstance(completed, str):
        raise ValueError("completed must be a collection of task names, not a string")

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

    completed_set = set(completed)

    # Validate that every completed name refers to a known task.
    for name in sorted(completed_set - known):
        raise ValueError("unknown completed task %r" % (name,))

    # Build the dependency graph over the pending tasks only.  Completed tasks
    # are externally satisfied, so edges to/from them are dropped.
    pending = [task for task in tasks if task not in completed_set]
    dependents = {task: [] for task in pending}
    remaining = {task: 0 for task in pending}

    for task in pending:
        seen = set()
        for prereq in tasks[task]:
            if prereq in seen or prereq in completed_set:
                continue  # duplicates and completed prerequisites are ignored
            seen.add(prereq)
            remaining[task] += 1
            dependents[prereq].append(task)

    # Start with every pending task that has no outstanding prerequisites.
    ready = [task for task in pending if remaining[task] == 0]
    heapq.heapify(ready)

    order = []
    while ready:
        task = heapq.heappop(ready)
        order.append(task)
        for dependent in dependents[task]:
            remaining[dependent] -= 1
            if remaining[dependent] == 0:
                heapq.heappush(ready, dependent)

    if len(order) != len(pending):
        raise ValueError("prerequisites contain a cycle")

    return order
