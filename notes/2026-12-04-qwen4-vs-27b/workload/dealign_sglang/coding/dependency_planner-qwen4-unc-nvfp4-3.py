"""Topological planning utilities.

This module provides :func:`plan`, which converts a mapping of tasks to their
prerequisites into a valid execution order.  Already-completed tasks can be
skipped, and the result can be restricted to a set of requested targets.
"""

import heapq

__all__ = ["plan"]


def plan(tasks, completed=(), targets=None):
    """Return a topological order of the selected, not-yet-completed tasks.

    ``tasks`` maps a task name to the list of task names that must be
    completed before it (its prerequisites).  The order is built greedily:
    at every step the lexicographically smallest task whose prerequisites
    have all been scheduled is chosen.

    ``completed`` names tasks that are already satisfied.  Such tasks never
    appear in the returned order, they count as satisfied prerequisites for
    their dependents, and their own prerequisites are irrelevant.

    ``targets`` restricts the result.  When ``None`` (the default), every
    unfinished task is scheduled.  Otherwise only the requested targets and
    their transitive unfinished prerequisites are scheduled; cycles among
    tasks outside that closure are ignored.  An empty ``targets`` yields an
    empty order.

    Args:
        tasks: dict mapping task name -> list of prerequisite names.
        completed: iterable of task names that are already done.  Every name
            must be a key of ``tasks``.
        targets: iterable of task names to schedule, or ``None`` for all
            unfinished tasks.  Every name must be a key of ``tasks``.

    Returns:
        list: names of the selected pending tasks in a valid order, each
        appearing after all of its selected prerequisites.

    Raises:
        ValueError: if ``tasks`` is not a mapping, if any prerequisite in
            ``tasks`` is unknown, if a completed or target name is unknown,
            or if the selected tasks contain a prerequisite cycle.

    Neither ``tasks``, ``completed`` nor ``targets`` is mutated.
    """
    if not isinstance(tasks, dict):
        raise ValueError("tasks must be a dict of task -> prerequisites")

    if isinstance(completed, str):
        raise ValueError(
            "completed must be a collection of task names, not a string"
        )

    known = set(tasks)

    # Validate prerequisites throughout the whole task map, even for tasks
    # that are completed or outside the requested closure.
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
    for name in sorted(completed_set - known):
        raise ValueError("unknown completed task %r" % (name,))

    if targets is None:
        # Schedule every unfinished task.
        selected = {task for task in tasks if task not in completed_set}
    else:
        if isinstance(targets, str):
            raise ValueError(
                "targets must be a collection of task names, not a string"
            )
        target_set = set(targets)
        for name in sorted(target_set - known):
            raise ValueError("unknown target task %r" % (name,))

        # Closure of the unfinished targets under their unfinished
        # prerequisites.  Completed tasks are externally satisfied, so they
        # (and their prerequisites) drop out of the selection.
        selected = set()
        stack = [task for task in target_set if task not in completed_set]
        while stack:
            task = stack.pop()
            if task in selected:
                continue
            selected.add(task)
            for prereq in tasks[task]:
                if prereq not in completed_set and prereq not in selected:
                    stack.append(prereq)

    # Build the dependency graph over the selected tasks only.
    dependents = {task: [] for task in selected}
    remaining = {task: 0 for task in selected}
    for task in selected:
        seen = set()
        for prereq in tasks[task]:
            if prereq in seen or prereq in completed_set or prereq not in selected:
                continue  # duplicates, completed, and unselected prereqs ignored
            seen.add(prereq)
            remaining[task] += 1
            dependents[prereq].append(task)

    # Start with every selected task that has no outstanding prerequisites.
    ready = [task for task in selected if remaining[task] == 0]
    heapq.heapify(ready)

    order = []
    while ready:
        task = heapq.heappop(ready)
        order.append(task)
        for dependent in dependents[task]:
            remaining[dependent] -= 1
            if remaining[dependent] == 0:
                heapq.heappush(ready, dependent)

    if len(order) != len(selected):
        raise ValueError("prerequisites contain a cycle")

    return order
