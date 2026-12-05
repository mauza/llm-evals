"""Topological planning utilities.

This module provides :func:`plan` and :func:`waves`, which convert a mapping
of tasks to their prerequisites into execution orders.  Already-completed
tasks can be skipped, and the result can be restricted to a set of requested
targets.
"""

import heapq

__all__ = ["plan", "waves"]


def _select(tasks, completed, targets):
    """Validate inputs and compute the selected pending task set.

    Returns a tuple ``(selected, dependents, remaining)`` where
    ``selected`` is the set of tasks to schedule, ``dependents`` maps each
    selected task to the selected tasks that directly depend on it, and
    ``remaining`` holds, per task, the number of its unsatisfied selected
    prerequisites.

    Raises:
        ValueError: on invalid inputs or unknown names (see :func:`plan`).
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

    return selected, dependents, remaining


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
    selected, dependents, remaining = _select(tasks, completed, targets)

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


def waves(tasks, completed=(), targets=None):
    """Return the selected pending tasks grouped into parallel waves.

    Uses the same inputs, validation, completed-task handling, target
    closure, and cycle rules as :func:`plan`.  The result is a list of
    waves; each wave is a lexicographically sorted list of tasks that can
    run in parallel.  A wave contains exactly the tasks that are ready at
    the START of that wave: a task joins a wave only when all of its
    selected prerequisites appear in earlier waves, so tasks newly enabled
    by a wave are placed in the following wave.

    Args:
        tasks: dict mapping task name -> list of prerequisite names.
        completed: iterable of task names that are already done.  Every name
            must be a key of ``tasks``.
        targets: iterable of task names to schedule, or ``None`` for all
            unfinished tasks.  Every name must be a key of ``tasks``.

    Returns:
        list of lists: the waves in execution order, each sorted
        lexicographically.  Empty (or fully completed) selections yield ``[]``.

    Raises:
        ValueError: if ``tasks`` is not a mapping, if any prerequisite in
            ``tasks`` is unknown, if a completed or target name is unknown,
            or if the selected tasks contain a prerequisite cycle.

    Neither ``tasks``, ``completed`` nor ``targets`` is mutated.
    """
    selected, dependents, remaining = _select(tasks, completed, targets)

    result = []
    scheduled = 0
    current = sorted(task for task in selected if remaining[task] == 0)
    while current:
        result.append(current)
        scheduled += len(current)
        nxt = []
        for task in current:
            for dependent in dependents[task]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    nxt.append(dependent)
        current = sorted(nxt)

    if scheduled != len(selected):
        raise ValueError("prerequisites contain a cycle")

    return result
