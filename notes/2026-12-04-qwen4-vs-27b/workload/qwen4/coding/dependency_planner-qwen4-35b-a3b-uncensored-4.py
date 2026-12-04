"""Topological planning over task dependencies.

Two views of the same dependency graph are provided:

* :func:`plan` -- a single serial order, always picking the lexicographically
  smallest task that is ready at each step.
* :func:`waves` -- the same graph levelised into parallel execution waves:
  every wave holds all tasks that are ready at the *start* of that wave, and
  tasks enabled by a wave are deferred to the following wave.

Both share the same validation, ``completed`` handling, target-closure rules
and cycle detection.
"""

from __future__ import annotations

import heapq
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

__all__ = ["plan", "waves"]


def _prepare(
    tasks: Optional[Mapping[str, Sequence[str]]],
    completed: Iterable[str],
    targets: Optional[Iterable[str]],
) -> Tuple[Set[str], Dict[str, List[str]], Dict[str, int]]:
    """Validate inputs and build the graph restricted to the selected tasks.

    Returns:
        ``(selected, dependents, indegree)`` where ``dependents`` maps a task
        to the selected tasks that require it and ``indegree`` counts the
        outstanding (selected, non-completed) prerequisites of each task.
    """
    if tasks is None:
        tasks = {}

    completed_set: Set[str] = set(completed)

    # Completed names must refer to known tasks.
    for name in completed:
        if name not in tasks:
            raise ValueError("completed task %r is not a known task" % (name,))

    # Unknown prerequisites are rejected throughout, regardless of selection.
    for name, prereqs in tasks.items():
        for prereq in prereqs:
            if prereq not in tasks:
                raise ValueError(
                    "unknown prerequisite %r for task %r" % (prereq, name)
                )

    # ---- Determine the selected set -------------------------------------
    if targets is None:
        selected: Set[str] = {name for name in tasks if name not in completed_set}
    else:
        selected = set()
        for target in targets:
            if target not in tasks:
                raise ValueError("unknown target %r" % (target,))
            if target in completed_set:
                # Externally satisfied: contributes nothing.
                continue
            stack = [target]
            while stack:
                current = stack.pop()
                if current in selected:
                    continue
                selected.add(current)
                for prereq in tasks[current]:
                    if prereq not in completed_set:
                        stack.append(prereq)

    # ---- Build the graph restricted to the selected tasks ---------------
    # Fresh structures, so the caller's data is never mutated.  Completed
    # prerequisites are skipped (they are satisfied) and duplicate
    # prerequisites are counted only once.
    dependents: Dict[str, List[str]] = {name: [] for name in selected}
    indegree: Dict[str, int] = {name: 0 for name in selected}

    for name in selected:
        seen = set()
        for prereq in tasks[name]:
            if prereq in seen or prereq in completed_set:
                continue
            seen.add(prereq)
            if prereq in selected:
                dependents[prereq].append(name)
                indegree[name] += 1

    return selected, dependents, indegree


def plan(
    tasks: Mapping[str, Sequence[str]],
    completed: Iterable[str] = (),
    targets: Optional[Iterable[str]] = None,
) -> List[str]:
    """Return a topological order of the selected, not-yet-completed tasks.

    Args:
        tasks: Mapping of task name to the sequence of prerequisite names that
            must come before it.  The mapping and its lists are only read,
            never modified.  Duplicate prerequisites are counted once.
            Unknown prerequisites are rejected wherever they occur, even in
            tasks that are completed or outside the selected closure.
        completed: Names of tasks that are already satisfied.  They are
            omitted from the result and treated as satisfied wherever they
            appear as a prerequisite.  Their own prerequisites need not be
            completed -- they are externally satisfied.
        targets: If ``None`` (the default), every unfinished task is selected.
            Otherwise only the requested targets and their transitive
            unfinished prerequisites are selected; completed targets
            contribute nothing.  Cycles lying entirely outside the selected
            closure are ignored.  An empty ``targets`` selects nothing.

    Returns:
        A list of the selected task names, ordered so that each task appears
        after all of its outstanding prerequisites.  Ties are broken
        lexicographically (smallest ready task first).

    Raises:
        ValueError: If a completed name or a target is not a known task, if a
            prerequisite is not a known task name, or if the dependency graph
            of the selected tasks contains a cycle.
    """
    selected, dependents, indegree = _prepare(tasks, completed, targets)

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

    if len(order) != len(selected):
        stuck = selected - set(order)
        raise ValueError(
            "cycle detected among tasks: %s" % ", ".join(sorted(stuck))
        )

    return order


def waves(
    tasks: Mapping[str, Sequence[str]],
    completed: Iterable[str] = (),
    targets: Optional[Iterable[str]] = None,
) -> List[List[str]]:
    """Return the selected tasks grouped into parallel execution waves.

    Each wave contains every task that is ready at the *start* of that wave
    (all of its outstanding prerequisites already scheduled in earlier waves).
    Tasks enabled by a wave are deferred to the next wave, so tasks within a
    wave may run concurrently.  Waves are returned in execution order and each
    wave is sorted lexicographically.

    Args:
        tasks: Mapping of task name to the sequence of prerequisite names that
            must come before it.  The mapping and its lists are only read,
            never modified.  Duplicate prerequisites are counted once.
            Unknown prerequisites are rejected wherever they occur, even in
            tasks that are completed or outside the selected closure.
        completed: Names of tasks that are already satisfied.  They are
            omitted from the result and treated as satisfied wherever they
            appear as a prerequisite.  Their own prerequisites need not be
            completed -- they are externally satisfied.
        targets: If ``None`` (the default), every unfinished task is selected.
            Otherwise only the requested targets and their transitive
            unfinished prerequisites are selected; completed targets
            contribute nothing.  Cycles lying entirely outside the selected
            closure are ignored.  An empty ``targets`` selects nothing.

    Returns:
        A list of waves; each wave is a sorted list of task names.  The result
        is empty when nothing is selected (e.g. empty ``targets``).

    Raises:
        ValueError: If a completed name or a target is not a known task, if a
            prerequisite is not a known task name, or if the dependency graph
            of the selected tasks contains a cycle.
    """
    selected, dependents, indegree = _prepare(tasks, completed, targets)

    result: List[List[str]] = []
    emitted: Set[str] = set()

    # All tasks ready at the start of the first wave.
    ready = sorted(name for name, degree in indegree.items() if degree == 0)

    while ready:
        result.append(ready)
        emitted.update(ready)

        next_ready: List[str] = []
        for name in ready:
            for dependent in dependents[name]:
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    next_ready.append(dependent)

        # Newly enabled tasks form the next wave, in lexicographic order.
        ready = sorted(next_ready)

    if len(emitted) != len(selected):
        stuck = selected - emitted
        raise ValueError(
            "cycle detected among tasks: %s" % ", ".join(sorted(stuck))
        )

    return result

