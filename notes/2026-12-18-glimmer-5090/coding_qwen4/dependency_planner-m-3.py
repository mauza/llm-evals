"""Topological planning utilities.

Provides :func:`plan`, which turns a mapping of tasks to their prerequisites
into a deterministic execution order, optionally skipping tasks that have
already been completed and optionally restricting the result to a selected
closure of targets.
"""

from __future__ import annotations

import heapq
from typing import Dict, Hashable, Iterable, List, Mapping, Optional, Sequence

__all__ = ["plan"]


def plan(
    tasks: Mapping[Hashable, Sequence[Hashable]],
    completed: Iterable[Hashable] = (),
    targets: Optional[Iterable[Hashable]] = None,
) -> List[Hashable]:
    """Return a topological order of the relevant not-yet-completed tasks.

    ``tasks`` maps a task name to the list of prerequisite names that must be
    completed before it.  ``completed`` names tasks that are already satisfied
    by an external source; they never appear in the result and their own
    prerequisites are irrelevant.

    If ``targets`` is ``None``, every unfinished task is included.  Otherwise
    only the requested targets and their transitive *unfinished* prerequisites
    are included; completed tasks cut off the dependency chain.  Cycles that
    lie entirely outside the selected closure are ignored, but unknown
    prerequisites are validated across the whole ``tasks`` mapping.

    The result is built greedily: at every step the lexicographically smallest
    task whose remaining prerequisites are all satisfied is chosen.  Duplicate
    prerequisites are counted only once.

    Args:
        tasks: Mapping of task name -> iterable of prerequisite names.  The
            mapping and its values are never mutated.
        completed: Iterable of task names that are already satisfied.  Every
            name must be a known task.
        targets: Iterable of task names to restrict the result to, or ``None``
            for all unfinished tasks.  Every name must be a known task.

    Returns:
        A new list of task names in a valid execution order.  Completed tasks
        and tasks outside the selected closure are omitted.

    Raises:
        ValueError: If ``tasks`` is not a mapping, if a prerequisite, a
            completed name, or a target is not a known task, or if the
            dependencies within the selected closure contain a cycle.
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

    # Validate unknown prerequisites throughout the entire mapping, even for
    # tasks that may later fall outside the selected closure.
    for task, deps in prerequisites.items():
        for dep in deps:
            if dep not in prerequisites:
                raise ValueError(
                    "unknown prerequisite %r for task %r" % (dep, task)
                )

    # Completed tasks must be known; they are externally satisfied.
    if completed is None or not hasattr(completed, "__iter__"):
        raise ValueError("completed must be an iterable of task names")
    completed_set = set()
    for name in completed:
        if name not in prerequisites:
            raise ValueError("unknown completed task %r" % (name,))
        completed_set.add(name)

    # Determine which tasks take part in the ordering.
    if targets is None:
        selected: List[Hashable] = [
            task for task in prerequisites if task not in completed_set
        ]
    else:
        if isinstance(targets, (str, bytes)) or not hasattr(targets, "__iter__"):
            raise ValueError("targets must be an iterable of task names")
        target_set = set()
        for name in targets:
            if name not in prerequisites:
                raise ValueError("unknown target task %r" % (name,))
            target_set.add(name)

        # Transitive closure over unfinished prerequisites.  Completed tasks
        # are satisfied externally, so they are not traversed or included.
        selected_set = set()
        stack = [task for task in target_set if task not in completed_set]
        while stack:
            task = stack.pop()
            if task in selected_set:
                continue
            selected_set.add(task)
            for dep in prerequisites[task]:
                if dep not in completed_set and dep not in selected_set:
                    stack.append(dep)
        selected = list(selected_set)

    selected_set = set(selected)

    # Build the dependency graph restricted to the selected closure.  Only
    # unfinished prerequisites (those inside the closure) create edges.
    dependents: Dict[Hashable, List[Hashable]] = {task: [] for task in selected}
    indegree: Dict[Hashable, int] = {}
    for task in selected:
        deps = [dep for dep in prerequisites[task] if dep in selected_set]
        indegree[task] = len(deps)
        for dep in deps:
            dependents[dep].append(task)

    # Kahn's algorithm with a min-heap for lexicographically smallest choice.
    ready: List[Hashable] = [task for task in selected if indegree[task] == 0]
    heapq.heapify(ready)

    order: List[Hashable] = []
    while ready:
        task = heapq.heappop(ready)
        order.append(task)
        for nxt in dependents[task]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(ready, nxt)

    if len(order) != len(selected):
        raise ValueError("cycle detected in task dependencies")

    return order

