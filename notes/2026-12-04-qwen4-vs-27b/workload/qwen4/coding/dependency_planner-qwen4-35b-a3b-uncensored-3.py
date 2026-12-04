"""Topological planning over task dependencies.

``plan(tasks, completed=(), targets=None)``, plus an optional collection of
already-completed task names, and an optional set of requested targets,
returns a topological ordering of the selected tasks.  Whenever several tasks
are ready (all of their outstanding prerequisites already emitted), the
lexicographically smallest one is chosen, so the result is deterministic and
reproducible.
"""

from __future__ import annotations

import heapq
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set

__all__ = ["plan"]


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
        selected: Set[str] = {
            name for name in tasks if name not in completed_set
        }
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
    # Reverse adjacency (prerequisite -> dependents) and in-degree counts,
    # built fresh so the caller's data is untouched.  Completed prerequisites
    # are skipped: they are satisfied.  Duplicate prerequisites count once.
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

    # ---- Kahn's algorithm with a min-heap for lexicographic order -------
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

