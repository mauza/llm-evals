"""Fold ledger events into per-account balances, with optional reconciliation.

The module exposes two public functions:

* :func:`ledger`    -> ``{account: balance}``
* :func:`reconcile` -> ``{"balances": {account: balance}, "applied": N}``

Both share a single internal pass over the events so that generator inputs
are consumed exactly once and never require re-iteration.

Rules implemented here
----------------------
* Every event carries an ``id`` and an ``account``.  It carries exactly one
  of ``amount`` (integer cents, possibly negative) or ``reversal_of`` (the
  id of an earlier ordinary event to undo).  Supplying both, or neither, is
  an error.
* Optional ``opening`` balances are copied into the result before any event
  is applied; the caller's mapping is never mutated.
* Events are applied in the order in which they are supplied.
* A reversal undoes the amount of an earlier ordinary event in the same
  batch.  The referenced event must exist, must be an ordinary event, must
  be on the same account, and must not already have been reversed.  Each
  ordinary event may be reversed at most once.
* An event whose ``id`` has already been seen is a *duplicate*.  If the
  duplicate carries exactly the same data as the first occurrence it is
  silently ignored (safe replay).  If it carries different data the two
  events conflict and :class:`ValueError` is raised.
* Amounts (and opening balances) must be integers; booleans are rejected
  with :class:`ValueError`.
* No account may hold a negative balance: if applying an event would drive
  an account below zero, :class:`ValueError` is raised.
* Accounts whose balance is zero are retained in the result.
* ``reconcile``'s ``applied`` count includes every unique accepted ordinary
  and reversal event (zero-amount ordinary events count); duplicate ids are
  excluded.
* The input is only ever read: neither the event sequence, the individual
  event mappings, nor the opening mapping are modified.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from typing import Any, Dict, Iterable, Optional, Set, Tuple, Union

__all__ = ["ledger", "reconcile"]

Event = Union[Mapping[str, Any], Any]


def _field(event: Event, name: str, position: int) -> Any:
    """Read ``name`` from a mapping-style or attribute-style event."""
    if isinstance(event, Mapping):
        if name not in event:
            raise ValueError(
                "event at position %d is missing required field %r"
                % (position, name)
            )
        return event[name]

    try:
        return getattr(event, name)
    except AttributeError:
        raise TypeError(
            "event at position %d must be a mapping (or expose %r), got %s"
            % (position, name, type(event).__name__)
        ) from None


def _has_field(event: Event, name: str) -> bool:
    """Return whether ``event`` exposes the field ``name``."""
    if isinstance(event, Mapping):
        return name in event
    return hasattr(event, name)


def _payload(
    event: Event,
    account: Any,
    kind: str,
    amount: Optional[int],
    target: Optional[Any],
) -> Any:
    """Build an immutable-ish snapshot of the event's data for comparison."""
    if isinstance(event, Mapping):
        # A copy: the caller's mapping is never touched.
        return dict(event)
    return (account, kind, amount, target)


def _as_int_cents(value: Any, description: str) -> int:
    """Return ``value`` as a plain ``int`` of cents.

    Booleans are rejected with :class:`ValueError` (they are technically
    ``int`` subclasses but are never valid monetary amounts).  Other
    non-integer types raise :class:`TypeError`.
    """
    if isinstance(value, bool):
        raise ValueError("%s must be integer cents, not a boolean" % description)
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(
            "%s must be integer cents, got %r" % (description, value)
        ) from None


def _parse_event(
    event: Event, position: int
) -> Tuple[Any, Any, str, Optional[int], Optional[Any]]:
    """Validate one event and return ``(id, account, kind, amount, target)``.

    ``kind`` is ``"ordinary"`` when the event carries an ``amount`` and
    ``"reversal"`` when it carries a ``reversal_of``.  Exactly one of the
    two must be present.
    """
    event_id = _field(event, "id", position)
    account = _field(event, "account", position)

    has_amount = _has_field(event, "amount")
    has_reversal = _has_field(event, "reversal_of")

    if has_amount and has_reversal:
        raise ValueError(
            "event %r has both 'amount' and 'reversal_of'; "
            "exactly one is required" % (event_id,)
        )
    if not has_amount and not has_reversal:
        raise ValueError(
            "event %r must carry either 'amount' or 'reversal_of'" % (event_id,)
        )

    if has_amount:
        amount = _as_int_cents(
            _field(event, "amount", position),
            "event %r amount" % (event_id,),
        )
        return event_id, account, "ordinary", amount, None

    target = _field(event, "reversal_of", position)
    if not isinstance(target, str):
        raise ValueError(
            "event %r has a non-string 'reversal_of': %r" % (event_id, target)
        )
    return event_id, account, "reversal", None, target


def _process_events(
    events: Iterable[Event],
    opening: Optional[Mapping[str, int]],
) -> Tuple[Dict[str, int], int]:
    """Single pass over ``events`` producing balances and the applied count.

    Returns:
        ``(balances, applied)`` where ``balances`` maps account -> integer
        cents and ``applied`` is the number of unique accepted events
        (ordinary and reversal), excluding duplicate ids.

    The iterable is consumed exactly once, so generators are safe.
    """
    if events is None:
        raise TypeError("events must be an iterable of ledger events, not None")

    balances: Dict[str, int] = {}

    if opening is not None:
        if not isinstance(opening, Mapping):
            raise TypeError(
                "opening must be a mapping of account -> integer cents, or "
                "None, got %s" % type(opening).__name__
            )
        for account, amount in opening.items():
            amount = _as_int_cents(
                amount, "opening balance for account %r" % (account,)
            )
            if amount < 0:
                raise ValueError(
                    "opening balance for account %r is negative: %d"
                    % (account, amount)
                )
            balances[account] = amount

    seen: Dict[Any, Any] = {}
    ordinary_events: Dict[Any, Tuple[Any, int]] = {}
    reversed_ids: Set[Any] = set()
    applied = 0

    for position, event in enumerate(events):
        event_id, account, kind, amount, target = _parse_event(event, position)
        payload = _payload(event, account, kind, amount, target)

        previous = seen.get(event_id)
        if previous is None:
            seen[event_id] = payload
        elif previous == payload:
            # Identical duplicate: already accounted for, ignore it.
            continue
        else:
            raise ValueError(
                "conflicting duplicate id %r: first seen as %r, got %r"
                % (event_id, previous, payload)
            )

        if kind == "ordinary":
            new_balance = balances.get(account, 0) + amount
            if new_balance < 0:
                raise ValueError(
                    "event %r would drive account %r to a negative balance: %d"
                    % (event_id, account, new_balance)
                )
            balances[account] = new_balance
            ordinary_events[event_id] = (account, amount)
            applied += 1
        else:  # reversal
            if target not in ordinary_events:
                raise ValueError(
                    "event %r reverses %r, which is not an earlier ordinary "
                    "event in this batch" % (event_id, target)
                )
            orig_account, orig_amount = ordinary_events[target]
            if orig_account != account:
                raise ValueError(
                    "event %r reverses %r on account %r, but is on account %r"
                    % (event_id, target, orig_account, account)
                )
            if target in reversed_ids:
                raise ValueError(
                    "event %r reverses %r, which has already been reversed"
                    % (event_id, target)
                )
            new_balance = balances.get(account, 0) - orig_amount
            if new_balance < 0:
                raise ValueError(
                    "event %r (reversing %r) would drive account %r to a "
                    "negative balance: %d"
                    % (event_id, target, account, new_balance)
                )
            reversed_ids.add(target)
            balances[account] = new_balance
            applied += 1

    return balances, applied


def ledger(
    events: Iterable[Event],
    opening: Optional[Mapping[str, int]] = None,
) -> Dict[str, int]:
    """Aggregate ledger events into per-account balances.

    Args:
        events: Iterable (list, tuple, generator, ...) of events.  Each event
            is a mapping -- or any object exposing attributes -- with the keys
            ``id`` (str), ``account`` (str) and exactly one of ``amount``
            (int, cents) or ``reversal_of`` (str, the id of an earlier
            ordinary event to undo).
        opening: Optional mapping of account -> starting balance in cents.
            These balances are copied into the result before events are
            applied.  The mapping is never mutated.

    Returns:
        A new dict mapping account -> integer balance in cents.  Opening
        accounts appear first (in the opening mapping's order), followed by
        any accounts first introduced by events.  Accounts whose balance is
        zero are retained.  An empty input with no opening yields ``{}``.

    Raises:
        ValueError: If an event is missing a required field, if an event
            carries both ``amount`` and ``reversal_of`` or neither, if two
            events share an ``id`` but do not carry identical data, if an
            amount or opening balance is a boolean, if an opening balance is
            negative, if a reversal does not reference an earlier ordinary
            event on the same account, if an ordinary event is reversed more
            than once, or if applying an event would drive an account to a
            negative balance.
        TypeError: If an event is not a mapping/attribute holder, if an
            amount/opening balance is a non-integer type, or if ``opening``
            is not a mapping.

    Examples:
        >>> ledger([
        ...     {"id": "e1", "account": "cash", "amount": 1000},
        ...     {"id": "e2", "account": "cash", "amount": -250},
        ...     {"id": "e3", "account": "bank", "amount": 250},
        ... ])
        {'cash': 750, 'bank': 250}

    A reversal undoes the amount of an earlier ordinary event:

        >>> ledger([
        ...     {"id": "e1", "account": "cash", "amount": 1000},
        ...     {"id": "e2", "account": "cash", "reversal_of": "e1"},
        ... ])
        {'cash': 0}

    Generator inputs are consumed exactly once:

        >>> def gen():
        ...     yield {"id": "e1", "account": "cash", "amount": 100}
        ...     yield {"id": "e2", "account": "cash", "amount": 50}
        >>> ledger(gen())
        {'cash': 150}
    """
    balances, _ = _process_events(events, opening)
    return balances


def reconcile(
    events: Iterable[Event],
    opening: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    """Aggregate ledger events and report how many were applied.

    Behaves exactly like :func:`ledger` for balance computation, but also
    returns the count of unique accepted events.

    Args:
        events: Iterable (list, tuple, generator, ...) of events, as
            described in :func:`ledger`.
        opening: Optional mapping of account -> starting balance in cents.

    Returns:
        A dict with two keys:

        ``"balances"``
            The same ``{account: balance}`` mapping :func:`ledger` returns.
        ``"applied"``
            The number of unique accepted ordinary and reversal events.
            Duplicate ids (identical replays) are excluded.  A zero-amount
            ordinary event still counts as one applied event.

    Raises:
        The same exceptions as :func:`ledger`.

    Examples:
        >>> reconcile([
        ...     {"id": "e1", "account": "cash", "amount": 1000},
        ...     {"id": "e2", "account": "cash", "amount": -250},
        ...     {"id": "e3", "account": "bank", "amount": 250},
        ... ])
        {'balances': {'cash': 750, 'bank': 250}, 'applied': 3}

    Duplicate ids are not counted:

        >>> reconcile([
        ...     {"id": "e1", "account": "cash", "amount": 100},
        ...     {"id": "e1", "account": "cash", "amount": 100},
        ... ])
        {'balances': {'cash': 100}, 'applied': 1}

    Reversals count as applied events:

        >>> reconcile([
        ...     {"id": "e1", "account": "cash", "amount": 1000},
        ...     {"id": "e2", "account": "cash", "reversal_of": "e1"},
        ... ])
        {'balances': {'cash': 0}, 'applied': 2}

    A zero-amount ordinary event still counts:

        >>> reconcile([
        ...     {"id": "e1", "account": "cash", "amount": 0},
        ... ])
        {'balances': {'cash': 0}, 'applied': 1}

    Generator inputs work here too:

        >>> def gen():
        ...     yield {"id": "e1", "account": "cash", "amount": 100}
        ...     yield {"id": "e2", "account": "cash", "amount": 50}
        >>> reconcile(gen())
        {'balances': {'cash': 150}, 'applied': 2}
    """
    balances, applied = _process_events(events, opening)
    return {"balances": balances, "applied": applied}
