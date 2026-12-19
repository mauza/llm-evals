"""Fold ledger events into per-account balances.

The module exposes a single public function, :func:`ledger`.

Rules implemented here
----------------------
* Every event carries an ``id``, an ``account`` and an ``amount`` (integer
  cents, possibly negative).
* Optional ``opening`` balances are copied into the result before any event
  is applied; the caller's mapping is never mutated.
* Events are applied in the order in which they are supplied.
* An event whose ``id`` has already been seen is a *duplicate*.  If the
  duplicate carries exactly the same data as the first occurrence it is
  silently ignored (safe replay).  If it carries different data the two
  events conflict and :class:`ValueError` is raised.
* Amounts (and opening balances) must be integers; booleans are rejected
  with :class:`ValueError`.
* No account may hold a negative balance: if applying an event would drive
  an account below zero, :class:`ValueError` is raised.
* The input is only ever read: neither the event sequence, the individual
  event mappings, nor the opening mapping are modified.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from typing import Any, Dict, Iterable, Optional, Union

__all__ = ["ledger"]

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


def _payload(event: Event, account: Any, amount: int) -> Any:
    """Build an immutable-ish snapshot of the event's data for comparison."""
    if isinstance(event, Mapping):
        # A copy: the caller's mapping is never touched.
        return dict(event)
    return (account, amount)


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


def ledger(
    events: Iterable[Event],
    opening: Optional[Mapping[str, int]] = None,
) -> Dict[str, int]:
    """Aggregate ledger events into per-account balances.

    Args:
        events: Iterable (list, tuple, generator, ...) of events.  Each event
            is a mapping -- or any object exposing attributes -- with the keys
            ``id`` (str), ``account`` (str) and ``amount`` (int, cents).
        opening: Optional mapping of account -> starting balance in cents.
            These balances are copied into the result before events are
            applied.  The mapping is never mutated.

    Returns:
        A new dict mapping account -> integer balance in cents.  Opening
        accounts appear first (in the opening mapping's order), followed by
        any accounts first introduced by events.  An empty input with no
        opening yields ``{}``.

    Raises:
        ValueError: If an event is missing a required field, if two events
            share an ``id`` but do not carry identical data, if an amount or
            opening balance is a boolean, if an opening balance is negative,
            or if applying an event would drive an account to a negative
            balance.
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

    Opening balances are copied into the result:

        >>> ledger([
        ...     {"id": "e1", "account": "cash", "amount": -250},
        ...     {"id": "e2", "account": "bank", "amount": 250},
        ... ], {"cash": 1000})
        {'cash': 750, 'bank': 250}

    The opening mapping is never mutated:

        >>> opening = {"cash": 100}
        >>> ledger([], opening)
        {'cash': 100}
        >>> opening
        {'cash': 100}

    An exact duplicate is ignored (idempotent replay):

        >>> ledger([
        ...     {"id": "e1", "account": "cash", "amount": 100},
        ...     {"id": "e1", "account": "cash", "amount": 100},
        ... ])
        {'cash': 100}

    A conflicting duplicate raises ``ValueError``:

        >>> try:
        ...     ledger([
        ...         {"id": "e1", "account": "cash", "amount": 100},
        ...         {"id": "e1", "account": "cash", "amount": 200},
        ...     ])
        ... except ValueError as exc:
        ...     print(type(exc).__name__)
        ValueError

    Boolean amounts are rejected:

        >>> try:
        ...     ledger([{"id": "e1", "account": "cash", "amount": True}])
        ... except ValueError as exc:
        ...     print(type(exc).__name__)
        ValueError

    Events are applied in input order, and a negative resulting balance is
    rejected even if a later event would have restored it:

        >>> try:
        ...     ledger([
        ...         {"id": "e1", "account": "cash", "amount": -100},
        ...         {"id": "e2", "account": "cash", "amount": 200},
        ...     ], {"cash": 50})
        ... except ValueError as exc:
        ...     print(type(exc).__name__)
        ValueError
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

    for position, event in enumerate(events):
        event_id = _field(event, "id", position)
        account = _field(event, "account", position)
        amount = _as_int_cents(
            _field(event, "amount", position),
            "event %r amount" % (event_id,),
        )

        payload = _payload(event, account, amount)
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

        new_balance = balances.get(account, 0) + amount
        if new_balance < 0:
            raise ValueError(
                "event %r would drive account %r to a negative balance: %d"
                % (event_id, account, new_balance)
            )
        balances[account] = new_balance

    return balances
