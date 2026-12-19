"""Fold ledger events into per-account balances.

The module exposes a single public function, :func:`ledger`.

Rules implemented here
----------------------
* Every event carries an ``id``, an ``account`` and an ``amount`` (integer
  cents, possibly negative).
* Events are applied in the order in which they are supplied.
* An event whose ``id`` has already been seen is a *duplicate*.  If the
  duplicate carries exactly the same data as the first occurrence it is
  silently ignored (safe replay).  If it carries different data the two
  events conflict and :class:`ValueError` is raised.
* The input is only ever read: neither the event sequence nor the individual
  event mappings are modified.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from typing import Any, Dict, Iterable, Union

__all__ = ["ledger"]

_REQUIRED_FIELDS = ("id", "account", "amount")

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


def _coerce_amount(amount: Any, event_id: Any) -> int:
    """Return ``amount`` as a plain ``int`` or raise ``TypeError``."""
    if isinstance(amount, bool):
        raise TypeError(
            "event %r has a boolean amount; expected integer cents" % (event_id,)
        )
    if isinstance(amount, int):
        return amount
    try:
        return operator.index(amount)
    except TypeError:
        raise TypeError(
            "event %r has a non-integer amount: %r" % (event_id, amount)
        ) from None


def ledger(events: Iterable[Event]) -> Dict[str, int]:
    """Aggregate ledger events into per-account balances.

    Args:
        events: Iterable (list, tuple, generator, ...) of events.  Each event
            is a mapping -- or any object exposing attributes -- with the keys
            ``id`` (str), ``account`` (str) and ``amount`` (int, cents).

    Returns:
        A new dict mapping account -> integer balance in cents.  Accounts are
        keyed in first-seen order.  An empty input yields ``{}``.

    Raises:
        ValueError: If an event is missing a required field, or if two events
            share an ``id`` but do not carry identical data.
        TypeError: If an event is not a mapping/attribute holder, or if an
            amount is not an integer.

    Examples:
        >>> ledger([
        ...     {"id": "e1", "account": "cash", "amount": 1000},
        ...     {"id": "e2", "account": "cash", "amount": -250},
        ...     {"id": "e3", "account": "bank", "amount": 250},
        ... ])
        {'cash': 750, 'bank': 250}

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

    The input is never mutated:

        >>> events = [{"id": "e1", "account": "cash", "amount": 100}]
        >>> ledger(events)
        {'cash': 100}
        >>> events
        [{'id': 'e1', 'account': 'cash', 'amount': 100}]
    """
    if events is None:
        raise TypeError("events must be an iterable of ledger events, not None")

    seen: Dict[Any, Any] = {}
    balances: Dict[str, int] = {}

    for position, event in enumerate(events):
        event_id = _field(event, "id", position)
        account = _field(event, "account", position)
        amount = _coerce_amount(_field(event, "amount", position), event_id)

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

        balances[account] = balances.get(account, 0) + amount

    return balances
