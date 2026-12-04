"""Ledger aggregation over a stream of events.

Public API
----------
``ledger(events, opening=None)`` -> ``dict[str, int]``

Each event is a mapping with the keys ``"id"`` (str), ``"account"`` (str) and
``"amount"`` (int, cents).  Events are applied in input order.  A repeated
``id`` whose data is identical is ignored; a repeated ``id`` whose data
differs raises ``ValueError``.  ``opening`` supplies starting balances that
are copied into the result.  The input is never mutated.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Dict, Optional, Tuple

__all__ = ["ledger"]


def _amount(value: Any, where: str) -> int:
    """Return ``value`` as an int; bools are rejected with ``ValueError``."""
    if isinstance(value, bool):
        raise ValueError("%s: amount must be an int, not a bool" % where)
    if not isinstance(value, int):
        raise TypeError(
            "%s: amount must be an int, got %s" % (where, type(value).__name__)
        )
    return value


def _validate_event(event: Any, index: int) -> Tuple[str, str, int]:
    """Return the canonical ``(id, account, amount)`` triple of ``event``."""
    if not isinstance(event, Mapping):
        raise TypeError(
            "event at index %d must be a mapping, got %s"
            % (index, type(event).__name__)
        )
    for key in ("id", "account", "amount"):
        if key not in event:
            raise KeyError("event at index %d is missing key %r" % (index, key))
    event_id = event["id"]
    account = event["account"]
    if not isinstance(event_id, str):
        raise TypeError(
            "event at index %d: 'id' must be a str, got %s"
            % (index, type(event_id).__name__)
        )
    if not isinstance(account, str):
        raise TypeError(
            "event at index %d: 'account' must be a str, got %s"
            % (index, type(account).__name__)
        )
    return event_id, account, _amount(event["amount"], "event at index %d" % index)


def ledger(
    events: Iterable[Mapping[str, Any]],
    opening: Optional[Mapping[str, int]] = None,
) -> Dict[str, int]:
    """Aggregate ``events`` into a mapping of account -> integer balance.

    Parameters
    ----------
    events:
        An iterable of mappings, each with ``"id"`` (str), ``"account"`` (str)
        and ``"amount"`` (int cents).  Events are applied in input order.
    opening:
        Optional mapping of account -> starting balance (int cents).  It is
        copied into the result, so mutating the result does not affect it.

    Returns
    -------
    dict
        ``{account: balance}`` for every account referenced by ``opening`` or
        by an applied event.

    Raises
    ------
    TypeError
        If ``events`` is not iterable, ``opening`` is not a mapping, an event
        is not a mapping, or a field has an unexpected type.
    KeyError
        If an event is missing one of the required keys.
    ValueError
        If the same ``id`` appears twice with conflicting data, if an amount
        is a ``bool``, or if applying an event would make an account's
        balance negative.

    Notes
    -----
    The input is only read, never modified.
    """
    balances: Dict[str, int] = {}

    if opening is not None:
        if not isinstance(opening, Mapping):
            raise TypeError(
                "opening must be a mapping or None, got %s"
                % type(opening).__name__
            )
        for account, amount in opening.items():
            if not isinstance(account, str):
                raise TypeError(
                    "opening: account must be a str, got %s"
                    % type(account).__name__
                )
            balances[account] = _amount(amount, "opening[%r]" % account)

    if isinstance(events, (str, bytes)) or not isinstance(events, Iterable):
        raise TypeError(
            "events must be an iterable of mappings, got %s"
            % type(events).__name__
        )

    seen: Dict[str, Tuple[str, int]] = {}

    for index, event in enumerate(events):
        event_id, account, amount = _validate_event(event, index)
        record = (account, amount)

        previous = seen.get(event_id)
        if previous is None:
            seen[event_id] = record
        elif previous != record:
            raise ValueError(
                "conflicting duplicate event id %r: %r != %r"
                % (event_id, previous, record)
            )

        new_balance = balances.get(account, 0) + amount
        if new_balance < 0:
            raise ValueError(
                "event id %r would make account %r negative (%d)"
                % (event_id, account, new_balance)
            )
        balances[account] = new_balance

    return balances
