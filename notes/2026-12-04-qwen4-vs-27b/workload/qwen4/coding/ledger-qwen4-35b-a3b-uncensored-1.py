"""Ledger aggregation over a stream of events.

Public API
----------
``ledger(events)`` -> ``dict[str, int]``

Each event is a mapping with the keys ``"id"`` (str), ``"account"`` (str) and
``"amount"`` (int, cents).  Events are applied in the order they appear.  A
repeated ``id`` whose data is identical is ignored; a repeated ``id`` whose
data differs raises ``ValueError``.  The input is never mutated.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Tuple

__all__ = ["ledger"]


def _validate_event(event: Any, index: int) -> Tuple[str, str, int]:
    """Return the canonical ``(id, account, amount)`` triple of ``event``.

    Raises ``TypeError`` when the event is not a mapping or a field has the
    wrong type, and ``KeyError`` when a required field is missing.
    """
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
    amount = event["amount"]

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
    if isinstance(amount, bool) or not isinstance(amount, int):
        raise TypeError(
            "event at index %d: 'amount' must be an int, got %s"
            % (index, type(amount).__name__)
        )

    return event_id, account, amount


def ledger(events: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    """Aggregate ``events`` into a mapping of account -> integer balance.

    Parameters
    ----------
    events:
        An iterable of mappings, each with ``"id"`` (str), ``"account"`` (str)
        and ``"amount"`` (int cents).  Amounts may be negative.

    Returns
    -------
    dict
        ``{account: balance}`` for every account referenced by at least one
        applied event.  Accounts appear in order of first use.  An empty
        iterable yields ``{}``.

    Raises
    ------
    TypeError
        If ``events`` is not iterable, or an event is not a mapping, or a
        field has an unexpected type.
    KeyError
        If an event is missing one of the required keys.
    ValueError
        If the same ``id`` appears twice with conflicting data.  The first
        occurrence is kept as the authoritative record.

    Notes
    -----
    The input is only read, never modified: no event mapping is touched and no
    reference to the input is stored in the result.
    """
    if events is None:
        raise TypeError("events must be an iterable of mappings, got None")
    if isinstance(events, (str, bytes)) or not isinstance(events, Iterable):
        raise TypeError(
            "events must be an iterable of mappings, got %s"
            % type(events).__name__
        )

    seen: Dict[str, Tuple[str, int]] = {}
    balances: Dict[str, int] = {}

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

        balances[account] = balances.get(account, 0) + amount

    return balances
