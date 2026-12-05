"""Ledger aggregation utilities.

This module provides :func:`ledger`, which folds a stream of ledger events
into per-account balances.

Rules
-----
* Every event is a mapping with the keys ``"id"``, ``"account"`` and
  ``"amount"`` (``amount`` is an integer number of cents, may be negative).
* ``id`` and ``account`` are strings.
* An event whose ``id`` was already seen is a duplicate:
    - if the duplicate carries *identical* data (same account and amount) it
      is ignored (idempotent replay),
    - if it carries *conflicting* data a :class:`ValueError` is raised.
* The input is never mutated: events are only read, never modified, and the
  returned mapping is a freshly built object.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Dict, Tuple

__all__ = ["ledger"]

_REQUIRED_FIELDS: Tuple[str, ...] = ("id", "account", "amount")


def _validate_event(event: Any, index: int) -> Tuple[str, str, int]:
    """Validate a single event and return its ``(id, account, amount)`` triple."""
    if not isinstance(event, Mapping):
        raise ValueError(
            f"event at index {index} must be a mapping, "
            f"got {type(event).__name__}"
        )

    missing = [field for field in _REQUIRED_FIELDS if field not in event]
    if missing:
        raise ValueError(
            f"event at index {index} is missing required field(s): "
            f"{', '.join(missing)}"
        )

    event_id = event["id"]
    account = event["account"]
    amount = event["amount"]

    if not isinstance(event_id, str):
        raise ValueError(
            f"event at index {index} has a non-string id: {event_id!r}"
        )
    if not isinstance(account, str):
        raise ValueError(
            f"event at index {index} has a non-string account: {account!r}"
        )
    if isinstance(amount, bool) or not isinstance(amount, int):
        raise ValueError(
            f"event at index {index} has a non-integer amount: {amount!r}"
        )

    return event_id, account, amount


def ledger(events: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    """Return a mapping of ``account`` -> integer balance in cents.

    Duplicate event ids with identical data are ignored; conflicting
    duplicates raise :class:`ValueError`.  The ``events`` iterable and the
    event mappings it contains are never mutated.
    """
    balances: Dict[str, int] = {}
    seen: Dict[str, Tuple[str, int]] = {}

    for index, event in enumerate(events):
        event_id, account, amount = _validate_event(event, index)

        previous = seen.get(event_id)
        if previous is not None:
            previous_account, previous_amount = previous
            if previous_account != account or previous_amount != amount:
                raise ValueError(
                    f"conflicting duplicate id {event_id!r}: "
                    f"previously (account={previous_account!r}, "
                    f"amount={previous_amount}) but got "
                    f"(account={account!r}, amount={amount})"
                )
            # Identical replay -> ignore, balance already applied.
            continue

        seen[event_id] = (account, amount)
        balances[account] = balances.get(account, 0) + amount

    return balances
