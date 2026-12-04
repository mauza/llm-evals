"""Ledger aggregation over a stream of events.

Public API
----------
``ledger(events, opening=None)`` -> ``dict[str, int]``

Each event is a mapping with ``"id"`` (str), ``"account"`` (str) and exactly
one of ``"amount"`` (int cents) or ``"reversal_of"`` (str id of an earlier
ordinary event on the same account).  Events are applied in input order.  A
repeated ``id`` with identical data is ignored; conflicting duplicates raise
``ValueError``.  ``opening`` supplies starting balances that are copied into
the result.  The input is never mutated.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Dict, Optional, Set, Tuple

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


def ledger(
    events: Iterable[Mapping[str, Any]],
    opening: Optional[Mapping[str, int]] = None,
) -> Dict[str, int]:
    """Aggregate ``events`` into a mapping of account -> integer balance.

    Parameters
    ----------
    events:
        An iterable of mappings.  Each has ``"id"`` (str), ``"account"`` (str)
        and exactly one of ``"amount"`` (int cents) or ``"reversal_of"`` (str).
        Events are applied in input order.
    opening:
        Optional mapping of account -> starting balance (int cents).  It is
        copied into the result, so mutating the result does not affect it.

    Returns
    -------
    dict
        ``{account: balance}`` for every account referenced by ``opening`` or
        by an applied event.  Zero-balance accounts are retained.

    Raises
    ------
    TypeError
        If ``events`` is not iterable, ``opening`` is not a mapping, an event
        is not a mapping, or a field has an unexpected type.
    KeyError
        If an event is missing ``"id"`` or ``"account"``.
    ValueError
        If the same ``id`` appears twice with conflicting data, if an amount
        is a ``bool``, if an event has both or neither of ``amount`` /
        ``reversal_of``, if a reversal does not reference an earlier ordinary
        event on the same account in this batch, if an ordinary event is
        reversed more than once, or if an event would make a balance negative.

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

    seen: Dict[str, Tuple[str, Any]] = {}
    ordinary: Dict[str, Tuple[str, int]] = {}
    reversed_ids: Set[str] = set()

    for index, event in enumerate(events):
        where = "event at index %d" % index
        if not isinstance(event, Mapping):
            raise TypeError(
                "%s must be a mapping, got %s" % (where, type(event).__name__)
            )
        if "id" not in event:
            raise KeyError("%s is missing key 'id'" % where)
        if "account" not in event:
            raise KeyError("%s is missing key 'account'" % where)

        event_id = event["id"]
        account = event["account"]
        if not isinstance(event_id, str):
            raise TypeError(
                "%s: 'id' must be a str, got %s"
                % (where, type(event_id).__name__)
            )
        if not isinstance(account, str):
            raise TypeError(
                "%s: 'account' must be a str, got %s"
                % (where, type(account).__name__)
            )

        has_amount = "amount" in event
        has_reversal = "reversal_of" in event
        if has_amount and has_reversal:
            raise ValueError("%s: has both 'amount' and 'reversal_of'" % where)
        if not has_amount and not has_reversal:
            raise ValueError(
                "%s: has neither 'amount' nor 'reversal_of'" % where
            )

        if has_amount:
            record: Tuple[str, Any] = (
                "amount",
                _amount(event["amount"], where),
            )
        else:
            ref = event["reversal_of"]
            if not isinstance(ref, str):
                raise TypeError(
                    "%s: 'reversal_of' must be a str, got %s"
                    % (where, type(ref).__name__)
                )
            record = ("reversal_of", ref)

        previous = seen.get(event_id)
        if previous is None:
            seen[event_id] = record
        elif previous != record:
            raise ValueError(
                "conflicting duplicate event id %r: %r != %r"
                % (event_id, previous, record)
            )
        else:
            # Identical duplicate: ignore entirely.
            continue

        if has_amount:
            amount = record[1]
            new_balance = balances.get(account, 0) + amount
            if new_balance < 0:
                raise ValueError(
                    "%s: would make account %r negative (%d)"
                    % (where, account, new_balance)
                )
            balances[account] = new_balance
            ordinary[event_id] = (account, amount)
        else:
            ref = record[1]
            target = ordinary.get(ref)
            if target is None:
                raise ValueError(
                    "%s: reversal_of %r does not reference an earlier "
                    "ordinary event in this batch" % (where, ref)
                )
            target_account, target_amount = target
            if target_account != account:
                raise ValueError(
                    "%s: reversal_of %r is on account %r, not %r"
                    % (where, ref, target_account, account)
                )
            if ref in reversed_ids:
                raise ValueError(
                    "%s: ordinary event %r has already been reversed"
                    % (where, ref)
                )
            reversed_ids.add(ref)
            new_balance = balances.get(account, 0) - target_amount
            if new_balance < 0:
                raise ValueError(
                    "%s: would make account %r negative (%d)"
                    % (where, account, new_balance)
                )
            balances[account] = new_balance

    return balances
