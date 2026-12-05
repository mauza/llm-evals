"""Ledger aggregation utilities.

This module provides :func:`ledger`, which folds a stream of ledger events
into per-account balances, optionally starting from opening balances.

Rules
-----
* Every event is a mapping with an ``"id"`` and an ``"account"`` (both
  strings) plus exactly one of ``"amount"`` (integer cents, may be negative)
  or ``"reversal_of"`` (string id of an earlier ordinary event).  Having both
  or neither raises :class:`ValueError`.
* An event whose ``id`` was already seen is a duplicate:
    - identical data (same account and same amount/reversal_of) is ignored,
    - conflicting data raises :class:`ValueError`.
* A reversal undoes the amount of the referenced ordinary event, which must
  appear earlier in this batch, be an ordinary (amount) event, and be on the
  same account.  Each ordinary event may be reversed at most once.
* ``opening`` (if provided) is a mapping of account -> integer balance in
  cents; it is copied, never mutated.
* Boolean amounts are rejected (``bool`` subclasses ``int``).
* Events are applied in input order; any resulting negative balance (after
  each event, or in the final result) raises :class:`ValueError`.
* Accounts with a zero balance are retained in the result.
* Inputs are never mutated.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Dict, Optional, Set, Tuple

__all__ = ["ledger"]


def ledger(
    events: Iterable[Mapping[str, Any]],
    opening: Optional[Mapping[str, int]] = None,
) -> Dict[str, int]:
    """Return a mapping of ``account`` -> integer balance in cents.

    Parameters
    ----------
    events:
        Iterable of event mappings.  Each event has ``"id"`` and
        ``"account"`` (strings) and exactly one of ``"amount"`` (int cents)
        or ``"reversal_of"`` (string id of an earlier ordinary event).
    opening:
        Optional mapping of account -> starting balance in cents.  Copied
        into the result; never mutated.

    Returns
    -------
    dict
        A new mapping of account -> integer balance.  Zero-balance accounts
        are retained.

    Raises
    ------
    ValueError
        On malformed events, bool amounts, conflicting duplicate ids,
        invalid reversals (unknown/later/non-ordinary/different-account/
        already-reversed targets), or any negative resulting balance.
    """
    balances: Dict[str, int] = {}

    if opening is not None:
        if not isinstance(opening, Mapping):
            raise ValueError("opening must be a mapping or None")
        for account, amount in opening.items():
            if not isinstance(account, str):
                raise ValueError(f"opening account must be a string: {account!r}")
            if isinstance(amount, bool) or not isinstance(amount, int):
                raise ValueError(
                    f"opening balance for {account!r} must be an integer, "
                    f"not bool: {amount!r}"
                )
            balances[account] = amount

    seen: Dict[str, Tuple[str, str, Any]] = {}  # id -> (account, kind, value)
    ordinary: Dict[str, Tuple[str, int]] = {}   # id -> (account, amount)
    reversed_targets: Set[str] = set()

    for index, event in enumerate(events):
        if not isinstance(event, Mapping):
            raise ValueError(
                f"event at index {index} must be a mapping, "
                f"got {type(event).__name__}"
            )

        for field in ("id", "account"):
            if field not in event:
                raise ValueError(
                    f"event at index {index} is missing required field(s): {field}"
                )

        event_id = event["id"]
        account = event["account"]

        if not isinstance(event_id, str):
            raise ValueError(
                f"event at index {index} has a non-string id: {event_id!r}"
            )
        if not isinstance(account, str):
            raise ValueError(
                f"event at index {index} has a non-string account: {account!r}"
            )

        has_amount = "amount" in event
        has_reversal = "reversal_of" in event
        if has_amount and has_reversal:
            raise ValueError(
                f"event at index {index} has both 'amount' and 'reversal_of'; "
                "exactly one is required"
            )
        if not has_amount and not has_reversal:
            raise ValueError(
                f"event at index {index} has neither 'amount' nor 'reversal_of'; "
                "exactly one is required"
            )

        if has_amount:
            amount = event["amount"]
            if isinstance(amount, bool) or not isinstance(amount, int):
                raise ValueError(
                    f"event at index {index} has a non-integer amount: {amount!r}"
                )
            data: Tuple[str, str, Any] = (account, "amount", amount)
        else:
            target = event["reversal_of"]
            if not isinstance(target, str):
                raise ValueError(
                    f"event at index {index} has a non-string reversal_of: "
                    f"{target!r}"
                )
            data = (account, "reversal_of", target)

        previous = seen.get(event_id)
        if previous is not None:
            if previous != data:
                raise ValueError(
                    f"conflicting duplicate id {event_id!r}: "
                    f"previously {previous!r} but got {data!r}"
                )
            continue  # identical replay -> ignore
        seen[event_id] = data

        if has_amount:
            ordinary[event_id] = (account, amount)
            balances[account] = balances.get(account, 0) + amount
            if balances[account] < 0:
                raise ValueError(
                    f"negative resulting balance for account {account!r} "
                    f"after event {event_id!r}: {balances[account]}"
                )
        else:
            if target not in seen:
                raise ValueError(
                    f"reversal {event_id!r} references unknown or later event "
                    f"{target!r}"
                )
            if target not in ordinary:
                raise ValueError(
                    f"reversal {event_id!r} must reference an ordinary event, "
                    f"but {target!r} is not one"
                )
            target_account, target_amount = ordinary[target]
            if target_account != account:
                raise ValueError(
                    f"reversal {event_id!r} must be on the same account as "
                    f"the event it reverses ({target_account!r} != {account!r})"
                )
            if target in reversed_targets:
                raise ValueError(
                    f"ordinary event {target!r} has already been reversed"
                )
            reversed_targets.add(target)
            balances[account] = balances.get(account, 0) - target_amount
            if balances[account] < 0:
                raise ValueError(
                    f"negative resulting balance for account {account!r} "
                    f"after reversal {event_id!r}: {balances[account]}"
                )

    for account, balance in balances.items():
        if balance < 0:
            raise ValueError(
                f"negative resulting balance for account {account!r}: {balance}"
            )

    return balances
