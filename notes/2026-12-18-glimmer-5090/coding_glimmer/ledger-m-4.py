from collections.abc import Mapping

__all__ = ["ledger", "reconcile"]

_MISSING = object()


def _validate_string(value, name):
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")


def _validate_amount(amount):
    if isinstance(amount, bool):
        raise ValueError("amount must be an integer, not a bool")
    if not isinstance(amount, int):
        raise TypeError("amount must be an integer")


def _extract_event(event):
    """Return (event_id, account, kind, value).

    kind is "amount" with value the integer amount, or "reversal"
    with value the reversal_of id. An event must have exactly one
    of amount / reversal_of (None counts as absent).
    """
    if isinstance(event, Mapping):
        event_id = event["id"]
        account = event["account"]
        amount_value = event.get("amount", _MISSING)
        reversal_value = event.get("reversal_of", _MISSING)
        has_amount = amount_value is not _MISSING and amount_value is not None
        has_reversal = (
            reversal_value is not _MISSING and reversal_value is not None
        )
        amount = amount_value if has_amount else None
        reversal_of = reversal_value if has_reversal else None
    elif hasattr(event, "id") and hasattr(event, "account"):
        event_id = event.id
        account = event.account
        amount = getattr(event, "amount", None)
        reversal_of = getattr(event, "reversal_of", None)
        has_amount = amount is not None
        has_reversal = reversal_of is not None
    elif isinstance(event, (list, tuple)):
        if len(event) == 3:
            event_id, account, third = event
            if isinstance(third, str):
                has_amount = False
                has_reversal = True
                amount = None
                reversal_of = third
            else:
                has_amount = True
                has_reversal = False
                amount = third
                reversal_of = None
        elif len(event) == 4:
            event_id, account, amount, reversal_of = event
            has_amount = amount is not None
            has_reversal = reversal_of is not None
        else:
            raise ValueError("event sequence must have 3 or 4 elements")
    else:
        raise TypeError(
            "event must be a mapping, an object with id/account "
            "attributes, or a sequence"
        )

    if has_amount and has_reversal:
        raise ValueError(
            "event must have either amount or reversal_of, not both"
        )
    if not has_amount and not has_reversal:
        raise ValueError("event must have either amount or reversal_of")

    if has_amount:
        return event_id, account, "amount", amount
    return event_id, account, "reversal", reversal_of


def _process(events, opening):
    """Single pass over events; return (balances, applied)."""
    balances = {}

    if opening is not None:
        if not isinstance(opening, Mapping):
            raise TypeError("opening must be a mapping or None")
        for account, amount in opening.items():
            _validate_string(account, "account")
            _validate_amount(amount)
            if amount < 0:
                raise ValueError("opening balance must not be negative")
            balances[account] = amount

    seen = {}  # id -> ("amount", account, amount) | ("reversal", account, reversal_of)
    ordinary = {}  # id -> (account, amount), ordinary events only
    reversed_ids = set()
    applied = 0

    for event in events:
        event_id, account, kind, value = _extract_event(event)

        _validate_string(event_id, "id")
        _validate_string(account, "account")

        if kind == "amount":
            _validate_amount(value)
            canonical = ("amount", account, value)
        else:
            if not isinstance(value, str):
                raise TypeError("reversal_of must be a string")
            canonical = ("reversal", account, value)

        if event_id in seen:
            if seen[event_id] != canonical:
                raise ValueError(
                    f"conflicting duplicate event id: {event_id!r}"
                )
            continue

        if kind == "amount":
            new_balance = balances.get(account, 0) + value
            if new_balance < 0:
                raise ValueError(
                    f"negative resulting balance for account: {account!r}"
                )
            seen[event_id] = canonical
            ordinary[event_id] = (account, value)
            balances[account] = new_balance
            applied += 1
        else:
            if value not in ordinary:
                raise ValueError(
                    "reversal references unknown or non-ordinary event: "
                    f"{value!r}"
                )
            orig_account, orig_amount = ordinary[value]
            if orig_account != account:
                raise ValueError(
                    f"reversal account does not match original event: {value!r}"
                )
            if value in reversed_ids:
                raise ValueError(f"event already reversed: {value!r}")
            new_balance = balances.get(account, 0) - orig_amount
            if new_balance < 0:
                raise ValueError(
                    f"negative resulting balance for account: {account!r}"
                )
            seen[event_id] = canonical
            reversed_ids.add(value)
            balances[account] = new_balance
            applied += 1

    return balances, applied


def ledger(events, opening=None):
    """Return a dict mapping account -> integer balance.

    Events are applied in input order. ``opening`` balances are
    copied and never mutated. Each event has either ``amount`` or
    ``reversal_of``, never both. A reversal must reference an
    earlier ordinary event in this batch on the same account and
    undoes its amount; an ordinary event may be reversed only
    once. A duplicate ``id`` with identical data is ignored; a
    conflicting duplicate raises ``ValueError``. Bool amounts and
    negative resulting balances raise ``ValueError``. Zero-balance
    accounts are retained. The input is never mutated. Generator
    inputs are supported.
    """
    balances, _applied = _process(events, opening)
    return balances


def reconcile(events, opening=None):
    """Return {"balances": ledger result, "applied": N}.

    N counts unique accepted ordinary and reversal events,
    excluding duplicate IDs. An ordinary zero-amount event counts.
    Generator inputs are supported (single pass).
    """
    balances, applied = _process(events, opening)
    return {"balances": balances, "applied": applied}
