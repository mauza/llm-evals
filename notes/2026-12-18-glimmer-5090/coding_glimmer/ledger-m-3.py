from collections.abc import Mapping

__all__ = ["ledger"]


def _validate_string(value, name):
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")


def _validate_amount(amount):
    if isinstance(amount, bool):
        raise ValueError("amount must be an integer, not a bool")
    if not isinstance(amount, int):
        raise TypeError("amount must be an integer")


def _extract_event(event):
    """Return (event_id, account, has_amount, amount, has_reversal, reversal_of)."""
    if isinstance(event, Mapping):
        event_id = event["id"]
        account = event["account"]
        has_amount = "amount" in event and event["amount"] is not None
        has_reversal = "reversal_of" in event and event["reversal_of"] is not None
        amount = event["amount"] if has_amount else None
        reversal_of = event["reversal_of"] if has_reversal else None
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
            raise ValueError("event tuple must have 3 or 4 elements")
    else:
        event_id = event.id
        account = event.account
        amount = getattr(event, "amount", None)
        reversal_of = getattr(event, "reversal_of", None)
        has_amount = amount is not None
        has_reversal = reversal_of is not None

    if has_amount and has_reversal:
        raise ValueError("event must have either amount or reversal_of, not both")
    if not has_amount and not has_reversal:
        raise ValueError("event must have either amount or reversal_of")

    return event_id, account, has_amount, amount, has_reversal, reversal_of


def ledger(events, opening=None):
    """Return a dict mapping account -> integer balance.

    Events are applied in input order. ``opening`` balances are copied
    and never mutated. Each event has either ``amount`` or
    ``reversal_of``, never both. A reversal must reference an earlier
    ordinary event in this batch on the same account and undoes its
    amount; an ordinary event may be reversed only once. A duplicate
    ``id`` with identical data is ignored; a conflicting duplicate
    raises ``ValueError``. Bool amounts and negative resulting
    balances raise ``ValueError``. Zero-balance accounts are retained.
    The input is never mutated.
    """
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

    seen = {}  # id -> ("amount", account, amount) or ("reversal", account, reversal_of)
    ordinary = {}  # id -> (account, amount) for ordinary events only
    reversed_ids = set()

    for event in events:
        event_id, account, has_amount, amount, has_reversal, reversal_of = (
            _extract_event(event)
        )

        _validate_string(event_id, "id")
        _validate_string(account, "account")

        if has_amount:
            _validate_amount(amount)
            canonical = ("amount", account, amount)
        else:
            if not isinstance(reversal_of, str):
                raise TypeError("reversal_of must be a string")
            canonical = ("reversal", account, reversal_of)

        if event_id in seen:
            if seen[event_id] != canonical:
                raise ValueError(f"conflicting duplicate event id: {event_id!r}")
            continue

        if has_amount:
            new_balance = balances.get(account, 0) + amount
            if new_balance < 0:
                raise ValueError(
                    f"negative resulting balance for account: {account!r}"
                )
            seen[event_id] = canonical
            ordinary[event_id] = (account, amount)
            balances[account] = new_balance
        else:
            if reversal_of not in ordinary:
                raise ValueError(
                    f"reversal references unknown or non-ordinary event: {reversal_of!r}"
                )
            orig_account, orig_amount = ordinary[reversal_of]
            if orig_account != account:
                raise ValueError(
                    f"reversal account does not match original event: {reversal_of!r}"
                )
            if reversal_of in reversed_ids:
                raise ValueError(f"event already reversed: {reversal_of!r}")
            new_balance = balances.get(account, 0) - orig_amount
            if new_balance < 0:
                raise ValueError(
                    f"negative resulting balance for account: {account!r}"
                )
            seen[event_id] = canonical
            reversed_ids.add(reversal_of)
            balances[account] = new_balance

    return balances
