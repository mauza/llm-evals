from collections.abc import Mapping

__all__ = ["ledger"]


def _validate_amount(amount):
    if isinstance(amount, bool):
        raise ValueError("amount must be an integer, not a bool")
    if not isinstance(amount, int):
        raise TypeError("amount must be an integer")


def _validate_string(value, name):
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")


def ledger(events, opening=None):
    """Return a dict mapping account -> integer balance.

    Events are applied in input order. ``opening`` balances are copied
    and never mutated. A duplicate ``id`` with identical ``account``
    and ``amount`` is ignored; a conflicting duplicate raises
    ``ValueError``. Bool amounts and negative resulting balances
    raise ``ValueError``. The input is never mutated.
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

    seen = {}

    for event in events:
        if isinstance(event, Mapping):
            event_id = event["id"]
            account = event["account"]
            amount = event["amount"]
        elif (
            hasattr(event, "id")
            and hasattr(event, "account")
            and hasattr(event, "amount")
        ):
            event_id = event.id
            account = event.account
            amount = event.amount
        elif isinstance(event, (list, tuple)):
            event_id, account, amount = event
        else:
            event_id = event.id
            account = event.account
            amount = event.amount

        _validate_string(event_id, "id")
        _validate_string(account, "account")
        _validate_amount(amount)

        if event_id in seen:
            if seen[event_id] != (account, amount):
                raise ValueError(
                    f"conflicting duplicate event id: {event_id!r}"
                )
            continue

        seen[event_id] = (account, amount)
        new_balance = balances.get(account, 0) + amount
        if new_balance < 0:
            raise ValueError(
                f"negative resulting balance for account: {account!r}"
            )
        balances[account] = new_balance

    return balances
