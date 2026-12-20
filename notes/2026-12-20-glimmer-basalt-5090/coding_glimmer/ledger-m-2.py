from collections.abc import Mapping


__all__ = ["ledger"]


def _extract(event, name, index):
    """Extract a field from a mapping, attribute-based, or sequence event."""
    if isinstance(event, Mapping):
        if name not in event:
            raise ValueError(f"event is missing required field: {name!r}")
        return event[name]
    if hasattr(event, name):
        return getattr(event, name)
    if isinstance(event, (list, tuple)) and len(event) == 3:
        return event[index]
    raise ValueError(f"event is missing required field: {name!r}")


def ledger(events, opening=None):
    """Return a dict mapping account -> integer balance.

    Events are applied in input order. ``opening`` balances are copied
    and used as starting balances. Duplicate ids with identical account
    and amount are ignored; conflicting duplicates raise ValueError.
    Bool amounts and negative resulting balances raise ValueError.
    The input is never mutated.
    """
    if opening is None:
        balances = {}
    else:
        if isinstance(opening, (str, bytes)) or not isinstance(opening, Mapping):
            raise TypeError("opening must be a mapping or None")
        balances = {}
        for account, balance in opening.items():
            if not isinstance(account, str):
                raise TypeError("account must be a string")
            if isinstance(balance, bool):
                raise ValueError("opening balance must not be a bool")
            if not isinstance(balance, int):
                raise TypeError("opening balance must be an integer")
            if balance < 0:
                raise ValueError("opening balance must not be negative")
            balances[account] = balance

    if events is None or isinstance(events, (str, bytes, Mapping)):
        raise TypeError("events must be an iterable of events")

    try:
        iterator = iter(events)
    except TypeError as exc:
        raise TypeError("events must be an iterable of events") from exc

    seen = {}

    for event in iterator:
        event_id = _extract(event, "id", 0)
        account = _extract(event, "account", 1)
        amount = _extract(event, "amount", 2)

        if not isinstance(event_id, str):
            raise TypeError("event id must be a string")
        if not isinstance(account, str):
            raise TypeError("account must be a string")
        if isinstance(amount, bool):
            raise ValueError("amount must not be a bool")
        if not isinstance(amount, int):
            raise TypeError("amount must be an integer")

        if event_id in seen:
            if seen[event_id] != (account, amount):
                raise ValueError(f"conflicting duplicate event id: {event_id!r}")
            continue

        seen[event_id] = (account, amount)

        new_balance = balances.get(account, 0) + amount
        if new_balance < 0:
            raise ValueError("resulting balance must not be negative")
        balances[account] = new_balance

    return balances
