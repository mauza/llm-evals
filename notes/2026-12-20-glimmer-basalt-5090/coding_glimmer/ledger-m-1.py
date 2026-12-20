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


def ledger(events):
    """Return a dict mapping account -> integer balance.

    Each event must provide ``id``, ``account``, and ``amount``.
    Duplicate ids with identical account and amount are ignored.
    Duplicate ids with different account or amount raise ValueError.
    The input is never mutated.
    """
    if events is None or isinstance(events, (str, bytes, Mapping)):
        raise TypeError("events must be an iterable of events")

    try:
        iterator = iter(events)
    except TypeError as exc:
        raise TypeError("events must be an iterable of events") from exc

    seen = {}
    balances = {}

    for event in iterator:
        event_id = _extract(event, "id", 0)
        account = _extract(event, "account", 1)
        amount = _extract(event, "amount", 2)

        if not isinstance(event_id, str):
            raise TypeError("event id must be a string")
        if not isinstance(account, str):
            raise TypeError("account must be a string")
        if isinstance(amount, bool) or not isinstance(amount, int):
            raise TypeError("amount must be an integer")

        if event_id in seen:
            if seen[event_id] != (account, amount):
                raise ValueError(
                    f"conflicting duplicate event id: {event_id!r}"
                )
            continue

        seen[event_id] = (account, amount)
        balances[account] = balances.get(account, 0) + amount

    return balances
