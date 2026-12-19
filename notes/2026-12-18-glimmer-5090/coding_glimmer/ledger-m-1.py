from collections.abc import Mapping

__all__ = ["ledger"]


def ledger(events):
    """Return a dict mapping account -> integer balance.

    Each event has ``id``, ``account``, and ``amount`` (integer cents).
    A duplicate ``id`` with identical ``account`` and ``amount`` is
    ignored. A duplicate ``id`` with different ``account`` or ``amount``
    raises ``ValueError``. The input is never mutated.
    """
    seen = {}
    balances = {}

    for event in events:
        if isinstance(event, Mapping):
            event_id = event["id"]
            account = event["account"]
            amount = event["amount"]
        elif isinstance(event, (list, tuple)):
            event_id, account, amount = event
        else:
            event_id = event.id
            account = event.account
            amount = event.amount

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
