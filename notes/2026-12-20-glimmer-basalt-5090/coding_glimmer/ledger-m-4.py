from collections.abc import Mapping


__all__ = ["ledger", "reconcile"]

_MISSING = object()


def _extract_event(event):
    """Return (id, account, has_amount, amount, has_reversal, reversal_of)."""
    if isinstance(event, Mapping):
        if "id" not in event:
            raise ValueError("event is missing required field: 'id'")
        if "account" not in event:
            raise ValueError("event is missing required field: 'account'")
        event_id = event["id"]
        account = event["account"]
        has_amount = "amount" in event and event["amount"] is not None
        amount = event["amount"] if has_amount else None
        has_reversal = (
            "reversal_of" in event and event["reversal_of"] is not None
        )
        reversal_of = event["reversal_of"] if has_reversal else None
        return event_id, account, has_amount, amount, has_reversal, reversal_of

    if isinstance(event, (list, tuple)):
        if len(event) == 3:
            event_id, account, third = event
            if isinstance(third, str):
                return event_id, account, False, None, True, third
            if third is None:
                return event_id, account, False, None, False, None
            return event_id, account, True, third, False, None
        if len(event) == 4:
            event_id, account, amount, reversal_of = event
            return (
                event_id,
                account,
                amount is not None,
                amount,
                reversal_of is not None,
                reversal_of,
            )
        raise ValueError("event sequence must have length 3 or 4")

    event_id = getattr(event, "id", _MISSING)
    if event_id is _MISSING:
        raise ValueError("event is missing required field: 'id'")
    account = getattr(event, "account", _MISSING)
    if account is _MISSING:
        raise ValueError("event is missing required field: 'account'")

    amount_value = getattr(event, "amount", _MISSING)
    has_amount = amount_value is not _MISSING and amount_value is not None
    amount = amount_value if has_amount else None

    reversal_value = getattr(event, "reversal_of", _MISSING)
    has_reversal = (
        reversal_value is not _MISSING and reversal_value is not None
    )
    reversal_of = reversal_value if has_reversal else None

    return event_id, account, has_amount, amount, has_reversal, reversal_of


def _copy_opening(opening):
    if opening is None:
        return {}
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
    return balances


def _process(events, opening=None):
    """Apply events once, returning (balances, applied_count)."""
    balances = _copy_opening(opening)

    if events is None or isinstance(events, (str, bytes, Mapping)):
        raise TypeError("events must be an iterable of events")
    try:
        iterator = iter(events)
    except TypeError as exc:
        raise TypeError("events must be an iterable of events") from exc

    seen = {}
    ordinary = {}
    reversed_ids = set()
    applied = 0

    for event in iterator:
        (
            event_id,
            account,
            has_amount,
            amount,
            has_reversal,
            reversal_of,
        ) = _extract_event(event)

        if not isinstance(event_id, str):
            raise TypeError("event id must be a string")
        if not isinstance(account, str):
            raise TypeError("account must be a string")
        if has_amount == has_reversal:
            raise ValueError(
                "event must have exactly one of 'amount' or 'reversal_of'"
            )

        if has_amount:
            if isinstance(amount, bool):
                raise ValueError("amount must not be a bool")
            if not isinstance(amount, int):
                raise TypeError("amount must be an integer")
            key = ("amount", account, amount)
        else:
            if not isinstance(reversal_of, str):
                raise TypeError("reversal_of must be a string")
            key = ("reversal", account, reversal_of)

        if event_id in seen:
            if seen[event_id] != key:
                raise ValueError(f"conflicting duplicate event id: {event_id!r}")
            continue

        if has_amount:
            new_balance = balances.get(account, 0) + amount
            if new_balance < 0:
                raise ValueError("resulting balance must not be negative")
            seen[event_id] = key
            ordinary[event_id] = (account, amount)
            balances[account] = new_balance
            applied += 1
        else:
            if reversal_of not in ordinary:
                raise ValueError(
                    "reversal references unknown or non-ordinary event: "
                    f"{reversal_of!r}"
                )
            target_account, target_amount = ordinary[reversal_of]
            if target_account != account:
                raise ValueError(
                    "reversal must be on the same account as the original event"
                )
            if reversal_of in reversed_ids:
                raise ValueError(f"event already reversed: {reversal_of!r}")
            new_balance = balances.get(account, 0) - target_amount
            if new_balance < 0:
                raise ValueError("resulting balance must not be negative")
            seen[event_id] = key
            reversed_ids.add(reversal_of)
            balances[account] = new_balance
            applied += 1

    return balances, applied


def ledger(events, opening=None):
    """Return a dict mapping account -> integer balance.

    Events are applied in input order. ``opening`` balances are copied
    and used as starting balances. Each event has exactly one of
    ``amount`` or ``reversal_of``. A reversal must reference an earlier
    ordinary event in this batch on the same account and undoes its
    amount; an ordinary event can be reversed only once.

    Duplicate ids with identical data are ignored; conflicting
    duplicates raise ValueError. Bool amounts and negative resulting
    balances raise ValueError. The input is never mutated.
    """
    balances, _applied = _process(events, opening)
    return balances


def reconcile(events, opening=None):
    """Return {"balances": ledger result, "applied": N}.

    ``N`` counts unique accepted ordinary and reversal events,
    excluding duplicate IDs. An ordinary zero-amount event counts.
    Generator inputs are consumed exactly once.
    """
    balances, applied = _process(events, opening)
    return {"balances": balances, "applied": applied}
