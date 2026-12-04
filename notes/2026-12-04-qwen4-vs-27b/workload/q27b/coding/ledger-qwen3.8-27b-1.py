def _get_field(event, name):
    try:
        return event[name]
    except (TypeError, KeyError):
        return getattr(event, name)


def ledger(events):
    balances = {}
    seen = {}

    for event in events:
        event_id = _get_field(event, "id")
        account = _get_field(event, "account")
        amount = _get_field(event, "amount")

        amount = int(amount)
        record = (account, amount)

        if event_id in seen:
            if seen[event_id] != record:
                raise ValueError("conflicting duplicate event id")
            continue

        seen[event_id] = record
        balances[account] = balances.get(account, 0) + amount

    return balances
