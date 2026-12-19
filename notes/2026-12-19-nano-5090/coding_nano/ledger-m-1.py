def ledger(events):
    """Return account balances after applying each unique event once."""
    balances = {}
    seen = {}

    for event in events:
        event_id = event["id"]
        account = event["account"]
        amount = event["amount"]
        data = (account, amount)

        if event_id in seen:
            if seen[event_id] != data:
                raise ValueError(f"Conflicting duplicate event id: {event_id!r}")
            continue

        seen[event_id] = data
        balances[account] = balances.get(account, 0) + amount

    return balances
