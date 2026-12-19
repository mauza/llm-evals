def ledger(events, opening=None):
    """Apply unique events in order and return the resulting account balances."""
    balances = dict(opening) if opening is not None else {}
    seen = {}

    for event in events:
        event_id = event["id"]
        account = event["account"]
        amount = event["amount"]

        if isinstance(amount, bool) or not isinstance(amount, int):
            raise ValueError("amount must be an integer number of cents")

        data = (account, amount)
        if event_id in seen:
            if seen[event_id] != data:
                raise ValueError(f"Conflicting duplicate event id: {event_id!r}")
            continue

        new_balance = balances.get(account, 0) + amount
        if new_balance < 0:
            raise ValueError(f"Negative resulting balance for account {account!r}")

        seen[event_id] = data
        balances[account] = new_balance

    return balances
