def ledger(events, opening=None):
    """Apply unique events in order and return the resulting account balances."""
    balances = dict(opening) if opening is not None else {}
    seen = {}
    ordinary = {}
    reversed_ids = set()

    for event in events:
        event_id = event["id"]
        account = event["account"]
        has_amount = "amount" in event
        has_reversal = "reversal_of" in event

        if has_amount == has_reversal:
            raise ValueError("event must have exactly one of amount or reversal_of")

        if has_amount:
            amount = event["amount"]
            if isinstance(amount, bool) or not isinstance(amount, int):
                raise ValueError("amount must be an integer number of cents")
            data = ("amount", account, amount)
        else:
            reversal_of = event["reversal_of"]
            data = ("reversal", account, reversal_of)

        if event_id in seen:
            if seen[event_id] != data:
                raise ValueError(f"Conflicting duplicate event id: {event_id!r}")
            continue

        if has_amount:
            new_balance = balances.get(account, 0) + amount
            if new_balance < 0:
                raise ValueError(f"Negative resulting balance for account {account!r}")

            balances[account] = new_balance
            seen[event_id] = data
            ordinary[event_id] = (account, amount)
        else:
            if reversal_of not in ordinary:
                raise ValueError(
                    f"Reversal must reference an earlier ordinary event: {reversal_of!r}"
                )

            original_account, original_amount = ordinary[reversal_of]
            if original_account != account:
                raise ValueError("Reversal and original event must use the same account")
            if reversal_of in reversed_ids:
                raise ValueError(f"Ordinary event has already been reversed: {reversal_of!r}")

            new_balance = balances.get(account, 0) - original_amount
            if new_balance < 0:
                raise ValueError(f"Negative resulting balance for account {account!r}")

            balances[account] = new_balance
            seen[event_id] = data
            reversed_ids.add(reversal_of)

    return balances
