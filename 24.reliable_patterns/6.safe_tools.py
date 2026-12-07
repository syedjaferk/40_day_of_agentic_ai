"""PATTERN 6: a safe tool. Most agent accidents happen inside tools, so the tool protects itself. No model needed."""

APPROVAL_LIMIT = 5000    # a refund above this needs a human
DAILY_LIMIT = 10000      # a hard cap per day, whoever asks

already_done = {}        # idempotency key -> the result of the first call
spent_today = 0


def refund(order_id, amount, idempotency_key, dry_run=False, approved=False):
    global spent_today

    # 1. the same request again? Return the FIRST result. Do not refund twice.
    if idempotency_key in already_done:
        return f"(repeat ignored) {already_done[idempotency_key]}"

    # 2. check the arguments
    if not order_id.isdigit():
        return f"REFUSED: order_id must be digits, got {order_id!r}"
    if not 0 < amount <= DAILY_LIMIT:
        return f"REFUSED: amount must be between 1 and {DAILY_LIMIT}, got {amount}"

    # 3. the hard daily limit, in code
    if spent_today + amount > DAILY_LIMIT:
        return f"REFUSED: daily limit {DAILY_LIMIT} would be exceeded (already {spent_today})"

    # 4. big amounts need a human
    if amount > APPROVAL_LIMIT and not approved:
        return f"NEEDS APPROVAL: refund of {amount} is above {APPROVAL_LIMIT}. Ask a human, then call again with approved=True."

    # 5. dry run: show what would happen, change nothing
    if dry_run:
        return f"DRY RUN: would refund {amount} for order {order_id}. Nothing was changed."

    # 6. do it, and remember it
    spent_today += amount
    result = f"refunded {amount} for order {order_id}"
    already_done[idempotency_key] = result
    return result


calls = [
    ("dry run first",               dict(idempotency_key="r1", order_id="8812", amount=3000, dry_run=True)),
    ("the real call",               dict(idempotency_key="r1", order_id="8812", amount=3000)),
    ("the SAME call again (retry)", dict(idempotency_key="r1", order_id="8812", amount=3000)),
    ("bad argument",                dict(idempotency_key="r2", order_id="88x2", amount=100)),
    ("negative amount",             dict(idempotency_key="r3", order_id="8812", amount=-50)),
    ("big refund, no approval",     dict(idempotency_key="r4", order_id="7001", amount=6000)),
    ("big refund, approved",        dict(idempotency_key="r4", order_id="7001", amount=6000, approved=True)),
    ("would pass the daily limit",  dict(idempotency_key="r5", order_id="7002", amount=2000)),
]
for label, args in calls:
    print(f"{label:<30} -> {refund(**args)}")
print("total refunded today:", spent_today)
