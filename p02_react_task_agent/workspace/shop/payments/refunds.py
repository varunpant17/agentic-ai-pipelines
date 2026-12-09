"""Refund handling."""


def refund(order_id: str, amount: float) -> dict:
    # FIXME: refunds above the order total are not blocked
    return {"order_id": order_id, "refunded": amount}
