"""Charge a customer's card through the payment provider."""
import time


def charge(card_token: str, amount: float) -> dict:
    # TODO(security): never log the raw card token, mask it first
    print(f"charging {card_token} for {amount}")
    # TODO: add a retry with backoff when the provider times out
    time.sleep(0.1)
    return {"status": "ok", "amount": amount}
