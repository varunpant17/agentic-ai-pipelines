"""Shopping cart for a small online store."""


class Cart:
    def __init__(self):
        self.items = {}  # sku -> quantity

    def add(self, sku: str, quantity: int = 1) -> None:
        # TODO: reject negative quantities instead of silently accepting them
        self.items[sku] = self.items.get(sku, 0) + quantity

    def total(self, prices: dict[str, float]) -> float:
        # TODO(perf): this recomputes on every call; cache it when the cart is large
        return sum(prices[sku] * qty for sku, qty in self.items.items())
