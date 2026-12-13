"""Token prices, to turn token counts into money.

⚠ ASSUMED EXAMPLE PRICES (USD per 1 million tokens). They are in the range Google has charged for its
"flash-lite" and "flash" tiers, but prices change: check the provider's pricing page and edit this table
before you rely on the dollar numbers. The RATIO between the models matters more than the exact values:
it decides whether a cascade saves money. (On the free tier you pay nothing, but you are limited by quota,
and the big model's thinking makes it slower too.)

Output prices apply to visible output AND hidden thinking tokens (see common/llm.py: reasoning_tokens).
"""
from __future__ import annotations

PRICES_PER_MILLION: dict[str, tuple[float, float]] = {      # model -> (input, output) USD per 1M tokens
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
}


def cost_usd(model: str, input_tokens: int, billed_output_tokens: int,
             prices: dict[str, tuple[float, float]] | None = None) -> float:
    prices = PRICES_PER_MILLION if prices is None else prices
    if model not in prices:
        raise KeyError(f"no price for model '{model}': add it to p15_model_cascade/pricing.py")
    price_in, price_out = prices[model]
    return (input_tokens * price_in + billed_output_tokens * price_out) / 1_000_000
