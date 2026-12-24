from __future__ import annotations

from typing import Callable

from option_pricing.contracts import Market, Option
from option_pricing.models import black_scholes

BOUNDS = (1e-3, 5.0)


def implied_volatility(
    target: float,
    market: Market,
    option: Option,
    pricer: Callable[[Market, Option], float] = black_scholes.price,
    tolerance: float = 1e-10,
    bounds: tuple[float, float] = BOUNDS,
    max_iterations: int = 200,
) -> float:
    def error(vol: float) -> float:
        return pricer(market.with_(volatility=vol), option) - target

    low, high = bounds
    if error(low) > 0 or error(high) < 0:
        raise ValueError("The price is outside of the no-arbitrage bounds.")

    vol = 0.2
    for _ in range(max_iterations):
        value = error(vol)
        if value > 0:
            high = vol
        else:
            low = vol
        if abs(value) < tolerance * max(target, 1.0) or high - low < 1e-12:
            return vol
        bump = 1e-4 * vol
        slope = (error(vol + bump) - value) / bump
        candidate = vol - value / slope if slope > 0 else low
        vol = candidate if low < candidate < high else 0.5 * (low + high)
    raise RuntimeError("The implied volatility did not converge.")
