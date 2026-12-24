from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from option_pricing.contracts import Market, Option


@dataclass(frozen=True)
class TreeResult:
    price: float
    delta: float
    gamma: float
    theta: float
    boundary: np.ndarray | None = field(default=None, repr=False)


def _peizer_pratt(z: float, n: int) -> float:
    shape = (z / (n + 1.0 / 3.0 + 0.1 / (n + 1.0))) ** 2 * (n + 1.0 / 6.0)
    return 0.5 + np.sign(z) * 0.5 * np.sqrt(1.0 - np.exp(-shape))


class BinomialTree:
    def __init__(self, steps: int = 501, scheme: str = "crr"):
        if scheme not in ("crr", "leisen-reimer"):
            raise ValueError("scheme must be 'crr' or 'leisen-reimer'")
        if steps < 1:
            raise ValueError("At least one step is needed.")
        if scheme == "leisen-reimer" and steps % 2 == 0:
            raise ValueError("The Leisen-Reimer tree needs an odd number of steps.")
        self.steps = steps
        self.scheme = scheme

    def parameters(self, market: Market, option: Option) -> tuple[float, float, float]:
        dt = option.maturity / self.steps
        growth = np.exp(market.carry * dt)
        if self.scheme == "crr":
            up = np.exp(market.volatility * np.sqrt(dt))
            down = 1.0 / up
            probability = (growth - down) / (up - down)
        else:
            std = market.volatility * np.sqrt(option.maturity)
            d1 = (np.log(market.spot / option.strike) + market.carry * option.maturity) / std + 0.5 * std
            probability = _peizer_pratt(d1 - std, self.steps)
            stock_probability = _peizer_pratt(d1, self.steps)
            up = growth * stock_probability / probability
            down = growth * (1.0 - stock_probability) / (1.0 - probability)
        if not 0.0 < probability < 1.0:
            raise ValueError("The probability is outside of (0, 1), more steps are needed.")
        return up, down, probability

    def evaluate(self, market: Market, option: Option, boundary: bool = False) -> TreeResult:
        if option.maturity <= 0 or market.volatility <= 0:
            raise ValueError("The tree needs a positive maturity and volatility.")
        n = self.steps
        up, down, p = self.parameters(market, option)
        discount = np.exp(-market.rate * option.maturity / n)
        american = option.exercise == "american"
        limits = np.full(n + 1, np.nan)

        ups = np.arange(n + 1)
        prices = market.spot * np.exp(ups * np.log(up) + (n - ups) * np.log(down))
        values = option.payoff(prices)
        limits[n] = option.strike
        nodes, exercised_now = {n: (prices, values)}, False
        for step in range(n - 1, -1, -1):
            values = discount * (p * values[1:] + (1.0 - p) * values[:-1])
            prices = prices[:-1] / down
            if american:
                intrinsic = option.payoff(prices)
                exercised = (intrinsic > values) & (intrinsic > 0)
                values = np.maximum(values, intrinsic)
                if boundary and exercised.any():
                    limits[step] = prices[exercised].max() if option.kind == "put" else prices[exercised].min()
                exercised_now = step == 0 and bool(exercised[0])
            if step in (1, 2):
                nodes[step] = (prices, values)

        value = float(values[0])
        s1, v1 = nodes[1]
        delta = float((v1[1] - v1[0]) / (s1[1] - s1[0]))
        if n < 2:
            return TreeResult(value, delta, np.nan, np.nan, limits if boundary else None)
        s2, v2 = nodes[2]
        slope_up = (v2[2] - v2[1]) / (s2[2] - s2[1])
        slope_down = (v2[1] - v2[0]) / (s2[1] - s2[0])
        gamma = float((slope_up - slope_down) / (0.5 * (s2[2] - s2[0])))
        theta = 0.0 if exercised_now else self._theta(market, value, delta, gamma)
        return TreeResult(value, delta, gamma, theta, limits if boundary else None)

    def price(self, market: Market, option: Option) -> float:
        return self.evaluate(market, option).price

    @staticmethod
    def _theta(market: Market, value: float, delta: float, gamma: float) -> float:
        s, vol = market.spot, market.volatility
        return float(market.rate * value - market.carry * s * delta - 0.5 * vol**2 * s**2 * gamma)
