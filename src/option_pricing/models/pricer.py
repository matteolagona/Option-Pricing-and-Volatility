from __future__ import annotations

from option_pricing.contracts import Market, Option
from option_pricing.models import black_scholes
from option_pricing.models.binomial import BinomialTree

TREE = BinomialTree(201, "leisen-reimer")


def value(market: Market, option: Option, tree: BinomialTree = TREE) -> float:
    if option.maturity <= 0:
        return float(option.payoff(market.spot))
    if option.exercise == "european":
        return black_scholes.price(market, option)
    return tree.price(market, option)


def greeks(market: Market, option: Option, tree: BinomialTree = TREE) -> dict[str, float]:
    if option.exercise == "european":
        return black_scholes.greeks(market, option)

    def shifted(ds: float = 0.0, dv: float = 0.0, dr: float = 0.0) -> float:
        bumped = market.with_(
            spot=market.spot + ds, volatility=market.volatility + dv, rate=market.rate + dr
        )
        return tree.price(bumped, option)

    node = tree.evaluate(market, option)
    ds, dv, dr = 0.01 * market.spot, 0.01, 0.0001
    up, down = shifted(dv=dv), shifted(dv=-dv)
    cross = shifted(ds, dv) - shifted(ds, -dv) - shifted(-ds, dv) + shifted(-ds, -dv)
    return {
        "delta": node.delta,
        "gamma": node.gamma,
        "vega": (up - down) / (2 * dv),
        "theta": node.theta,
        "rho": (shifted(dr=dr) - shifted(dr=-dr)) / (2 * dr),
        "vanna": cross / (4 * ds * dv),
        "volga": (up - 2 * node.price + down) / dv**2,
    }
