from __future__ import annotations

import numpy as np

from option_pricing.contracts import Market, Option
from option_pricing.simulation.engine import MCResult, _summary
from option_pricing.simulation.paths import terminal_prices


def _setup(market: Market, option: Option, n_paths: int, seed):
    z = np.random.default_rng(seed).standard_normal(n_paths)
    terminal = terminal_prices(market, option.maturity, z)
    return z, terminal, np.exp(-market.rate * option.maturity)


def pathwise(market: Market, option: Option, n_paths: int, seed=0) -> dict[str, MCResult]:
    z, terminal, discount = _setup(market, option, n_paths, seed)
    s, vol, t = market.spot, market.volatility, option.maturity
    exercised = discount * option.sign * (option.sign * (terminal - option.strike) > 0)
    samples = {
        "delta": exercised * terminal / s,
        # Given the kink in the payoff the second derivative is taken on the density
        "gamma": exercised * option.strike * z / (s**2 * vol * np.sqrt(t)),
        "vega": exercised * terminal * (np.sqrt(t) * z - vol * t),
        "rho": exercised * option.strike * t,
    }
    return {name: _summary(values, n_paths) for name, values in samples.items()}


def likelihood_ratio(market: Market, option: Option, n_paths: int, seed=0) -> dict[str, MCResult]:
    z, terminal, discount = _setup(market, option, n_paths, seed)
    s, vol, t = market.spot, market.volatility, option.maturity
    std = vol * np.sqrt(t)
    payoff = discount * option.payoff(terminal)
    samples = {
        "delta": payoff * z / (s * std),
        "gamma": payoff * (z**2 - 1.0 - std * z) / (s**2 * std**2),
        "vega": payoff * ((z**2 - 1.0) / vol - np.sqrt(t) * z),
        "rho": payoff * (z * np.sqrt(t) / vol - t),
    }
    return {name: _summary(values, n_paths) for name, values in samples.items()}


def finite_difference(
    market: Market, option: Option, n_paths: int, seed=0, common: bool = True, relative_bump: float = 0.01
) -> dict[str, MCResult]:
    draws = np.random.default_rng(seed).standard_normal((1 if common else 3, n_paths))

    def payoff(z, **changes):
        bumped = market.with_(**changes)
        return np.exp(-bumped.rate * option.maturity) * option.payoff(terminal_prices(bumped, option.maturity, z))

    def differences(name: str, bump: float):
        base = getattr(market, name)
        up, down = payoff(draws[0], **{name: base + bump}), payoff(draws[-1], **{name: base - bump})
        middle = payoff(draws[len(draws) // 2])
        return (up - down) / (2 * bump), (up - 2 * middle + down) / bump**2

    delta, gamma = differences("spot", relative_bump * market.spot)
    vega, _ = differences("volatility", 0.01)
    rho, _ = differences("rate", 0.001)
    samples = {"delta": delta, "gamma": gamma, "vega": vega, "rho": rho}
    return {name: _summary(values, n_paths) for name, values in samples.items()}
