from __future__ import annotations

import numpy as np
from scipy.stats import norm

from option_pricing.contracts import Market, Option

GREEKS = ("delta", "gamma", "vega", "theta", "rho", "vanna", "volga")


def _d1_d2(market: Market, option: Option):
    std = np.asarray(market.volatility * np.sqrt(option.maturity), dtype=float)
    log_forward = np.log(market.spot / option.strike) + market.carry * option.maturity
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = log_forward / std + 0.5 * std
    limit = np.where(log_forward > 0, np.inf, np.where(log_forward < 0, -np.inf, 0.0))
    d1 = np.where(std > 0, d1, limit)
    return d1, d1 - std, std


def _discounts(market: Market, option: Option):
    return np.exp(-market.dividend * option.maturity), np.exp(-market.rate * option.maturity)


def _result(values):
    return float(values) if np.ndim(values) == 0 else values


def _european_only(option: Option) -> None:
    if option.exercise != "european":
        raise ValueError("The Black-Scholes formula is only valid for European options.")


def price(market: Market, option: Option) -> float | np.ndarray:
    _european_only(option)
    d1, d2, _ = _d1_d2(market, option)
    dq, dr = _discounts(market, option)
    sign = option.sign
    return _result(sign * (market.spot * dq * norm.cdf(sign * d1) - option.strike * dr * norm.cdf(sign * d2)))


def exercise_probability(market: Market, option: Option) -> float | np.ndarray:
    _, d2, _ = _d1_d2(market, option)
    return _result(norm.cdf(option.sign * d2))


def greeks(market: Market, option: Option) -> dict[str, float | np.ndarray]:
    _european_only(option)
    d1, d2, std = _d1_d2(market, option)
    dq, dr = _discounts(market, option)
    s, k, t = market.spot, option.strike, option.maturity
    r, q, vol, sign = market.rate, market.dividend, market.volatility, option.sign
    density = norm.pdf(d1)

    with np.errstate(divide="ignore", invalid="ignore"):
        gamma = np.where(std > 0, dq * density / (s * std), 0.0)
        vega = np.where(std > 0, s * dq * density * np.sqrt(t), 0.0)
        decay = np.where(std > 0, s * dq * density * vol / (2.0 * np.sqrt(t)), 0.0)
        vanna = np.where(std > 0, -dq * density * d2 / vol, 0.0)
        volga = np.where(std > 0, vega * d1 * d2 / vol, 0.0)
    theta = -decay + sign * (q * s * dq * norm.cdf(sign * d1) - r * k * dr * norm.cdf(sign * d2))
    theta = np.where(np.asarray(t) > 0, theta, 0.0)

    values = {
        "delta": sign * dq * norm.cdf(sign * d1),
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": sign * k * t * dr * norm.cdf(sign * d2),
        "vanna": vanna,
        "volga": volga,
    }
    return {name: _result(np.asarray(value)) for name, value in values.items()}


def geometric_asian_price(market: Market, option: Option, fixings: int) -> float:
    t, m, vol = option.maturity, fixings, market.volatility
    variance = vol**2 * t * (m + 1) * (2 * m + 1) / (6 * m**2)
    mean = np.log(market.spot) + (market.carry - 0.5 * vol**2) * t * (m + 1) / (2 * m)
    d2 = (mean - np.log(option.strike)) / np.sqrt(variance)
    d1 = d2 + np.sqrt(variance)
    sign = option.sign
    undiscounted = np.exp(mean + 0.5 * variance) * norm.cdf(sign * d1) - option.strike * norm.cdf(sign * d2)
    return float(sign * np.exp(-market.rate * t) * undiscounted)
