from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from option_pricing.contracts import Market, Option
from option_pricing.models.black_scholes import geometric_asian_price
from option_pricing.simulation.paths import draw_normals, gbm_paths, terminal_prices

METHODS = ("plain", "antithetic", "control", "sobol")


@dataclass(frozen=True)
class MCResult:
    price: float
    std_error: float
    n_paths: int

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        width = norm.ppf(0.5 + 0.5 * level) * self.std_error
        return self.price - width, self.price + width


def _summary(samples: np.ndarray, n_paths: int) -> MCResult:
    return MCResult(float(samples.mean()), float(samples.std(ddof=1) / np.sqrt(len(samples))), n_paths)


def control_variate(samples: np.ndarray, control: np.ndarray, expected: float) -> np.ndarray:
    covariance = np.cov(samples, control)
    beta = covariance[0, 1] / covariance[1, 1] if covariance[1, 1] > 0 else 0.0
    return samples - beta * (control - expected)


class MonteCarlo:
    def __init__(self, n_paths: int = 100_000, method: str = "plain", seed: int | list[int] = 0, replicates: int = 16):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.n_paths = n_paths
        self.method = method
        self.seed = seed
        self.replicates = replicates

    def _european_only(self, option: Option) -> None:
        if option.exercise != "european":
            raise ValueError("The simulation only covers European exercise.")

    def _estimate(self, sampler, steps: int) -> MCResult:
        rng = np.random.default_rng(self.seed)
        if self.method == "sobol":
            # Points of one sequence are not independent, hence the error comes from separate scramblings
            size = self.n_paths // self.replicates
            means = [sampler(draw_normals(size, steps, rng, "sobol"))[0].mean() for _ in range(self.replicates)]
            return _summary(np.array(means), size * self.replicates)
        draws = "antithetic" if self.method == "antithetic" else "plain"
        samples, control, expected = sampler(draw_normals(self.n_paths, steps, rng, draws))
        if self.method == "antithetic":
            half = self.n_paths // 2
            samples = 0.5 * (samples[:half] + samples[half:])
        elif self.method == "control":
            samples = control_variate(samples, control, expected)
        return _summary(samples, self.n_paths)

    def price(self, market: Market, option: Option) -> MCResult:
        self._european_only(option)
        discount = np.exp(-market.rate * option.maturity)

        def sampler(normals):
            terminal = terminal_prices(market, option.maturity, normals[:, 0])
            known = market.spot * np.exp(-market.dividend * option.maturity)
            return discount * option.payoff(terminal), discount * terminal, known

        return self._estimate(sampler, 1)

    def price_asian(self, market: Market, option: Option, fixings: int) -> MCResult:
        self._european_only(option)
        discount = np.exp(-market.rate * option.maturity)

        def sampler(normals):
            paths = gbm_paths(market, option.maturity, normals)[:, 1:]
            arithmetic = discount * option.payoff(paths.mean(axis=1))
            geometric = discount * option.payoff(np.exp(np.log(paths).mean(axis=1)))
            return arithmetic, geometric, geometric_asian_price(market, option, fixings)

        return self._estimate(sampler, fixings)

    def price_with_drift(self, market: Market, option: Option, drift: float, reweight: bool = True) -> MCResult:
        self._european_only(option)
        t, vol = option.maturity, market.volatility
        z = np.random.default_rng(self.seed).standard_normal(self.n_paths)
        samples = np.exp(-market.rate * t) * option.payoff(terminal_prices(market, t, z, drift))
        if reweight:
            theta = (drift - market.carry) / vol
            samples = samples * np.exp(-theta * np.sqrt(t) * z - 0.5 * theta**2 * t)
        return _summary(samples, self.n_paths)
