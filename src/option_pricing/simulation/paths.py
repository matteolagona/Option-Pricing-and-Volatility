from __future__ import annotations

import numpy as np
from scipy.stats import norm, qmc

from option_pricing.contracts import Market

SCHEMES = ("exact", "euler", "milstein")


def draw_normals(n_paths: int, steps: int, rng: np.random.Generator, method: str = "plain") -> np.ndarray:
    if method == "plain":
        return rng.standard_normal((n_paths, steps))
    if method == "antithetic":
        if n_paths % 2:
            raise ValueError("The antithetic method needs an even number of paths.")
        half = rng.standard_normal((n_paths // 2, steps))
        return np.concatenate([half, -half])
    if method == "sobol":
        power = int(np.log2(n_paths))
        if 2**power != n_paths:
            raise ValueError("The Sobol sequence needs a power of two.")
        uniforms = qmc.Sobol(steps, scramble=True, rng=rng).random_base2(power)
        return norm.ppf(np.clip(uniforms, 1e-12, 1 - 1e-12))
    raise ValueError("method must be 'plain', 'antithetic' or 'sobol'")


def gbm_paths(
    market: Market, maturity: float, normals: np.ndarray, scheme: str = "exact", drift: float | None = None
) -> np.ndarray:
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    n_paths, steps = normals.shape
    dt = maturity / steps
    mu = market.carry if drift is None else drift
    vol = market.volatility
    shocks = np.sqrt(dt) * normals
    if scheme == "exact":
        growth = np.exp((mu - 0.5 * vol**2) * dt + vol * shocks)
    else:
        growth = 1.0 + mu * dt + vol * shocks
        if scheme == "milstein":
            growth += 0.5 * vol**2 * (shocks**2 - dt)
    paths = np.empty((n_paths, steps + 1))
    paths[:, 0] = market.spot
    paths[:, 1:] = market.spot * np.cumprod(growth, axis=1)
    return paths


def terminal_prices(market: Market, maturity: float, z: np.ndarray, drift: float | None = None) -> np.ndarray:
    mu = market.carry if drift is None else drift
    vol = market.volatility
    return market.spot * np.exp((mu - 0.5 * vol**2) * maturity + vol * np.sqrt(maturity) * z)
