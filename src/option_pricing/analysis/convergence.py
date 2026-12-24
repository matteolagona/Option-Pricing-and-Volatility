from __future__ import annotations

import time

import numpy as np
import pandas as pd

from option_pricing.contracts import Market, Option
from option_pricing.models import black_scholes
from option_pricing.models.binomial import BinomialTree
from option_pricing.simulation.engine import MonteCarlo
from option_pricing.simulation.paths import gbm_paths, terminal_prices


def tree_errors(market: Market, option: Option, steps: list[int], scheme: str, exact: float | None = None) -> pd.Series:
    exact = black_scholes.price(market, option) if exact is None else exact
    errors = [BinomialTree(n, scheme).price(market, option) - exact for n in steps]
    return pd.Series(errors, index=pd.Index(steps, name="steps"), name=scheme)


def running_estimate(market: Market, option: Option, n_paths: int, seed: int) -> pd.DataFrame:
    z = np.random.default_rng(seed).standard_normal(n_paths)
    samples = np.exp(-market.rate * option.maturity) * option.payoff(terminal_prices(market, option.maturity, z))
    n = np.arange(1, n_paths + 1)
    mean = np.cumsum(samples) / n
    variance = np.maximum(np.cumsum(samples**2) / n - mean**2, 0.0)
    return pd.DataFrame({"estimate": mean, "std_error": np.sqrt(variance / n)}, index=pd.Index(n, name="paths"))


def repeated_estimates(
    market: Market, option: Option, method: str, paths: list[int], repetitions: int, seed: int
) -> pd.DataFrame:
    rows = []
    for n in paths:
        for i in range(repetitions):
            result = MonteCarlo(n, method, seed=[seed, n, i]).price(market, option)
            rows.append({"method": method, "paths": n, "price": result.price, "std_error": result.std_error})
    return pd.DataFrame(rows)


def rmse_table(estimates: pd.DataFrame, exact: float) -> pd.DataFrame:
    squared = (estimates["price"] - exact) ** 2
    return np.sqrt(squared.groupby([estimates["paths"], estimates["method"]], sort=False).mean()).unstack()


def convergence_order(errors: pd.DataFrame | pd.Series) -> pd.Series | float:
    x = np.log(errors.index.to_numpy(dtype=float))
    if isinstance(errors, pd.Series):
        return float(np.polyfit(x, np.log(np.abs(errors.to_numpy())), 1)[0])
    return errors.apply(lambda column: np.polyfit(x, np.log(np.abs(column.to_numpy())), 1)[0])


def coverage(estimates: pd.DataFrame, exact: float, z: float = 1.959964) -> pd.Series:
    inside = (estimates["price"] - exact).abs() <= z * estimates["std_error"]
    return inside.groupby(estimates["paths"]).mean()


def efficiency_table(price, methods: list[str], n_paths: int, seed: int, repeats: int = 5) -> pd.DataFrame:
    rows = {}
    for method in methods:
        engine = MonteCarlo(n_paths, method, seed=seed)
        durations = []
        for _ in range(repeats):
            start = time.perf_counter()
            result = price(engine)
            durations.append(time.perf_counter() - start)
        rows[method] = {
            "price": result.price, "std_error": result.std_error,
            "variance": result.std_error**2 * result.n_paths, "seconds": min(durations),
        }
    table = pd.DataFrame(rows).T
    plain = table.loc["plain"]
    table["variance_ratio"] = plain["variance"] / table["variance"]
    table["efficiency"] = table["variance_ratio"] * plain["seconds"] / table["seconds"]
    return table.drop(columns="variance")


def discretisation_errors(
    market: Market, option: Option, steps: list[int], n_paths: int, seed: int, batches: int = 1
) -> pd.DataFrame:
    finest, size = max(steps), n_paths // batches
    if any(finest % n for n in steps):
        raise ValueError("Every number of steps must divide the largest one.")
    rng = np.random.default_rng(seed)
    discount = np.exp(-market.rate * option.maturity)
    rows = []
    for _ in range(batches):
        fine = rng.standard_normal((size, finest))
        exact = terminal_prices(market, option.maturity, fine.sum(axis=1) / np.sqrt(finest))
        for n in steps:
            normals = fine.reshape(size, n, finest // n).sum(axis=2) / np.sqrt(finest // n)
            for scheme in ("euler", "milstein"):
                terminal = gbm_paths(market, option.maturity, normals, scheme)[:, -1]
                bias = discount * (option.payoff(terminal) - option.payoff(exact))
                rows.append({
                    "steps": n, "scheme": scheme, "strong": np.abs(terminal - exact).mean(),
                    "weak": bias.mean(), "weak_se": bias.var(ddof=1),
                })
    table = pd.DataFrame(rows).groupby(["steps", "scheme"]).mean()
    table["weak_se"] = np.sqrt(table["weak_se"] / (size * batches))
    return table.unstack()


def exercise_boundary(market: Market, option: Option, steps: int = 2000) -> pd.Series:
    limits = BinomialTree(steps).evaluate(market, option, boundary=True).boundary
    times = np.linspace(0.0, option.maturity, steps + 1)
    return pd.Series(limits, index=pd.Index(times, name="time")).dropna()
