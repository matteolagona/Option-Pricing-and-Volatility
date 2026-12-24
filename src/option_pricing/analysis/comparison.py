from __future__ import annotations

import time

import numpy as np
import pandas as pd

from option_pricing.contracts import Market, Option
from option_pricing.models import black_scholes
from option_pricing.models.binomial import BinomialTree
from option_pricing.simulation import greeks as mc_greeks
from option_pricing.simulation.engine import MonteCarlo


def simulation_against_formula(market: Market, options: list[Option], engine: MonteCarlo) -> pd.DataFrame:
    rows = []
    for option in options:
        exact, result = black_scholes.price(market, option), engine.price(market, option)
        rows.append({
            "kind": option.kind, "strike": option.strike, "maturity": option.maturity,
            "Black-Scholes": exact, "Monte Carlo": result.price, "std_error": result.std_error,
            "z": (result.price - exact) / result.std_error,
        })
    return pd.DataFrame(rows).set_index(["kind", "maturity", "strike"])


def three_methods(market: Market, options: list[Option], tree: BinomialTree, engine: MonteCarlo) -> pd.DataFrame:
    rows = simulation_against_formula(market, options, engine).drop(columns="z")
    rows.insert(1, "Binomial", [tree.price(market, option) for option in options])
    return rows


def speed_and_accuracy(market: Market, option: Option, steps: list[int], paths: list[int], seed: int) -> pd.DataFrame:
    exact = black_scholes.price(market, option)
    rows = []

    def timed(method, size, function, repeats=5):
        durations = []
        for _ in range(repeats):
            start = time.perf_counter()
            error = function()
            durations.append(time.perf_counter() - start)
        rows.append({"method": method, "size": size, "error": error, "milliseconds": 1000 * min(durations)})

    for n in steps:
        timed("Binomial (CRR)", n, lambda: abs(BinomialTree(n).price(market, option) - exact))
        odd = n + 1 - n % 2
        timed("Binomial (Leisen-Reimer)", odd, lambda: abs(BinomialTree(odd, "leisen-reimer").price(market, option) - exact))
    for n in paths:
        timed("Monte Carlo (plain)", n, lambda: MonteCarlo(n, "plain", seed).price(market, option).std_error)
        timed("Monte Carlo (control)", n, lambda: MonteCarlo(n, "control", seed).price(market, option).std_error)
    return pd.DataFrame(rows).set_index(["method", "size"]).sort_index()


def simulated_greeks_table(market: Market, option: Option, n_paths: int, seed: int) -> pd.DataFrame:
    estimators = {
        "pathwise": mc_greeks.pathwise(market, option, n_paths, seed),
        "likelihood ratio": mc_greeks.likelihood_ratio(market, option, n_paths, seed),
        "bump, common draws": mc_greeks.finite_difference(market, option, n_paths, seed),
        "bump, separate draws": mc_greeks.finite_difference(market, option, n_paths, seed, common=False),
    }
    exact = black_scholes.greeks(market, option)
    columns = {("Black-Scholes", ""): {name: exact[name] for name in ("delta", "gamma", "vega", "rho")}}
    for label, results in estimators.items():
        columns[(label, "estimate")] = {name: r.price for name, r in results.items()}
        columns[(label, "std_error")] = {name: r.std_error for name, r in results.items()}
    return pd.DataFrame(columns)


def early_exercise_premium(market: Market, strikes: np.ndarray, maturity: float, kind: str, tree: BinomialTree) -> pd.DataFrame:
    rows = {}
    for strike in strikes:
        european = Option(float(strike), maturity, kind)
        american = european.with_(exercise="american")
        rows[strike] = {"european": tree.price(market, european), "american": tree.price(market, american)}
    table = pd.DataFrame(rows).T.rename_axis("strike")
    table["premium"] = table["american"] - table["european"]
    return table
