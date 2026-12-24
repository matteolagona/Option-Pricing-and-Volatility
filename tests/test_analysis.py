import numpy as np
import pandas as pd
import pytest

from option_pricing.analysis import comparison, convergence
from option_pricing.contracts import Option
from option_pricing.models import black_scholes as bs
from option_pricing.models.binomial import BinomialTree
from option_pricing.simulation.engine import MonteCarlo


def test_convergence_order_recovers_the_exponent():
    n = np.array([10, 100, 1000])
    errors = pd.DataFrame({"a": 3 * n**-0.5, "b": -2.0 / n}, index=n)
    np.testing.assert_allclose(convergence.convergence_order(errors), [-0.5, -1.0])
    assert convergence.convergence_order(errors["b"]) == pytest.approx(-1.0)


def test_monte_carlo_error_falls_with_the_square_root(market, option):
    estimates = convergence.repeated_estimates(market, option, "plain", [500, 8000], 3000, seed=1)
    exact = bs.price(market, option)
    rmse = convergence.rmse_table(estimates, exact)["plain"]
    assert rmse.loc[500] / rmse.loc[8000] == pytest.approx(4, rel=0.08)
    assert convergence.coverage(estimates, exact).loc[8000] == pytest.approx(0.95, abs=0.016)


def test_running_estimate_ends_at_the_full_sample(market, option):
    running = convergence.running_estimate(market, option, 5000, seed=3)
    full = MonteCarlo(5000, seed=3).price(market, option)
    assert running["estimate"].iloc[-1] == pytest.approx(full.price)
    assert running["std_error"].iloc[-1] == pytest.approx(full.std_error, rel=1e-3)


def test_discretisation_orders(market):
    errors = convergence.discretisation_errors(market, Option(100, 1.0, "call"), [4, 8, 16, 32], 50_000, seed=2)
    orders = convergence.convergence_order(errors["strong"])
    assert orders["euler"] == pytest.approx(-0.5, abs=0.08)
    assert orders["milstein"] == pytest.approx(-1.0, abs=0.08)


def test_tables_are_consistent(market):
    options = [Option(k, 1.0, kind) for kind in ("call", "put") for k in (90, 110)]
    table = comparison.three_methods(market, options, BinomialTree(501, "leisen-reimer"), MonteCarlo(100_000))
    np.testing.assert_allclose(table["Binomial"], table["Black-Scholes"], atol=1e-3)
    assert ((table["Monte Carlo"] - table["Black-Scholes"]).abs() < 4 * table["std_error"]).all()
    premium = comparison.early_exercise_premium(market, np.array([90.0, 110.0]), 1.0, "put", BinomialTree(200))
    assert (premium["premium"] > 0).all()
    assert premium["premium"].is_monotonic_increasing
