import numpy as np
import pandas as pd
import pytest

from option_pricing.config import load_config, resolve_path
from option_pricing.contracts import Market, Option
from option_pricing.data import load_moves, load_quotes
from option_pricing.models import black_scholes as bs
from option_pricing.models import pricer
from option_pricing.scenarios.analysis import historical_scenarios, position_table, scenario_grid
from option_pricing.scenarios.portfolio import Portfolio, Position, Scenario, VolatilityShock, portfolio_from_quotes


@pytest.fixture
def portfolio():
    positions = [
        Position("put", -10, Option(95, 0.25, "put"), 0.25, 100),
        Position("call", 5, Option(110, 1.0, "call"), 0.18, 100),
        Position("shares", 40),
    ]
    return Portfolio(positions, 100.0, 0.04, 0.01)


def test_base_scenario_has_no_profit(portfolio):
    assert portfolio.pnl(Scenario()) == 0.0


def test_full_revaluation_by_hand(portfolio):
    scenario = Scenario("crash", -0.1, 0.2, -0.01, 30)
    left = 30 / 365
    put = bs.price(Market(90, 0.03, 0.25 + 0.2 * np.sqrt(left / 0.25), 0.01), Option(95, 0.25 - left, "put"))
    call = bs.price(Market(90, 0.03, 0.18 + 0.2 * np.sqrt(left), 0.01), Option(110, 1 - left, "call"))
    assert portfolio.value(scenario) == pytest.approx(-1000 * put + 500 * call + 40 * 90)


def test_volatility_shock_is_scaled_and_floored():
    shock = VolatilityShock(30, 0.03)
    assert shock.apply(0.2, 10 / 365, 0.1) == pytest.approx(0.3)
    assert shock.apply(0.2, 120 / 365, 0.1) == pytest.approx(0.25)
    assert shock.apply(0.2, 10 / 365, -0.5) == 0.03
    assert VolatilityShock(None).apply(0.2, 2.0, 0.1) == pytest.approx(0.3)


def test_taylor_expansion_is_accurate_for_small_moves(portfolio):
    small = portfolio.explain(Scenario("small", 0.002, 0.002, 0.0001, 0.2))
    large = portfolio.explain(Scenario("large", -0.25, 0.4, 0.0, 10))
    assert abs(small["residual"]) < 0.005 * abs(small["full"])
    assert abs(large["residual"]) > 0.05 * abs(large["full"])
    for table in (small, large):
        assert table["explained"] + table["residual"] == pytest.approx(table["full"])


def test_positions_sum_to_the_total(portfolio):
    scenarios = [Scenario("a", -0.1, 0.1), Scenario("b", 0.05)]
    table = position_table(portfolio, scenarios)
    assert table.loc["Total", "a"] == pytest.approx(portfolio.pnl(scenarios[0]))
    assert portfolio.greeks()["delta"] == pytest.approx(portfolio.position_greeks()["delta"].sum())


def test_expired_options_are_worth_the_payoff(portfolio):
    late = Scenario("late", -0.2, days=100)
    assert portfolio.position_values(late)["put"] == pytest.approx(-1000 * 15)


def test_grid_matches_the_single_scenarios(portfolio):
    grid = scenario_grid(portfolio, [-0.1, 0.0], [0.0, 0.2])
    assert grid.loc[0.2, -0.1] == pytest.approx(portfolio.pnl(Scenario("", -0.1, 0.2)))
    assert grid.loc[0.0, 0.0] == 0.0


def test_delta_hedge(portfolio):
    hedged = portfolio.delta_hedged("shares")
    assert abs(hedged.greeks()["delta"]) <= 0.5
    assert abs(hedged.pnl(Scenario("", 0.001))) < abs(portfolio.pnl(Scenario("", 0.001)))


def test_historical_scenarios_by_hand():
    moves = pd.DataFrame(
        {"spy": [100.0, 90.0], "vix": [20.0, 45.0], "bill_rate": [1.5, 1.0]},
        index=pd.to_datetime(["2020-01-01", "2020-01-11"]),
    )
    (s,) = historical_scenarios(moves, {"x": ["2020-01-01", "2020-01-11"]})
    assert (s.spot_return, s.volatility_change, s.rate_change, s.days) == pytest.approx((-0.1, 0.25, -0.005, 10))


def test_book_reproduces_the_quotes():
    config = load_config()["scenarios"]
    quotes = load_quotes(resolve_path(config["quotes"]))
    book = portfolio_from_quotes(quotes, config["quantities"], config["book"])
    assert {*config['quantities'], *config['protection']} == set(quotes.index)
    mids = 0.5 * (quotes["bid"] + quotes["ask"]).loc[list(config["quantities"])]
    for position, mid in zip(book.positions, mids):
        market = Market(book.spot, book.rate, position.volatility, book.dividend)
        assert pricer.value(market, position.option) == pytest.approx(mid, abs=1e-5)


def test_episodes_are_inside_the_snapshot():
    config = load_config()["scenarios"]
    moves = load_moves(resolve_path(config["history"]["snapshot"]))
    assert moves.index.is_monotonic_increasing and not moves.isna().any().any()
    assert len(historical_scenarios(moves, config["episodes"])) == len(config["episodes"])
