import numpy as np
import pytest

from option_pricing.analysis.convergence import exercise_boundary
from option_pricing.contracts import Market, Option
from option_pricing.models import black_scholes as bs
from option_pricing.models import pricer
from option_pricing.models.binomial import BinomialTree

SCHEMES = [("crr", 1000), ("leisen-reimer", 501)]


def recursive_price(market, option, steps):
    up, down, p = BinomialTree(steps).parameters(market, option)
    discount = np.exp(-market.rate * option.maturity / steps)

    def node(step, spot):
        if step == steps:
            return option.payoff(spot)
        value = discount * (p * node(step + 1, spot * up) + (1 - p) * node(step + 1, spot * down))
        return max(value, option.payoff(spot)) if option.exercise == "american" else value

    return node(0, market.spot)


@pytest.mark.parametrize("exercise", ["european", "american"])
def test_vectorised_tree_matches_the_recursion(market, option, exercise):
    contract = option.with_(exercise=exercise)
    assert BinomialTree(12).price(market, contract) == pytest.approx(recursive_price(market, contract, 12))


def test_textbook_american_put():
    # Hull, example 21.1, five steps
    result = BinomialTree(5).evaluate(Market(50, 0.10, 0.40), Option(50, 5 / 12, "put", "american"))
    assert result.price == pytest.approx(4.49, abs=0.01)
    assert result.delta == pytest.approx(-0.41, abs=0.01)
    assert result.gamma == pytest.approx(0.034, abs=0.002)


@pytest.mark.parametrize("scheme, steps", SCHEMES)
def test_european_tree_converges_to_the_formula(market, option, scheme, steps):
    result, exact = BinomialTree(steps, scheme).evaluate(market, option), bs.greeks(market, option)
    assert result.price == pytest.approx(bs.price(market, option), abs=5e-3)
    for name in ("delta", "gamma", "theta"):
        assert getattr(result, name) == pytest.approx(exact[name], rel=5e-3), name


def test_leisen_reimer_is_second_order(market, option):
    exact = bs.price(market, option)
    errors = [abs(BinomialTree(n, "leisen-reimer").price(market, option) - exact) for n in (51, 101, 201)]
    assert errors[0] / errors[1] == pytest.approx(4, rel=0.1)
    assert errors[1] / errors[2] == pytest.approx(4, rel=0.1)


def test_probabilities_match_the_forward(market, option):
    for scheme, steps in SCHEMES:
        up, down, p = BinomialTree(steps, scheme).parameters(market, option)
        assert p * up + (1 - p) * down == pytest.approx(np.exp(0.03 * option.maturity / steps))


def test_american_call_without_dividends_is_european():
    market, call = Market(100, 0.05, 0.3), Option(95, 1.0, "call")
    tree = BinomialTree(500)
    assert tree.price(market, call.with_(exercise="american")) == pytest.approx(tree.price(market, call))


def test_american_put_is_worth_more_and_at_least_the_payoff(market):
    tree = BinomialTree(500)
    for strike in (80, 100, 120, 160):
        put = Option(strike, 1.0, "put")
        american = tree.price(market, put.with_(exercise="american"))
        assert american > tree.price(market, put)
        assert american >= put.payoff(100.0) - 1e-9


def test_theta_is_zero_when_the_option_is_exercised_today(market):
    result = BinomialTree(200).evaluate(market, Option(180, 1.0, "put", "american"))
    assert (result.price, result.delta, result.theta) == (pytest.approx(80), pytest.approx(-1), 0.0)


def test_exercise_boundary_of_the_put_rises_to_the_limit(market):
    boundary = exercise_boundary(market, Option(100, 1.0, "put", "american"), 500)
    assert boundary.iloc[-1] == 100
    assert boundary.iloc[:-1].max() < 100
    smooth = boundary.iloc[:-1].rolling(20).mean().dropna()
    assert smooth.iloc[-1] > smooth.iloc[0]


@pytest.mark.parametrize("exercise", ["european", "american"])
def test_quantlib_agrees(market, option, exercise):
    ql = pytest.importorskip("QuantLib")
    today = ql.Date(22, 12, 2026)
    ql.Settings.instance().evaluationDate = today
    days = 270
    count = ql.Actual365Fixed()

    def flat(rate):
        return ql.YieldTermStructureHandle(ql.FlatForward(today, rate, count))

    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(100.0)), flat(0.01), flat(0.04),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), 0.2, count)),
    )
    kind = ql.Option.Call if option.kind == "call" else ql.Option.Put
    style = ql.EuropeanExercise(today + days) if exercise == "european" else ql.AmericanExercise(today, today + days)
    reference = ql.VanillaOption(ql.PlainVanillaPayoff(kind, 105.0), style)
    contract = Option(105.0, days / 365, option.kind, exercise)
    if exercise == "european":
        reference.setPricingEngine(ql.AnalyticEuropeanEngine(process))
        assert bs.price(market, contract) == pytest.approx(reference.NPV(), abs=1e-10)
        assert bs.greeks(market, contract)["vega"] == pytest.approx(reference.vega(), rel=1e-8)
    else:
        reference.setPricingEngine(ql.FdBlackScholesVanillaEngine(process, 1000, 1000))
        assert BinomialTree(1001).price(market, contract) == pytest.approx(reference.NPV(), abs=5e-3)


def test_dispatcher_and_bumped_greeks(market, option):
    assert pricer.value(market, option) == bs.price(market, option)
    assert pricer.value(market, option.with_(maturity=0.0, exercise="american")) == option.payoff(100.0)
    exact = bs.greeks(market, Option(105.0, 0.75, "call"))
    # Early exercise of this call has almost no value, hence the comparison with the European Greeks
    bumped = pricer.greeks(market, Option(105.0, 0.75, "call", "american"))
    for name, value in exact.items():
        assert bumped[name] == pytest.approx(value, rel=0.02, abs=0.05), name


def test_one_step_tree_by_hand():
    market, call = Market(20, 0.04, 0.3), Option(21, 0.25, "call")
    up = np.exp(0.15)
    p = (np.exp(0.01) - 1 / up) / (up - 1 / up)
    result = BinomialTree(1).evaluate(market, call)
    assert result.price == pytest.approx(np.exp(-0.01) * p * (20 * up - 21))
    assert result.delta == pytest.approx((20 * up - 21) / (20 * up - 20 / up))
    assert np.isnan(result.gamma)
    assert BinomialTree(2).price(market, call) == pytest.approx(recursive_price(market, call, 2))


def test_invalid_trees(market, option):
    with pytest.raises(ValueError):
        BinomialTree(100, "leisen-reimer")
    with pytest.raises(ValueError):
        BinomialTree(2).price(market.with_(volatility=0.001, rate=0.5), option)
