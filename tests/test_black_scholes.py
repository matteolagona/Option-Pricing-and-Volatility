import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from option_pricing.contracts import Market, Option
from option_pricing.models import black_scholes as bs
from option_pricing.models.implied_volatility import implied_volatility


def test_textbook_values():
    # Hull, Options, Futures, and Other Derivatives, example 15.6
    market = Market(42, 0.10, 0.20)
    assert bs.price(market, Option(40, 0.5, "call")) == pytest.approx(4.76, abs=0.005)
    assert bs.price(market, Option(40, 0.5, "put")) == pytest.approx(0.81, abs=0.005)


def test_put_call_parity(market):
    strikes = np.linspace(50, 200, 31)
    call, put = (bs.price(market, Option(strikes, 0.75, kind)) for kind in ("call", "put"))
    forward = 100 * np.exp(-0.01 * 0.75) - strikes * np.exp(-0.04 * 0.75)
    np.testing.assert_allclose(call - put, forward, atol=1e-12)


def test_price_is_the_discounted_expected_payoff(market, option):
    def integrand(z):
        terminal = 100 * np.exp((0.03 - 0.02) * 0.75 + 0.2 * np.sqrt(0.75) * z)
        return option.payoff(terminal) * norm.pdf(z)

    kink = (np.log(1.05) - 0.01 * 0.75) / (0.2 * np.sqrt(0.75))
    expected = np.exp(-0.04 * 0.75) * (quad(integrand, -10, kink)[0] + quad(integrand, kink, 10)[0])
    assert bs.price(market, option) == pytest.approx(expected, abs=1e-8)


def test_greeks_match_numerical_derivatives(market, option):
    def value(ds=0.0, dv=0.0, dr=0.0, dt=0.0):
        shifted = Market(100 + ds, 0.04 + dr, 0.2 + dv, 0.01)
        return bs.price(shifted, option.with_(maturity=option.maturity - dt))

    h, e = 1e-2, 1e-4
    expected = {
        "delta": (value(ds=h) - value(ds=-h)) / (2 * h),
        "gamma": (value(ds=h) - 2 * value() + value(ds=-h)) / h**2,
        "vega": (value(dv=e) - value(dv=-e)) / (2 * e),
        "theta": (value(dt=e) - value(dt=-e)) / (2 * e),
        "rho": (value(dr=e) - value(dr=-e)) / (2 * e),
        "vanna": (value(h, e) - value(h, -e) - value(-h, e) + value(-h, -e)) / (4 * h * e),
        "volga": (value(dv=e) - 2 * value() + value(dv=-e)) / e**2,
    }
    greeks = bs.greeks(market, option)
    assert set(greeks) == set(expected)
    for name, target in expected.items():
        assert greeks[name] == pytest.approx(target, rel=1e-4, abs=1e-5), name


def test_greeks_satisfy_the_black_scholes_equation(market, option):
    g = bs.greeks(market, option)
    left = g["theta"] + 0.03 * 100 * g["delta"] + 0.5 * 0.2**2 * 100**2 * g["gamma"]
    assert left == pytest.approx(0.04 * bs.price(market, option))


def test_limits_without_time_or_volatility(market):
    for spot, call, delta in ((120.0, 20.0, 1.0), (80.0, 0.0, 0.0)):
        expired = Option(100, 0.0, "call")
        assert bs.price(market.with_(spot=spot), expired) == pytest.approx(call)
        greeks = bs.greeks(market.with_(spot=spot), expired)
        assert greeks["delta"] == delta
        assert greeks["gamma"] == greeks["vega"] == greeks["theta"] == 0.0
    certain = bs.price(market.with_(volatility=0.0), Option(90, 1.0, "call"))
    assert certain == pytest.approx(100 * np.exp(-0.01) - 90 * np.exp(-0.04))


def test_arrays_match_the_single_prices(market):
    spots = np.array([80.0, 100.0, 125.0])
    together = bs.greeks(market.with_(spot=spots), Option(100, 1.0, "put"))
    for i, spot in enumerate(spots):
        alone = bs.greeks(market.with_(spot=float(spot)), Option(100, 1.0, "put"))
        for name, value in alone.items():
            assert together[name][i] == pytest.approx(value)


@pytest.mark.parametrize("vol", [0.05, 0.2, 0.9])
@pytest.mark.parametrize("strike", [70.0, 100.0, 140.0])
def test_implied_volatility_inverts_the_price(market, vol, strike):
    contract = Option(strike, 1.0, "call" if strike > 100 else "put")
    target = bs.price(market.with_(volatility=vol), contract)
    if target > 1e-6:
        assert implied_volatility(target, market, contract, tolerance=1e-13) == pytest.approx(vol, abs=1e-5)


def test_invalid_inputs(market):
    with pytest.raises(ValueError):
        Option(100, 1.0, "straddle")
    with pytest.raises(ValueError):
        Market(-1, 0.0, 0.2)
    with pytest.raises(ValueError):
        bs.price(market, Option(100, 1.0, "put", "american"))
    with pytest.raises(ValueError):
        implied_volatility(150.0, market, Option(100, 1.0, "call"))
