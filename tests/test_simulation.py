import numpy as np
import pytest

from option_pricing.contracts import Option
from option_pricing.models import black_scholes as bs
from option_pricing.simulation import greeks as mc
from option_pricing.simulation.engine import METHODS, MonteCarlo
from option_pricing.simulation.paths import draw_normals, gbm_paths, terminal_prices

N = 2**18


def test_exact_paths_have_the_lognormal_moments(market):
    paths = gbm_paths(market, 2.0, draw_normals(N, 8, np.random.default_rng(0)))
    log_returns = np.log(paths[:, -1] / 100)
    assert paths.shape == (N, 9)
    assert (paths[:, 0] == 100).all()
    assert log_returns.mean() == pytest.approx(2 * (0.03 - 0.02), abs=4 * 0.2 * np.sqrt(2 / N))
    assert log_returns.std() == pytest.approx(0.2 * np.sqrt(2), rel=0.01)
    increments = np.diff(np.log(paths), axis=1)
    assert np.corrcoef(increments[:, 2], increments[:, 3])[0, 1] == pytest.approx(0, abs=0.01)


def test_discounted_price_is_a_martingale(market):
    paths = gbm_paths(market, 1.0, draw_normals(N, 4, np.random.default_rng(1)))
    times = np.linspace(0, 1, 5)
    discounted = paths * np.exp(-0.03 * times)
    errors = discounted.std(axis=0) / np.sqrt(N)
    assert (np.abs(discounted.mean(axis=0) - 100) <= 4 * errors + 1e-9).all()


def test_schemes_match_an_explicit_loop(market):
    z = np.random.default_rng(2).standard_normal((1, 5))
    dt = 0.2
    for scheme, correction in (("euler", 0.0), ("milstein", 1.0)):
        s = 100.0
        for value in z[0]:
            dw = np.sqrt(dt) * value
            s += 0.03 * s * dt + 0.2 * s * dw + correction * 0.5 * 0.2**2 * s * (dw**2 - dt)
        assert gbm_paths(market, 1.0, z, scheme)[0, -1] == pytest.approx(s)


def test_exact_scheme_does_not_depend_on_the_steps(market):
    z = np.random.default_rng(3).standard_normal((100, 16))
    direct = terminal_prices(market, 1.0, z.sum(axis=1) / 4)
    np.testing.assert_allclose(gbm_paths(market, 1.0, z)[:, -1], direct)


@pytest.mark.parametrize("method", METHODS)
def test_price_converges_to_the_formula(market, option, method):
    result = MonteCarlo(N, method, seed=4).price(market, option)
    assert result.n_paths == N
    assert abs(result.price - bs.price(market, option)) < 4 * result.std_error


def test_variance_reduction_lowers_the_error(market, option):
    errors = {method: MonteCarlo(N, method, seed=5).price(market, option).std_error for method in METHODS}
    assert max(errors["antithetic"], errors["control"]) < errors["plain"]
    assert errors["sobol"] < 0.1 * errors["plain"]


@pytest.mark.parametrize("method", ["plain", "antithetic", "control"])
def test_standard_error_is_the_dispersion_of_the_estimates(market, option, method):
    results = [MonteCarlo(4000, method, seed=[6, i]).price(market, option) for i in range(400)]
    observed = np.std([r.price for r in results], ddof=1)
    assert np.mean([r.std_error for r in results]) == pytest.approx(observed, rel=0.12)


def test_seed_makes_the_price_reproducible(market, option):
    a, b, c = (MonteCarlo(1000, seed=s).price(market, option).price for s in (1, 1, 2))
    assert a == b != c


def test_real_world_drift_needs_the_change_of_measure(market, option):
    exact, engine = bs.price(market, option), MonteCarlo(N, seed=7)
    weighted = engine.price_with_drift(market, option, 0.12)
    naive = engine.price_with_drift(market, option, 0.12, reweight=False)
    assert abs(weighted.price - exact) < 4 * weighted.std_error
    assert abs(naive.price - exact) > 20 * naive.std_error


def test_geometric_asian_formula(market, option):
    paths = gbm_paths(market, 0.75, draw_normals(N, 6, np.random.default_rng(8)))[:, 1:]
    payoff = np.exp(-0.04 * 0.75) * option.payoff(np.exp(np.log(paths).mean(axis=1)))
    exact = bs.geometric_asian_price(market, option, 6)
    assert abs(payoff.mean() - exact) < 4 * payoff.std() / np.sqrt(N)
    assert bs.geometric_asian_price(market, option, 1) == pytest.approx(bs.price(market, option))


def test_asian_option_estimators_agree(market, option):
    plain = MonteCarlo(N, "plain", seed=9).price_asian(market, option, 12)
    control = MonteCarlo(N, "control", seed=10).price_asian(market, option, 12)
    assert abs(plain.price - control.price) < 4 * np.hypot(plain.std_error, control.std_error)
    assert control.std_error < 0.1 * plain.std_error
    assert control.price < bs.price(market, option)


@pytest.mark.parametrize("estimator", [mc.pathwise, mc.likelihood_ratio, mc.finite_difference])
def test_simulated_greeks(market, option, estimator):
    exact = bs.greeks(market, option)
    for name, result in estimator(market, option, N, seed=11).items():
        assert abs(result.price - exact[name]) < 4 * result.std_error + 2e-3 * abs(exact[name]), name


def test_common_draws_reduce_the_error(market, option):
    common = mc.finite_difference(market, option, N, seed=12)
    separate = mc.finite_difference(market, option, N, seed=12, common=False)
    assert common["delta"].std_error < 0.1 * separate["delta"].std_error


def test_invalid_simulations(market, option):
    with pytest.raises(ValueError):
        MonteCarlo(1000, "sobol", replicates=16).price(market, option)
    with pytest.raises(ValueError):
        MonteCarlo(1001, "antithetic").price(market, option)
    with pytest.raises(ValueError):
        MonteCarlo(1000).price(market, option.with_(exercise="american"))
