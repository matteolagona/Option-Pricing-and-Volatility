import pytest

from option_pricing.contracts import Market, Option


@pytest.fixture
def market():
    return Market(spot=100.0, rate=0.04, volatility=0.2, dividend=0.01)


@pytest.fixture(params=["call", "put"])
def option(request):
    return Option(105.0, 0.75, request.param)
