from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from option_pricing.contracts import Market, Option
from option_pricing.models import black_scholes, pricer
from option_pricing.models.implied_volatility import implied_volatility


@dataclass(frozen=True)
class Position:
    name: str
    quantity: float
    option: Option | None = None
    volatility: float = 0.0
    multiplier: float = 1.0

    @property
    def units(self) -> float:
        return self.quantity * self.multiplier


@dataclass(frozen=True)
class Scenario:
    name: str = "base"
    spot_return: float = 0.0
    volatility_change: float = 0.0
    rate_change: float = 0.0
    days: float = 0.0


@dataclass(frozen=True)
class VolatilityShock:
    reference_days: float | None = 30.0
    floor: float = 0.03

    def apply(self, volatility: float, maturity: float, change: float) -> float:
        # The shock is on the 30-day volatility, longer maturities react less
        scale = 1.0
        if self.reference_days is not None and maturity > 0:
            scale = min(1.0, np.sqrt(self.reference_days / 365.0 / maturity))
        return max(volatility + scale * change, self.floor)


@dataclass
class Portfolio:
    positions: list[Position]
    spot: float
    rate: float
    dividend: float = 0.0
    shock: VolatilityShock = field(default_factory=VolatilityShock)

    def _shifted(self, position: Position, scenario: Scenario) -> tuple[Market, Option]:
        option = position.option
        remaining = max(option.maturity - scenario.days / 365.0, 0.0)
        volatility = self.shock.apply(position.volatility, option.maturity, scenario.volatility_change)
        market = Market(
            self.spot * (1.0 + scenario.spot_return), self.rate + scenario.rate_change, volatility, self.dividend
        )
        return market, option.with_(maturity=remaining)

    def position_values(self, scenario: Scenario = Scenario()) -> pd.Series:
        values = {}
        for p in self.positions:
            unit = self.spot * (1.0 + scenario.spot_return)
            if p.option is not None:
                unit = pricer.value(*self._shifted(p, scenario))
            values[p.name] = p.units * unit
        return pd.Series(values)

    def value(self, scenario: Scenario = Scenario()) -> float:
        return float(self.position_values(scenario).sum())

    def position_pnl(self, scenario: Scenario) -> pd.Series:
        return self.position_values(scenario) - self.position_values()

    def pnl(self, scenario: Scenario) -> float:
        return float(self.position_pnl(scenario).sum())

    def position_greeks(self) -> pd.DataFrame:
        rows = {}
        for p in self.positions:
            if p.option is None:
                unit = {name: 0.0 for name in black_scholes.GREEKS} | {"delta": 1.0}
            else:
                unit = pricer.greeks(Market(self.spot, self.rate, p.volatility, self.dividend), p.option)
            rows[p.name] = {name: p.units * value for name, value in unit.items()}
        return pd.DataFrame(rows).T

    def greeks(self) -> pd.Series:
        return self.position_greeks().sum()

    def explain(self, scenario: Scenario) -> pd.Series:
        table = self.position_greeks()
        ds, dr, dt = self.spot * scenario.spot_return, scenario.rate_change, scenario.days / 365.0
        dv = pd.Series({
            p.name: 0.0 if p.option is None
            else self.shock.apply(p.volatility, p.option.maturity, scenario.volatility_change) - p.volatility
            for p in self.positions
        })
        terms = pd.Series({
            "delta": (table["delta"] * ds).sum(),
            "gamma": (0.5 * table["gamma"] * ds**2).sum(),
            "vega": (table["vega"] * dv).sum(),
            "theta": (table["theta"] * dt).sum(),
            "rho": (table["rho"] * dr).sum(),
            "vanna": (table["vanna"] * ds * dv).sum(),
            "volga": (0.5 * table["volga"] * dv**2).sum(),
        })
        full = self.pnl(scenario)
        return pd.concat([terms, pd.Series({"explained": terms.sum(), "residual": full - terms.sum(), "full": full})])

    def without(self, name: str) -> "Portfolio":
        return Portfolio([p for p in self.positions if p.name != name], self.spot, self.rate, self.dividend, self.shock)

    def with_positions(self, positions: list[Position]) -> "Portfolio":
        return Portfolio([*self.positions, *positions], self.spot, self.rate, self.dividend, self.shock)

    def delta_hedged(self, name: str = "SPY shares") -> "Portfolio":
        others = self.without(name)
        hedge = Position(name, float(-round(others.greeks()["delta"])))
        return others.with_positions([hedge])


def portfolio_from_quotes(quotes: pd.DataFrame, quantities: dict, book: dict) -> Portfolio:
    spot, rate, dividend = book["spot"], book["rate"], book["dividend"]
    positions = []
    for contract, quantity in quantities.items():
        row = quotes.loc[contract]
        option = Option(float(row["strike"]), row["days"] / 365.0, row["kind"], "american")
        mid = 0.5 * (row["bid"] + row["ask"])
        vol = implied_volatility(mid, Market(spot, rate, 0.2, dividend), option, pricer.value, 1e-8, (0.03, 3.0))
        name = f"{row['days']}d {row['strike']:g} {row['kind']}"
        positions.append(Position(name, quantity, option, vol, book["multiplier"]))
    shock = VolatilityShock(book["volatility_shock"]["reference_days"], book["volatility_shock"]["floor"])
    return Portfolio(positions, spot, rate, dividend, shock)
