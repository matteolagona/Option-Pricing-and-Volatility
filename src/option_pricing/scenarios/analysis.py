from __future__ import annotations

import numpy as np
import pandas as pd

from option_pricing.scenarios.portfolio import Portfolio, Scenario


def scenario_grid(portfolio: Portfolio, spot_returns, volatility_changes, days: float = 0.0) -> pd.DataFrame:
    values = [
        [portfolio.pnl(Scenario("", s, v, days=days)) for s in spot_returns] for v in volatility_changes
    ]
    return pd.DataFrame(
        values, index=pd.Index(volatility_changes, name="volatility"), columns=pd.Index(spot_returns, name="spot")
    )


def historical_scenarios(moves: pd.DataFrame, episodes: dict[str, list[str]]) -> list[Scenario]:
    scenarios = []
    for name, (start, end) in episodes.items():
        first, last = moves.loc[start], moves.loc[end]
        scenarios.append(Scenario(
            name,
            spot_return=last["spy"] / first["spy"] - 1.0,
            volatility_change=(last["vix"] - first["vix"]) / 100.0,
            rate_change=(last["bill_rate"] - first["bill_rate"]) / 100.0,
            days=(pd.Timestamp(end) - pd.Timestamp(start)).days,
        ))
    return scenarios


def scenario_table(portfolio: Portfolio, scenarios: list[Scenario]) -> pd.DataFrame:
    rows = {}
    for s in scenarios:
        rows[s.name] = {
            "days": s.days, "spot (%)": 100 * s.spot_return, "volatility (points)": 100 * s.volatility_change,
            "rate (bp)": 1e4 * s.rate_change, "pnl": portfolio.pnl(s),
        }
    return pd.DataFrame(rows).T


def explain_table(portfolio: Portfolio, scenarios: list[Scenario]) -> pd.DataFrame:
    return pd.DataFrame({s.name: portfolio.explain(s) for s in scenarios}).T


def position_table(portfolio: Portfolio, scenarios: list[Scenario]) -> pd.DataFrame:
    table = pd.DataFrame({s.name: portfolio.position_pnl(s) for s in scenarios})
    table.loc["Total"] = table.sum()
    return table


def pnl_by_horizon(portfolio: Portfolio, spot_returns, days: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {d: [portfolio.pnl(Scenario("", s, days=d)) for s in spot_returns] for d in days},
        index=pd.Index(spot_returns, name="spot"),
    )


def approximation_profile(portfolio: Portfolio, spot_returns) -> pd.DataFrame:
    greeks = portfolio.greeks()
    moves = portfolio.spot * np.asarray(spot_returns)
    return pd.DataFrame({
        "Full revaluation": [portfolio.pnl(Scenario("", s)) for s in spot_returns],
        "Delta": greeks["delta"] * moves,
        "Delta-gamma": greeks["delta"] * moves + 0.5 * greeks["gamma"] * moves**2,
    }, index=pd.Index(spot_returns, name="spot"))
