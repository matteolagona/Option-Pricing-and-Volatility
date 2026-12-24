from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter, PercentFormatter
from scipy.stats import lognorm

from option_pricing.contracts import Market, Option
from option_pricing.models import black_scholes

BLUE, RED, GOLD, GREEN, GREY = "#1f77b4", "#c0392b", "#d99a1c", "#1b9e77", "#7f7f7f"
METHOD_STYLES = {
    "plain": (BLUE, "o"), "antithetic": (RED, "s"), "control": (GOLD, "^"), "sobol": (GREEN, "D"),
}
METHOD_NAMES = {
    "plain": "Plain", "antithetic": "Antithetic", "control": "Control variate", "sobol": "Sobol",
}
MATURITY_COLORS = ("#9ecae1", "#4292c6", "#08306b")
PROFIT_AND_LOSS = LinearSegmentedColormap.from_list("pnl", [RED, "#f2f2f2", BLUE])


def set_style() -> None:
    plt.rcParams.update(
        {"figure.dpi": 120, "font.family": "serif", "axes.grid": True, "grid.alpha": 0.3,
         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}
    )


def plot_greeks(market: Market, strike: float, maturities: list[float], kind: str = "call"):
    spots = np.linspace(0.6 * strike, 1.4 * strike, 300)
    panels = [
        ("price", "Price", 1.0), ("delta", "Delta", 1.0), ("gamma", "Gamma", 1.0),
        ("vega", "Vega (one volatility point)", 0.01), ("theta", "Theta (one day)", 1 / 365),
        ("rho", "Rho (one percentage point)", 0.01),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True)
    for maturity, color in zip(maturities, MATURITY_COLORS):
        shifted, option = market.with_(spot=spots), Option(strike, maturity, kind)
        values = black_scholes.greeks(shifted, option) | {"price": black_scholes.price(shifted, option)}
        for ax, (name, title, scale) in zip(axes.flat, panels):
            ax.plot(spots, scale * values[name], color=color, lw=1.8, label=f"T = {maturity:g}")
            ax.set_title(title, fontsize=10)
    for ax in axes.flat:
        ax.axvline(strike, color="black", lw=0.6, ls=":")
    for ax in axes[1]:
        ax.set_xlabel("Spot price")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=len(labels), loc="lower center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def plot_tree_convergence(oscillation: pd.DataFrame, errors: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(oscillation["crr"], color=BLUE, lw=1, label="CRR")
    axes[0].plot(oscillation["leisen-reimer"].dropna(), color=RED, lw=1.8, label="Leisen-Reimer")
    axes[0].axhline(0, color="black", lw=0.7)
    axes[0].set_xlabel("Steps")
    axes[0].set_ylabel("Tree minus Black-Scholes")
    for name, color, marker in (("crr", BLUE, "o"), ("leisen-reimer", RED, "s")):
        axes[1].loglog(errors[name].abs(), color=color, marker=marker, ms=5, lw=1.8,
                       label={"crr": "CRR", "leisen-reimer": "Leisen-Reimer"}[name])
    axes[1].set_xlabel("Steps (log scale)")
    axes[1].set_ylabel("Absolute error (log scale)")
    for ax in axes:
        ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_exercise_boundary(boundaries: dict[str, pd.Series], strike: float):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (label, boundary), color in zip(boundaries.items(), (BLUE, RED)):
        # Neighbouring nodes alternate, hence we show the average over a few steps
        smooth = boundary.iloc[:-1].rolling(25, center=True, min_periods=1).mean()
        ax.plot(smooth, color=color, lw=1.8, label=label)
    ax.axhline(strike, color="black", lw=0.7, ls=":", label="Strike")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Spot price")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_paths(paths: np.ndarray, terminal: np.ndarray, market: Market, maturity: float, strike: float):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, width_ratios=(3, 1))
    times = np.linspace(0, maturity, paths.shape[1])
    left.plot(times, paths[:60].T, color="#9ecae1", lw=0.6)
    lower, upper = np.quantile(paths, [0.05, 0.95], axis=0)
    left.plot(times, lower, color=BLUE, lw=1.5, ls="--", label="5% and 95% quantiles")
    left.plot(times, upper, color=BLUE, lw=1.5, ls="--")
    left.plot(times, paths.mean(axis=0), color=RED, lw=2, label="Average of all the paths")
    left.axhline(strike, color="black", lw=0.7, ls=":", label="Strike")
    left.set_xlabel("Time (years)")
    left.set_ylabel("Price")
    left.legend(fontsize=9, loc="upper left")
    std = market.volatility * np.sqrt(maturity)
    scale = market.spot * np.exp((market.carry - 0.5 * market.volatility**2) * maturity)
    grid = np.linspace(*np.quantile(terminal, [0.0002, 0.9998]), 300)
    right.hist(terminal, bins=80, range=(grid[0], grid[-1]), density=True, orientation="horizontal", color="#cccccc")
    right.plot(lognorm.pdf(grid, std, scale=scale), grid, color=RED, lw=1.8, label="Lognormal")
    right.set_xlabel("Density at maturity")
    right.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    return fig


def plot_running_estimate(running: pd.DataFrame, exact: float, first: int = 100):
    shown = running.iloc[first:]
    points = np.unique(np.geomspace(1, len(shown), 2000).astype(int)) - 1
    shown = shown.iloc[points]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 1.96 * shown["std_error"]
    ax.fill_between(shown.index, shown["estimate"] - width, shown["estimate"] + width, color="#9ecae1", alpha=0.5,
                    lw=0, label="95% confidence interval")
    ax.plot(shown["estimate"], color=BLUE, lw=1.5, label="Monte Carlo")
    ax.axhline(exact, color=RED, lw=1.5, label="Black-Scholes")
    ax.set_xscale("log")
    ax.set_xlabel("Number of paths (log scale)")
    ax.set_ylabel("Price")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_rmse(rmse: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for method in rmse:
        color, marker = METHOD_STYLES[method]
        ax.loglog(rmse[method], color=color, marker=marker, ms=6, lw=1.8, label=METHOD_NAMES[method])
    reference = rmse["plain"].iloc[0] * np.sqrt(rmse.index[0] / rmse.index.to_numpy())
    ax.loglog(rmse.index, reference, color="black", lw=0.8, ls=":", label=r"$N^{-1/2}$")
    ax.set_xlabel("Number of paths (log scale)")
    ax.set_ylabel("RMSE against Black-Scholes (log scale)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_discretisation(errors: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    names = {"euler": ("Euler", BLUE, "o"), "milstein": ("Milstein", RED, "s")}
    for ax, kind, title in zip(axes, ("strong", "weak"), ("Error on the path", "Error on the option price")):
        for scheme, (label, color, marker) in names.items():
            bars = 1.96 * errors["weak_se"][scheme] if kind == "weak" else None
            ax.errorbar(errors.index, errors[kind][scheme], bars, color=color, marker=marker, ms=6, lw=1.8,
                        capsize=3, label=label)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Time steps (log scale)")
        ax.set_xticks(errors.index, errors.index.astype(str))
        ax.minorticks_off()
        ax.legend(fontsize=9)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Average absolute error (log scale)")
    axes[1].axhline(0, color="black", lw=0.7)
    axes[1].set_ylabel("Bias")
    fig.tight_layout()
    return fig


def plot_scenario_grid(grid: pd.DataFrame):
    values = grid.to_numpy() / 1000
    limit = np.abs(values).max()
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.imshow(values, cmap=PROFIT_AND_LOSS, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto", origin="lower")
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=8,
                color="white" if abs(value) > 0.6 * limit else "black")
    ax.set_xticks(range(grid.shape[1]), [f"{x:+.0%}" if x else "0%" for x in grid.columns])
    ax.set_yticks(range(grid.shape[0]), [f"{100 * x:+.0f}" if x else "0" for x in grid.index])
    ax.set_xlabel("Change of the spot price")
    ax.set_ylabel("Change of the 30-day volatility (points)")
    ax.grid(False)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    return fig


def _spot_axis(ax) -> None:
    ax.axhline(0, color="black", lw=0.7)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:.0f}"))
    ax.set_xlabel("Change of the spot price")
    ax.set_ylabel("Profit or loss (thousands of dollars)")


def plot_profiles(profile: pd.DataFrame, by_horizon: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for (name, values), color, style in zip(profile.items(), (BLUE, GREY, RED), ("-", ":", "--")):
        axes[0].plot(values, color=color, ls=style, lw=1.8, label=name)
    for (days, values), color in zip(by_horizon.items(), MATURITY_COLORS):
        axes[1].plot(values, color=color, lw=1.8, label="Today" if days == 0 else f"After {days:g} days")
    for ax, title in zip(axes, ("Immediate change", "Passage of time")):
        _spot_axis(ax)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=9)
    fig.tight_layout()
    return fig
