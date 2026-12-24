from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Market:
    spot: float | np.ndarray
    rate: float | np.ndarray
    volatility: float | np.ndarray
    dividend: float | np.ndarray = 0.0

    def __post_init__(self):
        if np.any(np.asarray(self.spot) <= 0):
            raise ValueError("The spot price must be positive.")
        if np.any(np.asarray(self.volatility) < 0):
            raise ValueError("The volatility cannot be negative.")

    @property
    def carry(self) -> float | np.ndarray:
        return self.rate - self.dividend

    def with_(self, **changes) -> "Market":
        return replace(self, **changes)


@dataclass(frozen=True)
class Option:
    strike: float | np.ndarray
    maturity: float | np.ndarray
    kind: str = "call"
    exercise: str = "european"

    def __post_init__(self):
        if self.kind not in ("call", "put"):
            raise ValueError("kind must be 'call' or 'put'")
        if self.exercise not in ("european", "american"):
            raise ValueError("exercise must be 'european' or 'american'")
        if np.any(np.asarray(self.strike) <= 0) or np.any(np.asarray(self.maturity) < 0):
            raise ValueError("The strike must be positive and the maturity cannot be negative.")

    @property
    def sign(self) -> int:
        return 1 if self.kind == "call" else -1

    def payoff(self, spot: float | np.ndarray) -> float | np.ndarray:
        return np.maximum(self.sign * (spot - self.strike), 0.0)

    def with_(self, **changes) -> "Option":
        return replace(self, **changes)
