import numpy as np
from scipy.special import ndtr

from option_pricing.contracts import Market, Option
from option_pricing.models.implied_volatility import implied_volatility as invert_price


def implied_volatility(price, S, K, T, r, option_type="call", q=0.0):
    if min(price, S, K, T) <= 0:
        return np.nan
    try:
        return invert_price(price, Market(S, r, 0.2, q), Option(K, T, option_type), tolerance=1e-12)
    except ValueError:
        return np.nan


def implied_vol_from_forward(otm_price, F, K, T, sigma_min=1e-4, sigma_max=5.0, steps=50):
    # The prices are undiscounted, with puts below the forward and calls above it
    K = np.asarray(K, dtype=float)
    k = np.log(K / F)
    target = np.asarray(otm_price) / F
    sign = np.where(K < F, -1.0, 1.0)
    root_T = np.sqrt(T)

    low = np.full(np.shape(target), sigma_min)
    high = np.full(np.shape(target), sigma_max)
    for _ in range(steps):
        middle = 0.5 * (low + high)
        total = middle * root_T
        d1 = -k / total + 0.5 * total
        price = sign * (ndtr(sign * d1) - np.exp(k) * ndtr(sign * (d1 - total)))
        too_low = price < target
        low = np.where(too_low, middle, low)
        high = np.where(too_low, high, middle)
    return 0.5 * (low + high)
