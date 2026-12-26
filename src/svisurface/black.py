"""Black's formula in normalized form.

Prices are divided by the discount factor and the forward, and strikes become log-moneyness
``k = log(K / F)``. One function of ``k`` and total variance ``w = vol**2 * years`` is then enough.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.special import ndtr

Array = npt.NDArray[np.float64]
SMALLEST, LARGEST = 1e-6, 10.0  # range searched for vol * sqrt(years)


def otm_price(k: Array, w: Array) -> Array:
    """Price over forward of the out-of-the-money option: a put below the forward, else a call."""
    s = np.sqrt(w)
    side = np.where(k < 0, -1.0, 1.0)
    d1 = -k / s + s / 2
    return np.maximum(side * (ndtr(side * d1) - np.exp(k) * ndtr(side * (d1 - s))), 0.0)


def call_price(k: Array, w: Array) -> Array:
    """Price over forward of a call."""
    return otm_price(k, w) + np.maximum(1 - np.exp(k), 0.0)


def vega(k: Array, w: Array) -> Array:
    """Change in price over forward per unit of ``sqrt(w)``."""
    s = np.sqrt(w)
    return np.exp(-((-k / s + s / 2) ** 2) / 2) / np.sqrt(2 * np.pi)


def implied_variance(k: Array, price: Array) -> Array:
    """Total variance at which :func:`otm_price` returns ``price``; NaN if there is none."""
    k, price = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(price, dtype=float))
    low, high = np.full(k.shape, SMALLEST), np.full(k.shape, LARGEST)
    for _ in range(50):  # bisection cannot diverge, and 50 halvings exhaust double precision
        middle = (low + high) / 2
        above = otm_price(k, middle**2) > price
        low, high = np.where(above, low, middle), np.where(above, middle, high)
    possible = (price > otm_price(k, np.full(k.shape, SMALLEST**2))) & (
        price < otm_price(k, np.full(k.shape, LARGEST**2))
    )
    return np.where(possible, ((low + high) / 2) ** 2, np.nan)
