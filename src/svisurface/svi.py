"""The SVI curve for one expiry, and a fit that rules out arbitrage.

Raw SVI (Gatheral, 2004) writes total variance as a tilted hyperbola in log-moneyness:

    w(k) = a + b * (rho * (k - m) + sqrt((k - m)**2 + sigma**2))

Nothing in that formula stops the implied probability density from going negative, or one expiry
from crossing the next. Both are constraints of the fit here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, minimize

from svisurface.black import Array
from svisurface.quotes import Smile

WIDEST = 5.0  # log-moneyness out to which the constraints are enforced point by point
DENSITY_MARGIN = 1e-3
TOLERANCE = 2e-4  # how far the optimizer may stray into the margins
CALENDAR_MARGIN = 1e-3  # as a share of the earlier expiry's variance
STEEPEST = 1.999  # Lee (2004): total variance cannot grow faster than 2 per unit of k


@dataclass(frozen=True)
class SVI:
    """Raw SVI parameters."""

    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def variance(self, k: Array) -> Array:
        x = k - self.m
        return self.a + self.b * (self.rho * x + np.hypot(x, self.sigma))

    def density_factor(self, k: Array) -> Array:
        """Durrleman's ``g``: the implied density has the same sign, so it must not go negative."""
        x = k - self.m
        root = np.hypot(x, self.sigma)
        w = self.a + self.b * (self.rho * x + root)
        first = self.b * (self.rho + x / root)
        second = self.b * self.sigma**2 / root**3
        return (1 - k * first / (2 * w)) ** 2 - first**2 / 4 * (1 / w + 0.25) + second / 2

    @property
    def wings(self) -> tuple[float, float]:
        """Slopes of total variance far to the left and far to the right."""
        return self.b * (1 - self.rho), self.b * (1 + self.rho)

    @property
    def lowest(self) -> float:
        """The smallest total variance on the curve."""
        return self.a + self.b * self.sigma * float(np.sqrt(1 - self.rho**2))

    @property
    def skew(self) -> float:
        """Slope of total variance at the forward."""
        return self.b * (self.rho - self.m / float(np.hypot(self.m, self.sigma)))


def wide_grid(scale: float, points: int) -> Array:
    """Log-moneyness out to ``WIDEST``, densest within a few ``scale`` of the forward."""
    edge = np.arcsinh(WIDEST / scale)
    return scale * np.sinh(np.linspace(-edge, edge, points))


def error(curve: SVI, smile: Smile) -> float:
    """Weighted root mean squared miss, in implied volatility."""
    miss = np.sqrt(np.maximum(curve.variance(smile.k), 0) / smile.years) - smile.mid
    return float(np.sqrt(np.sum(smile.weight * miss**2)))


def _start(x: Array, y: Array, weight: Array) -> Array:
    """For fixed ``m`` and ``sigma`` SVI is linear, so scan those two and solve for the rest."""
    best, start = np.inf, np.zeros(5)
    root = np.sqrt(weight)
    for m in np.linspace(-2, 2, 9):
        for sigma in (0.1, 0.3, 0.7, 1.5, 3.0):
            z = x - m
            design = np.column_stack([np.ones_like(z), z, np.hypot(z, sigma)])
            a, tilt, b = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)[0]
            b = max(b, 1e-3)
            rho = float(np.clip(tilt / b, -0.99, 0.99))
            a = max(a, 1e-3 - b * sigma * np.sqrt(1 - rho**2))
            miss = a + b * (rho * z + np.hypot(z, sigma)) - y
            if (loss := float(np.sum(weight * miss**2))) < best:
                best, start = loss, np.array([a, b, rho, m, sigma])
    return start


def fit(smile: Smile, *, earlier: SVI | None = None, free: bool = False) -> SVI:
    """Fit one expiry by weighted least squares in implied volatility.

    The curve is kept free of butterfly arbitrage and, given the ``earlier`` expiry, never below
    it. ``free`` drops those constraints, which shows what ignoring arbitrage would do.
    """
    # Work in units of the at-the-money deviation: a four-day and a five-year smile then look
    # alike to the optimizer.
    level = float(np.interp(0.0, smile.k, smile.mid)) ** 2 * smile.years
    unit = float(np.sqrt(level))
    x, target = smile.k / unit, smile.mid * np.sqrt(smile.years) / unit
    low = np.array([-50, 1e-6, -0.999, -20, 0.01])
    high = np.array([50, 50, 0.999, 20, 50])

    def curve(p: Array) -> SVI:
        return SVI(*(float(v) for v in p))

    def misses(p: Array) -> Array:
        fitted = np.sqrt(np.maximum(curve(p).variance(x), 1e-12))
        return np.asarray(np.sqrt(smile.weight) * (fitted - target))

    def unscaled(p: Array) -> SVI:
        a, b, rho, m, sigma = (float(v) for v in p)
        return SVI(a * level, b * unit, rho, m * unit, sigma * unit)

    start = _start(x, target**2, smile.weight)
    loose = least_squares(misses, np.clip(start, low, high), bounds=(low, high), x_scale="jac").x
    if free:
        return unscaled(loose)

    grid = wide_grid(unit, 161)
    floor = np.zeros_like(grid)
    wings = (0.0, 0.0)
    if earlier is not None:
        floor, wings = earlier.variance(grid) * (1 + CALENDAR_MARGIN) / level, earlier.wings

    def constraints(p: Array) -> Array:
        raw = unscaled(p)
        left, right = raw.wings
        return np.concatenate(
            [
                raw.density_factor(grid) - DENSITY_MARGIN,
                (raw.variance(grid) / level - floor) / (1 + floor),
                [raw.lowest / level - 1e-3, STEEPEST - left, STEEPEST - right],
                [
                    (slope - w) / unit - 2 * TOLERANCE
                    for slope, w in zip(raw.wings, wings, strict=True)
                ],
            ]
        )

    def loss(p: Array) -> float:
        return float(1e4 * np.sum(misses(p) ** 2))

    starts = [loose, start]
    if earlier is not None:
        e, rise = earlier, level / float(earlier.variance(np.zeros(1))[0])
        shape = np.array([e.a / level, e.b / unit, e.rho, e.m / unit, e.sigma / unit])
        starts.append(shape * np.array([max(rise, 1.05), max(rise, 1.05), 1, 1, 1]))
    best, answer = np.inf, None
    for first in starts:
        # SLSQP can stall when it starts far outside the constraints. Least squares cannot, so it
        # goes first, with every violation counted as a large miss.
        inside = np.clip(first, low, high)
        for penalty in (1.0, 100.0):
            inside = least_squares(
                lambda p, size=penalty: np.append(
                    misses(p), size * np.minimum(constraints(p) - TOLERANCE, 0)
                ),
                inside,
                bounds=(low, high),
                x_scale="jac",
                max_nfev=100,
            ).x
        found = minimize(
            loss,
            inside,
            method="SLSQP",
            bounds=list(zip(low, high, strict=True)),
            constraints={"type": "ineq", "fun": constraints},
            options={"maxiter": 200, "ftol": 1e-10},
        )
        for p in (inside, found.x):
            if constraints(p).min() > -TOLERANCE and loss(p) < best:
                best, answer = loss(p), p
    if answer is None:
        raise ValueError(f"no arbitrage-free curve found for {smile.expiry:%Y-%m-%d}")
    return unscaled(answer)
