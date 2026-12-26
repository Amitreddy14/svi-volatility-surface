"""Stack one SVI curve per expiry into a full surface, and prove it is free of arbitrage."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from svisurface.black import Array, call_price, implied_variance
from svisurface.quotes import Smile
from svisurface.svi import STEEPEST, SVI, fit, wide_grid


@dataclass(frozen=True)
class Arbitrage:
    """The worst point of each no-arbitrage condition. All are fine when not negative."""

    butterfly: Array  # per expiry: lowest density factor
    calendar: Array  # per pair of neighbors: lowest relative rise in total variance
    wings: Array  # per expiry: room left under the steepest slope allowed

    @property
    def free(self) -> bool:
        return all(bool(np.all(part >= 0)) for part in (self.butterfly, self.calendar, self.wings))


@dataclass(frozen=True)
class Surface:
    """SVI curves at increasing times to expiry."""

    years: Array
    forwards: Array
    curves: tuple[SVI, ...]

    def _between(self, years: float) -> tuple[int, float]:
        if not self.years[0] <= years <= self.years[-1]:
            raise ValueError(
                f"the surface covers {self.years[0]:.3f} to {self.years[-1]:.3f} years"
            )
        right = max(1, int(np.searchsorted(self.years, years)))
        t0, t1 = self.years[right - 1], self.years[right]
        return right, float((years - t0) / (t1 - t0))

    def forward(self, years: float) -> float:
        """Forward price, growing at a constant rate between expiries."""
        return float(np.exp(np.interp(years, self.years, np.log(self.forwards))))

    def variance(self, k: Array, years: float) -> Array:
        """Total variance at any strike and any time between the first and last expiry.

        Between expiries, call prices at equal log-moneyness are averaged. An average of two
        curves without arbitrage has none either (Gatheral and Jacquier, 2014, lemma 5.1), which
        is not true when averaging volatilities. The weight makes at-the-money variance grow
        evenly in time.
        """
        right, share = self._between(years)
        early, late = self.curves[right - 1], self.curves[right]
        if share in (0.0, 1.0):
            return (late if share else early).variance(k)
        money = np.zeros(1)
        w0, w1 = early.variance(money), late.variance(money)
        c0, c1, c = (call_price(money, w) for w in (w0, w1, w0 + share * (w1 - w0)))
        weight = float((c - c0)[0] / (c1 - c0)[0])
        price = (1 - weight) * call_price(k, early.variance(k))
        price += weight * call_price(k, late.variance(k))
        return implied_variance(k, price - np.maximum(1 - np.exp(k), 0.0))

    def vol(self, k: Array, years: float) -> Array:
        """Implied volatility."""
        return np.asarray(np.sqrt(self.variance(k, years) / years))

    def arbitrage(self, points: int = 4001) -> Arbitrage:
        """Check every curve and every pair on a grid far finer than the one used to fit."""
        butterfly, calendar = [], []
        for i, curve in enumerate(self.curves):
            grid = wide_grid(float(np.sqrt(curve.variance(np.zeros(1))[0])), points)
            butterfly.append(curve.density_factor(grid).min())
            if i:
                before = self.curves[i - 1].variance(grid)
                rise = float((curve.variance(grid) / before - 1).min())
                # Beyond the grid the curves are straight lines, so the slopes settle it.
                left, right = np.subtract(curve.wings, self.curves[i - 1].wings)
                calendar.append(min(rise, left, right) if min(left, right) < -1e-9 else rise)
        room = [STEEPEST + 1e-6 - max(curve.wings) for curve in self.curves]
        return Arbitrage(np.array(butterfly), np.array(calendar), np.array(room))


def _stack(smiles: Sequence[Smile], curves: Sequence[SVI]) -> Surface:
    years, forwards = (np.array([getattr(s, f) for s in smiles]) for f in ("years", "forward"))
    return Surface(years, forwards, tuple(curves))


def fit_surface(smiles: Sequence[Smile]) -> Surface:
    """Fit every expiry in turn, each kept above the one before it."""
    curves: list[SVI] = []
    for smile in smiles:
        curves.append(fit(smile, earlier=curves[-1] if curves else None))
    surface = _stack(smiles, curves)
    if not surface.arbitrage().free:
        raise ValueError("the fitted surface failed its arbitrage check")
    return surface


def fit_free(smiles: Sequence[Smile]) -> Surface:
    """Fit every expiry on its own with nothing to rule out arbitrage, for comparison."""
    return _stack(smiles, [fit(smile, free=True) for smile in smiles])
