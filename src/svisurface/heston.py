"""Heston (1993) stochastic volatility, and Bates (1996), which adds jumps to it.

    dS/S = sqrt(v) dW,   dv = kappa (theta - v) dt + xi sqrt(v) dZ,   corr(dW, dZ) = rho

Variance ``v`` is pulled back to ``theta`` at speed ``kappa``. A negative ``rho`` makes volatility
rise as the price falls. Bates adds jumps that arrive ``jumps`` times a year on average, with
normally distributed log size. Both have a known characteristic function, so an option price is
one integral.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import astuple, dataclass

import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares

from svisurface.black import Array, implied_variance, otm_price, vega
from svisurface.quotes import Smile

Complex = npt.NDArray[np.complex128]
_nodes, _weights = np.polynomial.legendre.leggauss(160)
NODES, WEIGHTS = (_nodes + 1) / 2, _weights / 2

#: Expiries are grouped by life, and each group counts the same in a fit. Otherwise the many
#: weekly expiries would drown out the few long ones.
BUCKETS = {
    "under 2 weeks": (0, 14),
    "2 weeks to 3 months": (14, 91),
    "3 to 12 months": (91, 365),
    "over 1 year": (365, np.inf),
}


@dataclass(frozen=True)
class Heston:
    v0: float  # variance today
    theta: float  # long-run variance
    kappa: float  # speed of return to it
    xi: float  # volatility of variance
    rho: float  # correlation of price and variance

    def log_cf(self, u: Complex, years: float) -> Complex:
        """Log characteristic function of ``log(S_T / F)``.

        This is the form of Albrecher et al. (2007), which stays continuous at long expiries.
        """
        beta = self.kappa - self.rho * self.xi * 1j * u
        d = np.sqrt(beta**2 + self.xi**2 * (1j * u + u**2))
        g = (beta - d) / (beta + d)
        decay = np.exp(-d * years)
        pull = (beta - d) * years - 2 * np.log((1 - g * decay) / (1 - g))
        now = (beta - d) * (1 - decay) / (1 - g * decay)
        return np.asarray((self.kappa * self.theta * pull + self.v0 * now) / self.xi**2)

    @property
    def feller(self) -> float:
        """At least 1 when variance can never touch zero."""
        return 2 * self.kappa * self.theta / self.xi**2


@dataclass(frozen=True)
class Bates(Heston):
    jumps: float  # expected number of jumps a year
    jump_mean: float  # average log jump
    jump_vol: float  # spread of log jumps

    def log_cf(self, u: Complex, years: float) -> Complex:
        size = np.exp(1j * u * self.jump_mean - (self.jump_vol * u) ** 2 / 2)
        drift = np.exp(self.jump_mean + self.jump_vol**2 / 2) - 1
        return np.asarray(
            super().log_cf(u, years) + self.jumps * years * (size - 1 - 1j * u * drift)
        )


#: Without a limit the fit drives the jump rate up until jumps are so small and frequent that they
#: act like a second diffusion. One a month keeps them jumps.
BOUNDS = {
    "v0": (1e-5, 1.0),
    "theta": (1e-4, 1.0),
    "kappa": (0.01, 50.0),
    "xi": (0.01, 20.0),
    "rho": (-0.999, 0.999),
    "jumps": (0.0, 12.0),
    "jump_mean": (-0.5, 0.2),
    "jump_vol": (1e-3, 0.5),
}
STARTS: dict[type[Heston], list[tuple[float, ...]]] = {
    Heston: [(0.01, 0.05, 2.0, 0.8, -0.7), (0.01, 0.04, 10.0, 3.0, -0.6)],
    Bates: [
        (0.01, 0.05, 2.0, 0.8, -0.7, 0.3, -0.15, 0.10),
        (0.01, 0.04, 8.0, 2.0, -0.7, 3.0, -0.03, 0.03),
    ],
}


def model_price(model: Heston, k: Array, years: float, level: float) -> Array:
    """Out-of-the-money option price over forward (Lewis, 2001).

    Only the difference from a Black price is integrated, which is small and smooth. ``level`` is
    a rough total variance: it sets the Black price and the scale of the integration grid, and
    does not change the answer.
    """
    scale = 2 / np.sqrt(level)
    u = scale * NODES / (1 - NODES)  # maps (0, 1) to (0, infinity)
    weight = scale * WEIGHTS / (1 - NODES) ** 2 / (u**2 + 0.25)
    gap = np.exp(model.log_cf(u - 0.5j, years)) - np.exp(-level / 2 * (u**2 + 0.25))
    phase = np.outer(k, u)
    integral = np.cos(phase) @ (gap.real * weight) + np.sin(phase) @ (gap.imag * weight)
    return otm_price(k, np.full_like(k, level)) - np.exp(k / 2) / np.pi * integral


def model_vol(model: Heston, k: Array, years: float, level: float) -> Array:
    """Implied volatility of the model."""
    price = np.maximum(model_price(model, k, years, level), 1e-14)
    return np.asarray(np.sqrt(implied_variance(k, price) / years))


def level(smile: Smile) -> float:
    """At-the-money total variance."""
    return float(np.interp(0.0, smile.k, smile.mid)) ** 2 * smile.years


def bucket(days: float) -> str:
    return next(name for name, (low, high) in BUCKETS.items() if low <= days < high)


def expiry_weights(smiles: Sequence[Smile]) -> Array:
    """Equal weight for each bucket of expiries, and for each expiry inside it. Sums to one."""
    names = [bucket(s.days) for s in smiles]
    return np.array([1 / names.count(name) / len(set(names)) for name in names])


def _run(
    start: tuple[float, ...], *, kind: type[Heston], smiles: Sequence[Smile]
) -> tuple[float, Heston]:
    names = list(BOUNDS)[: len(start)]
    low, high = np.array([BOUNDS[n] for n in names]).T
    shares = expiry_weights(smiles)
    fixed = []
    for smile, share in zip(smiles, shares, strict=True):
        w = smile.mid**2 * smile.years
        # A price miss over vega is, to first order, a miss in volatility.
        factor = np.sqrt(share * smile.weight) / (vega(smile.k, w) * np.sqrt(smile.years))
        fixed.append((smile, level(smile), otm_price(smile.k, w), factor))

    def misses(p: Array) -> Array:
        model = kind(*(float(v) for v in p))
        return np.concatenate(
            [f * (model_price(model, s.k, s.years, lv) - price) for s, lv, price, f in fixed]
        )

    found = least_squares(misses, start, bounds=(low, high), x_scale="jac", max_nfev=200)
    return float(found.cost), kind(*(float(v) for v in found.x))


def calibrate(kind: type[Heston], smiles: Sequence[Smile]) -> Heston:
    """Fit one set of parameters to every expiry at once, from several starting points."""
    results = [_run(start, kind=kind, smiles=smiles) for start in STARTS[kind]]
    return min(results, key=lambda result: result[0])[1]


def parameters(model: Heston) -> dict[str, float]:
    return dict(zip(BOUNDS, astuple(model), strict=False))
