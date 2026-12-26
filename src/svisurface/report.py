"""Fit every model to one chain and turn the results into the page that gets published."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple, dataclass
from importlib.resources import files
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from svisurface.black import Array
from svisurface.chain import Chain
from svisurface.heston import (
    BUCKETS,
    Bates,
    Heston,
    bucket,
    calibrate,
    level,
    model_vol,
    parameters,
)
from svisurface.quotes import Cleaning, Smile, build_smiles
from svisurface.surface import Surface, fit_free, fit_surface

LONG_DAYS = BUCKETS["3 to 12 months"][0]
SKEW_DEPTH = 3.0  # downside skew is measured this many standard deviations below the forward
MODELS = ("svi", "heston", "bates")
Vol = Callable[[int, Array], Array]  # number of the expiry, log-moneyness -> volatility


@dataclass(frozen=True)
class Study:
    """One chain and everything fitted to it."""

    chain: Chain
    cleaning: Cleaning
    smiles: list[Smile]
    surface: Surface
    free: Surface  # SVI without the no-arbitrage constraints
    models: dict[str, Heston]  # "_long" ones saw only expiries beyond three months
    held_out: dict[str, Surface | Heston]  # fitted to every other strike

    def vols(self) -> dict[str, Vol]:
        fits: dict[str, Surface | Heston] = {"svi": self.surface, "free": self.free, **self.models}
        return {name: vol_of(fit, self.smiles) for name, fit in fits.items()}


def vol_of(fit: Surface | Heston, smiles: Sequence[Smile]) -> Vol:
    """The same interface for a stack of curves and for a stochastic volatility model."""

    def vol(i: int, k: Array) -> Array:
        if isinstance(fit, Surface):
            total = np.maximum(fit.curves[i].variance(k), 1e-12)
            return np.asarray(np.sqrt(total / smiles[i].years))
        return model_vol(fit, k, smiles[i].years, level(smiles[i]))

    return vol


def halves(smiles: Sequence[Smile]) -> tuple[list[Smile], list[Smile]]:
    """Every other strike to fit on, and the strikes between them to be judged on."""
    fit_on = [s.take(np.arange(0, len(s.k), 2)) for s in smiles]
    return fit_on, [s.take(np.arange(1, len(s.k), 2)) for s in smiles]


def study(chain: Chain) -> Study:
    """Clean the chain and run every fit, in parallel."""
    smiles, cleaning = build_smiles(chain)
    later = [s for s in smiles if s.days >= LONG_DAYS]
    if len(later) < 2:
        raise ValueError("too few expiries beyond three months")
    fit_on, _ = halves(smiles)
    # One maths thread per worker: more would only compete for the same cores.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:
        surface, held_surface = pool.submit(fit_surface, smiles), pool.submit(fit_surface, fit_on)
        free = pool.submit(fit_free, smiles)
        jobs = {
            "heston": pool.submit(calibrate, Heston, smiles),
            "bates": pool.submit(calibrate, Bates, smiles),
            "heston_long": pool.submit(calibrate, Heston, later),
            "bates_long": pool.submit(calibrate, Bates, later),
        }
        held_jobs = {
            "heston": pool.submit(calibrate, Heston, fit_on),
            "bates": pool.submit(calibrate, Bates, fit_on),
        }
        models = {name: job.result() for name, job in jobs.items()}
        held: dict[str, Surface | Heston] = {"svi": held_surface.result()}
        held |= {name: job.result() for name, job in held_jobs.items()}
        return Study(chain, cleaning, smiles, surface.result(), free.result(), models, held)


def miss(vol: Vol, smiles: Sequence[Smile]) -> Array:
    """Per expiry: weighted root mean squared miss, in volatility points."""
    return np.array(
        [100 * np.sqrt(np.sum(s.weight * (vol(i, s.k) - s.mid) ** 2)) for i, s in enumerate(smiles)]
    )


def inside(vol: Vol, smiles: Sequence[Smile]) -> Array:
    """Per expiry: share of quotes where the model lies between bid and ask."""
    shares = []
    for i, s in enumerate(smiles):
        v = vol(i, s.k)
        shares.append(np.mean((v >= s.bid) & (v <= s.ask)))
    return np.array(shares)


def by_bucket(values: Array, smiles: Sequence[Smile]) -> dict[str, float]:
    """Average over the expiries in each bucket."""
    names = np.array([bucket(s.days) for s in smiles])
    return {name: float(values[names == name].mean()) for name in BUCKETS if name in names}


def downside_skew(vol: Vol, smiles: Sequence[Smile]) -> Array:
    """Per expiry: volatility of a put three deviations down, minus at the money, in points."""
    out = []
    for i, s in enumerate(smiles):
        far, near = vol(i, np.array([-SKEW_DEPTH * np.sqrt(level(s)), 0.0]))
        out.append(100 * (far - near))
    return np.array(out)


def quoted(smiles: Sequence[Smile]) -> Vol:
    """The market itself, joined up between quotes.

    NaN beyond the last quote and in gaps wider than one standard deviation, where a straight
    line would overstate a curved smile.
    """

    def vol(i: int, k: Array) -> Array:
        s = smiles[i]
        right = np.clip(np.searchsorted(s.k, k), 1, len(s.k) - 1)
        known = s.k[right] - s.k[right - 1] <= np.sqrt(level(s))
        return np.where(known, np.interp(k, s.k, s.mid, left=np.nan, right=np.nan), np.nan)

    return vol


def free_violations(fitted: Study) -> dict[str, int]:
    """Where SVI goes wrong when nothing stops it: anywhere, and between quoted strikes."""
    checks = fitted.free.arbitrage()
    butterfly = calendar = 0
    for i, (smile, curve) in enumerate(zip(fitted.smiles, fitted.free.curves, strict=True)):
        k = np.linspace(smile.k[0], smile.k[-1], 1001)
        butterfly += bool(curve.density_factor(k).min() < 0)
        if i:
            before = fitted.smiles[i - 1]
            k = np.linspace(max(k[0], before.k[0]), min(k[-1], before.k[-1]), 1001)
            earlier = fitted.free.curves[i - 1]
            calendar += bool((curve.variance(k) < earlier.variance(k)).any())
    return {
        "butterfly": int((checks.butterfly < 0).sum()),
        "calendar": int((checks.calendar < 0).sum()),
        "butterfly_quoted": butterfly,
        "calendar_quoted": calendar,
    }


def worst_example(fitted: Study) -> dict[str, Any]:
    """The expiry where unconstrained SVI goes most negative, from half to twice the forward."""
    k = np.log(np.linspace(0.5, 2.0, 151))
    free = [curve.density_factor(k) for curve in fitted.free.curves]
    i = int(np.argmin([factor.min() for factor in free]))
    smile = fitted.smiles[i]
    return {
        "expiry": smile.expiry.isoformat(),
        "strike": (smile.forward * np.exp(k)).tolist(),
        "quoted": [float(smile.strike[0]), float(smile.strike[-1])],
        "free": free[i].tolist(),
        "svi": fitted.surface.curves[i].density_factor(k).tolist(),
    }


def scores(fitted: Study) -> dict[str, Any]:
    """The comparison table: misses by time to expiry, on fitted and on unseen strikes."""
    smiles, vols = fitted.smiles, fitted.vols()
    _, unseen = halves(smiles)
    return {
        "miss": {name: by_bucket(miss(vol, smiles), smiles) for name, vol in vols.items()},
        "inside": {name: by_bucket(inside(vol, smiles), smiles) for name, vol in vols.items()},
        "unseen": {
            name: by_bucket(miss(vol_of(fit, smiles), unseen), unseen)
            for name, fit in fitted.held_out.items()
        },
    }


def _sheet(fitted: Study) -> dict[str, Any]:
    """Each model's volatility over standard deviations and time, for the 3D view."""
    surface = fitted.surface
    deviations = np.linspace(-5, 2, 36)
    years = np.geomspace(surface.years[0], surface.years[-1], 40)
    years[[0, -1]] = surface.years[[0, -1]]
    sheets: dict[str, list[list[float]]] = {name: [] for name in MODELS}
    for t in years:
        total = float(surface.variance(np.zeros(1), t)[0])
        k = deviations * np.sqrt(total)
        sheets["svi"].append(surface.vol(k, t).tolist())
        for name in ("heston", "bates"):
            sheets[name].append(model_vol(fitted.models[name], k, t, total).tolist())
    return {"deviations": deviations.tolist(), "years": years.tolist(), "vols": sheets}


def summarize(fitted: Study) -> dict[str, Any]:
    """Everything the dashboard shows."""
    smiles, vols = fitted.smiles, fitted.vols()
    check = fitted.surface.arbitrage()
    misses = {name: miss(vol, smiles) for name, vol in vols.items()}
    expiries = []
    for i, s in enumerate(smiles):
        low, high = 1.1 * s.k[0], 1.25 * s.k[-1]
        k = np.linspace(low, high, 71)
        expiries.append(
            {
                "expiry": s.expiry.isoformat(),
                "root": s.root,
                "days": s.days,
                "years": s.years,
                "forward": s.forward,
                "quotes": {
                    "strike": s.strike.tolist(),
                    **{side: getattr(s, side).tolist() for side in ("bid", "mid", "ask")},
                },
                "k": k.tolist(),
                "vols": {name: vol(i, k).tolist() for name, vol in vols.items()},
                "miss": {name: float(values[i]) for name, values in misses.items()},
                "svi": list(astuple(fitted.surface.curves[i])),
                "butterfly": float(check.butterfly[i]),
                "calendar": float(check.calendar[i - 1]) if i else None,
            }
        )
    skew = {"market": quoted(smiles), **{n: v for n, v in vols.items() if n != "free"}}
    summary = {
        "time": fitted.chain.time.isoformat(),
        "spot": fitted.chain.spot,
        "rate": -float(np.log(smiles[-1].discount)) / smiles[-1].days * 365,
        "cleaning": dict(
            zip(
                ("listed", "two_sided", "out_of_the_money", "consistent"),
                astuple(fitted.cleaning),
                strict=True,
            )
        ),
        "expiries": expiries,
        "surface": _sheet(fitted),
        "skew": {n: [_number(x) for x in downside_skew(v, smiles)] for n, v in skew.items()},
        "short_days": BUCKETS["under 2 weeks"][1],
        "scores": scores(fitted),
        "violations": free_violations(fitted),
        "example": worst_example(fitted),
        "models": {
            name: parameters(model) | {"feller": model.feller}
            for name, model in fitted.models.items()
        },
    }
    rounded: dict[str, Any] = _rounded(summary)
    return rounded


def _number(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return float(f"{value:.5g}") if abs(value) < 1000 else round(value, 2)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    return [_rounded(v) for v in value] if isinstance(value, list) else value


def write_site(summary: dict[str, Any], out: Path) -> None:
    """Write ``results.json`` and a self-contained ``index.html``."""
    text = json.dumps(summary, allow_nan=False, separators=(",", ":"))
    template = files("svisurface").joinpath("dashboard.html").read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(text, encoding="utf-8")
    # "<" is escaped so that no string in the data can close the script element.
    page = template.replace("__DATA__", text.replace("<", "\\u003c"))
    (out / "index.html").write_text(page, encoding="utf-8")
