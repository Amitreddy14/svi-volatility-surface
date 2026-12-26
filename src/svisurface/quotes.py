"""From raw quotes to one clean smile per expiry.

Free chains are messy. Many options have no bid, and some still show a price from weeks ago. The
steps are: keep two-sided quotes, infer the forward from put-call parity, keep the
out-of-the-money option at each strike, convert to implied volatility, and drop quotes that do not
belong to the curve their neighbors form.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.special import ndtr

from svisurface.black import Array, implied_variance
from svisurface.chain import Chain, DataError
from svisurface.clock import trading_years

DAY = pd.Timedelta(days=1)
MIN_LIFE = DAY  # on the last day, minutes matter more than this data can tell
MIN_DELTA = 0.01  # cheaper options are a few ticks, so their volatility is mostly rounding
MIN_QUOTES, MIN_SIDE = 12, 3
PARITY_RANGE = 0.10  # strikes this close to the index are used to infer the forward
RATE_YEARS = (0.25, 2.5)  # expiries whose parity slope pins down the interest rate
NEIGHBORS = 6
VOL_FLOOR = 0.001  # no quote is trusted to better than 0.1 volatility points


@dataclass(frozen=True)
class Smile:
    """Clean quotes for one expiry. Arrays are sorted by log-moneyness ``k``."""

    expiry: pd.Timestamp
    root: str
    days: float  # calendar days to expiry
    years: float  # trading time to expiry, which volatilities are measured against
    forward: float
    discount: float
    strike: Array
    k: Array
    bid: Array  # implied volatilities
    mid: Array
    ask: Array
    weight: Array = field(init=False)  # sums to one; tighter quotes count for more

    def __post_init__(self) -> None:
        weight = 1 / np.maximum(self.ask - self.bid, VOL_FLOOR) ** 2
        object.__setattr__(self, "weight", weight / weight.sum())

    def take(self, rows: npt.NDArray[np.intp]) -> Smile:
        """The same smile with only some of its quotes."""
        parts = (a[rows] for a in (self.strike, self.k, self.bid, self.mid, self.ask))
        return Smile(
            self.expiry, self.root, self.days, self.years, self.forward, self.discount, *parts
        )


@dataclass(frozen=True)
class Cleaning:
    """How many options each step kept."""

    listed: int
    two_sided: int
    out_of_the_money: int
    consistent: int


def _pairs(quotes: pd.DataFrame, spot: float) -> pd.DataFrame:
    """Strikes near the index where both the call and the put are quoted."""
    near = quotes[np.abs(np.log(quotes["strike"] / spot)) < PARITY_RANGE]
    table = near.pivot_table(index="strike", columns="kind", values=["mid", "spread"])
    if table.shape[1] < 4:
        return pd.DataFrame(columns=["difference", "spread"], dtype=float)
    table = table.dropna()
    return pd.DataFrame(
        {
            "difference": table["mid", "C"] - table["mid", "P"],
            "spread": table["spread", "C"] + table["spread", "P"],
        }
    )


def _discount(pairs: pd.DataFrame) -> float:
    """Minus the parity slope: the median over many strike pairs, so stale quotes cannot move it."""
    strikes, difference = pairs.index.to_numpy(dtype=float), pairs["difference"].to_numpy()
    i, j = np.triu_indices(len(pairs), 1)
    apart = strikes[j] - strikes[i]
    wide = apart > np.ptp(strikes) / 3
    return float(-np.median((difference[j] - difference[i])[wide] / apart[wide]))


def _weighted_median(values: Array, weights: Array) -> float:
    order = np.argsort(values)
    share = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(share, share[-1] / 2)])


def _forward(pairs: pd.DataFrame, discount: float) -> float:
    """Each strike gives one forward; take the median, weighting tight quotes more."""
    forwards = pairs.index.to_numpy(dtype=float) + pairs["difference"].to_numpy() / discount
    return _weighted_median(forwards, 1 / pairs["spread"].to_numpy())


def consistent(k: Array, vol: Array, spread: Array) -> npt.NDArray[np.bool_]:
    """Mark quotes that agree with a curve through their nearest neighbors on both sides."""
    keep = np.ones(len(k), dtype=bool)
    for _ in range(3):  # a stale quote can hide its neighbor, so look again after dropping it
        rows = np.flatnonzero(keep)
        for i in rows:
            place = int(np.searchsorted(rows, i))
            around = rows[max(0, place - NEIGHBORS) : place + NEIGHBORS + 1]
            around = around[around != i]
            x = (k[around] - k[i]) / np.ptp(k[around])
            design = np.vander(x, 3)
            weight = np.ones(len(around))
            for _ in range(8):  # least absolute deviations by reweighting
                root = np.sqrt(weight)[:, None]
                curve = np.linalg.lstsq(design * root, vol[around] * root[:, 0], rcond=None)[0]
                miss = np.abs(vol[around] - design @ curve)
                weight = 1 / np.maximum(miss, 1e-5)
            noise = 1.5 * np.median(miss)
            keep[i] = abs(vol[i] - curve[2]) <= max(5 * noise, spread[i], 2 * VOL_FLOOR)
        if keep[rows].all():
            break
    return keep


def _smile(
    quotes: pd.DataFrame,
    root: str,
    start: pd.Timestamp,
    expiry: pd.Timestamp,
    forward: float,
    d: float,
) -> tuple[Smile | None, int]:
    years = trading_years(start, expiry)
    call = quotes["kind"] == "C"
    otm = quotes[call == (quotes["strike"] >= forward)].sort_values("strike")
    k = np.log(otm["strike"].to_numpy() / forward)
    bid, mid, ask = (
        np.sqrt(implied_variance(k, otm[c].to_numpy() / (d * forward)) / years)
        for c in ("bid", "mid", "ask")
    )
    s = mid * np.sqrt(years)
    delta = ndtr(-np.abs(k) / s + np.where(k < 0, -s, s) / 2)
    good = np.isfinite(bid) & np.isfinite(ask) & (delta >= MIN_DELTA)
    if good.sum() <= 2 * NEIGHBORS:
        return None, int(good.sum())
    parts = [a[good] for a in (otm["strike"].to_numpy(dtype=float), k, bid, mid, ask)]
    keep = consistent(parts[1], parts[3], parts[4] - parts[2])
    parts = [a[keep] for a in parts]
    sides = np.sum(parts[1] < 0), np.sum(parts[1] >= 0)
    if sum(sides) < MIN_QUOTES or min(sides) < MIN_SIDE:
        return None, int(good.sum())
    return Smile(expiry, root, (expiry - start) / DAY, years, forward, d, *parts), int(good.sum())


def build_smiles(chain: Chain) -> tuple[list[Smile], Cleaning]:
    """One clean smile per expiry date, shortest first."""
    raw = chain.quotes
    two = raw[(raw["bid"] > 0) & (raw["ask"] > raw["bid"])]
    two = two.assign(mid=(two["bid"] + two["ask"]) / 2, spread=two["ask"] - two["bid"])
    groups: dict[tuple[pd.Timestamp, str], tuple[pd.DataFrame, pd.DataFrame, float]] = {}
    key: Any
    for key, quotes in two.groupby(["expiry", "root"]):
        expiry, root = key
        if expiry - chain.time >= MIN_LIFE and len(pairs := _pairs(quotes, chain.spot)) >= 3:
            groups[expiry, root] = quotes, pairs, (expiry - chain.time) / DAY / 365
    # One interest rate serves every expiry. Over a few weeks discounting is smaller than quote
    # noise, so only expiries long enough to show a rate have a say, tightly quoted ones most.
    rates, trust = [], []
    for _, pairs, years in groups.values():
        if len(pairs) >= 10 and RATE_YEARS[0] <= years <= RATE_YEARS[1]:
            rates.append(-np.log(_discount(pairs)) / years)
            trust.append(len(pairs) * years / pairs["spread"].median())
    if not rates:
        raise DataError("too few call and put pairs to infer the interest rate")
    rate = _weighted_median(np.array(rates), np.array(trust))
    best: dict[pd.Timestamp, tuple[Smile, int]] = {}
    for (expiry, root), (quotes, pairs, years) in groups.items():
        discount = float(np.exp(-rate * years))
        forward = _forward(pairs, discount)
        smile, count = _smile(quotes, root, chain.time, expiry, forward, discount)
        # Morning- and afternoon-settled options can expire on one date. Keep the better quoted.
        day = expiry.normalize()
        if smile and (day not in best or len(smile.k) > len(best[day][0].k)):
            best[day] = smile, count
    if len(best) < 2:
        raise DataError("fewer than two expiries have enough usable quotes")
    chosen = [best[day] for day in sorted(best)]
    smiles = [smile for smile, _ in chosen]
    kept = sum(len(s.k) for s in smiles)
    return smiles, Cleaning(len(raw), len(two), sum(n for _, n in chosen), kept)
