from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from conftest import CURVES, RATE, forward, variance
from svisurface.chain import DataError, snapshot
from svisurface.quotes import build_smiles, consistent


def test_recovers_what_the_chain_was_built_from(chain):
    smiles, cleaning = build_smiles(chain)
    assert len(smiles) == len(CURVES)
    assert cleaning.listed == cleaning.two_sided == len(chain.quotes)
    for smile, day in zip(smiles, CURVES, strict=True):
        assert smile.forward == pytest.approx(forward(day), rel=1e-5)
        assert -np.log(smile.discount) / smile.days * 365 == pytest.approx(RATE, abs=1e-4)
        np.testing.assert_allclose(smile.mid**2 * smile.years, variance(day, smile.k), rtol=1e-2)
        assert (smile.bid < smile.mid).all()
        assert (smile.mid < smile.ask).all()
        assert smile.weight.sum() == pytest.approx(1)


def test_stale_quotes_are_dropped(chain):
    clean, _ = build_smiles(chain)
    quotes = chain.quotes.copy()
    rng = np.random.default_rng(1)
    stale = rng.choice(len(quotes), 30, replace=False)
    quotes.loc[stale, ["bid", "ask"]] *= 1.6
    quotes.loc[stale, ["bid", "ask"]] += 5
    smiles, cleaning = build_smiles(replace(chain, quotes=quotes))
    assert cleaning.consistent < cleaning.out_of_the_money
    for smile, reference in zip(smiles, clean, strict=True):
        assert smile.forward == pytest.approx(reference.forward, rel=1e-4)
        truth = np.interp(smile.k, reference.k, reference.mid)
        assert np.abs(smile.mid - truth).max() < 0.01


def test_one_sided_quotes_are_ignored(chain):
    quotes = chain.quotes.copy()
    quotes.loc[::7, "bid"] = 0
    _, cleaning = build_smiles(replace(chain, quotes=quotes))
    assert cleaning.two_sided == len(quotes) - len(quotes.iloc[::7])


def test_one_family_per_date(chain):
    morning = chain.quotes.iloc[::2].assign(
        root="SPX", expiry=lambda q: q["expiry"] - pd.Timedelta(hours=6.5)
    )
    both = replace(chain, quotes=pd.concat([chain.quotes, morning], ignore_index=True))
    smiles, _ = build_smiles(both)
    assert [s.root for s in smiles] == ["SPXW"] * len(CURVES)


def test_expiring_options_are_left_out(chain):
    late = pd.Timestamp("2026-06-12 10:00", tz=chain.time.tz)
    smiles, _ = build_smiles(replace(chain, time=late))
    assert len(smiles) == len(CURVES) - 1


def test_too_little_data(chain):
    first = chain.quotes[chain.quotes["expiry"] == chain.quotes["expiry"].min()]
    with pytest.raises(DataError, match="interest rate"):
        build_smiles(replace(chain, quotes=first))
    third = chain.quotes[chain.quotes["expiry"].dt.month == 10]
    with pytest.raises(DataError, match="fewer than two"):
        build_smiles(replace(chain, quotes=third))
    with pytest.raises(DataError):
        build_smiles(replace(chain, quotes=chain.quotes[chain.quotes["kind"] == "C"]))


def test_consistent_keeps_a_smooth_curve_and_drops_a_spike():
    k = np.linspace(-0.3, 0.2, 40)
    vol = 0.2 - 0.3 * k + k**2
    assert consistent(k, vol, np.full(40, 1e-3)).all()
    vol[17] += 0.02
    assert list(np.flatnonzero(~consistent(k, vol, np.full(40, 1e-3)))) == [17]


def test_real_chain():
    smiles, cleaning = build_smiles(snapshot())
    assert len(smiles) == 50
    assert cleaning.listed > cleaning.two_sided > cleaning.out_of_the_money > cleaning.consistent
    assert cleaning.consistent > 6000
    forwards = np.array([s.forward for s in smiles])
    assert (np.diff(forwards) > -2).all()  # carry is positive; the first days differ by cents
