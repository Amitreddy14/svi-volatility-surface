import numpy as np
import pytest

from svisurface import surface as module
from svisurface.black import call_price
from svisurface.chain import snapshot
from svisurface.quotes import build_smiles
from svisurface.surface import Surface, fit_free, fit_surface
from svisurface.svi import SVI, error


@pytest.fixture(scope="module")
def surface(smiles):
    return fit_surface(smiles)


def test_surface_is_free_of_arbitrage(surface):
    check = surface.arbitrage()
    assert check.free
    assert len(check.butterfly) == len(check.calendar) + 1 == len(surface.curves)


def test_prices_between_expiries_have_no_arbitrage(surface):
    """Checked on prices, without using any of the formulas that built the surface."""
    strikes = np.linspace(0.7, 1.4, 281)
    earlier = np.maximum(1 - strikes, 0)
    for t in np.linspace(surface.years[0], surface.years[-1], 30):
        price = call_price(np.log(strikes), surface.variance(np.log(strikes), t))
        slope = np.diff(price) / np.diff(strikes)
        assert (slope <= 1e-9).all()
        assert (slope >= -1 - 1e-9).all()
        assert (np.diff(slope) >= -1e-7).all()  # butterflies cost something
        assert (price >= earlier - 1e-9).all()  # and so does waiting
        earlier = price


def test_meets_the_curves_and_moves_evenly(surface):
    k = np.linspace(-0.2, 0.2, 9)
    for t, curve in zip(surface.years, surface.curves, strict=True):
        np.testing.assert_allclose(surface.variance(k, t), curve.variance(k))
    t0, t1 = surface.years[1:3]
    zero = np.zeros(1)
    w0, w, w1 = (surface.variance(zero, t)[0] for t in (t0, (t0 + t1) / 2, t1))
    assert w == pytest.approx((w0 + w1) / 2)
    np.testing.assert_allclose(surface.vol(k, t0) ** 2 * t0, surface.variance(k, t0))


def test_forward_and_range(surface, smiles):
    assert surface.forward(smiles[2].years) == pytest.approx(smiles[2].forward)
    for t in (surface.years[0] / 2, surface.years[-1] * 2):
        with pytest.raises(ValueError, match="covers"):
            surface.variance(np.zeros(1), t)


def test_crossing_curves_are_caught():
    flat, steep = SVI(0.02, 0.01, 0, 0, 0.1), SVI(0.021, 0.001, 0, 0, 0.1)
    check = Surface(np.array([0.1, 0.2]), np.ones(2), (flat, steep)).arbitrage()
    assert check.calendar[0] < 0
    assert not check.free


def test_a_failed_check_is_an_error(smiles, monkeypatch):
    monkeypatch.setattr(
        module, "fit", lambda smile, earlier=None: SVI(-0.041, 0.1331, 0.306, 0.3586, 0.4153)
    )
    with pytest.raises(ValueError, match="arbitrage"):
        fit_surface(smiles[:2])


def test_real_chain():
    """Twelve real expiries across the whole range, noise and all."""
    smiles = build_smiles(snapshot())[0][::4]
    fitted, free = fit_surface(smiles), fit_free(smiles)
    assert fitted.arbitrage().free
    assert not free.arbitrage().free
    misses = [100 * error(c, s) for c, s in zip(fitted.curves, smiles, strict=True)]
    assert np.median(misses) < 0.25
