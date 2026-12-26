from dataclasses import replace

import numpy as np
import pytest

from conftest import CURVES
from svisurface.svi import SVI, error, fit, wide_grid

#: Axel Vogt's example (Gatheral and Jacquier, 2014): looks harmless, has negative density.
VOGT = SVI(-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)


def test_density_factor_matches_finite_differences():
    curve = SVI(*CURVES["2026-10-30"])
    k, h = np.linspace(-0.4, 0.4, 41), 1e-4
    w, up, down = (curve.variance(k + x) for x in (0, h, -h))
    first, second = (up - down) / (2 * h), (up - 2 * w + down) / h**2
    g = (1 - k * first / (2 * w)) ** 2 - first**2 / 4 * (1 / w + 0.25) + second / 2
    np.testing.assert_allclose(curve.density_factor(k), g, rtol=1e-5)


def test_wings_lowest_and_skew():
    curve, far = SVI(*CURVES["2027-02-26"]), np.array([-1e4, 1e4])
    left, right = curve.wings
    np.testing.assert_allclose(curve.variance(far) / 1e4, [left, right], rtol=1e-3)
    assert curve.lowest == pytest.approx(curve.variance(np.linspace(-1, 1, 200001)).min())
    slope = np.diff(curve.variance(np.array([-1e-5, 1e-5])))[0] / 2e-5
    assert curve.skew == pytest.approx(slope)


def test_known_example_has_arbitrage():
    assert VOGT.density_factor(np.linspace(-1.5, 1.5, 301)).min() < 0


def test_fit_recovers_a_clean_curve(smiles):
    for smile in smiles:
        assert error(fit(smile), smile) < 2e-5
        assert error(fit(smile, free=True), smile) < 2e-5


def test_fit_removes_butterfly_arbitrage(smiles):
    k = np.linspace(-1.3, 1.3, 40)
    vol = np.sqrt(VOGT.variance(k))
    smile = replace(
        smiles[-1], years=1.0, strike=np.exp(k), k=k, bid=vol - 1e-3, mid=vol, ask=vol + 1e-3
    )
    grid = wide_grid(0.1, 4001)
    free, fitted = fit(smile, free=True), fit(smile)
    assert free.density_factor(grid).min() < 0
    assert fitted.density_factor(grid).min() >= 0
    assert error(fitted, smile) < 0.01


def test_fit_stays_above_the_earlier_expiry(smiles):
    # The later expiry is quoted 30% too cheap, so its own best fit would cross the earlier one.
    early, late = smiles[1], smiles[2]
    cheap = np.sqrt(0.7 * fit(early).variance(late.k) / late.years)
    late = replace(late, bid=cheap - 1e-3, mid=cheap, ask=cheap + 1e-3)
    before = fit(early)
    grid = wide_grid(0.05, 4001)
    assert (fit(late).variance(grid) < before.variance(grid)).any()
    assert (fit(late, earlier=before).variance(grid) >= before.variance(grid)).all()
