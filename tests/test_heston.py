from math import exp, factorial, log

import numpy as np
import pytest
from scipy.special import ndtr

from svisurface.black import implied_variance
from svisurface.heston import (
    BUCKETS,
    Bates,
    Heston,
    bucket,
    calibrate,
    expiry_weights,
    model_price,
    model_vol,
    parameters,
)

FANG = Heston(v0=0.0175, theta=0.0398, kappa=1.5768, xi=0.5751, rho=-0.5711)


@pytest.mark.parametrize(("years", "price"), [(1.0, 5.785155450), (10.0, 22.318945791)])
def test_published_heston_prices(years, price):
    """Fang and Oosterlee (2008): spot and strike 100, no interest."""
    found = 100 * model_price(FANG, np.zeros(1), years, 0.03 * years)
    assert found[0] == pytest.approx(price, abs=1e-7)


def test_the_scale_does_not_change_the_price():
    k = np.linspace(-0.3, 0.2, 11)
    a, b = (model_price(FANG, k, 0.5, level) for level in (0.01, 0.03))
    np.testing.assert_allclose(a, b, atol=1e-9)


def test_constant_variance_gives_black():
    calm = Heston(v0=0.04, theta=0.04, kappa=1.0, xi=0.01, rho=0.0)
    k = np.linspace(-0.4, 0.4, 9)
    np.testing.assert_allclose(model_vol(calm, k, 0.5, 0.02), 0.2, atol=1e-4)


def merton_call(strike, vol, years, jumps, mean, spread):
    """Merton (1976): a weighted sum of Black prices, one for each number of jumps."""
    drift, total = exp(mean + spread**2 / 2) - 1, 0.0
    for n in range(60):
        rate = jumps * years * (1 + drift)
        s = np.sqrt(vol**2 * years + n * spread**2)
        f = exp(-jumps * drift * years + n * log(1 + drift))
        d = log(f / strike) / s + s / 2
        # In the measure of the call the jump count has mean ``rate``.
        weight = exp(-rate) * rate**n / factorial(n)
        plain = exp(-jumps * years) * (jumps * years) ** n / factorial(n)
        total += weight * ndtr(d) - strike * plain * ndtr(d - s)
    return total


def test_bates_matches_the_merton_series():
    model = Bates(0.04, 0.04, 1.0, 0.01, 0.0, jumps=1.5, jump_mean=-0.08, jump_vol=0.1)
    k = np.array([0.0, 0.05, 0.2])
    expected = [merton_call(exp(x), 0.2, 0.5, 1.5, -0.08, 0.1) for x in k]
    np.testing.assert_allclose(model_price(model, k, 0.5, 0.03), expected, atol=2e-6)


def test_jumps_steepen_short_smiles():
    jumpy = Bates(*parameters(FANG).values(), jumps=1.0, jump_mean=-0.1, jump_vol=0.05)
    years = 5 / 252
    level = implied_variance(np.zeros(1), model_price(FANG, np.zeros(1), years, 4e-4))[0]
    k = np.array([-3 * np.sqrt(level), 0.0])
    plain, jumps = (np.ptp(model_vol(m, k, years, level)) for m in (FANG, jumpy))
    assert jumps > 1.5 * plain


def test_buckets_share_the_weight(smiles):
    assert [bucket(d) for d in (0, 14, 91, 365)] == list(BUCKETS)
    weights = expiry_weights(smiles)
    assert weights.sum() == pytest.approx(1)
    names = np.array([bucket(s.days) for s in smiles])
    assert {round(weights[names == n].sum(), 9) for n in set(names)} == {0.25}


@pytest.mark.parametrize("kind", [Heston, Bates])
def test_calibration_recovers_the_model(smiles, kind):
    truth = Heston(0.02, 0.05, 3.0, 0.9, -0.7)
    if kind is Bates:
        truth = Bates(0.02, 0.05, 3.0, 0.7, -0.7, 1.0, -0.08, 0.06)
    priced = []
    for s in smiles:
        k = s.k * 1.5
        vol = model_vol(truth, k, s.years, 0.03 * s.years)
        priced.append(
            type(s)(
                s.expiry,
                s.root,
                s.days,
                s.years,
                s.forward,
                1.0,
                s.strike,
                k,
                vol - 1e-3,
                vol,
                vol + 1e-3,
            )
        )
    found = calibrate(kind, priced)
    assert found.feller == pytest.approx(truth.feller, rel=0.05)
    for name, value in parameters(truth).items():
        assert parameters(found)[name] == pytest.approx(value, rel=0.05), name
