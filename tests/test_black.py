import numpy as np
import pytest

from svisurface.black import call_price, implied_variance, otm_price, vega

K = np.linspace(-1.5, 1.0, 26)


def test_textbook_price():
    # Hull: S = 42, K = 40, r = 10%, vol 20%, six months gives a call worth 4.76.
    forward = 42 * np.exp(0.05)
    price = np.exp(-0.05) * forward * call_price(np.log(np.array([40 / forward])), np.array([0.02]))
    assert price[0] == pytest.approx(4.76, abs=0.005)


@pytest.mark.parametrize("w", [1e-4, 0.01, 0.3, 2.0])
def test_implied_variance_inverts_the_price(w):
    k = K * np.sqrt(w)
    np.testing.assert_allclose(implied_variance(k, otm_price(k, np.full_like(k, w))), w, rtol=1e-8)


def test_impossible_prices_have_no_volatility():
    k = np.array([-0.1, 0.1, 0.1])
    assert np.isnan(implied_variance(k, np.array([0.0, 1.5, -0.1]))).all()


def test_vega_is_the_slope():
    w, h = 0.04, 1e-5
    up, down = (otm_price(K, np.full_like(K, (np.sqrt(w) + x) ** 2)) for x in (h, -h))
    np.testing.assert_allclose(vega(K, np.full_like(K, w)), (up - down) / (2 * h), atol=1e-8)
