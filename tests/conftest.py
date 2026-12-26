import numpy as np
import pandas as pd
import pytest

from svisurface.black import otm_price
from svisurface.chain import COLUMNS, MARKET, Chain
from svisurface.clock import trading_years
from svisurface.quotes import Smile

NOW = pd.Timestamp("2026-06-01 12:00", tz=MARKET)
SPOT, RATE = 7000.0, 0.04
CURVES = {  # SVI parameters without arbitrage, by expiry
    "2026-06-12": (0.00005, 0.012, -0.5, 0.0, 0.03),
    "2026-07-31": (0.0006, 0.04, -0.5, 0.01, 0.08),
    "2026-10-30": (0.002, 0.08, -0.5, 0.02, 0.14),
    "2027-02-26": (0.004, 0.11, -0.5, 0.03, 0.2),
    "2027-06-30": (0.006, 0.13, -0.5, 0.04, 0.25),
}


def variance(day: str, k: np.ndarray) -> np.ndarray:
    a, b, rho, m, sigma = CURVES[day]
    return a + b * (rho * (k - m) + np.hypot(k - m, sigma))


def forward(day: str) -> float:
    return SPOT * np.exp(0.03 * (pd.Timestamp(day, tz=MARKET) - NOW).days / 365)


@pytest.fixture(scope="session")
def chain() -> Chain:
    """A chain priced from known curves, so the truth is known."""
    rows = []
    for day in CURVES:
        expiry = pd.Timestamp(f"{day} 16:00", tz=MARKET)
        f = forward(day)
        d = np.exp(-RATE * (expiry - NOW) / pd.Timedelta(days=365))
        width = np.sqrt(variance(day, np.zeros(1))[0])
        strikes = np.unique(np.round(f * np.exp(np.linspace(-3 * width, 2 * width, 50)) / 5) * 5)
        k = np.log(strikes / f)
        otm = d * f * otm_price(k, variance(day, k))
        call = np.where(k >= 0, otm, otm + d * (f - strikes))
        for kind, price in (("C", call), ("P", call - d * (f - strikes))):
            rows += [
                ("SPXW", expiry, kind, x, p * 0.998, p * 1.002)
                for x, p in zip(strikes, price, strict=True)
            ]
    return Chain(SPOT, NOW, pd.DataFrame(rows, columns=COLUMNS))


@pytest.fixture(scope="session")
def smiles() -> list[Smile]:
    """The same curves as clean smiles."""
    out = []
    for day in CURVES:
        expiry = pd.Timestamp(f"{day} 16:00", tz=MARKET)
        years, days = trading_years(NOW, expiry), (expiry - NOW) / pd.Timedelta(days=1)
        k = np.linspace(-3, 2, 30) * np.sqrt(variance(day, np.zeros(1))[0])
        vol = np.sqrt(variance(day, k) / years)
        f = forward(day)
        out.append(
            Smile(
                expiry, "SPXW", days, years, f, 0.99, f * np.exp(k), k, vol - 1e-3, vol, vol + 1e-3
            )
        )
    return out
