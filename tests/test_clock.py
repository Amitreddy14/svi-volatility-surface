import pandas as pd
import pytest

from svisurface.chain import MARKET
from svisurface.clock import SESSIONS, trading_years


def sessions(start, end):
    return SESSIONS * trading_years(pd.Timestamp(start, tz=MARKET), pd.Timestamp(end, tz=MARKET))


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("2026-06-01 09:30", "2026-06-01 16:00", 0.75),  # one session, without the night before
        ("2026-06-01 16:00", "2026-06-02 09:30", 0.25),  # one night
        ("2026-06-01 16:00", "2026-06-02 16:00", 1),
        ("2026-06-05 16:00", "2026-06-08 16:00", 1),  # a weekend adds nothing
        ("2026-06-06 12:00", "2026-06-07 12:00", 0),
        ("2026-06-07 12:00", "2026-06-08 16:00", 1),
        ("2026-06-01 12:45", "2026-06-01 16:00", 0.375),  # half the session is left
        ("2026-12-24 13:20", "2026-12-28 16:00", 1),  # early close, holiday and weekend
        ("2026-04-02 16:00", "2026-04-06 16:00", 1),  # Good Friday
        ("2026-11-27 13:00", "2026-11-30 16:00", 1),  # early close after Thanksgiving
        ("2026-12-31 16:00", "2027-01-04 16:00", 1),
        ("2025-12-31 16:00", "2026-12-31 16:00", 251),  # the real count for 2026
    ],
)
def test_trading_time(start, end, expected):
    assert sessions(start, end) == pytest.approx(expected)


def test_time_adds_up():
    whole = sessions("2026-06-01 11:00", "2026-09-18 09:30")
    parts = sessions("2026-06-01 11:00", "2026-07-06 14:00")
    assert whole == pytest.approx(parts + sessions("2026-07-06 14:00", "2026-09-18 09:30"))
