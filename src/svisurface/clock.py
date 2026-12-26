"""Time to expiry in trading days.

Prices barely move while the market is shut. On a calendar clock an option that lives over a
weekend looks far less volatile than its neighbors, which has nothing to do with the smile.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)

SESSIONS = 252  # trading days in a year
OVERNIGHT = 0.25  # share of a trading day's variance that arrives before the open; an assumption
OPEN, CLOSE, EARLY_CLOSE = 9.5, 16.0, 13.0


class _Exchange(AbstractHolidayCalendar):
    rules = [  # noqa: RUF012
        Holiday("New Year", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


@lru_cache
def _holidays(first: int, last: int) -> np.ndarray[tuple[int], np.dtype[np.datetime64]]:
    days = _Exchange().holidays(pd.Timestamp(first, 1, 1), pd.Timestamp(last, 12, 31))
    return days.to_numpy().astype("datetime64[D]")


def _closes(day: pd.Timestamp) -> float:
    christmas_eve = (day.month, day.day) == (12, 24)
    before_july_4 = (day.month, day.day) == (7, 3)
    after_thanksgiving = day.month == 11 and day.weekday() == 4 and 23 <= day.day <= 29
    return EARLY_CLOSE if christmas_eve or before_july_4 or after_thanksgiving else CLOSE


def trading_years(start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Trading time between two moments in New York, in years."""
    holidays = _holidays(start.year, end.year + 1)

    def left_today(moment: pd.Timestamp) -> float:
        if not np.is_busday(np.datetime64(moment.date()), holidays=holidays):
            return 0.0
        hour = moment.hour + moment.minute / 60 + moment.second / 3600
        if hour < OPEN:
            return 1.0
        return (1 - OVERNIGHT) * max(0.0, 1 - (hour - OPEN) / (_closes(moment) - OPEN))

    whole = np.busday_count(start.date(), end.date(), holidays=holidays)
    counted = left_today(start) - left_today(end)
    if np.is_busday(np.datetime64(start.date()), holidays=holidays):
        whole -= 1  # the count includes the first day, which is only partly left
    if np.is_busday(np.datetime64(end.date()), holidays=holidays):
        whole += 1
    return float(whole + counted) / SESSIONS
