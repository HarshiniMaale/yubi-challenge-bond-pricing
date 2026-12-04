"""Day-count conventions. All functions are pure and deterministic."""
from __future__ import annotations

import calendar
from datetime import date
from enum import Enum


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"
    D30_360_US = "30/360 US"
    D30E_360 = "30E/360"


def _is_last_feb(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def _ydays(y: int) -> int:
    return 366 if calendar.isleap(y) else 365


def days_30_360(d1: date, d2: date, conv: DayCount) -> int:
    dd1, dd2 = d1.day, d2.day
    if conv == DayCount.D30_360_US:
        if _is_last_feb(d1) and _is_last_feb(d2):
            dd2 = 30
        if _is_last_feb(d1):
            dd1 = 30
        if dd2 == 31 and dd1 >= 30:
            dd2 = 30
        if dd1 == 31:
            dd1 = 30
    else:  # 30E/360
        dd1 = min(dd1, 30)
        dd2 = min(dd2, 30)
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def _act_act_isda(d1: date, d2: date) -> float:
    if d1 == d2:
        return 0.0
    if d1 > d2:
        return -_act_act_isda(d2, d1)
    if d1.year == d2.year:
        return (d2 - d1).days / _ydays(d1.year)
    frac = (date(d1.year + 1, 1, 1) - d1).days / _ydays(d1.year)
    frac += d2.year - d1.year - 1
    frac += (d2 - date(d2.year, 1, 1)).days / _ydays(d2.year)
    return frac


def year_fraction(
    d1: date,
    d2: date,
    conv: DayCount,
    ref_start: date | None = None,
    ref_end: date | None = None,
    freq: int | None = None,
) -> float:
    """Year fraction from d1 to d2.

    ACT/ACT ICMA needs the reference (notional regular) period and coupon
    frequency: yf = days / (freq * days_in_reference_period).
    """
    if conv == DayCount.ACT_360:
        return (d2 - d1).days / 360.0
    if conv == DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    if conv == DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if conv == DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not freq:
            raise ValueError("ACT/ACT ICMA requires ref_start, ref_end and freq")
        return (d2 - d1).days / (freq * (ref_end - ref_start).days)
    return days_30_360(d1, d2, conv) / 360.0
