"""Business-day calendars, term sheets and cash-flow schedule generation."""
from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum

from .daycount import DayCount, year_fraction

PER100 = 100.0  # all amounts are per 100 of nominal


class BDC(str, Enum):
    UNADJUSTED = "unadjusted"
    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified_following"
    PRECEDING = "preceding"


def is_business_day(d: date, holidays: frozenset[date]) -> bool:
    return d.weekday() < 5 and d not in holidays


def adjust(d: date, bdc: BDC, holidays: frozenset[date] = frozenset()) -> date:
    if bdc == BDC.UNADJUSTED or is_business_day(d, holidays):
        return d
    step = timedelta(days=-1 if bdc == BDC.PRECEDING else 1)
    x = d
    while not is_business_day(x, holidays):
        x += step
    if bdc == BDC.MODIFIED_FOLLOWING and x.month != d.month:
        x = d
        while not is_business_day(x, holidays):
            x -= timedelta(days=1)
    return x


def add_months(d: date, n: int, eom: bool = False) -> date:
    total = d.year * 12 + d.month - 1 + n
    y, m = divmod(total, 12)
    m += 1
    last = calendar.monthrange(y, m)[1]
    if eom and d.day == calendar.monthrange(d.year, d.month)[1]:
        return date(y, m, last)
    return date(y, m, min(d.day, last))


@dataclass(frozen=True)
class Bond:
    """Term sheet. `frequency` = coupons/year (0 => zero coupon)."""

    id: str
    issue: date
    maturity: date
    coupon: float  # annual rate as decimal, e.g. 0.065
    frequency: int = 2
    day_count: DayCount = DayCount.D30_360_US
    bdc: BDC = BDC.MODIFIED_FOLLOWING
    holidays: frozenset[date] = field(default_factory=frozenset)
    eom: bool = False
    yield_freq: int | None = None  # compounding freq for yield; default = frequency (2 for zeros)

    def __post_init__(self) -> None:
        if self.frequency not in (0, 1, 2, 4, 12):
            raise ValueError(f"{self.id}: unsupported frequency {self.frequency}")
        if self.maturity <= self.issue:
            raise ValueError(f"{self.id}: maturity must be after issue")
        if self.coupon < 0:
            raise ValueError(f"{self.id}: negative coupon")
        if self.frequency == 0 and self.coupon != 0:
            raise ValueError(f"{self.id}: zero-coupon bond must have coupon 0")

    @property
    def comp_freq(self) -> int:
        return self.yield_freq or self.frequency or 2


@dataclass(frozen=True)
class Period:
    start: date  # unadjusted accrual start
    end: date  # unadjusted accrual end
    pay: date  # adjusted payment date
    ref_start: date  # notional regular period (ICMA)
    ref_end: date
    coupon_amt: float  # per 100
    principal: float  # per 100, nonzero only on last period

    @property
    def amount(self) -> float:
        return self.coupon_amt + self.principal


def generate_schedule(b: Bond) -> list[Period]:
    """Backward-from-maturity schedule, short first stub, unadjusted accrual
    dates, adjusted payment dates. Month arithmetic is anchored on maturity
    (never iterated) so end-of-month clamping cannot drift."""
    dc = b.day_count
    if b.frequency == 0:
        pay = adjust(b.maturity, b.bdc, b.holidays)
        return [Period(b.issue, b.maturity, pay, b.issue, b.maturity, 0.0, PER100)]

    step = 12 // b.frequency
    gen: list[date] = []
    k = 0
    while True:
        d = add_months(b.maturity, -k * step, b.eom)
        if d <= b.issue:
            break
        gen.append(d)
        k += 1
    first_ref_start = d  # notional start of the first (possibly short) period
    bounds = [b.issue] + gen[::-1]
    periods: list[Period] = []
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        ref_s = first_ref_start if i == 0 else s
        yf = year_fraction(s, e, dc, ref_s, e, b.frequency)
        coupon = PER100 * b.coupon * yf
        last = i == len(bounds) - 2
        periods.append(
            Period(s, e, adjust(e, b.bdc, b.holidays), ref_s, e, coupon, PER100 if last else 0.0)
        )
    return periods
