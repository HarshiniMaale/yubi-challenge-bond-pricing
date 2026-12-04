from datetime import date

import pytest

from bondengine import BDC, Bond, DayCount, adjust, generate_schedule, year_fraction
from bondengine.schedule import add_months
from bondengine.sample import random_bonds

D = date


def test_act_act_isda_textbook_example():
    # ISDA definitions example: 2003-11-01 -> 2004-05-01 = 61/365 + 121/366
    assert year_fraction(D(2003, 11, 1), D(2004, 5, 1), DayCount.ACT_ACT_ISDA) == pytest.approx(61 / 365 + 121 / 366, abs=1e-15)


def test_simple_actual_conventions():
    assert year_fraction(D(2026, 1, 1), D(2026, 7, 1), DayCount.ACT_360) == 181 / 360
    assert year_fraction(D(2024, 1, 1), D(2025, 1, 1), DayCount.ACT_365F) == 366 / 365


def test_30_360_exact():
    from bondengine.daycount import days_30_360
    assert days_30_360(D(2007, 1, 31), D(2007, 2, 28), DayCount.D30_360_US) == 28
    assert days_30_360(D(2007, 2, 28), D(2007, 3, 31), DayCount.D30_360_US) == 30
    assert days_30_360(D(2007, 2, 28), D(2007, 3, 31), DayCount.D30E_360) == 32  # d1 stays 28, d2 31->30: 30*1 + (30-28)
    assert days_30_360(D(2007, 2, 28), D(2007, 2, 28), DayCount.D30_360_US) == 0
    assert days_30_360(D(2026, 1, 1), D(2027, 1, 1), DayCount.D30E_360) == 360


def test_icma_regular_period_is_exactly_one_over_f():
    s, e = D(2026, 4, 8), D(2026, 10, 8)
    assert year_fraction(s, e, DayCount.ACT_ACT_ICMA, s, e, 2) == pytest.approx(0.5, abs=1e-15)


def test_icma_requires_reference_period():
    with pytest.raises(ValueError):
        year_fraction(D(2026, 1, 1), D(2026, 2, 1), DayCount.ACT_ACT_ICMA)


def test_business_day_conventions():
    sat, hol = D(2026, 8, 15), frozenset([D(2026, 12, 25)])  # Saturday
    assert adjust(sat, BDC.FOLLOWING, hol) == D(2026, 8, 17)
    assert adjust(sat, BDC.PRECEDING, hol) == D(2026, 8, 14)
    assert adjust(sat, BDC.UNADJUSTED, hol) == sat
    # month-end Saturday: modified following must not roll into next month
    assert adjust(D(2026, 10, 31), BDC.MODIFIED_FOLLOWING) == D(2026, 10, 30)
    assert adjust(D(2026, 10, 31), BDC.FOLLOWING) == D(2026, 11, 2)
    assert adjust(D(2026, 12, 25), BDC.FOLLOWING, hol) == D(2026, 12, 28)  # holiday Fri + weekend


def test_add_months_no_drift_and_eom():
    assert add_months(D(2026, 8, 31), -6) == D(2026, 2, 28)
    assert add_months(D(2026, 8, 31), -12) == D(2025, 8, 31)  # anchored, no drift
    assert add_months(D(2026, 2, 28), 6, eom=True) == D(2026, 8, 31)
    assert add_months(D(2026, 2, 28), 6, eom=False) == D(2026, 8, 28)


def test_schedule_regular_and_stub():
    b = Bond("A", D(2026, 10, 20), D(2030, 6, 30), 0.08, 2, DayCount.D30_360_US, BDC.UNADJUSTED)
    s = generate_schedule(b)
    assert s[0].start == b.issue and s[0].end == D(2026, 12, 30)  # short first stub
    assert s[0].ref_start == D(2026, 6, 30)
    assert s[-1].end == b.maturity and s[-1].principal == 100.0
    assert all(s[i].end == s[i + 1].start for i in range(len(s) - 1))  # contiguous
    assert sum(p.principal for p in s) == 100.0
    # stub coupon is pro-rated: 70 days (30/360) of an 8% coupon
    assert s[0].coupon_amt == pytest.approx(100 * 0.08 * 70 / 360)


def test_schedule_zero_coupon():
    s = generate_schedule(Bond("Z", D(2026, 1, 1), D(2031, 1, 1), 0.0, 0))
    assert len(s) == 1 and s[0].amount == 100.0


def test_pay_dates_adjusted_but_accrual_unadjusted():
    b = Bond("B", D(2026, 1, 1), D(2027, 1, 31), 0.06, 2, bdc=BDC.FOLLOWING)  # 2026-07-31 is Fri; 2027-01-31 Sun
    s = generate_schedule(b)
    assert s[-1].end == D(2027, 1, 31) and s[-1].pay == D(2027, 2, 1)


def test_invalid_term_sheets_rejected():
    with pytest.raises(ValueError):
        Bond("X", D(2026, 1, 1), D(2025, 1, 1), 0.05)
    with pytest.raises(ValueError):
        Bond("X", D(2025, 1, 1), D(2026, 1, 1), 0.05, 3)
    with pytest.raises(ValueError):
        Bond("X", D(2025, 1, 1), D(2026, 1, 1), 0.05, 0)


def test_random_schedules_are_well_formed():
    for b in random_bonds(300, seed=11):
        s = generate_schedule(b)
        assert s[0].start == b.issue and s[-1].end == b.maturity
        assert all(p.start < p.end for p in s)
        assert all(p.coupon_amt >= 0 for p in s)
        assert all(p.pay.weekday() < 5 for p in s if b.bdc != BDC.UNADJUSTED)  # adjusted pay dates are business days
        assert all(p.pay not in b.holidays for p in s if b.bdc != BDC.UNADJUSTED)
