"""Invariant tests for the pricing kernel."""
from datetime import date
from decimal import Decimal, getcontext

import numpy as np
import pytest

from bondengine import BDC, BatchPricer, Bond, DayCount, PricingEngine, prepare
from bondengine.sample import random_bonds

D = date
SETTLE = D(2026, 12, 4)
getcontext().prec = 60


def ref_dirty_decimal(p, y: float) -> Decimal:
    """Independent 60-digit reference for the numeric kernel."""
    yy, f = Decimal(y), Decimal(p.f)
    if p.simple:
        return Decimal(float(p.cf[0])) / (1 + Decimal(float(p.t[0])) * yy / f)
    base = 1 + yy / f
    return sum(Decimal(float(c)) * base ** (-Decimal(float(t))) for c, t in zip(p.cf, p.t))


def test_par_bond_on_coupon_date_prices_at_100():
    b = Bond("P", D(2024, 4, 8), D(2034, 4, 8), 0.07, 2, DayCount.D30_360_US, BDC.UNADJUSTED)
    pr = prepare(b, D(2026, 4, 8))  # coupon date => accrued 0
    bp = BatchPricer([pr])
    assert pr.accrued == 0.0
    assert bp.clean(np.array([0.07]))[0] == pytest.approx(100.0, abs=1e-10)


def test_closed_form_annuity():
    b = Bond("C", D(2026, 6, 15), D(2036, 6, 15), 0.06, 2, DayCount.D30_360_US, BDC.UNADJUSTED)
    pr = prepare(b, D(2026, 6, 15))
    y, f, n = 0.05, 2, 20
    v = 1 / (1 + y / f)
    expect = 3 * (1 - v**n) / (y / f) + 100 * v**n
    assert BatchPricer([pr]).dirty(np.array([y]))[0] == pytest.approx(expect, abs=1e-10)


def test_zero_coupon_closed_form():
    b = Bond("Z", D(2026, 1, 1), D(2031, 1, 1), 0.0, 0, DayCount.ACT_ACT_ISDA)
    pr = prepare(b, SETTLE)
    from bondengine import year_fraction
    yf = year_fraction(SETTLE, b.maturity, DayCount.ACT_ACT_ISDA)
    expect = 100 / (1 + 0.08 / 2) ** (2 * yf)
    assert BatchPricer([pr]).dirty(np.array([0.08]))[0] == pytest.approx(expect, rel=1e-13)
    assert pr.accrued == 0.0


def test_last_coupon_period_uses_simple_interest():
    b = Bond("L", D(2026, 1, 15), D(2027, 1, 15), 0.06, 1, DayCount.D30_360_US, BDC.UNADJUSTED)
    pr = prepare(b, D(2026, 12, 4))
    assert pr.simple and len(pr.cf) == 1
    w = pr.t[0]
    assert BatchPricer([pr]).dirty(np.array([0.05]))[0] == pytest.approx(106 / (1 + w * 0.05), rel=1e-14)


def test_decimal_parity_over_random_book():
    bonds = random_bonds(400, seed=5)
    prep = PricingEngine().prepare_all(bonds, SETTLE)
    y = np.random.default_rng(3).uniform(-0.01, 0.15, len(bonds))
    got = BatchPricer(prep).dirty(y)
    for p, yi, g in zip(prep, y, got):
        ref = ref_dirty_decimal(p, float(yi))
        assert abs(Decimal(float(g)) - ref) / ref < Decimal("1e-12")


def test_price_strictly_decreasing_in_yield():
    prep = PricingEngine().prepare_all(random_bonds(200, seed=8), SETTLE)
    bp = BatchPricer(prep)
    grid = np.linspace(-0.02, 0.2, 40)
    prices = np.array([bp.dirty(np.full(bp.n, g)) for g in grid])
    assert (np.diff(prices, axis=0) < 0).all()


def test_yield_price_roundtrip_random_book():
    bonds = random_bonds(1500, seed=21)
    eng = PricingEngine()
    y = np.random.default_rng(4).uniform(0.0, 0.18, len(bonds))
    r = eng.price_from_yields(bonds, SETTLE, y)
    y2, ok = eng.yields_from_clean(bonds, SETTLE, r["clean"])
    assert ok.all()
    assert np.max(np.abs(y2 - y)) < 1e-9


def test_batch_order_independence_bitwise():
    bonds = random_bonds(300, seed=2)
    y = np.random.default_rng(9).uniform(0.01, 0.12, 300)
    eng = PricingEngine()
    a = eng.price_from_yields(bonds, SETTLE, y)["dirty"]
    perm = np.random.default_rng(0).permutation(300)
    b = eng.price_from_yields([bonds[i] for i in perm], SETTLE, y[perm])["dirty"]
    assert np.array_equal(a[perm], b)  # exactly equal, not approx


def test_single_equals_batch_and_runs_are_deterministic():
    bonds = random_bonds(50, seed=3)
    y = np.full(50, 0.07)
    eng = PricingEngine()
    batch = eng.price_from_yields(bonds, SETTLE, y)["dirty"]
    again = eng.price_from_yields(bonds, SETTLE, y)["dirty"]
    assert np.array_equal(batch, again)
    for i in (0, 17, 49):
        one = eng.price_from_yields([bonds[i]], SETTLE, y[i:i + 1])["dirty"][0]
        assert one == batch[i]


def test_duration_and_convexity_match_finite_differences():
    prep = PricingEngine().prepare_all(random_bonds(100, seed=6), SETTLE)
    bp = BatchPricer(prep)
    y, h = np.full(bp.n, 0.07), 1e-5
    r = bp.risk(y)
    up, dn, mid = bp.dirty(y + h), bp.dirty(y - h), bp.dirty(y)
    assert np.allclose(r["mod_duration"], -(up - dn) / (2 * h) / mid, rtol=1e-6)
    assert np.allclose(r["convexity"], (up - 2 * mid + dn) / h**2 / mid, rtol=1e-4)
    assert np.allclose(r["dv01"], (dn - up) / (2 * h) * 1e-4, rtol=1e-6)
    assert (r["macaulay"] > 0).all() and (r["mod_duration"] > 0).all()


def test_accrued_bounded_by_one_period_coupon_and_clean_le_dirty():
    for b in random_bonds(300, seed=14):
        if b.frequency == 0:
            continue
        pr = prepare(b, SETTLE)
        assert 0 <= pr.accrued <= 100 * b.coupon * 1.0 + 1e-9
        assert pr.accrued <= pr.cf[0] + 1e-9  # never exceeds the coupon being accrued towards


def test_settle_on_coupon_date_is_ex_coupon():
    b = Bond("E", D(2024, 4, 8), D(2034, 4, 8), 0.07, 2, DayCount.D30_360_US, BDC.UNADJUSTED)
    pr = prepare(b, D(2026, 10, 8))
    assert pr.accrued == 0.0 and pr.t[0] == 1.0  # a coupon dated today is not owed to the buyer
    assert len(pr.cf) == 15  # 2026-10-08 coupon excluded


def test_matured_and_pre_issue_rejected():
    b = Bond("M", D(2020, 1, 1), D(2026, 12, 4), 0.05, 2)
    with pytest.raises(ValueError):
        prepare(b, D(2026, 12, 4))
    with pytest.raises(ValueError):
        prepare(Bond("F", D(2027, 1, 1), D(2030, 1, 1), 0.05), D(2026, 12, 4))


def test_unreachable_prices_flagged_not_garbage():
    pr = prepare(Bond("U", D(2024, 1, 1), D(2034, 1, 1), 0.05, 2), SETTLE)
    bp = BatchPricer([pr, pr, pr])
    y, ok = bp.solve_yield(np.array([-5.0, 0.0, 1e30]))  # non-positive, zero, above price(-0.9 f)
    assert not ok.any() and np.isnan(y).all()
    y, ok = bp.solve_yield(np.array([95.0, np.nan, 95.0]))
    assert ok[0] and not ok[1] and ok[2]


def test_negative_and_extreme_yields():
    pr = prepare(Bond("N", D(2024, 1, 1), D(2034, 1, 1), 0.01, 2), SETTLE)
    bp = BatchPricer([pr])
    for y in (-0.02, 0.0, 0.5, 5.0):
        p = bp.dirty(np.array([y]))
        back, ok = bp.solve_yield(p)
        assert ok[0] and back[0] == pytest.approx(y, abs=1e-9)


def test_zero_yield_price_is_sum_of_cash_flows():
    pr = prepare(Bond("S", D(2024, 1, 1), D(2034, 1, 1), 0.05, 2, bdc=BDC.UNADJUSTED), SETTLE)
    assert BatchPricer([pr]).dirty(np.array([0.0]))[0] == pytest.approx(pr.cf.sum(), rel=1e-14)


def test_empty_batch():
    bp = BatchPricer([])
    assert bp.dirty(np.empty(0)).shape == (0,)
