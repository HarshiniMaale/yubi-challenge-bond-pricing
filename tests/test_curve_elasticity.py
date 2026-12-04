from datetime import date

import numpy as np
import pytest

from bondengine import (BDC, BatchPricer, Bond, DayCount, DemandCurve, OrderBook, ZeroCurve, curve_dirty,
                        fit_constant_elasticity, prepare, solve_z_spread)

D = date
SETTLE = D(2026, 12, 4)
BOND = Bond("G", D(2024, 4, 8), D(2034, 4, 8), 0.071, 2, DayCount.D30_360_US, BDC.UNADJUSTED)


def curve(method="loglinear_df"):
    return ZeroCurve(np.array([0.5, 1, 2, 5, 10]), np.array([0.05, 0.055, 0.06, 0.065, 0.07]), method)


def test_flat_curve_discount_factors():
    c = ZeroCurve(np.array([1.0, 10.0]), np.array([0.06, 0.06]))
    t = np.array([0.1, 1, 3.3, 10, 25])
    assert np.allclose(c.df(t), np.exp(-0.06 * t), rtol=1e-14)


@pytest.mark.parametrize("method", ["loglinear_df", "linear_zero"])
def test_curve_hits_nodes_and_df_decreasing(method):
    c = curve(method)
    assert np.allclose(c.zero(c.times), c.zeros)
    t = np.linspace(0.01, 30, 500)
    assert (np.diff(c.df(t)) < 0).all()


def test_invalid_curves_rejected():
    with pytest.raises(ValueError):
        ZeroCurve(np.array([2.0, 1.0]), np.array([0.05, 0.05]))
    with pytest.raises(ValueError):
        ZeroCurve(np.array([0.0, 1.0]), np.array([0.05, 0.05]))


def test_z_spread_round_trip_and_sign():
    c = curve()
    base = curve_dirty(BOND, SETTLE, c)
    assert solve_z_spread(BOND, SETTLE, c, base) == pytest.approx(0.0, abs=1e-10)
    for s in (-0.01, 0.0025, 0.04):
        assert solve_z_spread(BOND, SETTLE, c, curve_dirty(BOND, SETTLE, c, s)) == pytest.approx(s, abs=1e-10)
    assert curve_dirty(BOND, SETTLE, c, 0.01) < base  # wider spread => lower price


def test_z_spread_out_of_bracket_raises():
    with pytest.raises(ValueError):
        solve_z_spread(BOND, SETTLE, curve(), 1e-6)


def _book(seed=1, n=60):
    rng = np.random.default_rng(seed)
    return OrderBook(rng.normal(0.0715, 0.0035, n), rng.uniform(50, 300, n), 2.0)


def test_demand_decreasing_in_price():
    dc = DemandCurve(prepare(BOND, SETTLE), _book())
    wide = dc.demand(np.linspace(85, 115, 60))
    assert (np.diff(wide) <= 0).all() and wide[0] > wide[-1]  # saturates flat at low prices
    active = np.linspace(94, 104, 60)  # where the book's mass sits: strictly decreasing
    assert (np.diff(dc.demand(active)) < 0).all()
    assert (dc.elasticity(active) < 0).all()


def test_revenue_max_has_unit_elasticity():
    dc = DemandCurve(prepare(BOND, SETTLE), _book())
    p = dc.revenue_max_price()
    assert dc.elasticity(p)[0] == pytest.approx(-1.0, abs=5e-3)
    assert p * dc.demand(p)[0] >= max(0.999 * q * dc.demand(q)[0] for q in (p - 1, p + 1))


def test_clearing_price_covers_target_and_is_tight():
    dc = DemandCurve(prepare(BOND, SETTLE), _book())
    target = 6000.0
    p = dc.clearing_price(target)
    assert dc.demand(p)[0] >= target - 1e-6
    assert dc.demand(p + 0.01)[0] < target  # highest such price
    with pytest.raises(ValueError):
        dc.clearing_price(1e12)


def test_constant_elasticity_fit_recovers_parameters():
    rng = np.random.default_rng(0)
    p = np.linspace(90, 110, 50)
    q = 5000 * (p / 100) ** -3.5 * np.exp(rng.normal(0, 0.01, 50))
    e, k, r2 = fit_constant_elasticity(p, q)
    assert e == pytest.approx(-3.5, abs=0.1) and r2 > 0.99


def test_price_yield_demand_consistency():
    pr = prepare(BOND, SETTLE)
    dc = DemandCurve(pr, _book())
    y = dc.yields(np.array([95.0, 100.0]))
    assert y[0] > y[1]  # lower price => higher yield
    assert np.allclose(BatchPricer([pr, pr]).clean(y), [95.0, 100.0], atol=1e-9)
