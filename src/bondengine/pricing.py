"""Yield <-> price kernel: street-convention compounding, vectorised over bonds.

Conventions (per 100 nominal):
  dirty = sum_i CF_i / (1 + y/f)^(w + i),  w = 1 - elapsed fraction of current period
  single remaining coupon (last period): dirty = CF / (1 + w*y/f)   (simple interest)
  zero coupon: dirty = 100 / (1 + y/f)^(f * yf(settle, maturity))
  accrued = 100 * coupon * yf(period_start, settle);  clean = dirty - accrued
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .daycount import DayCount, year_fraction
from .schedule import PER100, Bond, Period, generate_schedule


@dataclass(frozen=True)
class Prepared:
    """Settlement-specific cash flows in the form the numeric kernel consumes."""

    bond_id: str
    t: np.ndarray  # periods (in units of 1/f) from settle to each cash flow
    cf: np.ndarray  # cash flow per 100
    f: int  # compounding frequency
    accrued: float
    simple: bool  # single-coupon-left simple-interest convention
    coupon: float


def _accrual_yf(p: Period, d1: date, d2: date, b: Bond) -> float:
    return year_fraction(d1, d2, b.day_count, p.ref_start, p.ref_end, b.frequency)


def prepare(b: Bond, settle: date, schedule: list[Period] | None = None) -> Prepared:
    if settle < b.issue:
        raise ValueError(f"{b.id}: settlement {settle} before issue {b.issue}")
    sched = schedule if schedule is not None else generate_schedule(b)
    rem = [p for p in sched if p.end > settle]
    if not rem:
        raise ValueError(f"{b.id}: matured on or before settlement {settle}")
    f = b.comp_freq
    if b.frequency == 0:
        dc = DayCount.ACT_ACT_ISDA if b.day_count == DayCount.ACT_ACT_ICMA else b.day_count
        yf = year_fraction(settle, b.maturity, dc)
        return Prepared(b.id, np.array([yf * f]), np.array([PER100]), f, 0.0, False, 0.0)

    cur = rem[0]
    elapsed = _accrual_yf(cur, cur.start, settle, b)
    whole = _accrual_yf(cur, cur.start, cur.end, b)
    frac = elapsed / whole
    n = len(rem)
    t = (1.0 - frac) + np.arange(n, dtype=np.float64)
    cf = np.array([p.amount for p in rem], dtype=np.float64)
    accrued = PER100 * b.coupon * elapsed
    # Use the day-count-consistent stub coupon for accrued when first period is a stub
    return Prepared(b.id, t, cf, f, accrued, n == 1, b.coupon)


class BatchPricer:
    """Flattened (CSR-style) cash-flow arrays; every op is a numpy kernel
    so results are independent of batch order and bit-reproducible."""

    Y_HI = 10.0

    def __init__(self, items: list[Prepared]):
        self.n = len(items)
        lens = np.fromiter((len(p.t) for p in items), dtype=np.int64, count=self.n)
        self.bidx = np.repeat(np.arange(self.n), lens)
        self.t = np.concatenate([p.t for p in items]) if self.n else np.empty(0)
        self.cf = np.concatenate([p.cf for p in items]) if self.n else np.empty(0)
        self.f = np.array([p.f for p in items], dtype=np.float64)
        self.accrued = np.array([p.accrued for p in items], dtype=np.float64)
        self.coupon = np.array([p.coupon for p in items], dtype=np.float64)
        simple = np.array([p.simple for p in items], dtype=bool)
        self.simple_row = simple[self.bidx]
        self.fr = self.f[self.bidx]

    # -- core kernels -------------------------------------------------------
    def _terms(self, y: np.ndarray):
        yb = y[self.bidx] / self.fr
        with np.errstate(all="ignore"):
            base = 1.0 + yb
            disc_c = base ** (-self.t)
            disc_s = 1.0 / (1.0 + self.t * yb)
        return base, np.where(self.simple_row, disc_s, disc_c)

    def dirty(self, y: np.ndarray) -> np.ndarray:
        _, disc = self._terms(np.asarray(y, dtype=np.float64))
        with np.errstate(all="ignore"):  # bracket probes at y -> -f may overflow to inf by design
            return np.bincount(self.bidx, weights=self.cf * disc, minlength=self.n)

    def derivs(self, y: np.ndarray):
        """Return dirty, dP/dy, d2P/dy2."""
        y = np.asarray(y, dtype=np.float64)
        base, disc = self._terms(y)
        pv = self.cf * disc
        with np.errstate(all="ignore"):
            d1_c = -self.t / self.fr * pv / base
            d2_c = self.t * (self.t + 1.0) / self.fr**2 * pv / base**2
            s = 1.0 + self.t * (y[self.bidx] / self.fr)
            d1_s = -self.cf * (self.t / self.fr) / s**2
            d2_s = 2.0 * self.cf * (self.t / self.fr) ** 2 / s**3
        d1 = np.where(self.simple_row, d1_s, d1_c)
        d2 = np.where(self.simple_row, d2_s, d2_c)
        agg = lambda w: np.bincount(self.bidx, weights=w, minlength=self.n)  # noqa: E731
        return agg(pv), agg(d1), agg(d2)

    def clean(self, y: np.ndarray) -> np.ndarray:
        return self.dirty(y) - self.accrued

    def risk(self, y: np.ndarray) -> dict[str, np.ndarray]:
        p, d1, d2 = self.derivs(y)
        mod = -d1 / p
        return {
            "dirty": p,
            "clean": p - self.accrued,
            "accrued": self.accrued,
            "mod_duration": mod,
            "macaulay": mod * (1.0 + np.asarray(y) / self.f),
            "convexity": d2 / p,
            "dv01": -d1 * 1e-4,
        }

    # -- inverse -------------------------------------------------------------
    def solve_yield(self, dirty_target: np.ndarray, tol: float = 1e-13, max_iter: int = 200):
        """Safeguarded Newton (bisection fallback) on a guaranteed bracket.

        Price is strictly decreasing in y on (-f, inf), so the root is unique.
        Returns (yields, ok_mask). ok=False => target outside representable
        range [price(Y_HI), price(-0.9 f)] or non-positive.
        """
        tgt = np.asarray(dirty_target, dtype=np.float64)
        lo = -0.9 * self.f
        hi = np.full(self.n, self.Y_HI)
        valid = (tgt > 0) & np.isfinite(tgt)
        valid &= (self.dirty(lo) >= tgt) & (self.dirty(hi) <= tgt)
        y = np.clip(np.where(self.coupon > 0, self.coupon, 0.05), lo + 1e-6, hi - 1e-6)
        for _ in range(max_iter):
            p, d1, _ = self.derivs(y)
            err = p - tgt
            lo = np.where(err > 0, y, lo)
            hi = np.where(err <= 0, y, hi)
            with np.errstate(all="ignore"):
                step = y - err / d1
            bad = ~np.isfinite(step) | (step < lo) | (step > hi)
            y_new = np.where(bad, 0.5 * (lo + hi), step)
            done = np.max(np.abs(y_new - y)[valid], initial=0.0) < tol
            y = y_new
            if done:
                break
        y = np.where(valid, y, np.nan)
        return y, valid

    def yield_from_clean(self, clean: np.ndarray):
        return self.solve_yield(np.asarray(clean, dtype=np.float64) + self.accrued)
