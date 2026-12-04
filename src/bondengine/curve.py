"""Zero curve (continuous compounding) and curve-based valuation / z-spread."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .schedule import Bond, generate_schedule


@dataclass(frozen=True)
class ZeroCurve:
    times: np.ndarray  # years, strictly increasing, > 0
    zeros: np.ndarray  # continuously compounded zero rates
    method: str = "loglinear_df"  # or "linear_zero"

    def __post_init__(self) -> None:
        if len(self.times) != len(self.zeros) or len(self.times) == 0:
            raise ValueError("times/zeros length mismatch")
        if np.any(np.diff(self.times) <= 0) or self.times[0] <= 0:
            raise ValueError("curve times must be positive and strictly increasing")
        if self.method not in ("loglinear_df", "linear_zero"):
            raise ValueError(f"unknown interpolation {self.method}")

    def zero(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        if self.method == "linear_zero":
            return np.interp(t, self.times, self.zeros)  # flat extrapolation
        # linear in t*z == log-linear in discount factor; flat zero before first node
        tz = np.interp(t, np.concatenate([[0.0], self.times]), np.concatenate([[0.0], self.times * self.zeros]))
        beyond = t > self.times[-1]
        tz = np.where(beyond, t * self.zeros[-1], tz)
        with np.errstate(all="ignore"):
            z = np.where(t > 0, tz / t, self.zeros[0])
        return z

    def df(self, t: np.ndarray, spread: float = 0.0) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        return np.exp(-(self.zero(t) + spread) * t)


def curve_cashflows(b: Bond, settle: date) -> tuple[np.ndarray, np.ndarray]:
    """(time in ACT/365F years from settle to payment date, amount per 100)
    for cash flows paid strictly after settlement."""
    rows = [((p.pay - settle).days / 365.0, p.amount) for p in generate_schedule(b) if p.pay > settle]
    if not rows:
        raise ValueError(f"{b.id}: no cash flows after {settle}")
    t, cf = zip(*rows)
    return np.array(t), np.array(cf)


def curve_dirty(b: Bond, settle: date, curve: ZeroCurve, spread: float = 0.0) -> float:
    t, cf = curve_cashflows(b, settle)
    return float(np.sum(cf * curve.df(t, spread)))


def solve_z_spread(b: Bond, settle: date, curve: ZeroCurve, dirty: float, tol: float = 1e-12) -> float:
    """Constant continuously-compounded spread s with PV(curve + s) = dirty."""
    t, cf = curve_cashflows(b, settle)
    base = cf * curve.df(t)
    lo, hi = -0.5, 5.0
    f = lambda s: float(np.sum(base * np.exp(-s * t))) - dirty  # noqa: E731
    if not (f(lo) >= 0 >= f(hi)):
        raise ValueError(f"{b.id}: dirty price {dirty} outside z-spread bracket")
    s = 0.0
    for _ in range(100):
        e = f(s)
        lo, hi = (s, hi) if e > 0 else (lo, s)
        d = -float(np.sum(t * base * np.exp(-s * t)))
        step = s - e / d if d != 0 else 0.5 * (lo + hi)
        s_new = step if lo <= step <= hi else 0.5 * (lo + hi)
        if abs(s_new - s) < tol:
            return s_new
        s = s_new
    return s
