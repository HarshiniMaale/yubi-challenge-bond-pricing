"""Price elasticity of demand for a primary-market order book.

Each investor i bids size_i and will buy if the yield offered y(P) >= limit_i.
Demand at price P is the sum of sizes, smoothed with a logistic kernel of width
`smoothing_bps` so Q(P) is differentiable and monotone decreasing in P.
Elasticity e(P) = dlnQ/dlnP (negative); revenue P*Q peaks where e = -1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pricing import BatchPricer, Prepared


@dataclass(frozen=True)
class OrderBook:
    limit_yields: np.ndarray  # decimal yields
    sizes: np.ndarray
    smoothing_bps: float = 2.0

    def demand_at_yield(self, y: np.ndarray) -> np.ndarray:
        s = self.smoothing_bps * 1e-4
        z = (np.asarray(y)[:, None] - self.limit_yields[None, :]) / s
        return (self.sizes[None, :] / (1.0 + np.exp(-np.clip(z, -700, 700)))).sum(axis=1)


class DemandCurve:
    """Demand as a function of clean price for one bond."""

    def __init__(self, prepared: Prepared, book: OrderBook):
        self.p, self.book = prepared, book

    def yields(self, clean: np.ndarray) -> np.ndarray:
        clean = np.atleast_1d(np.asarray(clean, dtype=np.float64))
        y, ok = BatchPricer([self.p] * len(clean)).yield_from_clean(clean)
        if not ok.all():
            raise ValueError("price outside invertible range")
        return y

    def demand(self, clean) -> np.ndarray:
        return self.book.demand_at_yield(self.yields(clean))

    def elasticity(self, clean, h: float = 1e-4) -> np.ndarray:
        """Central difference of ln Q wrt ln P."""
        c = np.atleast_1d(np.asarray(clean, dtype=np.float64))
        up, dn = c * (1 + h), c * (1 - h)
        return (np.log(self.demand(up)) - np.log(self.demand(dn))) / (np.log1p(h) - np.log1p(-h))

    def clearing_price(self, target_size: float, lo: float = 1.0, hi: float = 200.0) -> float:
        """Highest clean price at which demand still covers target_size."""
        if self.demand(lo)[0] < target_size:
            raise ValueError("book cannot cover target size at any price in range")
        if self.demand(hi)[0] >= target_size:
            return hi
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if self.demand(mid)[0] >= target_size else (lo, mid)
        return lo

    def revenue_max_price(self, lo: float = 50.0, hi: float = 150.0) -> float:
        grid = np.linspace(lo, hi, 401)
        rev = grid * self.demand(grid)
        i = int(np.argmax(rev))
        a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        g = (np.sqrt(5) - 1) / 2
        for _ in range(60):  # golden-section refine
            c, d = b - g * (b - a), a + g * (b - a)
            if c * self.demand(c)[0] > d * self.demand(d)[0]:
                b = d
            else:
                a = c
        return 0.5 * (a + b)


def fit_constant_elasticity(prices: np.ndarray, qty: np.ndarray) -> tuple[float, float, float]:
    """OLS on ln Q = ln k + e ln P. Returns (elasticity e, scale k, R^2)."""
    x, y = np.log(prices), np.log(qty)
    A = np.vstack([x, np.ones_like(x)]).T
    (e, lnk), *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ np.array([e, lnk])
    r2 = 1.0 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum())
    return float(e), float(np.exp(lnk)), r2
