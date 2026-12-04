"""High-level API: price a portfolio of term sheets from yields or clean prices."""
from __future__ import annotations

from datetime import date

import numpy as np

from .pricing import BatchPricer, Prepared, prepare
from .schedule import Bond, generate_schedule


class PricingEngine:
    """Caches the (expensive, scalar) schedule generation per bond; pricing
    itself is a single vectorised pass. Output order == input order."""

    def __init__(self) -> None:
        self._sched: dict[Bond, list] = {}

    def prepare_all(self, bonds: list[Bond], settle: date) -> list[Prepared]:
        out = []
        for b in bonds:
            s = self._sched.get(b)
            if s is None:
                s = self._sched[b] = generate_schedule(b)
            out.append(prepare(b, settle, s))
        return out

    def price_from_yields(self, bonds: list[Bond], settle: date, yields) -> dict[str, np.ndarray]:
        bp = BatchPricer(self.prepare_all(bonds, settle))
        return bp.risk(np.asarray(yields, dtype=np.float64))

    def yields_from_clean(self, bonds: list[Bond], settle: date, clean) -> tuple[np.ndarray, np.ndarray]:
        bp = BatchPricer(self.prepare_all(bonds, settle))
        return bp.yield_from_clean(np.asarray(clean, dtype=np.float64))
