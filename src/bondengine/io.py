"""JSON loaders / serialisers for term sheets, curves and order books."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

from .curve import ZeroCurve
from .daycount import DayCount
from .elasticity import OrderBook
from .schedule import BDC, Bond


def bond_from_dict(d: dict) -> Bond:
    return Bond(
        id=d["id"],
        issue=date.fromisoformat(d["issue"]),
        maturity=date.fromisoformat(d["maturity"]),
        coupon=float(d["coupon"]),
        frequency=int(d.get("frequency", 2)),
        day_count=DayCount(d.get("day_count", DayCount.D30_360_US.value)),
        bdc=BDC(d.get("bdc", BDC.MODIFIED_FOLLOWING.value)),
        holidays=frozenset(date.fromisoformat(h) for h in d.get("holidays", [])),
        eom=bool(d.get("eom", False)),
        yield_freq=d.get("yield_freq"),
    )


def bond_to_dict(b: Bond) -> dict:
    return {
        "id": b.id, "issue": b.issue.isoformat(), "maturity": b.maturity.isoformat(),
        "coupon": b.coupon, "frequency": b.frequency, "day_count": b.day_count.value,
        "bdc": b.bdc.value, "holidays": sorted(h.isoformat() for h in b.holidays),
        "eom": b.eom, "yield_freq": b.yield_freq,
    }


def load_market(path: str | Path) -> dict:
    """market.json: {"settle": ..., "curve": {...}, "quotes": {bond_id: {"yield"|"clean": x}}, "book": {...}}"""
    raw = json.loads(Path(path).read_text())
    out = {"settle": date.fromisoformat(raw["settle"]), "quotes": raw["quotes"]}
    c = raw["curve"]
    out["curve"] = ZeroCurve(np.array(c["times"], float), np.array(c["zeros"], float), c.get("method", "loglinear_df"))
    bk = raw["book"]
    out["book"] = OrderBook(np.array(bk["limit_yields"], float), np.array(bk["sizes"], float), bk.get("smoothing_bps", 2.0))
    out["book_bond"] = raw["book"]["bond_id"]
    out["book_target_size"] = raw["book"]["target_size"]
    return out


def load_bonds(path: str | Path) -> list[Bond]:
    return [bond_from_dict(d) for d in json.loads(Path(path).read_text())]
