"""Deterministic sample / synthetic data generators (seeded)."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

from .daycount import DayCount
from .io import bond_to_dict
from .schedule import BDC, Bond, add_months

# A few Indian-market-style public holidays for calendar tests (illustrative).
HOLIDAYS = frozenset(date.fromisoformat(d) for d in ["2026-01-26", "2026-08-15", "2026-10-02", "2026-12-25",
                                                     "2027-01-26", "2027-08-15", "2027-10-02", "2027-12-25"])

_DCS = [DayCount.D30_360_US, DayCount.ACT_ACT_ICMA, DayCount.ACT_365F, DayCount.ACT_360,
        DayCount.ACT_ACT_ISDA, DayCount.D30E_360]


def random_bonds(n: int, seed: int, settle: date = date(2026, 12, 4)) -> list[Bond]:
    rng = np.random.default_rng(seed)
    bonds = []
    for i in range(n):
        tenor_m = int(rng.integers(3, 12 * 30))
        age_m = int(rng.integers(0, 60))
        issue = add_months(settle, -age_m)
        freq = int(rng.choice([0, 1, 2, 2, 2, 4, 12]))
        mat = add_months(issue, max(tenor_m, 13) + (12 if age_m else 0))
        if mat <= settle:
            mat = add_months(settle, 12)
        bonds.append(Bond(
            id=f"SYN{i:06d}", issue=issue, maturity=mat,
            coupon=0.0 if freq == 0 else round(float(rng.uniform(0.01, 0.12)), 4),
            frequency=freq, day_count=_DCS[int(rng.integers(len(_DCS)))],
            bdc=BDC(rng.choice([b.value for b in BDC])), holidays=HOLIDAYS,
            eom=bool(rng.integers(2)), yield_freq=None,
        ))
    return bonds


def write_sample(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    settle = date(2026, 12, 4)
    named = [
        Bond("GSEC-7.10-2034", date(2024, 4, 8), date(2034, 4, 8), 0.071, 2, DayCount.D30_360_US, holidays=HOLIDAYS),
        Bond("CORP-9.25-2029", date(2025, 2, 28), date(2029, 2, 28), 0.0925, 4, DayCount.ACT_ACT_ICMA, eom=True, holidays=HOLIDAYS),
        Bond("NCD-10.5-2028", date(2026, 7, 15), date(2028, 7, 15), 0.105, 12, DayCount.ACT_365F, holidays=HOLIDAYS),
        Bond("ZCB-2031", date(2026, 1, 1), date(2031, 1, 1), 0.0, 0, DayCount.ACT_ACT_ISDA, holidays=HOLIDAYS),
        Bond("SDL-7.4-2027", date(2023, 3, 31), date(2027, 3, 31), 0.074, 1, DayCount.D30E_360, holidays=HOLIDAYS),
        Bond("STUB-8.0-2030", date(2026, 10, 20), date(2030, 6, 30), 0.08, 2, DayCount.ACT_360, holidays=HOLIDAYS),
    ]
    (root / "bonds.json").write_text(json.dumps([bond_to_dict(b) for b in named], indent=1))
    rng = np.random.default_rng(7)
    market = {
        "settle": settle.isoformat(),
        "curve": {"times": [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15], "method": "loglinear_df",
                  "zeros": [0.0560, 0.0575, 0.0590, 0.0610, 0.0625, 0.0650, 0.0670, 0.0690, 0.0700]},
        "quotes": {b.id: {"yield": round(0.065 + 0.012 * i, 4)} for i, b in enumerate(named)},
        "book": {"bond_id": "GSEC-7.10-2034", "target_size": 6000.0, "smoothing_bps": 2.0,
                 "limit_yields": [round(float(x), 5) for x in rng.normal(0.0715, 0.0035, 60)],
                 "sizes": [round(float(x), 1) for x in rng.uniform(50, 300, 60)]},
    }
    (root / "market.json").write_text(json.dumps(market, indent=1))
