"""`python -m bondengine demo` : end-to-end run on sample data + benchmark."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np

from .curve import curve_dirty, solve_z_spread
from .elasticity import DemandCurve
from .engine import PricingEngine
from .io import load_bonds, load_market
from .pricing import BatchPricer, prepare
from .sample import random_bonds, write_sample


def _pct(a: list[float], q: float) -> float:
    return float(np.percentile(np.array(a), q))


def run_pricing(data: Path, out: Path) -> None:
    bonds = load_bonds(data / "bonds.json")
    mk = load_market(data / "market.json")
    settle = mk["settle"]
    eng = PricingEngine()
    ys = np.array([mk["quotes"][b.id]["yield"] for b in bonds])
    r = eng.price_from_yields(bonds, settle, ys)
    back, ok = eng.yields_from_clean(bonds, settle, r["clean"])
    rows = []
    for i, b in enumerate(bonds):
        cd = curve_dirty(b, settle, mk["curve"])
        zs = solve_z_spread(b, settle, mk["curve"], float(r["dirty"][i]))
        rows.append({"id": b.id, "yield": ys[i], "clean": r["clean"][i], "accrued": r["accrued"][i],
                     "dirty": r["dirty"][i], "mod_dur": r["mod_duration"][i], "macaulay": r["macaulay"][i],
                     "convexity": r["convexity"][i], "dv01": r["dv01"][i],
                     "curve_dirty": cd, "z_spread_bp": zs * 1e4, "yield_roundtrip_err": abs(back[i] - ys[i])})
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.10f}" if isinstance(v, float) else v) for k, v in row.items()})
    print(f"{'bond':<16}{'yield%':>8}{'clean':>10}{'accrued':>9}{'modDur':>8}{'zSprd bp':>10}")
    for row in rows:
        print(f"{row['id']:<16}{row['yield']*100:8.3f}{row['clean']:10.4f}{row['accrued']:9.4f}"
              f"{row['mod_dur']:8.3f}{row['z_spread_bp']:10.1f}")

    # Demand elasticity on the primary book
    bond = next(b for b in bonds if b.id == mk["book_bond"])
    dc = DemandCurve(prepare(bond, settle), mk["book"])
    p_clear = dc.clearing_price(mk["book_target_size"])
    p_rev = dc.revenue_max_price()
    e_clear = float(dc.elasticity(p_clear)[0])
    e_rev = float(dc.elasticity(p_rev)[0])
    print(f"\nOrder book {bond.id}: clearing clean price {p_clear:.4f} (elasticity {e_clear:.2f}); "
          f"revenue-max price {p_rev:.4f} (elasticity {e_rev:.3f}, expect ~ -1)")
    (out / "elasticity.json").write_text(json.dumps(
        {"clearing_price": p_clear, "elasticity_at_clearing": e_clear,
         "revenue_max_price": p_rev, "elasticity_at_revenue_max": e_rev}, indent=1))


def run_benchmark(out: Path, n_distinct: int = 5000, tile: int = 20, repeats: int = 7) -> dict:
    settle = __import__("datetime").date(2026, 12, 4)
    bonds = random_bonds(n_distinct, seed=2026, settle=settle)
    eng = PricingEngine()
    t0 = time.perf_counter()
    prep = eng.prepare_all(bonds, settle)
    t_prep = time.perf_counter() - t0
    pool = prep * tile  # same term sheets, independent yields -> N = n_distinct*tile
    bp = BatchPricer(pool)
    rng = np.random.default_rng(1)
    y = rng.uniform(0.02, 0.14, bp.n)
    lat_price, lat_solve = [], []
    for _ in range(repeats):
        t = time.perf_counter(); p = bp.dirty(y); lat_price.append(time.perf_counter() - t)
    for _ in range(max(3, repeats // 2)):
        t = time.perf_counter(); y2, ok = bp.solve_yield(p); lat_solve.append(time.perf_counter() - t)
    err = float(np.nanmax(np.abs(y2 - y)))
    res = {
        "bonds_priced": int(bp.n), "cashflow_rows": int(len(bp.t)),
        "schedule_prep_bonds_per_s": n_distinct / t_prep,
        "price_p50_ms": _pct(lat_price, 50) * 1e3, "price_p95_ms": _pct(lat_price, 95) * 1e3,
        "price_throughput_bonds_per_s": bp.n / _pct(lat_price, 50),
        "yield_solve_p50_ms": _pct(lat_solve, 50) * 1e3,
        "yield_solve_throughput_bonds_per_s": bp.n / _pct(lat_solve, 50),
        "yield_roundtrip_max_abs_err": err, "solve_converged_frac": float(ok.mean()),
        "env": {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(),
                "cpu_count": __import__("os").cpu_count()},
    }
    (out / "benchmark.json").write_text(json.dumps(res, indent=1))
    print("\nBenchmark:")
    for k, v in res.items():
        if k != "env":
            print(f"  {k}: {v:,.4f}" if isinstance(v, float) else f"  {k}: {v:,}")
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="bondengine")
    ap.add_argument("cmd", choices=["demo", "price", "bench"])
    ap.add_argument("--data", default="data/sample")
    ap.add_argument("--out", default="out")
    a = ap.parse_args(argv)
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not (data / "bonds.json").exists():
        write_sample(data)
    if a.cmd in ("demo", "price"):
        run_pricing(data, out)
    if a.cmd in ("demo", "bench"):
        run_benchmark(out)


if __name__ == "__main__":
    main()
