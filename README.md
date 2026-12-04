# Yubi Challenge — Problem 1: High-Precision Bond Pricing Engine

Deterministic, vectorised bond pricing: term-sheet conventions → cash-flow schedules → price/yield/risk,
curve valuation with z-spread, and price elasticity of demand on a primary order book.

## Run (one command)

```bash
make run          # docker build (runs the 40 invariant tests) + demo + benchmark
```

No Docker? `make local` (pinned venv) · tests only: `make test`.
Outputs land in `out/` (`results.csv`, `elasticity.json`, `benchmark.json`). Full run ≈ 15 s.

## Execution flow

```
bonds.json (term sheets) ──► schedule.py   backward-from-maturity dates, stubs, EOM, business-day adjust
                                   │
market.json (settle, quotes)       ▼
                             pricing.prepare()   settlement-specific (t_i, CF_i, accrued)
                                   │
                                   ▼
                             BatchPricer         CSR-flattened arrays → numpy kernels
                              ├─ dirty/clean/accrued, duration, convexity, DV01
                              └─ solve_yield (safeguarded Newton on a guaranteed bracket)
curve.py       zero curve (log-linear DF / linear zero), curve PV, z-spread
elasticity.py  order book → Q(P) → dlnQ/dlnP, clearing price, revenue-max price, log-log fit
```

## Layout
`src/bondengine/` engine · `tests/` unit, edge-case, invariant tests · `data/sample/` sample term sheets & market data ·
`requirements.txt` fully pinned (incl. transitive) · `Dockerfile` pinned base image.

## Conventions
Per 100 nominal. Accrual on *unadjusted* dates, payment on *adjusted* dates. Street-convention yield
(period compounding at `f`, fractional first period, simple interest in the last coupon period). A coupon dated on the
settlement day is ex-coupon. Supported: ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA, 30/360 US, 30E/360;
Following / Modified Following / Preceding / Unadjusted; annual–monthly and zero-coupon; short first stub.

## Known limits
Long stubs, amortising/floating/callable structures and market-specific ex-coupon periods are out of scope.
