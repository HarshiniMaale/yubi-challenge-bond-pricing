# Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** [Full Name]
**Institution & Roll Identifier:** [College Name | Roll Number]
**GitHub Repository Link:** [URL]
**Target Commit Hash:** [SHA]

## 1. Problem Definition
Turn a term sheet (dates, coupon, frequency, day-count, business-day rule) plus market data (quote, zero curve, order book) into correct, reproducible prices and risk at portfolio scale, and estimate price elasticity of demand for primary issuance.

## 2. Solution Approach with Use Case
A desk prices a 100k-bond book at a settlement date:
1. Load term sheets and market data (JSON).
2. Generate each schedule once (cached per term sheet).
3. Get clean/dirty/accrued, duration, convexity and DV01 from yields, or yields from clean prices.
4. Value against the zero curve and solve the z-spread.
5. For a new issue, read the order book: Q(P), elasticity, clearing price, revenue-maximising price.

Trade-offs: float64 vectorised kernel vs Decimal (speed; Decimal is the test oracle). Street yield convention (matches market quotes). Short first stub only; long stubs deferred.

## 3. User Interface
CLI (`python -m bondengine demo|price|bench`) with CSV/JSON output. No GUI.

## 4. System Architecture & Technical Approach
Dirty price per 100: P(y) = Σ CFᵢ·(1+y/f)^−(w+i), w = unexpired fraction of the current period. The last coupon period uses simple interest, CF/(1+w·y/f). Zero-coupon: 100/(1+y/f)^(f·yf). Accrued = 100·c·yf(start, settle).
- Schedules run backward from maturity with month arithmetic anchored at maturity, so end-of-month dates cannot drift (31 Aug → 28 Feb → 31 Aug).
- Accrual uses unadjusted dates, payment uses adjusted dates. A coupon dated on settlement day is ex-coupon.
- Bonds are flattened into CSR-style arrays and aggregated with `np.bincount`: branch-free, fixed summation order, bit-identical results.
- Yield solve: safeguarded Newton inside a maintained bracket. P is strictly decreasing in y on (−f, ∞), so the root is unique. Unreachable targets return NaN with ok=False.
- Curve: log-linear discount factors or linear zeros; z-spread by safeguarded Newton.
- Elasticity: logistic-smoothed order book gives differentiable Q(P); ε = dlnQ/dlnP by central difference; clearing price by bisection; revenue-max by golden section.

## 5. Invariants, Concurrency & Edge Conditions
40 passing tests enforce:
- **Parity:** float64 kernel vs 60-digit Decimal oracle, within 1e-12 relative, on 400 random bonds across every convention.
- **Determinism:** bit-identical across runs and batch permutations; single-bond equals batch.
- **Monotonicity:** price strictly decreasing in yield.
- **Round trip:** price→yield→price error below 1e-9, including −2% to 500% yields.
- **Closed forms:** par = 100 on a coupon date, annuity, zero-coupon, zero-yield price = ΣCF.
- **Risk:** duration, convexity, DV01 match finite differences.
- **Elasticity:** ε = −1 at revenue-max; demand non-increasing; clearing price is the tightest price covering the target.

Edge cases: Feb-end 30/360 rules, ISDA year split (61/365 + 121/366), ICMA stubs, weekend/holiday/month-end rolls, matured or pre-issue settlement (rejected), ex-coupon day, empty batch, non-positive or NaN prices.

## 6. Empirical Benchmarks
Environment: 2 vCPU x86-64, Python 3.13, numpy 2.5.3, single process. Data: 5,000 seeded synthetic term sheets (all conventions, 3m–30y) tiled ×20 with random yields: 100,000 bonds, 4.6M cash-flow rows.

| Operation | p50 | Throughput |
|---|---|---|
| Price + risk kernel | 64 ms (p95 88 ms) | ≈1.55M bonds/s |
| Yield solve (100% converged) | 3.15 s | ≈32k bonds/s |
| Schedule generation (Python) | — | ≈6.9k bonds/s |

Max yield round-trip error 2.7e-15. Order-book demo: ε at revenue-max price = −1.001. `make run` takes about 15 s. Caveat: tiling repeats term sheets, so this measures kernel throughput, not schedule diversity.

## 7. Trade-Off Analysis & Scalability Limits
Trade-offs: Python preparation separated from the vectorised kernel (flexibility vs speed); CSR arrays trade memory (~48 B/row) for speed.

Bottlenecks at 10× (1M bonds, 46M rows):
- Schedule generation (~150 s): cache by term-sheet hash, vectorise date arithmetic or move to Rust, shard across processes.
- Yield solve iterates converged rows too: compact to the active set and seed with approximate YTM (estimated 3–5× gain, not measured).
- Memory (≥2 GB): fixed-size shards; the problem is parallel per bond.

## 8. AI Assistance Audit Log
Tool: Claude (Sonnet 5.5) for scaffolding, code and tests.
1. **Wrong test oracle.** AI expected 33 days for 30E/360, 2007-02-28→2007-03-31. The engine returned 32, which is correct: 30·1 + (30−28). I verified by hand and fixed the test, not the code.
2. **Vacuous assertions.** The first draft contained `assert … or True`, which can never fail. I replaced it with real checks (pay dates are business days, not holidays).
3. **Wrong unreachable case.** AI used price 1e12 as unreachable, but the bracket (y ≥ −0.9f) permits prices to ~1e20. I changed it to 1e30.

[Candidate: add your own review notes before submitting.]
