# Stage 1: feature engineering and selection consultation

Status: **decisions taken 2 Dec (see DECISIONS.md, "feature configuration and selection method"). The chosen
families are now implemented in `research/features.py` (`build_all`). The "Implemented" column below shows the state
before that.**
Written 2 Dec 2026, on development data only (before about 2 Dec 23:06 UTC). The frozen holdout was not read.

Sections:

1. [Data facts that constrain everything](#1-data-facts-that-constrain-everything)
2. [Research hypothesis: draft for DECISIONS.md entry 1](#2-research-hypothesis-draft-for-decisionsmd-entry-1)
3. [Raw variables and what is already implemented](#3-raw-variables-and-what-is-already-implemented)
4. [Feature catalogue F1–F11](#4-feature-catalogue)
5. [Configurations A–D](#5-configurations)
6. [Feature selection methods and recommendation](#6-feature-selection)
7. [Hyperparameter search strategy](#7-hyperparameter-search)
8. [Scope against the time budget](#8-scope-against-the-time-budget)
9. [Decisions I need from you](#9-decisions-i-need-from-you)

Notation:

* t is a 1-second grid point on receive time. "(t−w, t]" means messages with `ts_local` in that interval.
* b, a are the best bid and ask prices; q^b, q^a their sizes. m = (b+a)/2 is the mid.
* Suffix `_s` is spot, `_p` is perp.
* In the suitability columns: R = ridge, T = trees (LightGBM, XGBoost, CatBoost), N = neural sequence models.
* Each suitability column takes ✓, ~ or ✗. ✓ means a good fit; ~ means usable with care; ✗ means a poor fit.
* "Impl." says whether the feature already exists in `research/features.py`.

---

## 1. Data facts that constrain everything

Measured on 2 Dec over the development data so far (30 Nov 11:51 → 2 Dec 12:00 UTC), with `research.grid`.
These are descriptive statistics only; no model was fitted.

**Grid and labels:**

| Quantity | Value |
|---|---|
| Grid seconds | 173,305 |
| Seconds with any stream stale (> 10 s silent) | 7,078 (4.1%): the sleep and the two internet outages |
| Usable rows (all streams fresh from t − 300 s to t + h) | 163,935 (h = 5); 163,835 (h = 30) |
| y5 | std 2.07 bp, **24.6% exactly zero**, \|y\| > 1 bp: 41%, \|y\| > 2 bp: 20%, kurtosis 13 |
| y30 | std 5.37 bp, 1.1% zero, \|y\| > 3 bp: 45%, \|y\| > 5 bp: 25%, kurtosis 8 |
| 1 s spot mid returns | std 0.83 bp, **autocorrelation +0.12 at lag 1, +0.03 at lag 2** |

The positive autocorrelation means short-term continuation, consistent with spot repricing gradually after
information arrives.

**Book and trades:**

| Quantity | Spot | Perp |
|---|---|---|
| Spread = 1 tick | 99.84% of seconds (0.0017 bp) | 99.69% (0.017 bp) |
| bookTicker updates per second (mean / median) | 220 / 143 | 694 / 415 |
| aggTrades per second | 14.6 | 25.1 |
| Traded notional (30 Nov 11:51 → 2 Dec 11:20) | **$2.7 bn** | **$26.6 bn (9.7× spot)** |
| Median best-level size (BTC) | 2.5 | 3.8 |
| Seconds in which the mid changed | 34% | 41% |

The 10-level spot depth book spans 35–278 ticks (median 97) between levels 1 and 10. So the deeper book is
**sparse**, not one level per tick, and book-gap and slope features have real variation.

**Correlations among the 10 implemented features** (usable rows):

| Pair | ρ | Meaning |
|---|---|---|
| ret_spot_5s – ret_perp_5s | 0.97 | near-duplicate; their difference is Δbasis |
| ofi_spot_5s – ret_spot_5s | 0.80 | the contemporaneous OFI–price relation of CKS (2014) |
| ofi_spot_5s – ret_perp_5s | 0.81 | |
| qi_spot – qi_perp | 0.61 | |
| qi_spot – basis_dev | 0.58 | a bid-heavy spot book coincides with perp trading rich to spot |
| flow_perp_5s – ret_spot_5s | 0.53 | |
| all others | < 0.5 | |

**What this implies:**

* **Spread features carry almost no information**: the spread is one tick > 99.6% of the time in both markets.
  Drop spot spread, micro-price deviation (QI × a constant) and OFI × spread.
* **A quarter of 5 s labels are exactly zero.** The zero share is relevant to loss choice and to directional
  accuracy (rows with |y| ≤ θ are excluded anyway). A two-stage "move / no move" model is a possible extension.
* **Effective sample size is small.**
  * About 205k usable 1 s rows are expected once development data runs to the holdout bound (2 Dec 23:06 UTC).
  * Because labels overlap, that is only about **41k independent 5 s outcomes and about 6.8k independent 30 s
    outcomes**.
  * Anything with thousands of free parameters will overfit at 30 s. This is the strongest argument for compact
    models and for the core path in §8.
* **The perp dominates trading** (9.7× notional), and **spot returns continue at 1 s**. Both support the
  perp-leads-spot mechanism, but neither proves it. That is a hypothesis to test, not a finding.

**Hardware and cost.** The machine is an Apple M5 with 10 cores, 16 GB RAM and no CUDA (PyTorch could use Apple's
MPS backend). These are estimates, not measurements:

* **Grid build:** the 1 s grid for all four streams builds from the raw Parquet in 25 s.
* **100 ms sequence array:** about 2.1 M steps × 14 channels × 4 B ≈ 120 MB for the whole development period.
* **Small GRU:** hidden 32, 100 steps, about 200k samples. Roughly 0.5–2 min per epoch on CPU; about 1–2 h for 5
  outer folds × 2 horizons × 3 sizes with early stopping.
* **LightGBM:** about 40 features, 150k rows, shallow trees. Seconds to tens of seconds per fit; a 12-configuration
  grid × 5 folds × 2 horizons ≈ 15–30 min.
* **Feature build:**
  * Perp event-level OFI (about 115 M bookTicker rows) is the slowest, at a few minutes per full pass.
  * Signatures and Hawkes intensities are seconds to a minute.

---

## 2. Research hypothesis: draft for DECISIONS.md entry 1

The brief needs **one** falsifiable question, with a mechanism and a falsification criterion, committed before
modelling. Your decomposition, *future return = linear + nonlinear + temporal + noise*, is a research
*programme*. To be falsifiable it needs a specific mechanism for each correction term, and a result fixed in advance
that would count against it. Below is a draft for you to edit. It is your entry, so rewrite it in your own words.

> **Hypothesis.** On Binance BTCUSDT spot, the out-of-sample errors of a ridge forecast built from
> best-level book state and order flow are not pure noise. They contain two kinds of structure that a linear model
> on window totals cannot represent:
>
> **(H1) State dependence.** The price impact of order flow scales with the liquidity available to absorb it.
>
> **(H2) Ordering.** The *order* in which perp moves, spot moves and spot order flow arrive within the last few
> seconds carries information that the window totals discard.
>
> **Mechanism.**
>
> * **H1:** Cont, Kukanov & Stoikov (2014) find that mid changes are close to linear in OFI, with a slope inversely
>   proportional to depth. A ridge model with one OFI coefficient therefore under-reacts when the book is thin and
>   over-reacts when it is thick. The resulting error is a predictable function of OFI × (1/depth) and of volatility.
> * **H2:** Most BTC price discovery happens in the perp. It has several times spot's notional volume in this capture
>   (9.7× in the development data so far, §1). Spot quotes are repriced with a lag of hundreds of milliseconds to a few seconds. Two
>   paths can have the same 5-second totals but different orderings: "the perp has moved and spot has not followed
>   yet" versus "both moved together". These should predict different spot returns.
>
> **Falsification, fixed before any fitting.** All tests use the purged walk-forward on development data only.
> "Improves" means the paired difference in squared error against the reference model is positive in at least 4
> of the 5 outer folds, and its 95% moving-block bootstrap interval (5-minute blocks) excludes zero.
>
> * **H1 is falsified at a horizon if** ridge + residual gradient boosting, given the same features as basic ridge
>   plus depth and volatility, does not improve on basic ridge. H1's *mechanism* is falsified even if boosting
>   improves, when enhanced ridge with the pre-specified OFI/depth and OFI × volatility terms recovers less than
>   half of boosting's gain. In that case the nonlinearity exists but is not the one I proposed.
> * **H2 is falsified at a horizon if** a residual GRU on 100 ms sequences does not improve on the best tabular
>   residual model with the same information. It is also falsified if adding the lead-lag signature-area and lagged
>   perp features to the tabular model removes the GRU's advantage. In that case "ordering" is fully captured by a
>   few hand-made features.
> * **Prediction made in advance:** both effects are larger at 5 s than at 30 s, because the mechanisms act within
>   seconds. If they are larger at 30 s, my mechanism is wrong even if the models improve.
> * A null result on both is an acceptable, reportable outcome (brief: small or negative results are fine).

Your other sub-questions become *secondary analyses* that do not decide the hypothesis:

* residual versus direct boosting;
* whether ensembles are complementary;
* GRU versus Transformer.

Fixing a single primary test keeps the number of "forking paths" small. With effective sample sizes in the tens of
thousands (see §1), testing many architectures against each other would otherwise produce a winner by chance.

---

## 3. Raw variables and what is already implemented

**Streams and fields captured:**

| Stream | Rate (dev data) | Fields usable as inputs | Caveats |
|---|---|---|---|
| Spot `bookTicker` | see §1 | b, q^b, a, q^a, `update_id`, `ts_local` | No exchange timestamp. Every change at the best level, including size-only changes. |
| Perp `bookTicker` | see §1 | same, plus `ts_exchange` (E) and `ts_trade` (T) | Separate connection from perp trades, so ordering against perp trades is only by `ts_local` (with jitter). |
| Spot `aggTrade` | see §1 | price, qty, `is_buyer_maker`, `first/last_trade_id`, `ts_trade` | Same connection as spot bookTicker, so receive order between them is meaningful. |
| Perp `aggTrade` | see §1 | same | `nq` (undocumented) is stored but not interpreted, so it is not used. |
| Depth `bookTop` (spot, perp) | about 10 rows/s | 10 levels per side, `book_valid`, `ts_local` | 100 ms cadence; use rows with `book_valid` only. About 0.03% of rows are invalid, during resyncs. |
| Depth `depthDiff` | about 10 rows/s | full raw diffs | Lets us build more levels or change counts per level. |
| Bybit spot and perp `bbo`, `trade` | about 25–50 rows/s | b, q, a, q; trades with taker side | Optional venue. Clocks are not synchronised with Binance. |
| Not captured | | liquidations (`forceOrder`), mark price, funding | §11 idea 09 (liquidation flow) is **not** supported. |

**Trade sign:**

* `is_buyer_maker = True` means the buyer's order was resting, so the **seller** was the taker: a sell-initiated
  trade.
* One `aggTrade` aggregates the fills of one taker order *at one price*. A taker order that sweeps three price levels
  produces three aggTrades with the same `ts_trade`.
* So "number of aggTrades" counts taker order-price pieces, not trades or orders. `last_trade_id − first_trade_id + 1`
  is the number of individual fills.
* "Taker orders" can be approximated by grouping aggTrades with identical `ts_trade` and side.

**Already implemented** (`research/features.py`, used by the ridge benchmark code, which is written and tested but
**not yet run**):

* `qi_spot`, `qi_perp`
* `ofi_spot_5s`
* `flow_spot_5s`, `flow_spot_30s`, `flow_perp_5s`
* `ret_spot_5s`, `ret_spot_30s`, `ret_perp_5s`
* `basis_dev`

The infrastructure:

* `research/grid.py`: the complete 1-second grid, with receive-time `ceil` bucketing, per-stream staleness and
  event-level OFI with a reset after silences. OFI is computed at the event level before aggregation, as you asked.
* `research/labels.py`: exact-shift labels, with the gap rule.
* `research/validation.py`: purged expanding walk-forward and an inner split.
* `research/models.py`: closed-form ridge with fold-fitted winsorising and scaling.
* `research/evaluate.py`: the brief's metrics.
* `research/baseline.py`: the runner.
* `tests/test_grid_labels.py`: 10 alignment and leakage tests, including causality and the holdout guard.

**Leakage rules that apply to every feature below:**

* Inputs at t use only grid rows ≤ t, which hold only data with `ts_local` ≤ t.
* Never use `ts_exchange` to decide availability. It may be used as a value, for example latency as a feature, only
  if received by t.
* Rolling windows look backward only.
* Every normaliser is fitted inside the training fold: z-scores, percentiles, PCA, spline knots and winsor bounds.
* "Regime" percentiles are computed from trailing data or from training-fold quantiles, never from the full sample.

---

## 4. Feature catalogue

**Windows.** Default windows are w ∈ {1, 5, 30} s for 5-second targets and {5, 30, 120} s for 30-second
targets. Using roughly the horizon and a few multiples of it follows the usual practice, without testing many
windows.

**Normalisation codes:**

| Code | Meaning |
|---|---|
| Z | fold-fitted winsorise (0.1/99.9%) then z-score |
| SS | signed square root, sign(x)·√\|x\| |
| SL | signed log, sign(x)·log(1+\|x\|/c) with c the fold median of \|x\| |
| B | bounded already, in [−1, 1] |
| LOG | log of a positive quantity |
| R | trailing ratio (x divided by its trailing mean over 30 min) |

Trees do not need scaling; Z is for ridge and neural networks.

### F1: Order-book state (best level from bookTicker; deeper levels in F5)

**Intuition.** The best-level queue sizes predict the *next* mid move: the thinner side is more likely to be
depleted first (Cont, Stoikov & Talreja 2010; Gould & Bonart 2016 for queue imbalance; Stoikov 2018 for the
micro-price).

| # | Feature | Formula | Windows | Norm | Redundancy / leakage | R | T | N | Impl. |
|---|---|---|---|---|---|---|---|---|---|
| 1.1 | Queue imbalance | QI = (q^b − q^a)/(q^b + q^a) | point | B | Base variable | ✓ | ✓ | ✓ | spot, perp |
| 1.2 | Weighted mid | m_w = (b·q^a + a·q^b)/(q^b + q^a) | point | none | A price level, not stationary: use only through 1.3 | ✗ | ✗ | ✗ | no |
| 1.3 | Micro-price deviation | 1e4·ln(m_w/m) = **(s/2m)·QI·1e4** exactly | point | Z | **Algebraically QI × half-spread.** With a near-constant 1-tick spot spread it duplicates QI; it adds information only when the spread varies (perp). | ~ | ✗ | ~ | no |
| 1.4 | Relative spread | s_bp = 1e4·(a−b)/m | point | LOG / ticks | Spot: nearly constant (see §1), almost no variance. Perp: more informative. | ~ | ✓ | ✓ | no |
| 1.5 | Total L1 depth | D1 = q^b + q^a | point, 5 s mean | LOG | Enters 1.6 and 2.3 | ✓ | ✓ | ✓ | no |
| 1.6 | Bid/ask ratio | q^b/q^a | point | LOG | **log(q^b/q^a) = 2·atanh(QI)**: a monotone transform of QI. Trees: identical to QI. Ridge: differs only in the tails. Keep at most one. | ~ | ✗ | ✗ | no |
| 1.7 | Quote age | t − ts_local(last update) | point | LOG(1+x) | Also a data-quality signal. Spot updates are very frequent, so the value is mostly near 0. | ✗ | ✓ | ✓ | (in grid, not as a feature) |
| 1.8 | Time since last mid change | t − last time m changed | point | LOG(1+x) | Long quiet periods tend to come before larger moves (spread and queue state). | ✗ | ✓ | ✓ | no |
| 1.9 | ΔQI | QI(t) − QI(t−w) | 1, 5 s | B-ish | Partly captured by OFI (2.1) | ~ | ✓ | ✓ | no |
| 1.10 | Δspread, Δdepth | s(t) − s(t−w); ln D1(t) − ln D1(t−w) | 5 s | Z | Δdepth is partly OFI | ~ | ✓ | ✓ | no |

### F2: Order-flow imbalance

**Intuition.** OFI nets all changes at the best level: limit orders, cancellations and executions. It is the
best-documented *contemporaneous* driver of mid changes, with a slope of about 1/depth (Cont, Kukanov & Stoikov 2014).
Its *predictive* power is weaker and decays within seconds. Multilevel OFI adds information from deeper levels
(Xu, Gould & Howison 2018; Kolm, Turiel & Westray 2023 use it as deep-learning input).

OFI is already computed **per event** in `grid.ofi_events` before aggregation. It is reset across silences longer
than 10 s.

| # | Feature | Formula | Windows | Norm | Redundancy / leakage | R | T | N | Impl. |
|---|---|---|---|---|---|---|---|---|---|
| 2.1 | OFI | Σ e_n over (t−w, t], with e_n from Appendix A | 1, 5, 30 s | SS then Z | Base. Heavy-tailed, hence SS. | ✓ | ✓ | ✓ | spot 5 s |
| 2.2 | Cumulative OFI | Σ e_n since the start of the session | | | **Not stationary**: use only as a sequence or signature channel (F10), never as a level | ✗ | ✗ | path | no |
| 2.3 | Depth-normalised OFI | OFI_w / mean D1 over w | 1, 5, 30 s | Z | **The CKS-implied variable**, central to H1. Highly correlated with 2.1 when depth is stable. | ✓ | ✓ | ✓ | no |
| 2.4 | Volatility-normalised OFI | OFI_w / (σ_60 s · D1) | 5 s | Z | Use as an interaction (F8), not alongside 2.3 | ~ | ✓ | ~ | no |
| 2.5 | OFI⁺, OFI⁻ | Σ max(e_n, 0), Σ min(e_n, 0) | 5 s | SS | OFI = OFI⁺ + OFI⁻ exactly. Use the split *or* the net plus gross \|e\|. Tests asymmetric response. | ~ | ✓ | ✓ | no |
| 2.6 | OFI acceleration | OFI_1 s − OFI_5 s/5 | | Z | Linear combination of 2.1 windows, so redundant for ridge; only useful for trees | ✗ | ~ | ✗ | no |
| 2.7 | OFI persistence | corr(sign e_n, sign e_{n−1}) over the last N events, or the share of same-sign 1 s OFI over the last 30 s | 30 s | B | Noisy at 1 s | ✗ | ~ | ✗ | no |
| 2.8 | OFI sign changes | number of sign flips of the 1 s OFI in the last 30 s | 30 s | Z | Correlates with 2.7 | ✗ | ~ | ✗ | no |
| 2.9 | OFI / volume | OFI_w / traded qty_w | 5 s | clip | Undefined when there are no trades: use a guarded denominator | ~ | ✓ | ~ | no |
| 2.10 | Multilevel OFI (L1–L5, L1–L10) | per-level OFI_k from the depth book, every 100 ms | 5 s | Z | **Coarser time resolution** than L1 OFI from bookTicker (100 ms snapshots, not events). Highly correlated across k. | ✓ | ✓ | ✓ | no |
| 2.11 | Weighted multilevel OFI | Σ_k w_k OFI_k, with w_k ∝ 1/k or fitted | 5 s | Z | Fitted weights must be fold-fitted | ✓ | ✓ | ~ | no |
| 2.12 | PCA of multilevel OFI | first 1–2 PCs of (OFI_1..OFI_10) | 5 s | fold-fitted PCA | PC1 ≈ an equal-weighted sum (Xu, Gould & Howison: integrated OFI) | ✓ | ~ | ✗ | no |

### F3: Trade flow

**Intuition.**

* Taker flow reveals urgency.
* Trade signs are long-memory, so flow persists (Lillo & Farmer 2004; Bouchaud, Farmer & Lillo 2009, "How markets
  slowly digest changes in supply and demand").
* Large or clustered taker orders deplete queues.

| # | Feature | Formula | Windows | Norm | Redundancy / leakage | R | T | N | Impl. |
|---|---|---|---|---|---|---|---|---|---|
| 3.1 | Signed volume | V⁺ − V⁻ (BTC; V⁺ = taker buy) | 1, 5, 30 s | SS then Z | Base | ✓ | ✓ | ✓ | spot 5/30 s, perp 5 s |
| 3.2 | Volume imbalance | (V⁺ − V⁻)/(V⁺ + V⁻) | 5, 30 s | B (0 when there are no trades) | Bounded version of 3.1 | ✓ | ✓ | ✓ | no |
| 3.3 | Count imbalance | (N⁺ − N⁻)/(N⁺ + N⁻), N = aggTrades | 5, 30 s | B | Counts aggTrade pieces (see §3). Correlated with 3.2. | ~ | ✓ | ✓ | no |
| 3.4 | Buy, sell volume separately | V⁺, V⁻ | 5 s | LOG(1+x) | 3.1 = difference: give the pair *or* (net, gross) | ~ | ✓ | ✓ | no |
| 3.5 | Average trade size | (V⁺ + V⁻)/N | 30 s | LOG | Varies by session | ~ | ✓ | ~ | no |
| 3.6 | Size dispersion | std of log qty | 30 s | Z | Weak a priori | ✗ | ~ | ✗ | no |
| 3.7 | Large-trade intensity | Σ qty·1[qty > q95_train] by side | 30 s | SS | The threshold must be **fold-fitted** | ~ | ✓ | ~ | no |
| 3.8 | Arrival intensity | N per second | 5, 30 s | LOG(1+x) | Activity regime; overlaps with F7 | ~ | ✓ | ✓ | no |
| 3.9 | Sign persistence / autocorrelation | mean(s_n·s_{n−1}) over the last 100 trades | 100 trades | B | Same thing as 3.10, measured differently | ✗ | ~ | ✗ | no |
| 3.10 | Current run | signed length of the current same-side run | point | SS | | ~ | ✓ | ✓ | no |
| 3.11 | Flow acceleration | flow_1 s − flow_5 s/5 | | Z | Linear combination, so redundant for ridge | ✗ | ~ | ✗ | no |
| 3.12 | VWAP deviation | 1e4·ln(VWAP_w/m(t)) | 5, 30 s | Z | Where trades happened relative to the current mid. Related to 3.1 and the past return. | ~ | ✓ | ~ | no |
| 3.13 | Aggression vs liquidity | (V⁺ − V⁻)_w / D1 | 5 s | Z | **CKS-style normalisation of trade flow**, central to H1 | ✓ | ✓ | ✓ | no |

### F4: Liquidity dynamics (best level)

**What the data can and cannot tell us.** bookTicker shows only the *net* change of the best-level queue. When q^b
falls at an unchanged bid, the fall is executions plus cancellations, minus new orders. We cannot separate these
exactly.

The best approximation is on **spot**, because spot trades and quotes share one connection, so their receive order
is reliable:

* inferred execution at the bid = sell-taker volume at that price within the interval;
* inferred cancellation = max(0, queue decrease − inferred execution).

These columns are labelled *inferred*.

**Perp, corrected 2 Dec after a measurement on 09:00–10:00 UTC.** Perp trades and quotes arrive on different
connections, so receive order alone cannot attribute a queue change to a trade. However, perp quotes and trades both
carry Binance's transaction time T (1 ms resolution):

* 98% of perp trades have a quote update with the same T;
* 1.3% of consecutive received messages are out of T order.

So attribution *is* possible, but only per millisecond: 85% of perp quote updates share their millisecond with
another update (3.4 per ms on average). The proposed method:

* within each T-millisecond, compare the net change of the best queue with the taker volume at that price in the
  same millisecond;
* inferred execution = min(decrease, traded volume); inferred cancellation = the remainder.

Using T to *order* messages that have already been received (ts_local ≤ t) does not breach the information
boundary: availability is still decided by ts_local only. **Spot** bookTicker has no T at all, so spot relies on the
shared-connection receive order. In both markets the result stays *inferred*: bookTicker shows only net changes, and
an order cancelled and replaced between two updates is invisible.

| # | Feature | Formula | Windows | Norm | Redundancy / leakage | R | T | N | Impl. |
|---|---|---|---|---|---|---|---|---|---|
| 4.1 | Bid and ask depletion | Σ size decreases at an unchanged price, plus the full queue when the level is removed | 1, 5 s | SS | Components of OFI (OFI = additions − depletions, signed by side) | ~ | ✓ | ✓ | no |
| 4.2 | Bid and ask replenishment | Σ size increases at an unchanged price, plus the new queue when a level improves | 1, 5 s | SS | Same | ~ | ✓ | ✓ | no |
| 4.3 | Gross additions, reductions | Σ over both sides | 5 s | LOG(1+x) | Activity rather than direction | ✗ | ✓ | ✓ | no |
| 4.4 | Depletion rate | depletion_w / D1 | 5 s | Z | Normalised version of 4.1 | ~ | ✓ | ~ | no |
| 4.5 | Replenishment frequency | number of replenishment events per second | 5 s | LOG(1+x) | | ✗ | ✓ | ✓ | no |
| 4.6 | Recovery time | seconds since the last level depletion until depth regains its pre-event value | event | LOG | Only right-censored at t (a recovery still in progress is unknown), so it must use **completed** recoveries only, otherwise it leaks | ✗ | ~ | ✗ | no |
| 4.7 | Depth volatility | std of ln D1 over 1 s samples | 30 s | Z | | ✗ | ✓ | ~ | no |
| 4.8 | Resilience | replenishment within 1 s after a taker trade / traded qty | 30 s | clip | Spot only (needs the receive order) | ✗ | ~ | ✗ | no |
| 4.9 | Update frequency | bookTicker updates per second | 5, 30 s | LOG(1+x) | Overlaps with F7 activity | ✗ | ✓ | ✓ | no (in grid) |
| 4.10 | Spread after aggression | mean spread in the 1 s after each taker trade, minus before | 30 s | Z | Spot spread is nearly always 1 tick, so little variance | ✗ | ~ | ✗ | no |
| 4.11 | Replenishment after aggression | 4.8 split by side | 30 s | clip | | ✗ | ~ | ✗ | no |
| 4.12 | State–flow disagreement | 1[sign(QI) ≠ sign(flow_5 s)] or QI·(−flow_5 s) | point | B | **Economically interesting.** Absorption: aggressive selling into a bid-heavy book. Already implied by including QI × flow (F8). | ~ | ✓ | ✓ | no |

### F5: Deeper book (depth collector, 10 levels, 100 ms, `book_valid` only)

**Intuition.** Hidden demand beyond the best price absorbs flow. A steep book (much depth near the touch) means small
impact. Imbalance deeper in the book can predict the direction of the next level change (Cao, Hansch & Wang 2009 on
the information in the book beyond level 1).

As of t, use the last valid `bookTop` row received at or before t. If the book is invalid or older than 1 s, the
features are NaN. Trees handle NaN natively; ridge drops those rows or imputes 0 with a missing flag.

| # | Feature | Formula | Windows | Norm | Redundancy / leakage | R | T | N | Impl. |
|---|---|---|---|---|---|---|---|---|---|
| 5.1 | Imbalance at L1, L3, L5, L10 | (Σ_{k≤K} q^b_k − Σ q^a_k)/(Σ q^b_k + Σ q^a_k) | point, 5 s mean | B | L1 from depth duplicates F1 QI at a coarser cadence: use F1 for L1. L3/L5/L10 are nested and strongly correlated. | ✓ | ✓ | ✓ | no |
| 5.2 | Distance-weighted imbalance | weights e^{−δ_k/λ}, δ_k = distance from the mid in bp | point | B | Choose λ in advance (e.g. 1 bp); do not tune | ✓ | ✓ | ~ | no |
| 5.3 | Book slope | regress cumulative depth on distance, per side | point | LOG | | ~ | ✓ | ~ | no |
| 5.4 | Convexity | quadratic term of the same regression | point | Z | Noisy with 10 levels | ✗ | ~ | ✗ | no |
| 5.5 | Depth concentration | q_1 / Σ_{k≤10} q_k per side | point | B | | ~ | ✓ | ~ | no |
| 5.6 | Book gaps | number of empty ticks between levels 1 and 10; max gap | point | LOG | The spot book has dense ticks, so check variance first (§1) | ✗ | ~ | ✗ | no |
| 5.7 | Liquidity distribution | the 10 normalised level sizes per side | point | B | 20 inputs: neural networks only | ✗ | ✗ | ✓ | no |
| 5.8 | Multilevel OFI | see 2.10–2.12 | | | | | | | |
| 5.9 | Shape change | Δ of 5.3, 5.5 over 5 s | 5 s | Z | | ✗ | ~ | ~ | no |
| 5.10 | Liquidity asymmetry | ln(Σ q^b_{1..10} / Σ q^a_{1..10}) | point | Z | = 2·atanh(imbalance L10): **redundant with 5.1 L10** | ✗ | ✗ | ✗ | no |
| 5.11 | Depth-weighted fair price | 1e4·ln(VWAP-of-book / m) using the top-K levels | point | Z | Generalisation of the micro-price; correlates with 5.1 | ✓ | ✓ | ~ | no |

### F6: Spot–perp price discovery (your stated main interest)

**Intuition.**

* When the perp carries most of the informed flow, its price changes first and spot follows. Hasbrouck (1995)
  information shares formalise this.
* For crypto, futures lead spot in price discovery (Alexander, Choi, Park & Sohn 2020 on BitMEX).
* The basis is mean-reverting by arbitrage.

There is one caveat specific to our data. Lead-lag measured on `ts_exchange` is not what we can trade. Perp E/T
stamps are on Binance's clock, our receive time is later, and spot has no exchange time at all. **All features use
`ts_local`.**

| # | Feature | Formula | Windows | Norm | Redundancy / leakage | R | T | N | Impl. |
|---|---|---|---|---|---|---|---|---|---|
| 6.1 | Basis | 1e4·ln(m_p/m_s) | point | — | Non-stationary level (funding drift): use 6.2 and 6.3 | ✗ | ~ | ✗ | (inside basis_dev) |
| 6.2 | Basis change | Δbasis over w | 1, 5 s | Z | = ret_p,w − ret_s,w **exactly**. **Redundant** if both past returns are included. | ~ | ✓ | ✓ | no |
| 6.3 | Basis deviation / z-score | (basis − mean_300 s)/std_300 s | 300 s | Z | basis_dev is the un-standardised version | ✓ | ✓ | ✓ | basis_dev |
| 6.4 | Perp returns | 1e4·ln(m_p(t)/m_p(t−w)) | 1, 5, 30 s | Z | | ✓ | ✓ | ✓ | 5 s |
| 6.5 | Relative momentum | ret_p,w − ret_s,w | | | **= 6.2** | | | | |
| 6.6 | OFI divergence | OFI_p,w/D1_p − OFI_s,w/D1_s | 5 s | Z | A linear combination of the normalised OFIs, so redundant for ridge | ~ | ✓ | ~ | no |
| 6.7 | Relative QI | QI_p − QI_s | point | B | Linear combination of QI_p and QI_s | ✗ | ~ | ✗ | no |
| 6.8 | Relative intensity | ln(N_p/N_s) | 30 s | Z | | ~ | ✓ | ~ | no |
| 6.9 | Relative liquidity | ln(D1_p·m_p / D1_s·m_s) (notional) | point | Z | | ~ | ✓ | ~ | no |
| 6.10 | Lagged perp returns | ret_p over (t−2, t−1], (t−5, t−2] … | | Z | Disjoint lags let ridge fit a distributed lag | ✓ | ✓ | (seq) | no |
| 6.11 | Lagged perp OFI | same for OFI_p | | Z | Needs perp event-level OFI. The perp bookTicker is about 1,000 rows/s: feasible, but the costliest feature to build. | ✓ | ✓ | (seq) | no |
| 6.12 | Rolling cross-correlation of returns | corr of 100 ms returns, perp vs spot, over 30 s | 30 s | B | Regime variable | ✗ | ~ | ✗ | no |
| 6.13 | Rolling correlation of OFI | same for OFI | 30 s | B | | ✗ | ~ | ✗ | no |
| 6.14 | Receive-time lead-lag | the lag maximising the cross-correlation over the last 60 s | 60 s | — | Very noisy per window: **diagnostic in the notebook**, not a feature | ✗ | ✗ | ✗ | no |
| 6.15 | Perp innovation | ret_p,1 s minus its prediction from lagged spot | 1 s | Z | The beta must be fold-fitted. Adds little over 6.4 + 6.10. | ~ | ~ | ✗ | no |
| 6.16 | Perp flow × spot illiquidity | flow_p,5 s / D1_s | 5 s | Z | **Pre-specified interaction for H1 and H2** | ✓ | ✓ | ~ | no |
| 6.17 | Staleness per market | t − last update, spot and perp | point | LOG | Data-quality signal too | ✗ | ✓ | ✓ | no |
| 6.18 | Bybit returns and QI | as 6.4 and 1.1 on Bybit | 5 s | Z | Cross-venue leadership (idea 04). Bybit bbo is at most 10 ms throttled. | ✓ | ✓ | ✓ | no |

### F7: Volatility and regimes

**Intuition.** Volatility and activity scale the *size* of returns, not their sign. For ridge they matter only
through interactions with directional features (F8). Trees and neural networks can use them directly. Every regime
label is computed causally: trailing windows, with percentile cut-offs fitted on the training fold.

| # | Feature | Formula | Windows | Norm | Notes | R | T | N | Impl. |
|---|---|---|---|---|---|---|---|---|---|
| 7.1 | Realised volatility | √Σ r_1 s² (Appendix A) | 30, 120, 600 s | LOG | Base | ~ | ✓ | ✓ | no |
| 7.2 | EWMA volatility | σ²_t = λσ²_{t−1} + (1−λ)r² | half-life 30 s, 5 min | LOG | Near-duplicate of 7.1: pick one family | ~ | ✓ | ✓ | no |
| 7.3 | Short/long volatility ratio | RV_30/RV_600 | | LOG | | ~ | ✓ | ✓ | no |
| 7.4 | Spread regime | trailing percentile of s_bp (perp) | 30 min | B | Spot spread has little variance | ✗ | ✓ | ✗ | no |
| 7.5 | Liquidity regime | trailing percentile of D1 | 30 min | B | | ✗ | ✓ | ✗ | no |
| 7.6 | Intensity regime | trailing percentile of trades/s | 30 min | B | | ✗ | ✓ | ✗ | no |
| 7.7 | Price-change frequency | share of 100 ms steps where m changed, over w | 30 s | B | Relates to Roll-type noise and the zero-label share | ~ | ✓ | ✓ | no |
| 7.8 | Update intensity | = 4.9 | | | Duplicate | | | | |
| 7.9 | Volatility percentile | rank of RV_30 among the last 1 h of RV_30 | 1 h | B | | ✗ | ✓ | ✗ | no |
| 7.10 | Joint regime | 2×2 cell (high/low RV × high/low depth), fold-fitted cut-offs | | one-hot | Use for **evaluation by regime** more than as an input | ~ | ✗ | ✗ | no |
| 7.11 | Activity acceleration | ln(N_5 s/5) − ln(N_60 s/60) | | Z | | ~ | ✓ | ✓ | no |

### F8: Economically motivated nonlinear terms (for "enhanced ridge")

Each term is tied to a mechanism; nothing is a blind product. The aim is to test whether ridge plus these few terms
recovers what boosting finds (the H1 mechanism test).

| # | Term | Mechanism | Keep? |
|---|---|---|---|
| 8.1 | OFI_s,5 / D1_s (= 2.3) | CKS: impact ∝ flow/depth | **core** |
| 8.2 | OFI_s,5 × σ_120 | Flow matters more when informed traders are active (volatile) | **core** |
| 8.3 | OFI × spread | With a near-constant spot spread, almost a rescaled OFI. Perp only. | weak |
| 8.4 | OFI × QI | Flow into a thin opposite queue is more likely to clear the level | **core** |
| 8.5 | Trade imbalance / depth (= 3.13) | as 8.1 for market orders | **core** |
| 8.6 | QI × depletion rate | A thin queue that is also being eaten | candidate |
| 8.7 | Perp OFI / spot depth (= 6.16) | Cross-market impact | **core** |
| 8.8 | basis_dev × flow_s | Convergence is faster when spot flow pushes toward it | candidate |
| 8.9 | OFI × replenishment intensity | Flow is absorbed when liquidity refills quickly (resilience) | candidate |
| 8.10 | SS, SL transforms | Concave impact (square-root law, Tóth et al. 2011) | **core** for OFI and flow |
| 8.11 | x², \|x\| | Sign-symmetric terms do not predict *direction*. In ridge they only help when multiplied by a signed variable. **Do not add** as plain inputs. | no |
| 8.12 | Splines (3–5 knots, fold-fitted quantiles) on QI and OFI/D1 | Saturating response (QI near ±1) | candidate |
| 8.13 | State–flow disagreement (= 4.12) | Absorption | **core** (as QI × flow) |

### F9: Hawkes-inspired intensities

**Definition.** I_k(t) = Σ_{events i of type k, t_i ≤ t} exp(−(t − t_i)/τ). It is computed recursively in O(N):

* at each event, I ← I·e^{−Δ/τ} + 1;
* at a grid point, I(t) = I(t_last)·e^{−(t − t_last)/τ}.

This is cheap even at about 1,000 events per second.

**How this differs from a fitted Hawkes process.** A multivariate Hawkes model *estimates* a baseline μ_k and an
excitation matrix α_kj (how much event j raises the rate of k), usually by maximum likelihood (Bacry, Mastromatteo &
Muzy 2015). That yields a conditional intensity with a structural interpretation. Here we fix the kernel and τ and
let the downstream model weight the decayed counts. It is a *feature map*, with no fitting and no stationarity or
branching-ratio assumptions. It captures clustering and recency, but not the cross-excitation structure explicitly.
The model can learn some of it from the cross-type inputs.

**Proposed.**

* Event types:
  * aggressive buy and sell, spot and perp;
  * spot bid/ask depletion and replenishment (F4 definitions);
  * spot mid up and down;
  * perp mid up and down.
* τ ∈ {0.5, 5} s for tabular models. 50 ms and 250 ms decay to ≈0 within one 1 s grid step: they are only meaningful
  for 100 ms sequences (F11).
* Derived features:
  * **imbalance** (I_buy − I_sell)/(I_buy + I_sell);
  * **acceleration** ln(I_τ=0.5/I_τ=5);
  * **cross-market** I_perp-up − I_perp-down.

Mostly redundant with flow windows for ridge (an exponential versus a box kernel). They add more for trees and
recency-sensitive effects.

### F10: Path signatures

**What they are.** For a path X: [t−w, t] → ℝ^d:

* level 1: the increments S_i = ΔX_i;
* level 2: S_ij = ∫ (X_i − X_i(t−w)) dX_j.

The antisymmetric part A_ij = ½(S_ij − S_ji) is the **Lévy area**. It is zero for straight-line paths and measures
**which coordinate moved first**.

With X_1 = perp log-mid and X_2 = spot log-mid, A_12 > 0 means "perp rose, then spot rose" (perp leads). A_12 < 0
means spot moved first. Window totals (level 1) cannot tell these apart. The same works with X = (cumulative OFI,
spot depth) for "flow came before depletion".

* **Log-signature at level 2** = d increments + d(d−1)/2 areas. The symmetric part of level 2 is just ½ΔX_iΔX_j,
  which is redundant with level 1 products.
* The lead-lag transform turns one channel into two, so its area gives a quadratic-variation-like quantity. Useful
  for a single channel, but not needed when we already have cross-channel areas and RV.
* References: Lyons (2014); Chevyrev & Kormilitzin (2016), "A primer on the signature method in machine learning".

**Proposal.**

* d = 4 channels on a 100 ms path:
  * spot log-mid;
  * perp log-mid;
  * cumulative spot OFI / D1;
  * cumulative spot signed volume.
* Windows: 10 s and 30 s.
* Only the **6 Lévy areas per window** are new; the increments duplicate F2, F3 and F6. That gives **12 features**.
* Cost: each area is Σ_n (X_i,n − X_i,0) ΔX_j,n over 100–300 increments. For about 200k grid points that is about
  10⁸ multiply-adds: seconds in numpy, with no extra library.
* A full level-3 signature on 8 channels would be 584 terms. Not proposed.

### F11: Sequential representations (for GRU and Transformer)

| Clock | Steps for 10 s | Preserves | Discards | Memory (dev, float32) |
|---|---|---|---|---|
| 100 ms | 100 | order within a second; perp-to-spot lags of ≥ 100 ms | sub-100 ms order | see §1 |
| 250 ms | 40 | most cross-market ordering | the fastest lags | ÷2.5 |
| 500 ms | 20 | coarse ordering | most lead-lag | ÷5 |
| 1 s | 10 | almost nothing beyond tabular lags | ordering within a second | ÷10 |
| Event time (spot bookTicker updates) | variable (very many per 10 s) | exact order | clock time (needs a Δt channel) | very large; must be subsampled |
| Volume time (e.g. 1 BTC buckets) | variable | activity-adjusted dynamics (Easley, López de Prado & O'Hara 2012) | clock alignment with the 1 s target | moderate |

**Recommendation.** Use a **100 ms clock** as the main representation. It keeps the ordering H2 is about, aligns
exactly with the 1 s target grid, and is cheap. Build it once as a dense array [T_100 ms × C], 10 per grid second.
Training samples are the 1 s grid points; a sample is a *view* `arr[i−L:i]` taken at batch time. Nothing
overlapping is materialised, so memory is T × C × 4 bytes once (see §1).

* Lookback: 10 s first; 30 s only for the 30 s horizon if 10 s is beaten by tabular features.
* Channels, all stationary and all already in grid form at 100 ms:
  * Δlog-mid spot and perp;
  * QI spot and perp;
  * OFI_100 ms spot;
  * signed volume spot and perp;
  * ln D1 spot;
  * spread perp in ticks;
  * Δbasis;
  * update counts;
  * age.
* Count: C ≈ 12–14.

Event-time and volume-time are **not recommended** within this budget. They need their own alignment to the 1 s
grid and a Δt channel, and the GRU-versus-tabular comparison becomes harder to interpret.

**Causality for the Transformer.** The encoder sees only the window [t−L, t], which is past data by construction.
No future tokens exist in the input, so a causal mask is not strictly needed. We read the representation at the last
token (or mean-pool). A test will assert that perturbing anything after t leaves predictions unchanged.

---

## 5. Configurations

| | A: minimal (ridge benchmark) | B: enhanced microstructure | C: advanced event dynamics | D: sequential |
|---|---|---|---|---|
| Features | the 10 implemented (§3) | A + F1 1.4, 1.5, 1.8; F2 2.1 (1/30 s), 2.3, 2.5; F3 3.2, 3.13; F4 4.1, 4.2, 4.12; F6 6.3, 6.4 (1/30 s), 6.10, 6.16, 6.18; F7 7.1, 7.3, 7.7; F8 core terms | B + F5 5.1 (L3/L10), 5.2, 5.5; F2 2.10/2.12; F9 (8 types × 2 τ → ~10 derived); F10 12 areas | 100 ms × 10 s × ~13 channels (+ optionally the B features of t as a static vector) |
| Count | 10 | ~38 (ridge) / ~32 (trees, without explicit interactions) | ~65 | 13 channels × 100 steps |
| Windows | 5, 30, 300 s | 1, 5, 30, 120, 300 s | + τ 0.5/5 s, signature 10/30 s | 10 s (30 s for h = 30 if justified) |
| Normalisation | fold-fitted winsor + Z | + SS on flows, LOG on depth and intensity | same | per-channel fold-fitted Z on the 100 ms array |
| Build cost | already built | +1 pass over spot bookTicker for F4; perp event OFI is the costliest (about 115 M rows) | + depth bookTop pass + signatures | one 100 ms pass per stream; ~2 M steps |
| Overfitting risk | low | moderate (ridge) / moderate-high (trees) | high: many weak, correlated features | high at h = 30 (few independent samples) |
| Models | M0, M1-basic | M1-enhanced, M2–M4, M7 | M2–M4, M7, M9 | M5, M8, M9, M10 |

You can also select by family. For example: "B without F4, plus F10 only".

**My recommendation:**

* **A → B → (B + F10 + F6 extras)**, with F5 and F9 deferred.
* F10 and the F6 terms test H2 directly with few features.
* F9 largely duplicates flow windows.
* F5 adds a 100 ms-cadence data source with its own validity handling, for an idea (deeper levels) that is not the
  hypothesis.
* **D as specified**, but only for h = 5 unless the 5 s results justify h = 30.

---

## 6. Feature selection

| Method | For our data | Verdict |
|---|---|---|
| **A. Economic pre-selection** | The configurations above *are* this. They spend no degrees of freedom on the data. | **Use, first** |
| **B. Statistical screening**: missingness, variance, algebraic redundancy | Free and leak-free: e.g. micro-price dev = QI × half-spread; log ratio = 2·atanh(QI); Δbasis = ret_p − ret_s. Spot spread may have near-zero variance. | **Use** |
| B. Correlation screening (\|ρ\| > 0.95 within the training fold) | Good for removing near-duplicates (e.g. RV vs EWMA volatility) | **Use** |
| B. Pearson/Spearman IC, IC by block, by regime, decay by lag | IC is expected to be small at these horizons (no model has been run yet). Daily IC stability has only about 2.5 days in dev, so use the 6 blocks. | **Report, do not filter** (as you said: a low standalone IC does not mean no conditional value) |
| **C. Ridge coefficients across folds** | Sign stability across 5 folds is a cheap, honest diagnostic | **Use as a diagnostic** |
| C. Lasso / Elastic Net | With correlated features, Lasso arbitrarily picks one from each group and is unstable across folds | Only as a stability check (how often each feature is selected), not to choose |
| **D. Gain importance** (LightGBM/XGBoost/CatBoost) | Biased toward high-cardinality, continuous, noisy features | Do not use for selection |
| D. **Permutation importance on the outer test fold** | Honest, but correlated features share importance (permuting one, its twin covers) | **Use, grouped by family** |
| D. SHAP (TreeSHAP) | Good for *explaining* how the residual model uses depth and volatility (H1) | **Use for interpretation**, not selection |
| D. Drop-column | Expensive (refit per feature) | Do per **family** instead: that is E |
| **E. Family ablation** (add-one-family to A, drop-one-family from B) | Directly answers your question 10. Few comparisons. | **Main evidence** |
| F. PCA of multilevel OFI and depth | Sensible for 10 correlated levels (fold-fitted) | Use if F5 is chosen |
| F. Learned GRU embedding | An extension (§6 of your brief), not selection | Later |
| G. Mutual information, mRMR | MI estimates on a weak signal, with about 41k / 6.8k effective samples, are noise-dominated | **Do not use** |
| G. Sequential forward selection, RFE | Many data-driven decisions over ~40–65 features: selection bias will exceed the signal | **Do not use** |
| G. Stability selection | Reasonable with Lasso, but adds little beyond C and E here | Optional |
| G. Conditional permutation importance | Fixes the correlated-feature problem in D, but is complex | Optional, for the final model only |

**Recommended methodology (both horizons):**

1. Economic pre-selection (the configuration you choose).
2. Leak-free screening inside each training fold: missingness under 5%, non-zero variance, drop algebraic
   duplicates, cluster at |ρ| > 0.95 and keep the more interpretable member.
3. **Fix the feature set per configuration before comparing models.** Every model in a comparison gets the same
   inputs (your point 10).
4. Family ablation on the outer walk-forward: paired ΔMSE plus block bootstrap.
5. Diagnostics, never filters: IC tables, coefficient stability, grouped permutation importance, SHAP.

The same feature set is used for both horizons; separate models are fitted per horizon. Different sets per horizon
would double the selection degrees of freedom for little expected gain.

---

## 7. Hyperparameter search

| Option | Fit for us |
|---|---|
| Small manual grid | Transparent and easy to defend in an interview. 6–12 points per model. |
| Random search | Better than a grid for ≥ 4 parameters at the same budget |
| Optuna (TPE) | Gains over random search appear only after about 50 trials. Adds a dependency and more "garden of forking paths". |
| Sequential (tune depth, then learning rate, …) | Fine for boosting; cheap |

**Recommendation.** Small, heavily regularised grids or random search (**≤ 12 configs per model family**), tuned
only on the *inner* validation block of each outer fold, with early stopping on that same inner block. Ridge α is
already done this way. Starting points:

* **LightGBM:** num_leaves {4, 8, 16}, min_data_in_leaf {500, 2000}, lr 0.03, feature_fraction 0.7,
  bagging 0.7, λ₂ {1, 10}, ≤ 2,000 rounds, early stopping 100.
* **XGBoost:** max_depth {2, 3, 4}, min_child_weight {100, 1000}, lr 0.03, subsample 0.7, colsample 0.7,
  λ {1, 10}.
* **CatBoost:** depth {3, 4, 6}, l2_leaf_reg {3, 10, 30}, lr 0.03, plain versus ordered.
* **GRU:** hidden {16, 32, 64}, dropout 0.1, lr 1e-3, weight decay 1e-4, ≤ 30 epochs, patience 5.

Cost estimates are in §1. The expensive runs need your go-ahead (§9).

---

## 8. Scope against the time budget

The brief allows 15–20 h of work, with 25 h as the maximum. Today is 2 Dec, and the holdout must be evaluated once by
6–7 Dec. Implementing and properly evaluating all of M0–M10 does not fit, and running many architectures on about
2.5 days of data mostly produces noise winners.

**Recommended order:** the *core path*, which answers H1 and H2.

1. M0 and M1 basic/enhanced (config A/B).
2. **One** boosting library standalone and as a residual model (M2 + M7a, LightGBM: fastest, NaN-aware).
3. M5 and M8 GRU (100 ms, h = 5 first).
4. M9 with the components that survive.

XGBoost and CatBoost (M3, M4, M7b/c) and M10 become optional extensions if time remains after M9. Their research
value is "does the library matter?", which is not the hypothesis.

---

## 9. Decisions I need from you

1. **Hypothesis:** approve or edit the draft in §2. It goes into DECISIONS.md entry 1, and should be committed
   before any model is run. There is no git repository yet: `git init` plus a first commit is needed for the
   "committed before modelling" requirement.
2. **Features:** which configuration (A/B/C/D, or a family-level custom mix)? Any feature to add or remove?
3. **Selection:** approve the 5-step methodology in §6?
4. **Models and scope:** core path (§8) or the full M0–M10 list? Which boosting library first?
5. **Sequence clock:** 100 ms × 10 s, as recommended?
6. **Libraries:** OK to `pip install` into `.venv` (local, not global) `scikit-learn`, `lightgbm`, `torch`, and
   later `xgboost` and `catboost` if chosen? I will pin them in requirements.txt.
7. **Run the ridge benchmark (config A) now?** It is about one minute of compute once the grid is cached.
