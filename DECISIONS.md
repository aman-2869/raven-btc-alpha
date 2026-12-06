# Decisions log

A running log of choices, the alternatives rejected and the dead ends. Newest entries go at the bottom.

**3 December audit notice:** implementation defects invalidate the earlier experimental comparisons and hypothesis verdicts as current evidence. They are retained as history. See [docs/AUDIT.md](docs/AUDIT.md) and the new audit entry below.

## 1. Research question

_Status: accepted 2 Dec 2026, before any Stage 3 model was fitted. It was first committed on 3 Dec together with
the code, so git history alone does not show that ordering. Drafted with the AI agent from my research direction
(see AI_USAGE.md). The depth group used to test H1's mechanism is not defined here; it was fixed in
`research/attribution.py` after the Stage 4 results were seen (see the 2 Dec attribution entry)._

**Hypothesis.** On Binance BTCUSDT spot, the out-of-sample errors of a ridge forecast built from best-level book
state and order flow are not pure noise. They contain two kinds of structure that a linear model on window totals
cannot represent:

* **(H1) Depth dependence.** The price impact of order flow scales inversely with the liquidity available to absorb
  it.
* **(H2) Ordering.** The *order* in which perp moves, spot moves and spot order flow arrive within the last few
  seconds carries information that the window totals discard.

**Mechanism.**

* H1: Cont, Kukanov & Stoikov (2014) find that mid changes are close to linear in order-flow imbalance (OFI), with a
  slope inversely proportional to depth. A ridge model with one OFI coefficient therefore under-reacts when the
  book is thin and over-reacts when it is thick. The resulting error is a predictable function of OFI and depth.
* H2: most BTC price discovery happens in the perp, which traded 9.7 times spot's notional in the development data.
  Spot quotes are repriced with a lag of hundreds of milliseconds to a few seconds. Two paths with the same 5-second
  totals but different orderings should predict different spot returns: "the perp has moved and spot has not
  followed yet" versus "both moved together".

**Falsification, fixed before any fitting.** All tests use the purged walk-forward on development data only.
"Improves" means the paired difference in squared error against the reference model is positive in at least 4 of
the 5 outer folds, and its 95% moving-block bootstrap interval (5-minute blocks) excludes zero.

* **H1 is falsified at a horizon if** neither enhanced ridge (ridge on the full approved feature set, which includes
  the depth-normalised flow terms) nor ridge + residual gradient boosting (same features) improves on basic ridge.
  H1's *mechanism* is falsified, even if boosting improves, when the depth features carry no weight in the residual
  model (grouped permutation importance not above zero) and enhanced ridge recovers less than half of boosting's
  gain. In that case the nonlinearity exists but is not the depth effect I proposed.
* **H2 is falsified at a horizon if** a residual GRU on 100 ms sequences does not improve on the best tabular
  residual model with the same information. It is also falsified if the same GRU on 1 s sequences (same channels and
  lookback) does as well as the 100 ms one, or if adding the lead-lag signature areas and lagged perp features to the
  tabular model removes the GRU's advantage.
* **Prediction made in advance:** both effects are larger at 5 s than at 30 s, because the mechanisms act within
  seconds. If they are larger at 30 s, the mechanism is wrong even if the models improve.
* A null result on both is an acceptable, reportable outcome.

Secondary analyses, which do not decide the hypothesis: residual versus direct boosting; complementarity of the
ensembles; GRU versus Transformer.

## Engineering decisions so far

The collector design rationale is in [collector/README.md](collector/README.md), covering routing, receive timestamps, schema, durability, reconnects and backpressure. I will summarise the key ones here as dated entries.

### 2026-11-30: optional captures run as separate processes

Depth books (since 12:01 UTC) and Bybit (since 14:46 UTC) each run in their own process, writing to `data/depth` and
`data/bybit`. Neither change touched the code paths of the mandatory collector, which kept running throughout. A
crash or restart of an optional capture cannot interrupt the mandatory one. Adding the streams to the running
collector would have meant restarting it and losing capture time.

### 2026-11-30: the 42 minutes lost to sleep are added to the end of the capture

The lid was closed on battery and macOS slept from 13:19:19 to 14:01:06 UTC. `caffeinate -i` does not stop
lid-close sleep. The fix was `sudo pmset -a disablesleep 1`. The 72 h target is counted as *captured* time, so the
earliest stop moves from 11:51 UTC to **12:33 UTC on 3 Dec**. Stopping at 72 h elapsed would have given about 71.3 h
of data. The gap stays in the data as it is: it is documented and not filled.

Update 1 Dec: by the same rule, a 34-minute loss of internet (08:25–08:59 UTC) moves the earliest stop to **13:10 UTC
on 3 Dec**. That gap is also left unfilled.

Update 1 Dec, 11:45 UTC: the internet kept dropping between 10:50 and 11:45 UTC, about 43 min lost in total, while
the Mac was on battery on a phone hotspot. By the same rule the earliest stop is now **13:55 UTC on 3 Dec**. It is
recomputed from the quality report's all-four-stream coverage, so the short stalls count too.

### 2026-11-30: Bybit added for cross-exchange comparison, with Bybit's own timestamps

Bybit is not part of the required dataset. It records BTCUSDT spot and perp best bid/ask (`orderbook.1`) and trades.
Bybit's push time `ts` is stored as `ts_exchange` and its matching-engine time `cts`/`T` as `ts_trade`, matching the
meaning of Binance E/T. Cross-venue alignment uses `ts_trade`. Anything tradable still uses `ts_local`, because the
two exchanges' clocks are not synchronised to a known precision. Bybit's best bid/ask is pushed at most every 10 ms,
so it has far fewer updates than Binance bookTicker. Details: [collector/README.md](collector/README.md) (Bybit).

### 2026-11-30: research loader uses receive time and refuses the holdout

`research/data.py` buckets seconds on `ts_local`, the time the data was known here, and does not fill gaps. The
frozen holdout is the final 20% of [11:51:36 UTC, `CAPTURE_END`]. Once `CAPTURE_END` is set at the end of the
capture, the loader raises an error for any window reaching into the holdout unless `allow_holdout=True` is passed.
That flag is reserved for the single final evaluation.

### 2026-12-02: the holdout is guarded before the capture ends; grid and gap rules

`research/data.py` now refuses data after the *earliest possible* holdout start, even before `CAPTURE_END` is
known. The capture cannot stop before 3 Dec 13:55 UTC, so the final 20% cannot start before about **2 Dec 23:06
UTC**. A later stop only moves the true holdout start later, so the bound stays safe.

Grid rules (`research/grid.py`, `research/labels.py`):

* Each message belongs to grid second ceil(`ts_local`). A message received exactly at t is known at t; one 1 µs
  later is not.
* A stream is stale when it has been silent for more than 10 s, the quality report's gap threshold.
* Labels are exact shifts on the complete grid, set to NaN if the spot quote is stale anywhere in [t, t+h].
* A row is usable only if all four streams are fresh from t − 300 s (the longest feature lookback) to t + h.
* On the data to 2 Dec 12:00 UTC, 4.1% of grid seconds are stale, and 163,935 of 173,305 rows are usable at h = 5.
* Rejected: forward-filling quotes across the outages. That would invent prices nobody could have seen.

### 2026-12-02: feature configuration and selection method (chosen by me)

Options were presented in [docs/stage1_feature_consultation.md](docs/stage1_feature_consultation.md).

* **Chosen families:** F1 c (book state), F2 c (OFI, including perp OFI and multilevel OFI), F3 c (trade flow),
  F4 c (liquidity dynamics, both markets), F5 c (10-level book), F6 c (spot–perp, including Bybit), F10 b (4
  signature areas).
* **Liquidity attribution:** inferred execution versus cancellation uses receive order for spot (quotes and trades
  share one connection) and Binance's transaction time, per millisecond, for perp.
* **Not chosen:**
  * F7 (volatility and regime features). About 3 days of data cannot identify market regimes. Volatility
    therefore does not appear in the hypothesis either.
  * F8 (hand-built interaction terms). "Enhanced ridge" means ridge on the full feature set.
  * F9 (Hawkes intensities).
* **Sequences:** 100 ms steps over 10 s, with a 1 s × 10 s control on the same channels.
* **Feature selection, the five steps of §6 of that document:**
  1. economic pre-selection;
  2. leak-free screening inside each training fold;
  3. one fixed feature set per comparison;
  4. family ablation with paired squared-error differences and block bootstrap;
  5. IC tables, coefficient stability, grouped permutation importance and SHAP, as diagnostics only.
* **Common sample:** all models are scored on the same timestamps. These require every input stream to be fresh,
  so the sample starts after Bybit's first message (30 Nov 14:46 UTC).

### 2026-12-02: how the approved features were built, and what the build showed

Implementation choices (`research/grid.py`, `research/features.py`, `python -m research.build_features`):

* **Execution versus cancellation:** spot by receive order on the shared connection, counting only trades at the
  previous best price; perp per Binance transaction millisecond. A millisecond's result is assigned to the grid
  second at which all its messages had been received.
* **"Large" trades:** larger than the 95th percentile of the *previous* hour's spot trade sizes. This is causal;
  a full-sample threshold would leak.
* **Distance-weighted imbalance:** uses rank weights 1/k, not a tuned price-distance scale, so nothing is fitted
  on the data.
* **10-level books:** required fresh at t only. Book resyncs are frequent and short, and a 300 s lookback around
  each would discard a large share of the sample.
* **Common sample:** also requires the Bybit best bid/ask to be fresh, so it starts about 5 minutes after Bybit
  began (30 Nov 14:46 UTC).
* **Flow path for the signature areas:** normalised by the trailing 10 s mean best-level size. Dividing by the
  instantaneous size gave extreme values whenever the queue was nearly empty.

Descriptive findings (`reports/feature_diagnostics.md`, data to 2 Dec 13:00 UTC; no labels used):

* **Usable common sample:** 159,645 rows at h = 5. No feature has missing values on usable rows.
* **Depletions are almost all cancellations:**
  * About **99% of best-level depletion is inferred to be cancellation**: 99.2% on spot and 98.5% on perp.
  * Best-level depletion is about 28 times taker volume on spot, so even if every trade matched, the share could
    not fall below about 96%.
  * The cancellation features are therefore near-copies of the depletion features (ρ ≈ 1.00). The
    execution/cancellation split adds almost nothing on this data.
* **Spot levels 2–10 hold almost no size.** In a sample minute, level 1 had a median of 0.95 BTC and levels 2–10
  held 0.0002–0.007 BTC each, spread over about 150 ticks (about 0.17 bp). The spot "deep book" within 10 levels
  is mostly dust, so F5 can say little about spot liquidity. Real depth sits further from the mid; the stored raw
  diffs could rebuild it in price bands if needed.
* **Perp spread:** one tick 99.7% of the time, so it is near-constant and screening will remove it.
* **Near-duplicates** (|Spearman ρ| > 0.95) that the in-fold screening will reduce:
  * depletion versus cancellation;
  * rank-weighted versus level-3 imbalance;
  * basis deviation versus basis z-score;
  * flow versus flow ÷ depth;
  * OFI versus OFI ÷ depth.

  The last two mean that, at the 5 s window, depth varies much less than flow does. So the depth-normalised
  variables differ from the raw ones mainly in the tails, which is where H1 says they should matter.
* **Signature area of (perp mid, spot mid):** positive on average (median +0.33 bp² over 10 s, +1.65 bp² over 30 s),
  meaning perp moves tend to come before spot moves. This is descriptive only and is not a test of H2.

### 2026-12-02: Stage 3 results (tabular models; development data to 2 Dec 13:00 UTC; preliminary)

Setup:

* Common sample: 132,007 out-of-sample rows at h = 5 and 131,950 at h = 30, over 5 purged walk-forward folds, with
  identical timestamps for every model.
* Hyperparameters: the approved grids, tuned on the last 20% of each training set, with early stopping there.
* Full results: `reports/stage3_tabular.md`; reproduce with `python -m research.tabular run --model all` and
  `report`.
* These numbers will change when the development data is extended to the holdout bound (about 2 Dec 23:06 UTC).

| h | zero | basic ridge (10 features) | enhanced ridge (about 80) | LightGBM | XGBoost | CatBoost |
|---|---|---|---|---|---|---|
| 5 s, R²_zero | 0 | **+5.78%** | +5.34% | +5.81% | +5.86% | +5.63% |
| 30 s, R²_zero | 0 | **+1.48%** | +1.26% | +0.82% | +0.23% | +0.28% |

Paired tests, using the rule fixed in entry 1:

* **h = 5:**
  * Enhanced ridge is significantly *worse* than basic ridge: it wins in 1 of 5 folds, with the 95% interval below
    zero.
  * LightGBM and XGBoost significantly beat enhanced ridge on the same features (5 of 5 folds).
  * No boosting model beats basic ridge: the intervals include zero.
* **h = 30:** every boosting model is significantly worse than both ridge models. In the first fold, with about
  27k training rows, the inner validation stopped the boosting after 2–4 rounds, which is close to a zero forecast.

What this means so far:

* **The predictable part at 5 s is mostly linear.** It is carried by best-level queue imbalance (spot and perp) and
  the basis deviation. Adding 70 more features to a linear model costs accuracy. Trees given the same 80 features
  recover that cost but add nothing over the 10-feature ridge. The H1 test is ridge + *residual* boosting
  (Stage 4), so it has not been run yet.
* **The signal is very short-lived.** Delaying the basic-ridge features by 1, 2, 5 and 10 s cuts the pooled
  R²_zero at h = 5 from 5.8% to 1.9%, 1.0%, 0.2% and 0. This decay is smooth, which is consistent with a real
  microstructure signal and not with a leak.
* **MAE:** the zero forecast has the lowest MAE at h = 5 (1.093 bp against 1.105 for basic ridge), because 25% of
  5 s labels are exactly zero. MAE is reported but is not the target metric.

### 2026-12-02: Stage 4 results (ridge + residual boosting, M7a/b/c; same data and folds as Stage 3; preliminary)

Method (`research/residual.py`; full tables in `reports/stage3_tabular.md`):

* Forecast = basic ridge + gamma × tree, where the tree (LightGBM, XGBoost or CatBoost) is trained on basic ridge's
  errors, using the same screened features and grids as Stage 3.
* The error target on the training rows comes from **out-of-fold** ridge predictions: a purged 5-fold split inside
  each outer training set, where no fitting row's label window overlaps a held-out label window. In-sample errors
  would be slightly too small (training R²_zero at h = 5: 3.8–5.2% out-of-fold against 4.1–5.2% in-sample).
* gamma ∈ {0, 0.25, 0.5, 0.75, 1} is chosen on the last 20% of each training set; gamma = 0 is exactly basic ridge.
  The ridge part's test predictions were checked to be identical to the Stage 3 basic ridge.

| h | basic ridge | ridge + LightGBM on errors | ridge + XGBoost on errors | ridge + CatBoost on errors |
|---|---|---|---|---|
| 5 s, R²_zero | +5.78% | **+5.94%** | +5.83% | +5.79% |
| 30 s, R²_zero | **+1.48%** | +1.21% | +0.85% | +1.32% |

Paired tests against basic ridge (entry 1 rule):

* **h = 5: ridge + LightGBM on errors passes.**
  * It is better in 5 of 5 folds, with a mean gain of +0.0058 bp² and a 95% interval of [+0.0033, +0.0082].
  * The result holds with a Bonferroni adjustment for the three libraries tested (98.3% interval
    [+0.0028, +0.0087]), and with 10- and 30-minute bootstrap blocks.
  * The XGBoost and CatBoost versions do not pass (4/5 and 3/5 folds; intervals include zero).
* **h = 30: no residual model beats basic ridge.**
  * Fold 3 is where every tree loses: the residual trees' test R²_zero on ridge's errors is −1.0% to −2.8% there.
  * In the other folds the trees mostly stop after 1–12 rounds, or gamma = 0 is chosen.
  * Residual boosting is still significantly better than standalone boosting at 30 s (LightGBM and XGBoost), so
    anchoring on ridge limits the damage.

What this means (my reading, for the user to confirm or revise):

* **At 5 s there is a small, consistent gain on top of basic ridge.** The next entry shows it comes from a variable basic ridge lacks (Bybit perp queue imbalance), not from a nonlinearity. It is about +0.17
  points of R²_zero, roughly 3% of what ridge explains. Only one of three libraries finds it significantly.
* **The component grows with training data.** The LightGBM tree's test R²_zero on ridge's errors is +0.09%,
  +0.17%, +0.09%, +0.31% and +0.44% in folds 1–5. This is consistent with an effect that needs more data to
  estimate, and the final rerun on the full development data is the real test.
* **H1 says the residual depends on market depth.** This run does not show which features the trees use, so it
  does not yet attribute the gain to depth. That needs a feature-attribution step (SHAP or a depth-only
  ablation) before H1 can be called supported.
* **At 30 s the data supports a linear model only.**

### 2026-12-02: H1 mechanism check on the Stage 4 residual LightGBM (h = 5; preliminary)

Method (`python -m research.attribution`, report `reports/h1_attribution.md`):

* **The depth group was fixed in code before anything was computed,** because entry 1 did not list it: every
  feature that measures resting liquidity or divides flow by it. That is best-level depth and its changes, the three
  depth-normalised flows and the 10-level book features (21 features; 18 survive screening). Queue imbalance is
  excluded: it is a ratio of the two sides, not an amount, and it is already in basic ridge.
* **Grouped permutation importance on the test blocks:** a group's columns are shuffled together, 5 times, and
  judged by the entry 1 rule. Results are also given for each catalogue family, with TreeSHAP shares as a
  descriptive check.
* **Ablations:** the residual tree is refitted without the depth group, and with the depth group only.
* The refitted trees reproduce the stored Stage 4 predictions exactly.

Results:

| check | result |
|---|---|
| Depth group, permutation importance | above zero: 5/5 folds, 95% CI [+0.0005, +0.0017] bp²; about 19% of the residual model's gain |
| Cross-market family (F6), permutation importance | the largest by far: 5/5 folds; shuffling it removes all of the gain |
| Top feature (mean \|SHAP\|) | `qi_bybit_perp`, Bybit perp queue imbalance: 19% of the attribution in the last fold |
| Residual tree without depth | 5.930%, not significantly different from all features (5.943%) |
| Residual tree with depth only | 5.808%: significantly better than basic ridge (5.778%), but recovers only about 18% of the gain |
| **Basic ridge + `qi_bybit_perp` as one linear term** (exploratory) | **5.947% at 5 s**: beats basic ridge (4/5 folds, CI above zero). The residual LightGBM does not beat it (3–4/5 folds, CI includes zero). At 30 s it adds nothing. |

What this means:

* **By the rule fixed in entry 1, H1's mechanism is not falsified at 5 s.** The depth features carry weight in the
  residual model, and enhanced ridge recovers less than half of boosting's gain.
* **But the effect is small and not the main story.** Depth accounts for about a fifth of a +0.17-point gain.
  Removing the depth features costs nothing significant, because the tree finds the same information in other
  features.
* **The Stage 4 gain is a missing linear variable, not a nonlinearity.** A single linear term for Bybit perp queue
  imbalance (correlation 0.60 with Binance perp queue imbalance) matches the residual LightGBM exactly. So far, the
  nonlinear structure that H1 and H2 posit has not been shown beyond what a better linear model captures.
* **The extra term was found by looking at the test folds** (SHAP on the residual model), so the 5.947% is
  optimistic. Whether to add it to the reference model is a research decision for me (the user), and its real test
  is the holdout.
* **Pending:** whether nonlinear structure remains. That needs residual boosting on top of basic ridge + Bybit
  queue imbalance, with the depth attribution repeated.

### 2026-12-02: reference ridge = basic ridge + Bybit perp queue imbalance; residual boosting rerun on it (preliminary)

**Decision (mine, 2 Dec):** the reference linear model from now on is basic ridge plus `qi_bybit_perp` (model
`ridge_ref`). Basic ridge is kept in the results for the record. The extra term was found by looking at the test
folds (previous entry), so `ridge_ref`'s development score is optimistic, and the holdout is its real test.
Residual models on it are named `resref_*`.

| model | 5 s R²_zero | 30 s R²_zero |
|---|---|---|
| basic ridge | +5.778% | +1.484% |
| **reference ridge** | **+5.947%**: beats basic ridge (4/5 folds, CI above zero) | +1.487%: no difference |
| reference ridge + LightGBM on its errors | **+5.984%**: beats the reference ridge, narrowly (see below) | +1.173%: worse (1/5 folds) |

Ridge + LightGBM on errors vs the reference ridge at 5 s:

* +0.037 points of R²_zero, about 0.6% of what the reference ridge explains.
* Better in 4 of 5 folds, with a 95% interval of [+0.00012, +0.00246] bp². It holds with 10- and 30-minute
  bootstrap blocks.
* Fold 3 supplies most of the gain; fold 5 is slightly negative.
* Only LightGBM was rerun, and it was picked because it was the library that passed in Stage 4. A strict reading
  counts that selection against it.

Depth check on this model (`reports/h1_attribution_resref.md`):

* The depth group's permutation importance is above zero (4/5 folds), about half of the small gain.
* The residual tree on **depth features only** matches the all-feature tree (5.980% against 5.984%) and beats the
  reference ridge in 5 of 5 folds.
* The residual tree **without depth** scores 5.995% pooled but wins in only 3 of 5 folds, so it does not pass.
* The top attributions are spot queue imbalance, the (perp, spot) signature area, 30 s spot OFI and 10-level spot
  depth imbalance.

What this means:

* **Once the missing linear variable is in the linear model, the nonlinear part at 5 s is very small but not
  zero.** What remains is consistent with H1: depth features alone reproduce it.
* **H1 at 5 s, by the entry 1 rule:** not falsified, but the effect is economically tiny and statistically
  fragile. It will be re-tested on the full development data and on the holdout.
* **At 30 s, H1 is falsified:** no model beats the linear one. Entry 1 predicted the effects would be larger at
  5 s than at 30 s, and they are.

### 2026-12-02: library check, XGBoost and CatBoost on the reference ridge's errors (preliminary)

The other two libraries were run the same way, to remove the doubt from having rerun only LightGBM.

| model at 5 s | R²_zero | vs reference ridge (5.947%) | folds > 0 | 95% CI (bp²) | improves? |
|---|---|---|---|---|---|
| + LightGBM on errors | +5.984% | +0.037 points | 4/5 | [+0.00012, +0.00246] | yes |
| + XGBoost on errors | +5.950% | +0.003 points | 2/5 | [−0.00014, +0.00032] | no |
| + CatBoost on errors | +5.944% | −0.003 points | 1/5 | [−0.00342, +0.00251] | no |

* **XGBoost** mostly chooses gamma = 0 or 0.25 and stops after 1–28 rounds; **CatBoost** stops after 1–49 rounds.
  Neither finds anything in the reference ridge's errors.
* **LightGBM's pass does not survive a Bonferroni adjustment for the three libraries.** The 98.3% interval is
  [−0.00010, +0.00270] bp² with 5-minute blocks and [−0.00018, +0.00294] with 30-minute blocks; the one-sided
  bootstrap p is about 0.015–0.017, against a threshold of 0.0083.
* **At 30 s,** all three residual models are worse than or no different from the reference ridge.

**Conclusion on development data:** with Bybit perp queue imbalance in the linear model, residual gradient boosting
finds no robust nonlinear structure at either horizon. One library passes the entry 1 rule at 5 s by a very small
margin (+0.04 points), and that pass disappears once multiple testing is accounted for. On these data, H1's depth
nonlinearity is at most a very small effect. The rerun on the full development data and the holdout will settle it.

### 2026-12-03: final development-data results (all models rerun to the holdout bound)

**Data.** The full development sample runs from 30 Nov 11:51 to 2 Dec 23:06:19 UTC, the holdout bound computed from
the earliest possible capture end. That is 213,284 grid seconds and 195,375 usable rows at h = 5 (22% more than the
preliminary run).

* Out-of-sample: 161,682 rows at h = 5 and 161,575 at h = 30, over the same 5-fold purged walk-forward.
* Rerun with `scripts/full_rerun.sh`: build_features → tabular all → residual (both anchors) → attribution ×2 →
  report.
* The preliminary results (data to 2 Dec 13:00) are kept in `data/derived/oof_prelim_to_1300/` and
  `reports/*_prelim_to_1300.md`.
* The frozen holdout was not read.

| model | 5 s R²_zero (preliminary) | 30 s R²_zero (preliminary) |
|---|---|---|
| zero | 0 | 0 |
| basic ridge | +5.91% (5.78) | +1.44% (1.48) |
| **reference ridge** (basic + Bybit perp QI) | **+6.12%** (5.95) | **+1.46%** (1.49) |
| enhanced ridge | +5.89% (5.34) | +0.55% (1.26) |
| LightGBM, direct | +6.12% (5.81) | +0.72% (0.82) |
| XGBoost, direct | +5.90% (5.86) | +0.35% (0.23) |
| CatBoost, direct | +5.70% (5.63) | +0.51% (0.28) |
| basic ridge + LightGBM / XGBoost / CatBoost on errors | +6.07 / 5.98 / 5.97% | +1.03 / 1.02 / 1.09% |
| reference ridge + LightGBM / XGBoost / CatBoost on errors | +6.13 / 6.12 / 5.76% | +1.15 / 0.93 / 1.15% |

**Paired tests (entry 1 rule):**

* **Reference ridge vs basic ridge:** better at 5 s (4/5 folds, +0.21 points); no difference at 30 s.
* **Nothing beats the reference ridge at either horizon.**
  * Its residual models win in only 1 of 5 folds at 5 s (+0.008 and +0.002 points for LightGBM and XGBoost) and
    are significantly worse at 30 s.
  * Direct LightGBM ties it at 5 s (2/5 folds, −0.004 points).
  * **The preliminary LightGBM pass over the reference ridge did not replicate.**
* **Basic ridge + LightGBM on errors still beats basic ridge at 5 s** (5/5 folds, +0.16 points). This is the
  Bybit term found earlier, as the attribution shows.

**H1, decided by the entry 1 rule on the full development data:**

* **5 s, mechanism falsified.** Residual boosting improves on basic ridge, but:
  * the depth group's permutation importance in that residual model is *not* above zero (3/5 folds, 95% CI
    [−0.0001, +0.0019] bp²; about 17% of the gain);
  * enhanced ridge recovers none of the gain (5.89% against basic ridge's 5.91%).

  Under entry 1, that means "the nonlinearity exists but is not the depth effect I proposed". The attribution
  places it in the cross-market family (F6, 5/5 folds, more than all of the gain), which is the Bybit perp queue
  imbalance that is now linear in the reference ridge. On the reference ridge's residual model, depth is not above
  zero either (3/5).
* **30 s, falsified:** neither enhanced ridge nor residual boosting improves on basic ridge.

**Leakage check, repeated:** delaying the reference-ridge features by 0, 1, 2, 5 and 10 s gives R²_zero of
6.12%, 1.98%, 0.96%, 0.19% and −0.01% at 5 s, and 1.46%, 0.49%, 0.24%, 0.04% and −0.01% at 30 s. The decay is
smooth, as in the preliminary run.

**What changed with more data:**

* All the 5 s numbers rose, by 0.1–0.5 points.
* Enhanced ridge closed most of its gap at 5 s, but collapsed at 30 s (1.26% → 0.55%), the clearest sign that 80
  linear features overfit the weak 30 s signal.
* The small nonlinear effects seen on the preliminary data (LightGBM on the reference ridge's errors; depth weight
  in the residual model) did not survive. That fits the earlier multiple-testing caveat.

**Summary for the write-up (my reading, for the user to confirm):** at both horizons, the forecastable part of
BTCUSDT spot returns in these data is linear and very short-lived. It is carried by best-level queue imbalance on
Binance spot, Binance perp and Bybit perp, plus order flow and the perp–spot basis. Gradient boosting, used directly
or on ridge's errors, adds nothing robust over an 11-feature ridge. H2 (ordering; Stage 5) is still untested.


### 2026-12-03: redundancy study, fixed before any arm is run (approved by me)

**Question.** Does a less redundant representation of the features improve accuracy or coefficient stability of
ridge at 5 s and 30 s? Collinearity is *not* assumed to explain the current rankings. Ridge already handles
correlated inputs, and dropping a correlated feature can lose information. The full proposal is in
`research/redundancy.py`'s docstring; the parts fixed here are the ones a result could otherwise bend.

**Found while reading the code, before running anything:**

* Enhanced ridge's screened inputs contain an exact linear dependency (before winsorisation):
  `dbasis_5s = ret_perp_1s + ret_perp_lag1_2 + ret_perp_lag2_5 − ret_spot_5s`. The Spearman screen compares only
  pairs, so it cannot catch this.
* Basic ridge is not nested in enhanced ridge: screening drops raw `flow_spot_5s`, `flow_perp_5s` and
  `ofi_spot_5s`, and the transforms differ. "Enhanced vs basic ridge" therefore changes three things at once.
* Screening and the multilevel-OFI PCA are fitted on the whole outer training block, before the inner split that
  chooses α. The new pipeline fits them on the inner-fit rows while tuning, then refits them on the outer block.
* About 30 screened features carry no direction (depth, counts, time since the last quote). In a ridge with no
  intercept they can only add a time-varying drift. That is a competing explanation for the 30 s collapse, tested
  by its own arm (F-dir).
  * Made precise before running: a feature is *directionless* if it is unchanged when bid and ask are swapped and
    the price path is mirrored. That gives 24 features: depth levels and their changes, time since the mid
    changed, quote age, the perp spread, trade counts, average trade size, update counts, the depth standard
    deviation, resilience, `relint_30s`, `corr_ps_30s`, `disagree_spot` (a product of two signed terms), and the 4
    Lévy areas (the area of a mirrored path is unchanged).
  * Paired bid/ask quantities (depletion, replenishment, cancellation, concentration, slope, span) stay in F-dir,
    because their bid − ask contrast is directional. The list is `DIRECTIONLESS` in `research/redundancy.py`.
* `evaluate.block_bootstrap_mean` draws 300-row blocks across gaps and fold boundaries. This study uses a
  gap-aware version (below). The old interval is still reported.

**Arms** (same rows, labels, folds, purge and inner split; ridge only, no trees or residual models):

* Baseline (10 basic columns):
  * B0, existing basic ridge;
  * B1, compact (one option per group, all 48 combinations tried with α on the inner block; at most 9 columns,
    all linear functions of the 10 basic columns. The proposal said "at most 8"; its own candidate lists allow 9,
    and the lists are what is fixed);
  * B2, PCA with all components (implementation check);
  * B3, PCA with k components (k and α chosen on the inner block);
  * B-E10, a full-span re-parameterisation (secondary).
* Broad inventory:
  * F0, enhanced ridge with screening refitted inside the inner split;
  * F0-old, the stored procedure (check);
  * F1, compact (directional groups, one coordinate pass in a fixed order);
  * F2, PCA with all components (check);
  * F3, PCA with k components;
  * secondary: F-dir (F0 without the directionless features), F-noscreen (all 104, no Spearman screen) and
    F0-ext (α grid + {30, 100}).
* Exploratory only (snooped, never called confirmation): R0 = reference ridge, R1 = B1 + `qi_bybit_perp`.
* The candidate lists for B1 and F1 are fixed in `research/redundancy.py` now. The diagnostics may remove a
  candidate only if it is identical to another.

**Primary comparisons, 8 tests:** B1 vs B0, B3 vs B0, F1 vs F0 and F3 vs F0, each at h = 5 and h = 30.

**Decision rules:**

* **"Improves"** needs all of:
  * mean squared-error gain > 0 in ≥ 4 of 5 folds (entry 1);
  * the gap-aware bootstrap interval of ΔR²_zero excludes zero at the Bonferroni level 1 − 0.05/8 = 99.375%. The
    bootstrap uses 300 s blocks inside contiguous runs of seconds, resampled within each fold, with 2,000
    replicates;
  * the same sign with 1,800 s blocks. Made precise before running: the 1,800 s-block interval at the same
    adjusted level must also exclude zero on the same side.
* **"No material difference"** only if the whole adjusted interval lies inside ±δ: δ = 0.10 R² points at 5 s and
  0.05 at 30 s. Otherwise **inconclusive**, never "equivalent".
* **Coefficient stability (descriptive):** at a fixed common α:
  * the median across-fold coefficient of variation falls by ≥ 25%;
  * the median within-fold bootstrap standard error falls;
  * sign agreement is no worse;
  * accuracy is non-inferior (adjusted lower bound > −δ).
* **Implementation checks, before any result is read:**
  * B0 and F0-old reproduce the stored `ridge_basic` and `ridge_full` predictions;
  * B2 ≡ B0 and F2 ≡ F0;
  * B-E10 ≡ B0 at α = 0 with winsorisation off.
* **`qi_bybit_perp`:** F1 may select it (it was in the catalogue approved before fitting); results that use it are
  flagged.

**Predictions stated in advance (the agent's, not results):**

* B2 and F2 equal B0 and F0 to numerical precision.
* B3 ties or loses: truncation ranks components by variance, and the (perp − spot) return direction that carries
  signal is likely a low-variance component.
* B1 changes predictions little. Its re-parameterised return pair may stabilise the `ret_spot`/`ret_perp`
  coefficients.
* If F-dir recovers most of F0's 30 s loss, the cause is directionless features, not redundancy.

### 2026-12-03: redundancy study, results (development data; holdout not read)

Source: `reports/redundancy.md|json` (`python -m research.redundancy run`, `diagnose`, `report`). Wall time about
10 minutes for all arms plus 5 for the diagnostics; ridge only.

**Implementation checks: all pass at both horizons.**

* B0, R0 and F0old reproduce the stored `ridge_basic`, `ridge_ref` and `ridge_full` with a maximum difference of 0.
  * The first B0 run differed by 1.6e-12 to 6.6e-12 bp, above the 1e-12 tolerance, so the report refused to
    tabulate.
  * The cause was memory layout: the same values in column-major order change BLAS rounding. The baseline arms now
    pass row-major arrays. The tolerance was not changed.
* B2 ≡ B0 and F2 ≡ F0: relative difference ≤ 9e-12, the same α in every fold, and inner R² equal at every α.
* BE10 ≡ B0 at α = 0 without winsorisation: relative difference ≤ 5e-12.

**Primary comparisons** (ΔR²_zero in points; 99.375% gap-aware intervals, 300 s blocks):

| | 5 s | verdict | 30 s | verdict |
|---|---|---|---|---|
| B1 compact vs B0 | −0.011, 1/5 folds, [−0.049, +0.029] | no material difference | +0.026, 5/5, [−0.047, +0.098] | inconclusive |
| B3 PCA-k vs B0 | −0.044, 2/5, [−0.124, +0.033] | inconclusive | −0.028, 3/5, [−0.127, +0.075] | inconclusive |
| F1 compact vs F0 | +0.079, 4/5, [−0.133, +0.287] | inconclusive | **+0.809, 4/5, [+0.172, +1.547]** (1,800 s: [+0.077, +1.542]) | **improves** |
| F3 PCA-k vs F0 | −0.018, 2/5, [−0.042, +0.005] | no material difference | +0.109, 2/5, [−0.070, +0.291] | inconclusive |

**Secondary and exploratory** (95%, unadjusted):

* **F-dir vs F0:** +0.197 at 5 s (4/5 folds, interval above zero) and +0.334 at 30 s (4/5 folds, interval includes
  zero).
* **F-noscreen vs F0:** −0.047 and +0.030, neither significant. The Spearman screen makes no measurable
  difference to ridge.
* **F0 vs F0old:** about 0 at both horizons. Fitting the screen inside the inner split changed one α choice and
  nothing material.
* **F0-ext:** identical to F0 (α = 30 and 100 were never chosen).
* **F1 vs B0:** +0.057 at 5 s and −0.081 at 30 s, neither significant.
* **R0 vs B0:** +0.209 at 5 s and +0.013 at 30 s, as before. Snooped.

**Coefficient stability: no arm meets the stability criteria fixed in advance.**

* B1 and B3 are *less* stable than B0: the across-fold coefficient of variation is up by more than 100% at both
  horizons.
* **At a common α (0.1), basic ridge's coefficients are stable.** At 5 s, `ret_spot_5s` is −0.044 to −0.055 and
  `ret_perp_5s` +0.026 to +0.063 across the folds.
* The swings reported earlier (−0.20/+0.14 in folds 2–3) come from α = 0 being chosen in those folds, not from
  estimation noise.
* **The perp − spot contrast is weakly identified.**
  * Parameterisations that use `dbasis_5s` (B1 options a/c/d, BE10) give contrast coefficients 3–6 times larger,
    for example −0.31/+0.32.
  * Their predictions are nearly identical: BE10 vs B0 is inside ±δ at both horizons.
  * The penalty geometry decides the coefficients, not the data.

**Diagnostics:**

* **Basic set:** condition number 13–15. One near-pair, `ret_spot_5s`–`ret_perp_5s` (Pearson 0.96, VIF about
  22).
* **Screened set:** condition number 56–64.
* **All 104:** condition number 225–257. Cancellation vs depletion has VIF above 1,000, and `dimb3`/`dimb10`/
  `dimbw` spot has ρ ≈ 1.00.
* **The exact dependency (ii) is exact only before winsorisation.**
  * Clipping each column at its own 0.1%/99.9% quantiles touches 0.8% of rows.
  * It leaves a residual whose standard deviation is 42% of `dbasis_5s`'s.
  * So ridge does not see an exact dependency: it sees a basis-change column partly made of clipping noise.
* **PCA scores are not orthogonal out of sample:** the largest |r| between components on test blocks is up to
  0.44 for the basic set and 0.47 for the screened set.

**Predictions stated in advance, against the outcome:**

* B2/F2 equivalence: **confirmed**.
* B3 ties or loses: **consistent** (−0.044 and −0.028), but inconclusive, not proven.
* B1 changes predictions little: **confirmed**.
* B1 may stabilise the return coefficients: **wrong**. It made them larger and less stable; the "instability"
  was the choice of α.
* F-dir recovers most of F0's 30 s loss: **not supported**. It recovers 0.33 of the 0.89-point gap to B0 (about
  37%), with an interval that includes zero.

**Reading (the agent's, for the user to confirm):**

* **Collinearity, as such, does not explain the rankings.**
  * Rotating to uncorrelated components is exactly neutral.
  * Truncating low-variance components helps nowhere.
* **Enhanced ridge's 30 s collapse is caused by its size.**
  * The compact economic set (13–16 columns) repairs it (+0.81 points, the only primary test that passes).
  * Removing only the directionless features repairs about a third of it.
  * This points to too many weak predictors for a weak 30 s signal, of which redundancy is one part.
  * **The three causes cannot be separated with these arms:** redundancy, directionless features and sheer
    count were all removed together in F1.
* **Unchanged:** the compact broad set still does not beat basic ridge at either horizon, and no representation
  improves on basic ridge. The earlier conclusion stands: the forecastable part is linear and carried by a few
  features, and adding more linear features does not help.

**Flags:**

* F1 selected `qi_bybit_perp` in 2/5 folds at 5 s and 3/5 at 30 s. Bybit adds only +0.013 points at 30 s
  (R0 vs B0), so it cannot account for F1's +0.81.
* F1 selected `area_os_10s`, a directionless feature by the symmetry definition, in all 5 folds at 5 s. That
  suggests an up/down asymmetry in the data; it was not investigated.


### 2026-12-03: code and scientific-rigour audit

At the user's request, audited the implementation against the supplied brief and
repaired receive-time depth availability, invalid-book propagation, non-causal
cancellation proxies, inner preprocessing leakage, residual cross-fit leakage,
XGBoost stopping-round prediction and writer shutdown durability. Added artifact
provenance, gap-aware uncertainty and regression tests. Removed duplicate/unused
code while preserving the existing redundancy work and historical record.

Earlier scores and mechanism verdicts must be regenerated; they are not endorsed
by the corrected code. Chronological residual fitting excludes its warm-up and
keeps an independent pre-validation anchor. Cancellation columns are explicitly
unmatched-depletion proxies. Failure to reject a null is not proof that a market
mechanism is absent. The development model search remains exploratory.

The original 123 tests passed despite these defects. Added tests target the
counterexamples directly. A bounded integration run used 2 December 12:00–13:00
UTC only and exercised both horizons and all three native tree libraries. The
final verification record is in docs/AUDIT.md. The audit did not evaluate the
holdout, alter raw data, restart capture or commit changes. Historical collector
invalid markers still merit replay from diffs/snapshots before strong depth claims.


### 2026-12-03: submission cleanup and remaining scope

The user requested an ordered completion plan and deletion of unnecessary final
submission material. Removed superseded output artifacts and reports, scratch
files/caches, the duplicate historical dossier and the extra exploration notebook.
Replaced the feature-planning draft with a current implementation reference at the
same path so earlier references remain traceable. The raw captures, operational
logs, small sample, corrected baseline evidence and useful research code remain.
The historical results above are retained as a record, even though their old
output files have now been removed.

Recommended completion scope: focus the final comparison on the accepted H1 depth
question using the retained baseline, enhanced ridge and one residual LightGBM;
prefer required BBO-derived best-level depth if historical reconstructed-book
availability cannot be independently validated. Do not add new neural-model or
trading-economics work as a requirement to finish. This is a proposed completion
scope, not a claim that new model comparisons or final selection have been made.

Before any final holdout run: certify captured coverage and fixed endpoints,
resolve input validity, rerun selected development comparisons, freeze model and
implementation, test an isolated single-use evaluator, and finish personal and
reproducibility requirements. README.md contains the full ordered plan. The
holdout was not opened during this cleanup.


### 2026-12-04: final experiment and holdout protocol, fixed before it is run

_Drafted by the AI agent on 4 Dec from the completion plan in README.md. I approved that plan on 4 Dec ("rest go")
and the agent's recommendations in it: best bid/ask depth for H1, and using the whole pre-holdout period once the
capture end is fixed. This entry was written after that approval and before any run it describes._

**Why best bid/ask only.** The audit found that the old depth collector could backdate invalid-book markers, and
the historical diffs and snapshots have not been replayed to check them. The final experiment therefore leaves
out the reconstructed 10-level books (families F2_mlofi and F5_depth). H1 is tested with best-level depth from the
required bookTicker feeds. The depth group is the one fixed in `research/attribution.py` on 2 Dec, without its
10-level part: `logd1_spot`, `logd1_perp`, `dlogd1_spot_5s`, `dlogd1_perp_5s`, `logd1_std_spot_30s`,
`ofi_depth_spot_5s`, `aggr_depth_spot_5s`, `pflow_sdepth_5s`.

**Eligible rows.** The four required Binance streams fresh over the 300 s lookback and the spot quote fresh through
t + h: the baseline's rule, for every model. Optional Bybit values are carried forward as known at t and never
select rows. (In the audit version, Bybit staleness also removed rows from the extended experiment.) Before
Bybit's first quote (30 Nov 11:51–14:46 UTC, 3.6% of eligible development rows) the four Bybit features are set to
0, meaning no information. The rehearsal found this case on 4 Dec, when `ridge_ref` failed on the missing values.
It was fixed before any result was produced.

**Development period.** Everything before the holdout once `CAPTURE_END` is set; the holdout is the final 20% by
clock time. The conservative 2 Dec 23:06 cutoff no longer applies, because every comparison is rerun. No model has
used the data between that cutoff and the holdout start.

**Candidates, simplest first.**
1. `ridge_basic`: the brief's baseline, 10 features from the four required streams.
2. `ridge_ref`: plus Bybit perp queue imbalance (my 2 Dec decision). It was found on test folds, so its
   development comparison is optimistic and the holdout is its real test.
3. `ridge_full`: enhanced ridge on the best bid/ask feature set, screened inside each fold.
4. `res_lgbm`: basic ridge plus LightGBM on ridge's chronological cross-fit errors, same features.

XGBoost, CatBoost, direct trees, residuals on the reference ridge, the redundancy arms and the GRU are not part of
the final experiment. **H2 was not tested** and will be reported as untested.

**H1 decision (entry 1, unchanged except the interval).** At each horizon H1 is falsified if neither `ridge_full`
nor `res_lgbm` improves on `ridge_basic`: gain > 0 in at least 4 of 5 folds and the 95% block-bootstrap interval
above zero. That interval is now the audit's gap-aware bootstrap with 5-minute blocks inside each fold, not the
original row blocks. If `res_lgbm` improves, H1's mechanism is falsified when the depth group's grouped
permutation importance is not above zero and `ridge_full` recovers less than half of the residual model's gain.
Prediction, unchanged: the effects are larger at 5 s than at 30 s.

**Selection rule, per horizon.** Start from `ridge_basic`. For each later candidate in the order above, switch to
it if it improves on the current choice under the same entry-1 test. `python -m research.final select` applies the
rule and writes `docs/evidence/final_spec.json`. The spec records the code fingerprint, the development feature
artifact, the capture end, the holdout start, the selected model per horizon and the development evidence.

**Holdout, evaluated once (`python -m research.final evaluate`).**
* Every candidate is refitted with the same per-fold procedure on all development rows whose label ends before the
  holdout, then predicts every eligible holdout row. All four are reported; the baseline always appears and the
  selected model is marked.
* Uncertainty: four equal-time holdout segments, gap-aware 5-minute block bootstrap within them.
* "The selected model beats the baseline on the holdout" is claimed only if its ΔR² is positive and the 95%
  interval is above zero; otherwise it is reported as not shown. The result is reported whatever it is, with no
  retuning afterwards.
* Safeguards in code: the evaluation refuses to start if the research code, capture end or holdout start differ
  from the spec. It claims a receipt (`docs/evidence/holdout_receipt.json`) before reading any holdout row. A
  completed receipt cannot be reused. A failed attempt can be retried only with a stated reason, which the
  receipt keeps. The development rows of the evaluation frame must equal the frozen development features.

**Order of work.**
1. Stop the capture and set `CAPTURE_END`.
2. Run `scripts/final_dev.sh`.
3. Review the spec.
4. Commit.
5. Evaluate the holdout.
6. Final commit with the results.

A rehearsal on the development data available on 4 Dec (to 2 Dec 23:06) checks the code path first. Its numbers
are not evidence and do not change these choices.

### 2026-12-04: capture stopped; capture end and holdout boundary fixed (engineering)

- **Stop:** at my request, the three collectors were stopped with SIGTERM at 17:33:50.38 UTC. Each logged
  `run_stop` as `stopped`, with nothing left unwritten.
- **Capture end:** all four required Binance streams have data up to 17:33:50.1–.4 UTC, so
  `CAPTURE_END = 2026-12-04 17:33:50 UTC`. That end was read from the last files' Parquet statistics only; no
  holdout values were loaded.
- **Holdout:** it starts at 2026-12-03 21:13:23.2 UTC and runs 20 h 20 m 26.8 s.
- **Development data:** everything before that start, minus the label purge at each horizon.
- **Quality:** coverage with all four streams up is 98.025% of the 101 h 42 m 14 s window, about 99.7 h, so the
  72 h requirement is met on captured time. Exact aggTrade loss is 102,617 spot and 158,100 perp ids. The report is
  in `docs/evidence/data_quality.md`.

### 2026-12-04: final development results and frozen selection (before the holdout is read)

**Run.** `scripts/final_dev.sh` ran from 17:37 to 18:09 UTC. All 152 tests passed. Out-of-sample rows: 236,982 at
5 s and 236,911 at 30 s. The selection was frozen by the rule from the protocol entry above, and the result is in
`docs/evidence/final_spec.json` (code fingerprint `ad96825…`).

**R² against zero, pooled over the 5 development folds:**

| Model | 5 s | 30 s |
|---|---:|---:|
| ridge_basic | 0.01825 | 0.00612 |
| ridge_ref | 0.01860 | 0.00617 |
| ridge_full | 0.01814 | 0.00344 |
| res_lgbm | 0.01486 | 0.00480 |

**Selection:**
- **5 s: ridge_ref.** It beats ridge_basic in 4 of 5 folds, with a 95% interval of [0.0015, 0.0091]. Neither
  ridge_full nor res_lgbm improves on it.
- **30 s: ridge_basic.** ridge_ref is positive in 4 of 5 folds, but its interval [−0.0024, 0.0096] includes
  zero. No later candidate improves on ridge_basic.

**H1 is falsified at both horizons** by entry 1's rule:
- Neither ridge_full nor res_lgbm beats ridge_basic in at least 4/5 folds with an interval above zero.
- The depth group's permutation importance is not above zero.

**Regime.** From about 05:00 UTC on 3 December activity rose sharply:
- message rates rose 3–5×;
- the standard deviation of 5 s returns rose from about 2 bp to 6–8 bp;
- BTC fell from about 59,300 to 52,500 USDT, on spot and perp together;
- the median spread stayed at one tick, but the widest 1% of spreads grew several-fold;
- feed latency was normal and no sampled quote was crossed, so it is a real market move, not bad data.

That period is fold 5. There every model's R² is low; the baseline's is 0.0086 at 5 s. Squared-error weighting
lets fold 5 dominate the pooled numbers and several of the comparisons.

The holdout (from 21:13 UTC on 3 December) starts inside this period. Nothing in the protocol is changed in
response. The evaluator's four equal-time holdout segments will show whether the regime persists.

### 2026-12-05: delayed-feed rows, and a spline ridge test fixed before it is run

_Written by the AI agent after I asked for another model ("maybe lets try spline ridge or another model"). The
holdout is unread. The frozen specification of 4 Dec is committed (`2893918`) and unchanged by this test._

**Correction to the 4 Dec entry.** It said feed latency was normal on 3 December, from samples taken every 3 hours.
That missed delayed delivery. Per-second checks of the development period found 12 episodes in which a required
Binance stream arrived more than 1 s late (up to 34 s), 11 on 1 December and one on 3 December. At 20:10–20:11 UTC on
3 December the spot feed ran up to 21 s late, then "jumped" 99 bp when it reconnected. The eligibility rule checks
that messages arrive, not that they are recent. With the stored `ridge_basic` predictions, rows touched by a delay are
about 0.35% (5 s) and 0.5% (30 s) of the sample. Removing them moves R² from 0.01825 to 0.01771 at 5 s and from 0.00612
to 0.00516 at 30 s. A nonlinear model on the spot-perp gap would be rewarded for predicting these false jumps.

**Rows for this test.** The existing eligible rows, minus those with a required stream more than 1 s late (receive time
minus exchange time) anywhere in the 300 s lookback, or the spot feed more than 1 s late anywhere from t to t + h.
Spot quotes carry no exchange time, so the spot trades on the same connection stand in for them.

**Models, all refitted on the same rows, folds and inner splits:**
* `ridge_basic` and `ridge_ref`, as before.
* `spline_ridge`: the 11 `ridge_ref` inputs as straight lines, plus bends. For each input and for `dbasis_5s` (perp
  minus spot 5 s return), the bends are sign(x)·max(|x| − k, 0) at the 50%, 80% and 95% quantiles of |x| in the fitting
  rows. The functions are odd, so mirrored inputs give mirrored forecasts and there is no drift term.
* `spline_state`: `spline_ridge` plus each of the 11 inputs multiplied by market activity (`ntr_spot_30s`, standardised
  on the fitting rows, clipped at ±3).
Same penalty grid and clipping as the other ridges. No other variant will be tried in this test.

**Decision.** The entry-1 rule, unchanged: gain > 0 in at least 4 of 5 folds and the 95% interval above zero, starting
from `ridge_basic` and moving through `ridge_ref`, `spline_ridge`, `spline_state`. Fold 5 (3 December) has been seen
and motivated the activity term, so a pass is optimistic evidence, and the holdout is the real test.
If neither passes, that is reported, and neither replaces the selected model.

**Result (5 Dec, development data only; `scripts/spline_candidate.py`, `docs/evidence/spline_candidate.json`).**

| R² against zero | ridge_basic | ridge_ref | spline_ridge | spline_state |
|---|---:|---:|---:|---:|
| 5 s (231,825 rows) | 0.01755 | 0.01824 | **0.01930** | 0.01929 |
| 30 s (231,479 rows) | **0.00480** | 0.00485 | 0.00522 | 0.00488 |

- **5 s: `spline_ridge` passes.** It beats `ridge_ref` in 5 of 5 folds, with a 95% interval of [0.0061, 0.0248] bp².
  `spline_state` adds nothing to it.
- **30 s: nothing passes.** `spline_ridge` is ahead of `ridge_basic` in 4 of 5 folds, but the interval
  [−0.0275, 0.1014] includes zero.
- The intervals are not adjusted for the number of models tried on these folds. The frozen specification still names
  `ridge_ref` at 5 s; adopting `spline_ridge` needs the research code, the eligibility rule and the specification
  to be updated before the holdout is read.

### 2026-12-05: leaner trees and leaner splines, fixed before they are run

_My idea; the AI agent wrote out the definitions. Development data only, same rows, folds and inner splits as the
spline test above. Holdout unread._

**Reasoning.** The residual tree saw about 65 columns and lost to ridge, so most of them may be noise it overfits.
`spline_ridge` has 47 coefficients against `ridge_ref`'s 11, so most of its bends may be unnecessary.

**Models:**
* `lgbm_lean`: `ridge_ref` + gamma × LightGBM on its errors. The tree sees 15 columns: the 11 `ridge_ref` inputs,
  `ntr_spot_30s`, `logd1_spot`, `age_spot`, and `rv_60s`, the square root of the summed squared 1 s spot returns over
  the last 60 s (past data only).
* `lgbm_wide`: the control. Same anchor and tuning, with the tree on the full best bid/ask set.
* `spline_lean1`: `ridge_ref` plus one bend, at the 80% quantile of |x|, for `qi_spot`, `qi_perp`, `ofi_spot_5s` and
  `basis_dev` (15 coefficients).
* `spline_lean2`: the same four inputs with two bends, at the 50% and 95% quantiles (19 coefficients).

**Decision, per horizon.** A model passes if it beats `ridge_ref` under the entry-1 rule. If more than one passes,
prefer the fewest coefficients among those that `spline_ridge` does not beat under the same rule. Intervals are not
adjusted for the number of models tried on these folds.

**Result (5 Dec; `scripts/lean_candidates.py`, `docs/evidence/lean_candidates.json`).** R² against zero, same rows as
the spline test:

| Model | coefficients / columns | 5 s | 30 s |
|---|---|---:|---:|
| ridge_ref | 11 | 0.01824 | 0.00485 |
| spline_lean1 | 15 | **0.01930** | 0.00479 |
| spline_lean2 | 19 | 0.01916 | 0.00470 |
| spline_ridge | 47 | 0.01930 | 0.00522 |
| lgbm_lean | ridge_ref + tree on 15 | 0.01841 | 0.00427 |
| lgbm_wide | ridge_ref + tree on 67–69 | 0.01539 | 0.00091 |

**5 s.**
- **Passes against `ridge_ref`:** `spline_lean1` (5 of 5 folds, interval [0.0099, 0.0203]), `spline_lean2` (4/5) and
  `spline_ridge` (5/5).
- **The bigger spline adds nothing:** `spline_ridge` beats neither lean spline.
- **Selected by the rule:** `spline_lean1`, the fewest coefficients. One bend on four inputs gives all of the
  47-coefficient spline's gain.
- **Neither tree passes.** `lgbm_lean` stopped after 2–49 rounds and adds almost nothing (2 of 5 folds). Its pooled
  lead over `lgbm_wide` comes from fold 5, where the wide tree lost heavily; in folds 1–4 the two are level. Dropping
  the extra columns stops the damage but adds no signal.

**30 s.** Nothing passes, so `ridge_basic` stays.

### 2026-12-06: final experiment amended before the holdout is read (my decision)

_I decided this on 6 Dec, when asked whether to evaluate the 4 Dec freeze (`2893918`) as committed or to adopt the
5 Dec findings first. The AI agent wrote out the details. This entry was written before any code change or rerun it
describes. The holdout is still unread: no receipt exists._

**What changes.**
1. **Late-delivery rule, for every model and the holdout.** The rows of the 5 Dec tests become the rows of the final
   experiment. A grid second is *late* for a stream if a message of that stream received in (T − 1 s, T] arrived more
   than 1 s after its exchange time. The streams are spot aggTrade (standing in for spot bookTicker, which has no
   exchange time), perp aggTrade and perp bookTicker. A row is eligible only if no stream is late anywhere in the
   300 s lookback and spot is not late anywhere in [t, t + h]. This is on top of the 4 Dec rule. It lives in
   `research/lateness.py` and is applied in `research/build_features.py` and `research/baseline.py`, so the
   regenerated baseline evidence uses the same rows. The derived sample cannot apply it, because it has no raw
   exchange timestamps.
2. **`spline_lean1` becomes a candidate,** defined exactly as in the 5 Dec lean test: the `ridge_ref` inputs plus
   sign(x)·max(|x| − k, 0) for `qi_spot`, `qi_perp`, `ofi_spot_5s` and `basis_dev`, where k is the 80% quantile of |x|.
   Knots come from the inner-fit rows while the penalty is tuned, then from all training rows for the refit. That
   gives 15 coefficients.

**Unchanged.** The selection rule is unchanged. Candidates are taken simplest first: `ridge_basic` < `ridge_ref` <
`spline_lean1` < `ridge_full` < `res_lgbm`. Each step switches only on the entry-1 test: gain > 0 in at least 4 of 5
folds and the gap-aware 95% interval above zero. Also unchanged: the H1 test (`ridge_full` and `res_lgbm` against
`ridge_basic`), the folds, the penalty grid, the holdout boundary and the single-use evaluator. `spline_ridge`, the
lean and wide trees, and `spline_state` are not candidates.

**Why.** The late rows are a data fault, not a market feature. About 0.35% of rows at 5 s and 0.5% at 30 s are
built from quotes that were seconds old, and a model that learns the "reconnect jump" learns an artefact. Leaving
them in the holdout would score the frozen models partly on that artefact. `spline_lean1` is the smallest model that
passed the entry-1 test against `ridge_ref` on development data. One bend on four inputs gave all of the
47-coefficient spline's gain.

**Cost to the evidence, stated in advance.** This is a further model search on the same five folds. `spline_lean1`
was found after fold 5 had been seen and after five other variants were tried on 5 Dec. Its development pass is
therefore optimistic, and its intervals are not corrected for the number of models tried. Only the holdout tests it
independently. The 4 Dec freeze is superseded and stays in the history (`2893918`), so the change is visible.
`scripts/final_dev.sh` is rerun in full, and `python -m research.final select --replace` writes the new
specification. The holdout is evaluated once after that commit.

### 2026-12-06: holdout result (evaluated once; nothing retuned afterwards)

`python -m research.final evaluate` ran once, 18:48–19:01 UTC, on the specification committed in `10da393`. Its
receipt (`docs/evidence/holdout_receipt.json`) shows one completed attempt. Full tables are in
`docs/evidence/final_holdout.md`.

| R² against zero | 5 s (69,058 rows) | 30 s (68,908 rows) |
|---|---:|---:|
| ridge_basic (baseline) | 0.01394 | **0.00415** (selected) |
| ridge_ref | 0.01417 | 0.00424 |
| spline_lean1 | **0.01399** (selected) | 0.00394 |
| ridge_full | 0.01440 | 0.00383 |
| res_lgbm | 0.01331 | 0.00516 |

* **The baseline signal survives.** At 5 s: R² 0.0139, positive in all 4 holdout segments, IC 0.118, 56.3% of moves
  over 1 bp correctly signed. At 30 s: R² 0.0042, positive in 3 of 4 segments, IC 0.065, 52.5% of moves over 3 bp
  correctly signed. The holdout is as volatile as development fold 5 (zero-forecast RMSE 5.07 bp at 5 s, against
  3.77 bp over development). The baseline's 5 s R² sits between fold 5 (0.0075) and the calmer folds 1–4
  (0.03–0.07).
* **"The selected model beats the baseline" is not shown at either horizon.** At 5 s, `spline_lean1` gains
  +0.00005 R² (+0.0011 on development). Its interval [−0.017, +0.020] bp² includes zero, and it is ahead in 2 of 4
  segments. Its development gain was selection, as the 6 Dec entry warned it might be. No other candidate's
  interval excludes zero either: `ridge_ref` +0.0002 (3/4 segments), `ridge_full` +0.0005 (3/4), `res_lgbm` −0.0006
  at 5 s and +0.0010 at 30 s (3/4).
* **H1:** falsified on development data at both horizons. The holdout agrees: neither `ridge_full` nor `res_lgbm` is
  distinguishable from the baseline. **H2:** untested.
* **Economics** (`scripts/cost_curve.py`, thresholds fixed on development forecasts): at the mid, the 5 s forecast
  earns 0.50 bp per trade traded every 5 s and 1.17 bp for the most confident 5% of signals. The 30 s forecast earns
  1.16 bp for its top 5%. At 5 s, development gave the same figures to within 0.15 bp, except the top 1% (1.66 bp
  on development). At 30 s, the holdout figures are 0.2–0.4 bp lower. None of this survives a retail taker's
  ~10 bp round trip.

Conclusion: a small, linear, stable microstructure signal at 5 s, and a weaker one at 30 s. None of the extensions
I tried adds to it out of sample. I report the frozen selection (`spline_lean1` at 5 s) as specified. Its holdout
score equals the baseline's, so in practice the baseline is the model.
