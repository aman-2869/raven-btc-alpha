# Decisions log

A running log of choices, the alternatives rejected and the dead ends. Newest entries go at the bottom.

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

