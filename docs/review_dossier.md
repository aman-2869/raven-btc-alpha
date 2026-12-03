# Review dossier: everything built so far, for independent checking

Snapshot: 3 Dec 2026. Development data only; **the frozen holdout has not been read.** Git history starts on 3 Dec
2026, after the models below were run (the author chose to commit at this point), so the history does not show the
order in which things were done; file timestamps and the dated entries in `DECISIONS.md` are the only record.

This document is written for a reviewer, human or AI, who wants to check the work. It states what was built, every
modelling choice and why, the results, and where they can be reproduced. It ends with a list of the places where
the work is most likely to be wrong (§12). Every number below comes from files in the repository; the source is
given next to it.

Sources of truth, in order of authority:

1. The code in `research/` and `collector/`, and the tests in `tests/`.
2. `DECISIONS.md`: the dated research log, including the pre-registered hypothesis (entry 1).
3. Generated reports (git-ignored): `reports/stage3_tabular.md|json`, `reports/h1_attribution*.md|json`,
   `reports/feature_diagnostics.md`. Preliminary versions (data to 2 Dec 13:00 UTC) have the suffix
   `_prelim_to_1300`.
4. Out-of-sample predictions: `data/derived/oof/<model>_h<h>.parquet` (columns `t, fold, y, yhat`; the residual
   models also have `ridge, tree`), with per-fold metadata in `<model>_h<h>.json`.

---

## 1. Task

Raven Trading BTC short-horizon alpha challenge:

* Capture live Binance BTCUSDT spot and USDⓈ-M perpetual data for at least 72 h.
* Forecast the **Binance spot mid log return** h = 5 s and h = 30 s ahead, on a 1-second grid in *receive* time:
  y_h(t) = 1e4 · ln(m(t+h) / m(t)), in basis points.
* Evaluate honestly, with the final 20% of the capture (by time) frozen as a holdout.
* The headline metric is R²_zero = 1 − Σ(y − ŷ)² / Σy², which is R² against a zero forecast, not against the
  sample mean.

---

## 2. Data

### 2.1 Capture (`collector/`)

| Stream | Source | Start (UTC) | Role |
|---|---|---|---|
| Binance spot `bookTicker` + `aggTrade` | one combined WebSocket | 30 Nov 11:51:36 | mandatory |
| Binance USDⓈ-M perp `bookTicker` + `aggTrade` | one combined WebSocket | 30 Nov 11:51:36 | mandatory |
| Binance spot and perp 10-level books (diff depth + REST snapshot sync, 100 ms) | separate process | 30 Nov 12:01:36 | optional |
| Bybit spot and linear perp best bid/ask + trades | separate process | 30 Nov 14:46:47 | optional, cross-exchange |

* Each message stores `ts_local`, the receive time (µs, UTC), and a process-wide `recv_seq` that orders messages
  received in the same microsecond. Spot `bookTicker` has no exchange timestamp.
* Writes are atomic hourly Parquet partitions.
* The collector reconnects automatically and has a silence watchdog. Gaps are detected and reported in
  `reports/data_quality.md` (`collector/quality.py`).
* The design rationale is in `collector/README.md`. The test suite (109 tests in total, all passing) covers
  parsing, routing, reconnects, book sync and writing, as well as the research code.

### 2.2 Information boundary

* **Everything is keyed on receive time.** A feature at grid time t may use only messages with `ts_local ≤ t`.
* Exchange timestamps are used only to *order* messages when inferring perp cancellations (§3.2). The resulting
  quantity is assigned to the grid point at which all of its messages had been received.

### 2.3 Holdout guard (`research/data.py`)

* `holdout_start() = CAPTURE_START + 0.8 × (CAPTURE_END − CAPTURE_START)`.
* `CAPTURE_END` is not set yet, because the capture is still running. Until it is, the loaders use
  `EARLIEST_CAPTURE_END = 3 Dec 13:55 UTC`, the earliest time the capture may stop. This gives a bound of
  **2 Dec 23:06:19.2 UTC**.
* A later stop moves the real holdout start *later*, so this bound is conservative: development data can never
  overlap the eventual holdout.
* `_window` refuses or clips any request past the bound unless `allow_holdout=True` is passed; nothing in the
  research code passes it.
* Tests: `test_loader_refuses_data_past_the_earliest_holdout_start` and
  `test_holdout_is_refused_once_capture_end_is_set`.

### 2.4 Development sample (final run)

From `reports/feature_diagnostics.md`:

| Item | Value |
|---|---|
| Window | 30 Nov 11:51:36 to 2 Dec 23:06:19 UTC; 213,284 grid seconds |
| Seconds with all best-bid/ask and trade streams fresh | 92.9% |
| Seconds with 10-level books fresh | 96.3% |
| **Usable rows** (common sample; Bybit is required, so effectively from about 30 Nov 14:52) | h = 5: **195,375**; h = 30: **195,264** |
| Out-of-sample rows (folds 1–5) | h = 5: **161,682**; h = 30: **161,575** |
| y5 | std 1.99 bp; **25.5% exactly zero** |
| y30 | std 5.16 bp; 1.2% exactly zero |

Data facts that shaped the design (preliminary diagnostics; see `docs/stage1_feature_consultation.md` §1):

* The spread is one tick on 99.85% of valid seconds for spot (tick 0.01 USDT, about 0.0017 bp at a median mid of
  59,837) and on 99.7% for perp (tick 0.1). So mid changes are price level changes, not bid–ask bounce.
* Perp notional is about 9.7× spot.
* About 99% of best-level depletion is inferred to be cancellation, not execution (spot 99.1%, perp 98.6%).
* Spot levels 2–10 hold very small quantities (about 0.0002–0.007 BTC).
* The 1-second spot return has positive autocorrelation, about +0.12.

---

## 3. Grid and labels

### 3.1 Grid (`research/grid.py`, build_grid)

* **Grid point k** (step 1 s, or 100 ms for the fine grid) carries:
  * the state known at k·step: for each best bid/ask stream, the last quote with `ts_local ≤ k·step`;
  * flows summed over receive times in ((k−1)·step, k·step].
* Every message is keyed by `ceil(ts_local / step)`. A message at exactly t belongs to t; one at t + 1 µs belongs
  to the next point. Test: `test_grid_second_includes_exact_time_and_excludes_one_microsecond_later`.
* **The grid is complete:** every step is present, including inside gaps.
* **Staleness:** a stream is stale at k if its last message is older than `STALE_S = 10 s`, or older than
  `DEPTH_STALE_S = 1 s` for the 10-level books.
  * `valid` = every stream other than the 10-level books is fresh: Binance best bid/ask and trades, and the Bybit
    streams.
  * `depth_ok` = both 10-level books are fresh.
  * Stale values are never filled.
* **Cache:** `data/derived/grid_v2_{step}us_{full|binance}_{start}_{end}.parquet`. The 100 ms grid holds only
  the Binance streams and is stored as float32.

### 3.2 Event-level quantities computed before aggregation

* **Best-level book flows**, for consecutive quotes on the bid side:
  * bid improved: replenishment = q_n;
  * bid unchanged: replenishment = max(Δq, 0) and depletion = max(−Δq, 0);
  * bid worsened: depletion = q_{n−1}.

  The ask side mirrors this. CKS OFI = (repl_bid − depl_bid) − (repl_ask − depl_ask), which is exactly the
  Appendix A / Cont–Kukanov–Stoikov (2014) event. Flows reset after silences longer than 10 s. Tests:
  `test_book_flows_decompose_ofi_exactly`, `test_ofi_matches_appendix_a_and_resets_after_silence`.
* **Inferred cancellations:** cancellation = max(depletion − execution, 0).
  * Spot: executions are taker trades received between quotes n−1 and n, by `recv_seq`, at the previous best
    price.
  * Perp: executions are taker trades in the same Binance transaction-time millisecond. 98% of perp trades share
    a millisecond with a quote update.

  Tests: `test_cancels_by_receive_order`, `test_cancels_by_exchange_ms_are_known_when_all_messages_arrived`.
* **Trades:** `is_buyer_maker = True` means the seller was the taker.
  * Runs are consecutive aggTrades on the same taker side, and carry across file chunks.
  * A trade is "large" if it is bigger than the 95th percentile of the *previous* hour's trade sizes (causal).
* **10-level book** (valid rows only):
  * imbalances at levels 1, 3 and 10, plus a rank-weighted (1/k) imbalance;
  * concentration, slope and span per side;
  * deviation of the depth-weighted fair price from the mid;
  * per-level OFI between consecutive valid rows of the same sync (Xu, Gould & Howison 2018), reset across
    resyncs.

### 3.3 Labels (`research/labels.py`)

* y_h is an exact h-step shift on the complete grid. Rows are dropped only afterwards.
* A label is NaN if the spot quote is stale anywhere in [t, t+h].
* **usable_h(t)** = `valid` at every second in [t − 300, t + h], and `depth_ok` at t, and the label is defined.
  The 300 s lookback is the longest feature window.
* `depth_ok` is required at t only: book resyncs are short and frequent, and requiring it over the full lookback
  would discard a large share of the sample. This is a deliberate trade-off.
* Tests: `test_label_is_exact_forward_shift_on_the_complete_grid`,
  `test_label_touching_a_gap_is_dropped_and_usable_respects_lookback`.

---

## 4. Features (`research/features.py`)

All features are causal functions of grid rows at or before t. Fixed monotone transforms are applied with no
fitting: a signed square root `ss(x)` for heavy-tailed flows, and log or log1p for counts and volumes. All
learned scaling happens inside training folds. Tests: `test_features_are_causal`,
`test_full_feature_set_is_causal_and_complete` (both change all data after t and check that the features at t
are unchanged).

### 4.1 Basic set: 10 features (Configuration A, `FEATURES`, stored with prefix `A__`)

| Feature | Definition | Mechanism |
|---|---|---|
| `qi_spot`, `qi_perp` | (Q_bid − Q_ask) / (Q_bid + Q_ask) at the best level | a thin queue is depleted first (Cont–Stoikov–Talreja; Gould–Bonart) |
| `ofi_spot_5s` | CKS OFI summed over 5 s, BTC | net book pressure |
| `flow_spot_5s`, `flow_spot_30s`, `flow_perp_5s` | taker buy − taker sell, BTC | trade-sign persistence (Lillo–Farmer) |
| `ret_spot_5s`, `ret_spot_30s`, `ret_perp_5s` | past mid log returns, bp | continuation or reversal; perp leading spot |
| `basis_dev` | perp/spot log basis, bp, minus its 300 s mean | basis mean reversion |

The micro-price is excluded: with a one-tick spread it equals queue imbalance × half-spread, so it duplicates
`qi_spot`.

### 4.2 Reference set: 11 features (`ridge_ref`; `REF_EXTRA` in `research/tabular.py`)

* The basic set plus **`qi_bybit_perp`**, the Bybit perp best-level queue imbalance.
* It was added on 2 Dec after the attribution of a residual model (§8) **showed it on the test folds**. The
  development score of every model using it is therefore optimistic (see §12).

### 4.3 Full approved set: 104 features (`FULL_FEATURES`, families in `FAMILY`)

The families were chosen by the author from the catalogue in `docs/stage1_feature_consultation.md` §4.
Volatility/regime features (F7), hand-built interactions (F8) and Hawkes intensities (F9) were rejected: three
days is too short for regimes, and the rest was kept out to limit researcher degrees of freedom.

| Family | n | Features |
|---|---|---|
| F1 book state | 13 | qi_spot, qi_perp; log best-level depth spot/perp; log seconds since the mid changed; 5 s change in QI and in log depth; log ms since the last quote; perp spread in log ticks |
| F2 OFI | 9 | ss(OFI spot) over 1/5/30 s; OFI_5s / mean best-level depth (**`ofi_depth_spot_5s`**); positive and negative OFI parts; perp OFI over 1/5 s; OFI per traded volume |
| F2 multilevel OFI | 10 | per-level OFI over 5 s / mean 10-level depth (replaced in-fold by 2 PCs) |
| F3 trades | 17 | ss(flow) spot 5/30 s, perp 5 s; volume and count imbalance over 5/30 s; log trade counts; VWAP − mid; perp volume imbalance and count; spot flow / spot depth (**`aggr_depth_spot_5s`**); run length; large-trade net over 30 s; average trade size |
| F4 liquidity dynamics | 19 | log1p of depletion, replenishment and cancellation per side over 5 s (spot, perp); update counts; depletion imbalance / depth; QI–flow disagreement; std of log depth over 30 s; replenishment per volume |
| F5 10-level book | 13 | depth imbalance at levels 3 and 10, rank-weighted imbalance, concentration bid/ask, fair-price deviation, log slope and span bid/ask (spot); level-3 and level-10 imbalance and fair-price deviation (perp) |
| F6 cross-market | 19 | spot returns over 1/5/30 s; perp returns over 1/30 s; lagged perp returns (lags 1–2 and 2–5 s); 5 s basis change; basis_dev; basis z-score; perp flow / spot depth (**`pflow_sdepth_5s`**); lagged perp OFI; Bybit spot/perp 5 s returns and QI; perp/spot trade-intensity ratio; 30 s correlation of 100 ms perp and spot returns |
| F10 path signatures | 4 | Lévy area of (perp log-mid, spot log-mid) over 10 s and 30 s on the 100 ms grid; Lévy area of (cumulative spot OFI / trailing 10 s mean depth, spot log-mid). A > 0 means the first coordinate moved first. |

* The three **bold** depth-normalised flows are the H1 variables. Screening protects them (§5.2).
* Lévy areas use prefix sums and are tested against brute force (`test_levy_area_matches_brute_force_and_sign`).

---

## 5. Validation and selection

### 5.1 Purged expanding walk-forward (`research/validation.py`)

* The usable rows are cut into **6 blocks of equal clock time**. Fold k (k = 1…5) tests on block k and trains on
  everything earlier.
* **Purge:** a training row is kept only if t + h < test_start, so no training label overlaps the test period.
  Nothing after a test block is ever used for training, so no embargo is needed.
* Test rows' features may read up to 300 s back into the training period. That is past information.
* Final fold layout, h = 5 (h = 30 is within seconds of this):

| Fold | Test block (UTC) | Training rows | Test rows |
|---|---|---|---|
| 1 | 1 Dec 00:14 – 09:36 | 33,688 | 31,020 |
| 2 | 1 Dec 09:36 – 18:59 | 64,708 | 30,119 |
| 3 | 1 Dec 18:59 – 2 Dec 04:21 | 94,827 | 33,722 |
| 4 | 2 Dec 04:21 – 13:43 | 128,549 | 33,723 |
| 5 | 2 Dec 13:43 – 23:06 | 162,272 | 33,098 |

* **Inner split for hyperparameters:** the last 20% (by time) of each training set, purged the same way. Early
  stopping uses the same inner block.
* **Purged k-fold** (`purged_kfold`, k = 5) inside a training set is used only to make out-of-fold ridge
  predictions for the residual models (§6.3). A fitting row must satisfy t + h < start_j or t ≥ end_j + h.

### 5.2 In-fold feature screening (`research/selection.py`, Screen)

Screening is unsupervised and never uses the target. It is fitted on each fold's training rows:

1. Drop features with more than 5% missing values.
2. Drop features whose most common value covers more than 95% of rows.
3. **Greedy |Spearman ρ| > 0.95 filter** on an evenly spaced 50k-row subsample. The order of preference is the
   protected H1 variables, then catalogue order.
4. Replace the 10 multilevel-OFI columns with their first 2 PCs, fitted on training rows (PC1 explains about
   0.60, PC2 about 0.09).

Result: 79–81 features kept per fold. Always dropped:

* the 4 cancellation features (ρ ≈ 0.999 with depletion; inferred cancellation is almost all of depletion);
* `basis_z`, `ret_perp_30s`, `flow_spot_5s`, `flow_perp_5s`, `ofi_spot_5s` (near-duplicates of the protected
  depth-normalised versions);
* perp replenishment, `dimbw_spot`, `dimb10_perp`;
* `spread_perp` (constant 99.6% of the time).

The full list is in `reports/stage3_tabular.md`.

**Planned versus done** (the selection method approved in `docs/stage1_feature_consultation.md` §6):

| Step | Status |
|---|---|
| 1. Economic pre-selection | done: the configurations themselves |
| 2. In-fold screening | done, as above |
| 3. Fix the feature set before comparing models | done |
| 4. Family ablation (add-one-family / drop-one-family) | **not done.** Only depth-group ablations inside the residual model (§8). |
| 5. Diagnostics (grouped permutation importance, SHAP, coefficient stability) | partly done. **IC tables by block are not done.** |

---

## 6. Models

**Common to all models:**

* Separate models per horizon, the same folds, and identical test timestamps (the report asserts this).
* Each training set is split into inner-fit and inner-validation parts. Hyperparameters are chosen there, then the
  model is refitted on the full training set and predicts the test block.

### 6.1 Ridge (`research/models.py`, Ridge)

* Winsorise each feature at its training 0.1% and 99.9% quantiles, z-score on training statistics, then solve in
  closed form: β = (Z'Z + α·n·I)⁻¹ Z'y.
* **No intercept.** Over a day the training-period drift is noise, and the benchmark is a zero forecast, not the
  mean.
* α ∈ {0, 1e-3, 1e-2, 0.1, 1, 10}, chosen by inner-validation R²_zero.
* Test: `test_ridge_fits_preprocessing_on_training_rows_only`.

| Name | Inputs |
|---|---|
| `ridge_basic` (M1) | the 10 basic features |
| `ridge_ref` | the 10 basic features + `qi_bybit_perp` |
| `ridge_full` ("enhanced ridge") | the screened full set, about 80 features |

### 6.2 Gradient-boosted trees, direct (`Tree`; M2 LightGBM, M3 XGBoost, M4 CatBoost)

* Same screened inputs as `ridge_full`.
* Learning rate 0.03; up to 2,000 rounds; early stopping after 100 rounds without improvement on the inner block.
  The model is then refitted on the full training set with the best number of rounds.
* LightGBM and XGBoost use row and column subsampling of 0.7.
* **Boosting starts from 0** (`boost_from_average=False` / `base_score=0`), for the same reason ridge has no
  intercept.
* Grids, 12 configurations each:

| Library | Grid |
|---|---|
| LightGBM | num_leaves {4, 8, 16} × min_data_in_leaf {500, 2000} × λ₂ {1, 10} |
| XGBoost | max_depth {2, 3, 4} × min_child_weight {100, 1000} × λ {1, 10} |
| CatBoost | depth {3, 4, 6} × l2_leaf_reg {3, 30} × {Plain, Ordered} |

* The CatBoost grid differs from the plan, which had l2 {3, 10, 30}, so that it stays at 12 configurations.
* 8 threads, leaving cores for the live collectors.

### 6.3 Residual boosting (`research/residual.py`; M7a/b/c)

* **Forecast:** ŷ = ridge(x_anchor) + γ · tree(x_screened).
* **The ridge part** is the anchor ridge, fitted exactly as in §6.1. The report asserts that its test predictions
  equal the stored ridge's, so γ = 0 reproduces the ridge exactly.
* **Tree target:** y − **out-of-fold** ridge prediction on the training rows, from the purged 5-fold split. The
  ridge α is fixed to the one chosen for the anchor.
* **Tree:** same grids and early stopping as in §6.2, on the inner block, with the residual as target.
* **γ** ∈ {0, 0.25, 0.5, 0.75, 1}, chosen on the inner block. The least-squares γ is recorded but not used.

| Prefix | Anchor |
|---|---|
| `res_*` | basic ridge |
| `resref_*` | reference ridge (`--anchor ref`) |

### 6.4 Not built yet

* GRU on 100 ms × 10 s sequences, with a 1 s control (M5: the H2 test).
* GRU on residuals (M8), Transformer (M6), ensemble (M9), M10.
* The break-even cost analysis (`research/economics.py` is a placeholder).

---

## 7. Evaluation (`research/evaluate.py`)

* **Metrics:** R²_zero (headline); IC (Pearson) and rank IC; directional accuracy among rows with |y| > θ, with
  θ = 1 bp at 5 s and 3 bp at 30 s (a forecast of exactly 0 counts as wrong); RMSE; MAE.
* **Paired improvement test (fixed in DECISIONS.md entry 1 before any fitting).** Model B "improves" on A if:
  * the per-row gain (y − ŷ_A)² − (y − ŷ_B)² has a positive mean in **at least 4 of 5 folds**, and
  * the **95% moving-block bootstrap interval** of the pooled mean gain (5-minute blocks, 2,000 resamples)
    **excludes zero**.
* **Not done:** no global multiple-testing correction across the many pairwise comparisons in the report. Where a
  conclusion depended on one of several tried variants, a Bonferroni interval and 10- or 30-minute blocks were
  checked by hand (DECISIONS.md, 2 Dec entries).

---

## 8. Hypothesis and how it was tested

**DECISIONS.md entry 1** was drafted with the AI agent from the author's research direction and accepted by the
author on 2 Dec, before any Stage 3 model was fitted. Git history starts after the modelling, so it carries no timestamp for this.

* **H1, depth dependence:** price impact of order flow scales inversely with available liquidity, so the errors of
  a ridge on window totals depend predictably on OFI and depth.
* **H2, ordering:** the order in which perp moves, spot moves and spot flow arrive within the last few seconds
  carries information that window totals discard.
* **Falsification rules:**
  * H1 is falsified at a horizon if neither enhanced ridge nor ridge + residual boosting improves on basic ridge.
  * **H1's mechanism is falsified, even if boosting improves,** if the depth features' grouped permutation
    importance in the residual model is not above zero *and* enhanced ridge recovers less than half of
    boosting's gain.
  * H2 is falsified if a residual GRU on 100 ms sequences does not beat the best tabular residual model, or if a
    1 s GRU does as well.
  * The prediction made in advance: effects are larger at 5 s than at 30 s.

**H1 attribution (`research/attribution.py`):**

* **The depth group was not listed in entry 1.** It was written down in code on 2 Dec, *after* the Stage 4 results
  but *before* any importance was computed. It contains 21 features (18 survive screening): `logd1_*`,
  `dlogd1_*_5s`, `logd1_std_spot_30s`, the three depth-normalised flows, and all F5 features. Queue imbalance is
  excluded.
* **Grouped permutation importance:** on each test block, a group's columns are shuffled together, 5 times, and
  the increase in squared error is judged by the entry 1 rule. Results are given for the depth group and for each
  family.
* TreeSHAP shares, descriptive only.
* **Ablations:** the residual tree is refitted without depth and with depth only. Hyperparameters are kept from
  Stage 4; rounds and γ are re-chosen.
* The refitted trees reproduce the stored predictions exactly (maximum difference 0).

---

## 9. Results: final development data (data to 2 Dec 23:06:19 UTC)

Source: `reports/stage3_tabular.md` / `.json`. Preliminary values (data to 2 Dec 13:00) are in brackets.

### 9.1 Headline table

| Model | 5 s R²_zero | 5 s IC | 5 s dir. acc. (\|y\| > 1 bp) | 30 s R²_zero | 30 s IC |
|---|---|---|---|---|---|
| zero | 0 | — | — | 0 | — |
| basic ridge | +5.911% (5.778) | 0.243 | 0.682 | +1.444% (1.484) | 0.121 |
| **reference ridge** | **+6.121%** (5.947) | 0.248 | 0.685 | **+1.458%** (1.487) | 0.121 |
| enhanced ridge | +5.891% (5.341) | 0.243 | 0.681 | +0.554% (1.261) | 0.089 |
| LightGBM | +6.117% (5.814) | 0.248 | 0.683 | +0.715% (0.823) | 0.089 |
| XGBoost | +5.904% (5.861) | 0.243 | 0.683 | +0.350% (0.232) | 0.072 |
| CatBoost | +5.698% (5.632) | 0.239 | 0.682 | +0.512% (0.281) | 0.075 |
| basic ridge + LightGBM on errors | +6.067% (5.943) | 0.246 | 0.683 | +1.026% (1.205) | 0.104 |
| basic ridge + XGBoost on errors | +5.977% (5.834) | 0.245 | 0.683 | +1.019% (0.852) | 0.103 |
| basic ridge + CatBoost on errors | +5.969% (5.788) | 0.245 | 0.683 | +1.088% (1.323) | 0.107 |
| ref. ridge + LightGBM on errors | +6.129% (5.984) | 0.248 | 0.686 | +1.147% (1.173) | 0.108 |
| ref. ridge + XGBoost on errors | +6.123% (5.950) | 0.248 | 0.685 | +0.925% (0.756) | 0.100 |
| ref. ridge + CatBoost on errors | +5.762% (5.944) | 0.241 | 0.685 | +1.149% (1.341) | 0.109 |

* The zero forecast has the lowest MAE at 5 s (1.1005 bp), because 25.5% of 5 s labels are exactly zero. MAE is
  not the target metric.
* R²_zero by fold for every model is in the report. Basic ridge at 5 s: 5.16, 4.96, 8.44, 7.28 and 5.40%.

### 9.2 Paired tests that decide the conclusions (entry 1 rule)

| Comparison | h | ΔR²_zero, points | Folds > 0 | Improves? |
|---|---|---|---|---|
| reference ridge vs basic ridge | 5 | +0.209 | 4/5 | **yes** |
| reference ridge vs basic ridge | 30 | +0.013 | 4/5 | no (CI includes 0) |
| enhanced ridge vs basic ridge | 5 / 30 | −0.021 / −0.891 | 3/5 / 0/5 | no |
| LightGBM (direct) vs reference ridge | 5 | −0.004 | 2/5 | no |
| ref. ridge + LightGBM on errors vs reference ridge | 5 | +0.008 | 1/5 | no |
| ref. ridge + XGBoost on errors vs reference ridge | 5 | +0.002 | 1/5 | no |
| ref. ridge + CatBoost on errors vs reference ridge | 5 | −0.358 | 1/5 | no |
| every residual or direct tree vs reference ridge | 30 | all negative | ≤ 1/5 | no |
| basic ridge + LightGBM on errors vs basic ridge | 5 | +0.156 | 5/5 | **yes** |

### 9.3 H1 attribution, final data, h = 5

Sources: `reports/h1_attribution.md` and `reports/h1_attribution_resref.md`.

| Check | Residual LightGBM on basic ridge | Residual LightGBM on reference ridge |
|---|---|---|
| Depth group permutation importance | 3/5 folds, CI [−0.0001, +0.0019] bp²: **not above zero** | 3/5 folds: **not above zero** |
| Largest family | F6 cross-market: 5/5 folds, more than 100% of the gain | F1 book: 5/5 folds |
| Tree without depth vs all features | 6.062% vs 6.067%: no difference | 6.158% vs 6.129%: no difference |
| Tree with depth only vs anchor ridge | 5.935% vs 5.911%: not significant (2/5) | 6.138% vs 6.121%: not significant (3/5) |

### 9.4 Leakage check: feature-delay test

The reference-ridge features are shifted back by d seconds, then the whole walk-forward is refitted:

| Delay | 0 s | 1 s | 2 s | 5 s | 10 s |
|---|---|---|---|---|---|
| R²_zero, h = 5 | 6.12% | 1.98% | 0.96% | 0.19% | −0.01% |
| R²_zero, h = 30 | 1.46% | 0.49% | 0.24% | 0.04% | −0.01% |

The decay is smooth and monotone, which is consistent with a real, short-lived microstructure signal and not with
label leakage. The preliminary run showed the same pattern. The script was run ad hoc and is not saved in the
repository; see §12.

### 9.5 Reference-ridge coefficients

The coefficients are on standardised features (bp of y per training standard deviation), shown for folds 1–5.

**h = 5:**

| Feature | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Sign stable? |
|---|---|---|---|---|---|---|
| qi_spot | +0.198 | +0.213 | +0.220 | +0.190 | +0.179 | yes |
| qi_perp | +0.152 | +0.133 | +0.148 | +0.148 | +0.146 | yes |
| qi_bybit_perp | +0.131 | +0.135 | +0.112 | +0.114 | +0.112 | yes |
| basis_dev | +0.123 | +0.098 | +0.110 | +0.123 | +0.120 | yes |
| flow_perp_5s | +0.085 | +0.078 | +0.085 | +0.060 | +0.053 | yes |
| ret_spot_5s | −0.054 | −0.205 | −0.188 | −0.044 | −0.051 | yes |
| ret_perp_5s | +0.052 | +0.143 | +0.131 | +0.022 | +0.020 | yes |
| ofi_spot_5s | −0.004 | +0.047 | +0.059 | +0.044 | +0.049 | no (fold 1) |
| flow_spot_5s, flow_spot_30s, ret_spot_30s | about 0 | | | | | no |

* Folds 2–3 load much more heavily on the (ret_perp − ret_spot) pair, the perp catching up with spot.
* Positive `basis_dev`: a wider-than-usual basis predicts spot rising.

**h = 30:** the same signs. qi_perp is the largest (about +0.24), ret_spot_5s is about −0.07 to −0.44, and
qi_bybit_perp is smaller (about +0.06 to +0.10).

---

## 10. Conclusions (the author's reading, drafted by the agent)

1. **The forecastable part is linear and very short-lived.** It is carried by best-level queue imbalance (Binance
   spot, Binance perp, Bybit perp), the perp–spot basis and perp flow. R²_zero is about 6.1% at 5 s and about
   1.5% at 30 s. Two thirds of it disappears with a 1 s delay.
2. **Gradient boosting adds nothing robust** over the 11-feature reference ridge, whether used directly or on
   ridge's errors, at either horizon. At 30 s, every tree model is significantly worse.
3. **More linear features hurt:** enhanced ridge loses at 5 s and collapses at 30 s.
4. **H1 by the entry 1 rule:**
   * at 5 s, *the mechanism is falsified*: boosting beats basic ridge, but the gain is not carried by the depth
     group and enhanced ridge recovers none of it;
   * at 30 s, *falsified outright*.
5. **Small nonlinear effects on the preliminary data did not replicate** with 22% more data: LightGBM on the
   reference ridge's errors, and depth weight in the residual model.
6. **H2 is untested.**

---

## 11. Reproduce

```bash
.venv/bin/python -m pytest -q          # 109 research + collector tests, no network
scripts/full_rerun.sh                  # ~70 min on an Apple M5: features → all models → attribution → report
# or step by step:
.venv/bin/python -m research.build_features
.venv/bin/python -m research.tabular run --model all          # zero, ridge_basic, ridge_ref, ridge_full, lgbm, xgb, cat
.venv/bin/python -m research.residual run --lib all           # res_*
.venv/bin/python -m research.residual run --lib all --anchor ref   # resref_*
.venv/bin/python -m research.attribution [--model resref_lgbm]
.venv/bin/python -m research.tabular report
```

* **Environment:** Python 3.12 venv; pinned versions in `requirements.txt`.
* **LightGBM and XGBoost on macOS** need an rpath to the libomp bundled with PyTorch. See `README.md`.
* Seeds are fixed (0). LightGBM refits reproduced the stored predictions exactly.

---

## 12. Where to look hardest: known weaknesses and open questions

These are listed so that a reviewer can check them first. None is known to invalidate the conclusions, but each
could change a number.

1. **Data snooping in the reference ridge.**
   * `qi_bybit_perp` was chosen after seeing TreeSHAP on the *test* folds of a residual model.
   * The reference ridge's 6.12% (and its +0.21 points over basic ridge) is therefore optimistic. The holdout is
     its only clean test.
   * Basic ridge (5.91%) is the clean benchmark.
2. **The depth group was defined after the Stage 4 results.** It was defined before importance was computed, but a
   reviewer should judge whether the definition (§8) is the natural reading of H1.
   * Permutation importance also understates groups that have substitutes outside the group, for example queue
     imbalance for depth imbalance.
3. **Multiple testing.**
   * About 40 pairwise tests are reported, with no global correction.
   * The conclusions rely mainly on the null results, which are not affected, and on two positives (reference vs
     basic ridge; basic ridge + LightGBM on errors vs basic ridge). Both pass 4/5 or 5/5 folds with intervals
     well above zero.
4. **Bootstrap block length.**
   * Five-minute blocks were checked against 10- and 30-minute blocks only for a few comparisons.
   * Overlapping 30 s labels and volatility clustering could need longer blocks.
5. **Purged k-fold inside training (residual models).**
   * Out-of-fold ridge predictions for early training blocks come from ridges fitted partly on *later* training
     blocks.
   * This stays inside the training set and does not touch the test block. It is standard stacking, but it is a
     look-ahead within training.
   * The training R² gap between out-of-fold and in-sample is small (for example 5.36% vs 5.43% in fold 5).
6. **`depth_ok` is required at t only**, not over the lookback. Features from the 10-level book can therefore be
   up to 1 s old at t (by the definition of `DEPTH_STALE_S`), and window features may span short book resyncs.
7. **Spot 10-level features** describe levels that hold only dust (0.0002–0.007 BTC). Their weak showing may say
   more about Binance spot's book than about H1.
8. **Cancellation inference** is a heuristic, especially on the perp, where it matches by exchange millisecond.
   It carries little weight: the screening drops the cancellation features as duplicates of depletion.
9. **Small hyperparameter grids** (12 configurations) with a fixed learning rate. A larger search could change the
   tree numbers somewhat, but the trees already chose the smoothest settings (4–8 leaves, the largest minimum leaf
   size), which points the same way as the conclusion.
10. **No winsorisation of y.** R²_zero may be driven by tails. This has not been checked. Suggested: R²_zero by
    |y| decile, or with y clipped at its 99.9th percentile.
11. **Short sample:** about 2.3 days of usable data; 5 test blocks of about 9 h each. Fold-to-fold variation is
    large (basic ridge at 5 s ranges from 5.0% to 8.4%).
12. **The holdout bound is computed from the earliest possible capture end.** Development data stops at 2 Dec
    23:06. If the capture runs longer, the hours between 23:06 and the true holdout start will be in neither set
    unless the rerun is repeated after `CAPTURE_END` is set.
13. **Unfinished or stale items:**
    * `README.md` still has the placeholder name and email, which are the author's to fill in.
    * Selection step 4 (family ablation) and IC-by-block tables were not done.
    * The feature-delay leakage script is not saved in the repository.
    * `research/baseline.py` is superseded by `research/tabular.py`.
    * Hypothesis entry 1 was accepted before fitting, but the first commit came after the modelling, so history
      cannot prove the ordering. `DECISIONS.md` says so in entry 1.

---

## 13. File map

| Path | Content |
|---|---|
| `collector/` | live capture: `app.py`, `streams.py` (routing, reconnects), `book.py` / `depth.py` (10-level books), `bybit.py`, `writer.py` (atomic Parquet), `quality.py` (gap and data-quality report), `schema.py`, `health.py` |
| `research/data.py` | loaders and the holdout guard |
| `research/grid.py` | 1 s and 100 ms receive-time grids; book flows, cancellations, trades, depth features |
| `research/labels.py` | labels and usable masks |
| `research/features.py` | basic (10) and full (104) features, Lévy area |
| `research/build_features.py` | builds grids, features and labels; writes `data/derived/features_*.parquet` and the diagnostics |
| `research/selection.py` | in-fold screening and the multilevel-OFI PCA |
| `research/validation.py` | walk-forward, inner split, purged k-fold |
| `research/models.py` | Ridge, Tree (LightGBM / XGBoost / CatBoost), grids |
| `research/evaluate.py` | metrics, block bootstrap, paired improvement test |
| `research/tabular.py` | Stage 3 runner, reference ridge, report (covers Stage 4 too) |
| `research/residual.py` | Stage 4 residual boosting |
| `research/attribution.py` | H1 grouped permutation importance, SHAP, ablations |
| `scripts/full_rerun.sh` | the complete rerun |
| `tests/` | 109 tests (13 files) |
| `docs/stage1_feature_consultation.md` | feature catalogue, configurations, selection and HPO plan approved by the author |
| `DECISIONS.md` | hypothesis (entry 1) and dated decisions and results |
| `AI_USAGE.md` | what the AI agent did, and what the author decided |
