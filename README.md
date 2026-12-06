**Name:** Aman Mehta  
**Email:** am3826@ic.ac.uk

# BTC short-horizon alpha

I captured 101.7 hours of live Binance BTCUSDT spot and perpetual market data, together with Bybit and 10-level
order books. From it I forecast the spot mid-price log return 5 and 30 seconds ahead on a 1-second receive-time
grid, and evaluated the forecasts on a frozen holdout exactly once.

## Result

The final 20% of the capture by clock time (3 Dec 21:13 UTC to 4 Dec 17:33 UTC, 20 h 20 m) was held out. It was
evaluated once, after the model choice had been frozen and committed:

| Holdout, evaluated once | 5 s: `spline_lean1` (selected) | 5 s: `ridge_basic` (baseline) | 30 s: `ridge_basic` (selected = baseline) |
|---|---:|---:|---:|
| Rows | 69,058 | 69,058 | 68,908 |
| R² against zero | 0.01399 | 0.01394 | 0.00415 |
| Information coefficient (Pearson) | 0.1187 | 0.1183 | 0.0647 |
| Directional accuracy, \|y\| > θ | 56.4% (θ = 1 bp) | 56.3% (θ = 1 bp) | 52.5% (θ = 3 bp) |
| RMSE, bp (zero forecast) | 5.0351 (5.0707) | 5.0353 (5.0707) | 12.6014 (12.6277) |
| R² in each of 4 equal-time segments | .0147 / .0182 / .0116 / .0129 | .0149 / .0176 / .0112 / .0133 | .0120 / −.0024 / .0046 / .0006 |
| Development, out of fold (5 walk-forward folds) | 0.01930 | 0.01755 | 0.00480 |

Directional accuracy at other thresholds (0.5 and 2 bp at 5 s; 1 and 5 bp at 30 s), and the other candidates, are
in [docs/evidence/final_holdout.md](docs/evidence/final_holdout.md). The holdout receipt is
[docs/evidence/holdout_receipt.json](docs/evidence/holdout_receipt.json).

* **A small linear signal holds out of sample:** R² 0.014 at 5 s, positive in every holdout segment, and 0.004 at
  30 s. Its inputs are queue imbalance, recent taker flow and the spot–perp gap. These are the brief's
  "meaningfully above zero" numbers, not large ones.
* **Nothing beats the baseline on the holdout.** The selected `spline_lean1` led by +0.0011 R² on development and
  by +0.00005 on the holdout (interval spans zero). That development gain came from model selection on the same
  folds, a risk written down before the holdout was read. The Bybit term, the enhanced ridge and residual boosting
  are all within noise of the baseline.
* **My research question (H1: does order-flow impact depend on book depth?) is falsified** at the best-level depth
  tested. H2 (does the order of events matter?) was not tested, for time.
* **After costs:** at the mid, the 5 s forecast earns about 0.5 bp per trade, or about 1.2 bp if only the most
  confident 5% of signals are traded. That is far below a retail taker's ~10 bp round trip. Any value it has would
  be to a market maker, and I did not simulate one ([cost curve](docs/evidence/cost_curve.md)).
* **The market changed during the capture.** From 3 Dec, BTC fell about 11% and the volatility of 5 s returns rose more than
  threefold. The holdout sits entirely in that regime, where every model's R² is lower than in the calm folds.

The argument, with charts, is in [the notebook](notebooks/btc_short_horizon.ipynb). Every decision, including
dead ends and withdrawn results, is in [DECISIONS.md](DECISIONS.md), and AI use is in [AI_USAGE.md](AI_USAGE.md).

## What I built

* **A live collector** (`collector/`, about 3,600 lines with the optional captures, plus tests). It
  captures Binance BTCUSDT spot and USDⓈ-M perp `bookTicker` and `aggTrade`. Every record carries the exchange
  time (where the stream has one) and the local receive time, stamped before parsing. Records are written as typed, zstd-compressed Parquet, partitioned by
  venue/channel/symbol/date/hour. Part files are written atomically every 30 s (or 25,000 rows), so a crash costs
  at most the last 30 seconds. The collector:
  * routes each stream to the current Binance endpoints and watches each stream separately: it warns when a
    stream goes silent and reconnects if the silence lasts, so a subscription routed nowhere cannot go unnoticed;
  * answers Binance's pings, sends its own to catch half-dead connections, and reconnects with capped
    exponential backoff after any drop, including Binance's scheduled 24 h close;
  * records every disconnect, reconnect seam, silence warning and wall-clock jump in an event journal;
  * comes with `python -m collector.check` (live health) and `python -m collector.quality` (the full report).

  Two optional captures run as separate processes, so a crash in either cannot touch the required one:
  * a **10-level local book per market** (`collector.depth`) from `@depth@100ms` diffs and REST snapshots, with
    sequence validation, resynchronisation on any gap and a book-valid flag;
  * **Bybit** spot and perp best bid/ask and trades (`collector.bybit`), as a second venue.
* **A research package** (`research/`): receive-time grids, causal features, exact labels, purged walk-forward
  validation, models and metrics, all as importable code with tests. Derived artifacts carry a fingerprint of the
  code that made them and refuse to load under different code.
* **A single-use holdout evaluator** (`research/final.py`). `select` freezes the model choice from development
  data into `docs/evidence/final_spec.json`. `evaluate` refuses to start unless the code, capture end and holdout
  boundary match that specification. It claims a receipt before reading any holdout row and cannot be run twice.
* **A narrative notebook** (`notebooks/btc_short_horizon.ipynb`) that reads only the versioned evidence in
  `docs/evidence/`, so it runs from a clean checkout.

Hardware: one MacBook (macOS, Apple silicon), kept awake on mains power. Data: Binance and Bybit public market data
only, captured by this collector; no historical dumps, no other person's data.

## How to run

Python 3.12 is the tested runtime. On macOS, LightGBM needs an OpenMP runtime (`brew install libomp`).

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q                       # 158 offline tests: parsers, writer durability, books, grids, labels, leakage
python -m research.sample                 # baseline end to end on the committed one-hour sample (seconds)
jupyter nbconvert --to notebook --execute notebooks/btc_short_horizon.ipynb --output btc_short_horizon.ipynb
```

Live capture (leave running on a machine that will not sleep):

```bash
python -m collector --output data/raw                                    # required: 4 Binance streams
python -m collector.depth --output data/depth --log-dir logs/depth       # optional: 10-level books
python -m collector.bybit --output data/bybit --log-dir logs/bybit       # optional: Bybit
python -m collector.check --input data/raw --last-hours 1                # health
python -m collector.quality --input data/raw --logs logs --start 2026-11-30T11:51:36.5Z \
  --output docs/evidence/data_quality.md                                 # quality report
```

Research, on a full capture (`CAPTURE_END` is set in `research/data.py`):

```bash
scripts/final_dev.sh              # features, the five candidates, H1 attribution, baseline evidence, sample, frozen spec
python scripts/export_evidence.py # versioned development summaries for the notebook
python -m research.final evaluate # the single holdout evaluation (refuses a second run)
python scripts/cost_curve.py      # break-even cost curve
```

`collector/README.md` covers endpoints, timestamp semantics, reconnection, book synchronisation, disk use and
shutdown. On a laptop, `caffeinate -i` does not prevent lid-close sleep; I learned that on day one (below).

## The research

**Question (DECISIONS.md, entry 1).**
* **H1:** the price impact of order flow scales inversely with the depth available to absorb it (Cont, Kukanov &
  Stoikov, 2014). A single OFI coefficient therefore leaves predictable errors.
* **H2:** the order in which perp, spot and flow move within a few seconds carries information that window totals
  discard.
* **Falsification test:** a model must gain in at least 4 of 5 folds, with a gap-aware 95% block-bootstrap interval
  above zero.

**Baseline.** A ridge on ten features, each with a mechanism:
* spot and perp queue imbalance;
* 5 s spot order-flow imbalance;
* signed taker volume over 5 s and 30 s on both markets;
* past spot and perp returns;
* the de-meaned spot–perp basis.

All ten come from the four required streams. Winsorisation, scaling and the penalty are fitted inside each training
fold.

**Candidates, simplest first** (each must beat the current choice to be selected):
1. `ridge_basic`, the baseline.
2. `ridge_ref`, adding Bybit perp queue imbalance.
3. `spline_lean1`, adding one odd bend on four inputs (15 coefficients).
4. `ridge_full`, the full best bid/ask feature set (≈60 after in-fold screening), including the depth-normalised
   flow terms of H1.
5. `res_lgbm`, LightGBM on the baseline's chronologically cross-fitted errors.

On development data, `ridge_ref` then `spline_lean1` passed at 5 s, so `spline_lean1` was frozen. Nothing passed at
30 s. Neither H1 model improved on the baseline, and the depth group's permutation importance was not above zero
([development evidence](docs/evidence/development_models.md),
[attribution](docs/evidence/h1_attribution_h5.md)).

**What was cut, and why.**
* **H2's GRU arm:** time. It is reported as untested.
* **The 10-level book as model input:** the 3 Dec audit found the old depth collector could backdate invalid-book
  markers, and I did not replay the raw diffs to verify every reset.
* **XGBoost, CatBoost, direct trees and a redundancy study:** run during development, then dropped from the final
  comparison to keep the model search small.
* **A market-making fill simulation:** time.

## Data quality

From [the quality report](docs/evidence/data_quality.md), which counts every gap and anomaly it found:

| | |
|---|---|
| Window | 30 Nov 11:51:36 to 4 Dec 17:33:50 UTC, 101 h 42 m |
| All four required streams up together | **98.025%** of the window, about **99.7 h** captured (the brief asks for ≥ 72 h) |
| Rows | 122.5 M spot BBO, 10.3 M spot trades, 335.7 M perp BBO, 21.0 M perp trades; 8.6 GB of Parquet, no corrupt file |
| Message rates (mean / p99 per second) | spot BBO 335 / 1,349; perp BBO 917 / 3,683; spot trades 28 / 225; perp trades 57 / 526 |
| Gaps over 10 s | 10–14 per stream, about 1 h 56 m each in total; three over 30 min |
| Exact loss | 102,617 spot and 158,100 perp aggTrade ids skipped |
| Book anomalies | no crossed books, zero spreads or duplicate ids; 2 receive-time regressions on the perp BBO |

What actually happened:

1. **30 Nov, 42 min:** the laptop slept with the lid closed. `caffeinate -i` does not prevent lid-close sleep. The fix
   was `pmset disablesleep` on mains power. The sleep also shows up as two wall-clock jumps.
2. **1 Dec, 34 min and about 43 min:** lost internet. The collector logged 265 DNS failures and reconnected by itself
   each time.
3. **Spot bookTicker has no exchange timestamp,** as the brief warns. Its ordering comes from receive time and the
   update id.
4. **Late delivery** (found on 5 Dec): twelve episodes in the development period in which a required stream kept
   arriving, but more than 1 s behind the exchange (up to 34 s). When the backlog clears, the mid appears to jump, by 99 bp at 20:10 UTC on
   3 Dec. Seconds built from late messages are removed from every model's inputs and label windows
   (`research/lateness.py`).

Gaps are left as they are; nothing is interpolated or backfilled. Grid seconds in a gap, or within 300 s after one,
are not scored. A label is defined only if the spot quote is fresh and on time throughout its window. That removes
about 5% of development grid seconds; exact counts are in the [baseline evidence](docs/evidence/baseline_ridge.md).
Receive-minus-exchange time is about 124 ms at the median. That figure includes clock offset as well as network
delay.

## How the result was protected

* **Information boundary.** A feature for y(t) uses only messages with receive time ≤ t. Labels come from the
  complete grid before any filtering. Every fitted transformation (winsorising, scaling, screening, imputation, PCA,
  spline knots, penalties, tree settings) is fitted inside the training split. Tests check the off-by-one cases
  directly: changing a future message must not change a past feature, and changing holdout labels or features must
  not change a fitted model.
* **Overlapping labels.** Neighbouring 5 s labels share 4 s of future, and 30 s labels share 29 s. Training labels
  end before each test block (a purge of h seconds). Inner validation is chronological and purged too. Intervals come
  from 5-minute blocks of contiguous seconds that never cross a gap or a fold boundary. "Better" requires a gain in
  4 of 5 folds as well as an interval above zero. Nothing assumes independent rows.
* **Frozen holdout.** The final 20% of the capture by clock time was evaluated once, with the receipt in
  [docs/evidence/holdout_receipt.json](docs/evidence/holdout_receipt.json). The protocol was amended on 6 Dec,
  before the holdout was read: the late-delivery rule and `spline_lean1` were added, and that amendment is committed
  ahead of the evaluation. The superseded 4 Dec freeze (`2893918`) stays in the history.
* **Limits of the record.** Git history starts on 3 Dec, after the first exploratory models, so it cannot prove
  that entry 1 of DECISIONS.md predates them. The log says so. A correctness audit on 3 Dec found several bugs in
  the earlier experiments (depth timing, residual cross-fitting, screening fitted outside folds, XGBoost prediction
  rounds, float32 mids). All earlier scores are withdrawn ([docs/AUDIT.md](docs/AUDIT.md)) and kept in
  DECISIONS.md only as history. `ridge_ref` and `spline_lean1` were found by looking at development folds, so their
  development gains are optimistic.

## Repository layout

| Path | Contents |
|---|---|
| `collector/` | Live capture, local books, Bybit, health check and quality report ([collector/README.md](collector/README.md)) |
| `research/` | Grids, features, labels, late-delivery rule, validation, models, metrics, final selection and evaluation |
| `scripts/` | Final development run, evidence export, cost curve, sample builder, the 5 Dec development tests |
| `tests/` | 158 offline tests on recorded payloads and synthetic data |
| `notebooks/btc_short_horizon.ipynb` | The narrative |
| `docs/evidence/` | Versioned results: quality report, baseline, development models, frozen spec, holdout, cost curve |
| `docs/AUDIT.md` | The 3 Dec correctness audit |
| `docs/stage1_feature_consultation.md` | Feature catalogue (historical filename) |
| `data/sample/` | A one-hour derived development grid (1 MB) for `python -m research.sample` |
| `DECISIONS.md`, `AI_USAGE.md` | Decision log, AI use |

## What I would do with another week

1. **More days, more regimes.** Four days with one regime change is the binding limit: the holdout is a single
   20-hour volatile episode. A second week would show whether the 5 s signal's strength tracks volatility, as the
   folds suggest.
2. **A maker simulation.** Turn the forecast into a quote skew on the perp, with queue position and adverse
   selection (§11 question 13). The cost curve says a taker cannot use this signal. The open question is whether
   about 1 bp at the extremes is worth anything to a maker.
3. **Replay the depth diffs** to certify the 10-level books, then test whether levels beyond the touch add anything
   (§11 question 10). That is the part of H1 I could not test.
4. **Test H2 as registered.** Train the GRU on 100 ms sequences against a 1 s control and signature features.
5. **A latency curve.** Delay every feature by 10, 50 and 250 ms and measure the IC decay (§11 question 12). An
   early delay check suggested a smooth decay, but it ran before the 3 Dec audit and was never rerun on the
   corrected pipeline.

## What I would change about what I did

* **Commit the question before modelling.** I started git on 3 Dec, after the first exploratory models, so the
  history cannot prove that entry 1 came first.
* **Write a smaller model search down in advance, and stop there.** The ridge variants, three tree libraries,
  residual boosting, a redundancy study, then six more variants on 5 Dec all ran on the same five folds. The holdout
  showed the last addition was selection, not signal.
* **Check delivery lateness from the first day.** I checked that each feed was arriving, not that it was current.
  The late-delivery episodes were found on day six. A per-second `ts_local − ts_exchange` alarm in the collector
  would have caught them live.
* **Build provenance and nested preprocessing into the first version.** The 3 Dec audit found leaks and bugs that
  my 123 tests had not caught. Every result before it had to be withdrawn.
* **Disable lid-close sleep before starting a capture on a laptop,** not after losing 42 minutes.
