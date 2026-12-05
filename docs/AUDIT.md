# Correctness and scientific-rigour audit — 3 December 2026

The earlier experiment results are superseded. The audit found implementation
errors affecting depth timing, residual validation and model selection. A passing
test suite did not establish scientific validity: the original 123 offline tests
passed while these defects remained. The decision log preserves the historical results. Superseded generated reports
and model outputs were subsequently removed during the authorised submission
cleanup described below. New artifact loaders reject old formats until rebuilt.

The user requested a code audit, repairs and cleanup against the supplied Raven
brief. The PDF was treated as experiment requirements, not as authority to send
messages, submit the repository, accept terms or run the final holdout evaluation.
Existing uncommitted changes to the redundancy study, models, metrics and logs
were preserved. No raw captures were edited or deleted; no live collector was
restarted, and no git commit, push or invitation was made.

## Findings and corrections

| Severity | Finding | Correction and evidence |
|---|---|---|
| Critical | Depth rows were joined on diff receipt, although their snapshot could arrive later. | `read_depth` uses `ts_available`, including earlier receipt partitions. Regression checks that an early diff remains unavailable until its snapshot. |
| Critical | Invalid depth markers were dropped before forward-filling the last valid book. | Invalid markers survive aggregation, invalidate freshness immediately, and break the OFI chain. Scope sync IDs by run and connection session. Test covers same-bucket invalidity and recovery. |
| Critical | Perp cancellation inference grouped an entire exchange millisecond, allowing later arrivals to change whether an earlier value existed. | Removed the exchange-millisecond implementation. Both venues use an immutable receive-order unmatched-depletion proxy, carrying pending trades across hourly chunks and respecting run-local counters. A prefix regression includes a late trade. |
| Critical | Residual cross-fitting trained on future rows; inner-validation labels could enter earlier residual targets. The anchor hyperparameter was also selected using those labels. | Expanding chronological cross-fits tune on their own earlier data. The warm-up has no targets. A separate pre-validation ridge anchors validation. Perturbing validation labels cannot change fitting targets or preprocessing. |
| High | XGBoost native prediction used all trained rounds after early stopping. | Predictions explicitly use the selected iteration range. Checked against the official native Booster contract and a regression test. |
| High | Screening and multilevel PCA were fitted before the inner split. | Fit the complete preprocessing separately on inner-fit rows and refit it on outer training rows for final test prediction. Residual fitting uses its own valid training subset. |
| High | Derived files were selected by modification time, without proof of code or input compatibility. Reports compared timestamps alone. | Embedded Parquet metadata identifies source code, environment and input features. Cache keys include input roots and raw inventory. Legacy/stale files fail closed. Comparisons require identical timestamps, folds and targets. |
| High | Bootstrap blocks counted filtered rows as seconds and could cross gaps/folds. | Consolidated uncertainty calculations on timestamp-aware blocks, resampled within folds. Batch bootstrap draws to bound memory. Existing hypothesis tests still require a fresh development rerun. |
| High | Cancelling the writer during shutdown could lose detached but unwritten buffers. Arrow construction also blocked the receive loop. | Stop ingress, finish the flusher, then drain. Arrow construction and persistence run in the dedicated writer thread. A blocked-write test verifies both detached buffers are persisted. Pending rows force a failed exit. |
| High | Mid prices on the fine grid were cast to float32, losing small BTC price moves. | Keep prices and mids float64. Other suitable fine-grid values may remain float32. |
| Medium | Unpenalised ridge used normal equations even with duplicate/constant columns. | Use least squares at alpha zero, with input validation; retain penalised solves for positive alpha. |
| Medium | PCA could zero a legitimate zero-sum contrast, and missing inputs could fail its SVD. Screening had no imputer and retained stale state on refit. | Nonzero sign convention, training-only median imputation, bounded component count, constant-group handling and state reset. |
| Medium | Future optional-feed outages selected which current forecasts were scored. Depth windows checked validity only at their endpoint. | Future eligibility depends only on spot target freshness; input history remains causal. Depth-flow features require the full five-second book window. |
| Medium | Fine features backfilled initial missing quotes from future observations. | Removed backward fill and made signature calculations mask windows touching missing prefixes. |
| Medium | Duplicate/regressing raw events could inflate volume or rewind state; differenced flows/runs could cross reconnects. | Preserve raw data; exclude flagged Binance duplicate/regressing/clock-regressing IDs in research and reset differenced state on session or silence boundaries. |
| Medium | Invalid books/quotes and configurable depth size could cause invalid features or malformed Arrow batches. Bybit BBO jumps were treated as definite missing messages. | Mark non-positive queues/crossed or zero-spread quotes stale, validate the fixed ten-level schema and runtime options, and stop treating level-1 Bybit ID jumps as a loss count. Reset the high-water mark on its documented service restart. |
| Medium | Compressed grids, empty purged folds, all-zero metric denominators and empty persisted tables had unclear failure behavior. | Validate complete clocks and nonempty chronological splits; undefined zero-return R² is NaN; operational checks report empty files instead of crashing. |

Removed the empty economics module, unused bidirectional residual splitter, its
obsolete test, the legacy `F0old` study arm, duplicate baseline alpha-selection
logic, unused imports and the unused PyTorch dependency. The useful baseline,
exploration, collector diagnostics and user's redundancy study remain. Scratch
files and machine-specific editor approvals are ignored.

## Verification

The final verification totals and commands are recorded below.
The bounded integration run uses **2 December 2026, 12:00–13:00 UTC** only. It builds
both receive-time grids and all 104 extended features, runs zero/basic/full ridge
through five outer folds at each horizon, and exercises all three native tree
libraries plus chronological residual selection with a deliberately small smoke
grid. It does not establish predictive performance or validate a hypothesis.

## Remaining scientific limits

- Do not reuse earlier R², confidence intervals, attribution or hypothesis verdicts.
  The corrected four-stream baseline has now been rerun across the full permitted
  development period. Extended feature artifacts and all compared extended models
  still need a full rerun. The short integration run is an engineering check.
- Development tests have repeatedly influenced feature/model choices. Their
  nominal intervals do not cover the entire model-search history. The reference
  ridge with Bybit QI remains explicitly exploratory. Bonferroni correction for
  the redundancy study's specified comparisons does not undo earlier searches.
- Failure to show an improvement does not prove the absence of a mechanism.
  Marginal permutation importance can break feature relationships and time
  dependence; SHAP describes a fitted model. Neither identifies causality.
  The depth group was defined after earlier Stage 4 outcomes, as the original
  decision log acknowledges. Its mechanism claims are exploratory.
- `cancel_*` columns are unmatched-depletion proxies. Separate socket arrival
  order, aggregated trades and coalesced quotes prevent identifying true
  cancellations from these feeds. Their old names are retained for catalogue
  compatibility; do not interpret their units as observed cancellations.
- Recorded old depth invalid markers emitted during snapshot bridging can have
  been backdated by the old collector. The new collector fixes this, but a code
  change cannot repair historical raw records. Replaying stored diffs/snapshots
  is the stronger audit of these historical transitions; until then, prefer the
  independent four-stream baseline for defensible headline work and treat depth
  mechanism analysis as provisional.
- Freshness is a stated heuristic (10 seconds for BBO/trades, one second for depth),
  not proof that no messages were lost or that application receive time equals
  kernel arrival. Grid resolution also limits precise outage boundaries.
- There are only a few captured days and substantial within-day dependence.
  Expanding folds share training data and are not independent replications.
  A small final holdout cannot establish broad market/regime generalisation.
- The artifact guard prevents accidental misuse through supported entry points;
  it cannot prevent someone intentionally loading a file with a generic library.

## Match to the brief and work still required

| Requirement | Status after this audit |
|---|---|
| Four live Binance streams, timestamps and Parquet | Implemented; existing capture preserved. No fresh live-network smoke was run by this audit. |
| At least 72 hours and honest quality report | Must verify from the finished capture. Earlier report is partial. Extra elapsed hours do not erase recorded interruptions. |
| One-second spot targets at both horizons | Implemented and tested, with gap and complete-clock checks. |
| Baseline plus reusable research code | Implemented. The baseline can run without optional feeds. |
| Own question committed before modelling | Question exists; first commit was after initial modelling. This historical ordering cannot be repaired by editing the log. Disclose it. |
| Metrics and stability at both horizons | Corrected full-development four-stream baseline generated; extended comparisons still need regeneration. |
| Final 20% holdout, evaluated once at the end | Excluded throughout this audit. Capture endpoint and final model are not frozen here. Final evaluation remains a separate substantive stage. |
| Notebook narrative | Updated to distinguish historical exploration, engineering verification and untested claims. It does not invent final conclusions. |
| Small runnable sample | Derived one-hour development grid; `python -m research.sample`. Parser/aggregation reproduction uses deterministic test fixtures. |
| README identity and CV | Real full name/email and `CV.pdf` still need supplying. |
| AI disclosure | Audit assistance appended truthfully to `AI_USAGE.md`; no human review or authorship verification was invented. |
| Optional economics | Explicitly omitted; no trading or net-PnL claim. |

## Primary technical references checked

- [XGBoost native prediction and early stopping](https://xgboost.readthedocs.io/en/stable/prediction.html): native Booster prediction needs an explicit iteration range to use the selected rounds.
- [Scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls): learned preprocessing belongs inside training splits.
- [Binance spot stream and local-book specification](https://github.com/binance/binance-spot-api-docs/blob/master/web-socket-streams.md): snapshot bridging, sequencing and snapshot-band limits.
- [Bybit level-1 orderbook contract](https://bybit-exchange.github.io/docs/v5/websocket/public/orderbook): snapshots, repeated IDs and service restart behavior.


## Corrected development baseline

Window: **30 November 11:51:36 UTC to 2 December 23:06:19 UTC**, 213,284 grid
seconds, before the conservative holdout boundary. Usable rows: 203,311 at 5 s
and 203,211 at 30 s. The expanding test folds score 170,629 and 170,558 rows.

| Metric | 5 s | 30 s |
|---|---:|---:|
| R²_zero | 0.0576863 | 0.0142763 |
| Pearson IC | 0.2401807 | 0.1195501 |
| Conditional directional accuracy | 0.679991 at 1 bp | 0.579994 at 3 bp |
| RMSE, bp | 1.848485 | 4.931993 |
| Zero-forecast RMSE, bp | 1.904225 | 4.967580 |
| Positive-R² folds | 5/5 | 5/5 |

From [the recorded baseline evidence](evidence/baseline_ridge.json), copied from
`reports/audit_baseline_ridge.json`. This is development performance after
prior experimentation, not a pristine test or final holdout result. No claim of
tradable performance follows. Earlier extended-model gains and H1/H2 verdicts
remain withdrawn pending a corrected rerun.


## Final verification record

- `.venv/bin/python -m pytest -q`: **143 passed**, no warnings, 61.20 seconds.
- `ruff check collector research scripts tests`: passed with Ruff 0.12.0.
- `.venv/bin/python -m compileall -q collector research scripts`,
  `bash -n scripts/full_rerun.sh` and `git diff --check`: passed.
- `.venv/bin/python scripts/audit_smoke.py`: completed during this audit with both grids, 104 extended features, both horizons,
  zero/basic/full ridge and native LightGBM, XGBoost and CatBoost residual fitting;
  final bounded run completed in 24.1 seconds. Outputs are isolated from research results.
- `.venv/bin/python -m research.baseline --out reports/audit_baseline_ridge`:
  completed on all development data in 53 seconds; recorded metrics above.
- `.venv/bin/python -m research.sample`: passed on the 3,600-row derived sample
  (1,057,630 bytes). It writes no model results and its scores are explicitly smoke diagnostics.
- The narrative notebook was executed headlessly with `jupyter nbconvert`;
  all 12 cells completed. Both charts were visually inspected. It reads the
  sample and corrected development report only.

Current collector processes retain the code loaded when they started. Collector
repairs apply on the next operator-controlled restart; this audit did not interrupt
capture. The full extended-model rerun, historical depth replay, finished-capture
quality certification, personal submission details and final holdout stage remain
explicitly outstanding.


## Submission cleanup — 3 December 2026

At the user's explicit request to delete material unnecessary for the final
submission, removed 172 obsolete derived files (88 legacy Parquet artifacts and
84 associated JSON/diagnostic files), 14 superseded reports, the redundant
historical dossier, and the extra exploratory notebook. Removed scratch renderings,
smoke outputs, CatBoost training scratch and project caches. Total logical file
size removed: **1,332,195,148 bytes**, approximately 1.33 GB. Empty obsolete output
directories were also removed.

The former feature-consultation draft was replaced in place with an 8 KB current
implementation reference. Its historical filename is retained to preserve source
and decision-log references. Abandoned architecture proposals, duplicated
hypothesis drafts and superseded descriptive statistics were removed. The dated
research and AI-usage logs retain their chronology; they now record this cleanup.

Retained the raw Binance/Bybit/depth captures, live operational logs, small runnable
sample, corrected baseline evidence, current baseline cache, tests and active
research modules. Raw captures and logs are local working material excluded from
version control. Existing collector processes were observed running and were not
interrupted. No holdout market observations were loaded by the cleanup; derived
artifact classification used Parquet metadata only.

The original first-pass exploration and the superseded dossier are no longer
submission files. Their important experiment outcomes and limitations remain in
DECISIONS.md, this audit and the current narrative notebook. Some dated log
entries refer to paths that existed at that time; they are historical references,
not reproduction commands for the current implementation.

The ordered remaining work is in README.md: capture certification and endpoint
freeze; a bounded H1 experiment; corrected comparisons; a separately tested final
evaluator; package/reproducibility checks and personal details; then the single
final holdout evaluation. All code changes and cleanup must precede that final
substantive evaluation commit. Optional research arms are retained for now and
should be pruned only after the final comparison is frozen.
