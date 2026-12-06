**Name:** Aman Mehta  
**Email:** am3826@ic.ac.uk

# BTC short-horizon alpha

Live Binance BTCUSDT spot and USDⓈ-M perpetual capture, followed by forecasts of
spot mid-price log returns 5 and 30 seconds ahead. Headline targets use a complete
one-second grid on local receive time and returns in basis points.

**Status, 3 December 2026:** the implementation has undergone a correctness audit.
Several bugs affected the earlier experiments, so the historical scores in
`DECISIONS.md` and the old generated reports are superseded and
must not be presented as validated findings. See [the audit](docs/AUDIT.md) for
findings, fixes, verification and remaining limitations. The audit did not read
or evaluate the frozen holdout. The final model has not been selected here.

## Run

Python 3.12 is the tested runtime. On macOS the tree libraries require an OpenMP
runtime, normally installed with `brew install libomp`. This workstation already
has library paths patched to its existing PyTorch OpenMP copy; a fresh installation
should use the standard runtime. PyTorch is not a project dependency.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m research.sample
```

The sample is a small **derived** grid from one hour of development capture. It
exercises features, labels, baseline fitting, chronological tuning and metrics.
It does not reproduce the full experiment or replace the live capture. Its
provenance and limitations are in [data/sample/README.md](data/sample/README.md).

```bash
# Mandatory four-stream capture; leave running on a machine that will stay awake.
python -m collector --output data/raw
python -m collector.check --input data/raw --last-hours 1

# Optional collectors are separate processes and output roots.
python -m collector.depth --output data/depth --log-dir logs/depth
python -m collector.bybit --output data/bybit --log-dir logs/bybit

# Operational quality report; the start excludes the earlier smoke test.
python -m collector.quality --input data/raw --logs logs \
  --start 2026-11-30T11:51:36.5Z --output reports/data_quality.md
```

See [collector/README.md](collector/README.md) for endpoints, timestamp semantics,
reconnection, order-book synchronization, disk use and shutdown. On a laptop,
`caffeinate -i` prevents idle sleep but does not prevent lid-close sleep. Keep the
machine awake and on mains power. Previously enabled `pmset disablesleep` must be
restored by the operator when capture is finished; this audit changed no OS settings.

## Final experiment

The final comparison and the single holdout evaluation are fixed in DECISIONS.md (4 December, amended on
6 December before the holdout was read). In outline:
- Inputs are best bid/ask only; the reconstructed 10-level books are left out.
- Rows built from messages delivered more than 1 s late are excluded (`research/lateness.py`).
- There are five candidates: the baseline, the reference ridge, `spline_lean1`, an enhanced ridge and a residual
  LightGBM. The frozen selection is `spline_lean1` at 5 s and `ridge_basic` at 30 s.
- The H1 test and the selection rule are written down before the run.

```bash
# After CAPTURE_END is set in research/data.py: rebuild features, fit the candidates on development data,
# run the H1 attribution, regenerate the baseline evidence and sample, and freeze the selection.
scripts/final_dev.sh

# Optional dry run of the evaluation path on development data only (last 20% as a stand-in holdout).
python -m research.final rehearse

# The single holdout evaluation. It refuses to run unless the code and capture end match the frozen
# spec, and it refuses a second run (docs/evidence/holdout_receipt.json).
python -m research.final evaluate
```

## Development experiments

```bash
# Required baseline, using only the four Binance streams.
python -m research.baseline

# Extended experiment: requires the optional Bybit data (and --depth the 10-level books).
python -m research.build_features
python -m research.tabular run --model all
python -m research.residual run --lib all
python -m research.tabular report

# Optional, more expensive development analyses.
python -m research.residual run --lib all --anchor ref
python -m research.attribution
python -m research.redundancy diagnose
python -m research.redundancy run
python -m research.redundancy report
```

`.venv/bin/python scripts/audit_smoke.py` runs the bounded engineering check using
one captured development hour; outputs stay under `tmp/audit-smoke/`.

`scripts/full_rerun.sh` rebuilds the extended features, direct models, both
residual anchors, attribution and the tabular report. It runs tests first. It
excludes the redundancy study and final holdout evaluation. Generated results
stay under ignored `data/derived/` and `reports/` directories.

Old feature files and prediction artifacts are deliberately rejected. Rebuild
features and all compared models together. New Parquet artifacts carry a source
code fingerprint, creation time, package versions and identity; prediction
artifacts also record their input feature identity. Grid cache keys include raw
file inventory and input roots. Raw captures are preserved; obsolete derived
files and superseded reports were removed during submission cleanup.

## Scientific protocol

- The target is `1e4 * log(spot_mid(t+h) / spot_mid(t))`, with `h = 5, 30`.
  The mid is the last BBO received at or before each grid point. Labels are
  calculated before filtering rows; missing clock points cannot compress horizons.
- Rolling features use past receive-time information only. A reconstructed depth
  state is available at `ts_available`, which includes snapshot receipt. Invalid
  book markers remain invalid until a valid state arrives. Float64 mid prices
  preserve small BTC price moves on the 100 ms grid.
- Baseline input history must be fresh over the preceding 300 seconds. Only spot
  quote freshness is required after prediction time, for label construction.
  Optional-feed outages in the future do not select which predictions are scored.
  Five-second depth-flow windows require five seconds of valid depth.
- Six equal-clock-time blocks give five expanding walk-forward tests. Training
  labels end strictly before the next test block. Inner validation is also
  chronological and purged. Screening, imputation, PCA and scaling fit on
  inner-fitting rows during tuning, then refit on outer training rows.
- Residual targets use chronological cross-fitting. Their initial warm-up block
  is excluded. Tree and ensemble choices use an independent inner-validation
  anchor, with no validation labels entering residual-fitting targets.
- Report R² against zero, Pearson IC, conditional directional accuracy and its
  threshold sensitivity, and RMSE in bp, for both horizons and across folds.
  Bootstrap blocks use actual timestamps and never bridge gaps or fold boundaries.
- Development folds have already informed feature and model choices. Their
  confidence intervals are exploratory and do not correct the whole history of
  model searches. Non-significance is not evidence that a mechanism is absent.

This audit used the conservative development cutoff of **2 December 2026, 23:06:19.2 UTC**. Interpret it against
that cutoff. `CAPTURE_END` has since been set to 4 December 17:33:50 UTC. The holdout, the final 20% by clock time,
starts at 3 December 21:13:23.2 UTC.

Final evaluation is a separate unfinished stage: verify capture coverage, select
and freeze the model and all choices using development data, fix the capture
endpoint, then evaluate the final holdout once as the last substantive commit.
The development commands above cannot perform that evaluation. No commits, pushes
or collaborator invitations were made by this audit.

## Capture quality and interpretation

The long capture began **30 November 2026, 11:51:36 UTC**. Recorded incidents
include approximately 42 minutes of lid-close sleep on 30 November, 34 minutes
of lost internet on 1 December, and intermittent outages around
10:50–11:45 UTC on 1 December. The capture was stopped cleanly with SIGTERM at
**4 December 2026, 17:33:50 UTC** (`CAPTURE_END`), with no unwritten messages.

From the [final quality report](docs/evidence/data_quality.md):
- The window is 101 h 42 m 14 s, and all four required streams were up together for **98.025%** of it, about
  **99.7 h**. That clears the 72-hour requirement on captured time, not only on elapsed time.
- Gaps longer than 10 s total about 1 h 56 m to 1 h 59 m per stream, three of them over 30 min.
- Exact trade loss: 102,617 spot and 158,100 perp aggTrade ids were skipped.
- No file is corrupt.

The frozen holdout is the final 20% by clock time: **3 December 21:13:23.2 UTC to 4 December 17:33:50 UTC**
(20 h 20 m).

Elapsed time, fresh-stream coverage and uninterrupted capture are different
quantities. Adding extra hours after an outage does not make the intervening
record continuous. Disclose the gaps, the freshness threshold and the measured
coverage. Local/exchange timestamp differences include clock skew and are not
pure network latency.

The corrected four-stream baseline was rerun on the full development period, which runs to the holdout start on
3 December at 21:13 UTC:

| Development metric | 5 s | 30 s |
|---|---:|---:|
| Out-of-sample rows | 236,982 | 236,911 |
| R² against zero | 0.01825 | 0.00612 |
| Pearson IC | 0.1356 | 0.0795 |
| Conditional directional accuracy | 62.86% (|y| > 1 bp) | 56.04% (|y| > 3 bp) |
| RMSE, bp | 3.8109 | 9.5327 |
| Folds with positive R² | 5/5 | 5/5 |

**Why these numbers are lower than the earlier ones.** The earlier figures (R² 0.0577 at 5 s, 0.0143 at 30 s)
stopped at the conservative cutoff of 2 December 23:06 UTC.

From about 05:00 UTC on 3 December the market was far more active:
- message rates rose 3–5×;
- the standard deviation of 5 s returns rose from about 2 bp to 6–8 bp;
- BTC fell from about 59,300 to 52,500 USDT, on spot and perp together;
- the median spread stayed at one tick, but the widest 1% of spreads grew several-fold;
- Bybit's feeds show the same move, so the episode is real. However, the spot feed was delivered up to 21 s late for
  39 s at 20:10–20:11 UTC that day, which creates false price jumps. The eligibility rule does not catch late
  delivery (DECISIONS.md, 5 Dec).

That period is the new fold 5. In it:
- the baseline's R² is 0.0086 at 5 s and 0.0041 at 30 s, against 0.03–0.07 and 0.009–0.017 in folds 1–4;
- each row weighs in by its squared return, so fold 5 dominates the pooled R².

The holdout starts inside this period.

Source: [corrected baseline evidence](docs/evidence/baseline_ridge.md), with
[machine-readable metrics](docs/evidence/baseline_ridge.json), generated by the
baseline command above. The report also contains threshold sensitivity and fold details. These
are exploratory development estimates after prior model searches. They are not
holdout results. Extended-model comparisons and mechanism claims still require
a corrected full rerun. One-hour smoke scores must not decide the hypothesis.
Historical hypotheses, results and mistakes remain recorded in
[DECISIONS.md](DECISIONS.md); assistance is disclosed in [AI_USAGE.md](AI_USAGE.md).
Git history starts on 3 December, after initial modelling, and cannot prove
that the hypothesis was committed before modelling.

## Layout

| Path | Purpose |
|---|---|
| `collector/` | Public WebSocket capture, local books, typed Parquet, monitoring |
| `research/` | Grids, causal features, labels, validation, models and reports |
| `tests/` | Offline parser, durability and scientific regression tests |
| `data/sample/` | Small derived development sample and provenance |
| `notebooks/btc_short_horizon.ipynb` | Narrative and current limits of the evidence |
| `docs/AUDIT.md` | Audit findings, corrections, verification and submission gaps |
| `docs/stage1_feature_consultation.md` | Current implemented feature and model reference |
| `docs/evidence/` | Corrected baseline metrics and supporting detail |

## Remaining completion plan

The recommended finish is a small, defensible comparison around the original
depth-dependence question (H1). Additional architectures, the full model-library
contest, the redundancy study and optional trading economics are not prerequisites
for completion. Unfinished H2 work must be disclosed rather than represented as a
result. Available research code is retained until this scope is frozen.

1. **Verify the capture and freeze its endpoints.** Produce a fresh operational
   quality summary from all four required streams: row counts, span, message
   rates, gap intervals, anomalies and the definition of coverage. State honestly
   whether the 72-hour requirement is met; elapsed time alone is insufficient.
   Save a fixed capture manifest and the final 20% time boundary. Continue to use
   the existing conservative development cutoff for selection; any intervening
   time before the final holdout can remain an unused buffer.
Status on 4 December:
- **Done:** step 2 (best bid/ask inputs only) and the evaluator in step 4, which is `research/final.py`
  with tests on synthetic data.
- **Done:** step 1. The capture stopped at 17:33:50 UTC, `CAPTURE_END` is set, and the quality report is in
  `docs/evidence/data_quality.md`.
- **Done:** the step 3 run (`scripts/final_dev.sh`, 4 Dec 17:37–18:09 UTC). The frozen choice is in
  `docs/evidence/final_spec.json`: `ridge_ref` at 5 s and `ridge_basic` at 30 s. H1 is falsified at both horizons
  by entry 1's rule.
- **6 Dec:** protocol amended and re-frozen (`spline_lean1` at 5 s, `ridge_basic` at 30 s; DECISIONS.md).
- **Next:** step 4, the single holdout evaluation (`python -m research.final evaluate`).

2. **Resolve input validity and settle one comparison.** Prefer a test of H1 using
   best-level depth from the required BBO feeds. Use reconstructed deeper-book
   features only after replaying their raw diffs/snapshots and verifying
   availability, resets and invalid intervals on development data. If that audit
   cannot be completed, omit those model inputs and disclose the limitation.
3. **Rerun the chosen development experiment.** Compare the retained baseline,
   a fixed enhanced ridge and one residual LightGBM on identical eligible rows at
   both horizons. Fit all transformations inside chronological splits; include
   the relevant feature-group ablation, actual-time block uncertainty, threshold
   sensitivity and fold/day stability. Accept null or negative results. Choose
   the simplest adequately supported model and freeze all choices before final
   testing. Other study arms can then be removed from the final source tree.
4. **Prepare the final evaluation before opening the holdout.** Implement and
   test an isolated evaluator on synthetic fixtures: immutable experiment/data
   identities, purged training labels, fixed models, both horizons in one run,
   and a persistent receipt that prevents accidental repeat evaluation. The
   current development commands intentionally do not support this stage.
5. **Finish the package before the final evaluation.** Supply the actual name,
   email and CV.pdf; complete the quality section, experiment narrative and AI
   disclosure; preserve the true chronology in DECISIONS.md. Prune unused final
   study arms after model selection. Verify tests, the narrative notebook and
   the sample in an isolated checkout using the pinned dependencies. Check that
   raw captures, logs, virtual environments, secrets and generated caches are
   excluded from the submission.
6. **Evaluate the final holdout once, last.** With the model and implementation
   frozen, generate the final metrics, tables and charts together, and record
   the result regardless of performance. Incorporate the result into the README
   and notebook in the final substantive commit. Do not retune afterward. The
   eventual repository invitation is a separate user action; this cleanup does
   not publish the repository or invite anyone.

Tests, parser fixtures, dependency files and current experiment evidence are part
of a maintainable submission even though the brief does not enumerate each file.
Local raw data and operational logs remain necessary until the experiment is
finished, but are already excluded from version control. The personal `.venv`,
`.git` and ignored editor settings are retained for ongoing work.

## What I would do with another week

1. Rebuild and evaluate the corrected development experiment, then freeze a small
   model family before the single final holdout evaluation.
2. Reconstruct historical depth from raw diffs and snapshots to audit every
   availability and invalidity transition, including old collector versions.
3. Collect more independent days and test stability under new market conditions.
4. Add a break-even cost curve with explicit execution assumptions, position
   overlap and costs per completed round trip. No tradable PnL claim is made here.

## What I would change about what I did

Keep the first committed experiment smaller, record the hypothesis before fitting,
and test event-level prefix invariance before exploring many models. Build
artifact provenance and nested preprocessing into the first pipeline. Keep
historical results as evidence of the process, while clearly withdrawing results
when their implementation is found to be wrong.

Before submission, supply the real name/email above and `CV.pdf`, regenerate the
quality summary and corrected headline metrics, and complete the single final
holdout stage. Those personal and final research choices are not fabricated here.
