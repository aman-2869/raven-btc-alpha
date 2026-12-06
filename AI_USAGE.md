# AI usage

This is an honest log, kept as I go. It records where AI tools were used, where I chose not to use them, and one
case where the AI was wrong and I caught it.

## Where AI was used

**30 Nov 2026: collector, Phase 1 (Claude Code in VS Code, model Claude Opus 5.5).** I gave the agent the brief
(the PDF), a restatement of the requirements and an `AGENTS.md` implementation spec, and asked it to build the
collector. The agent:

* checked Binance's current WebSocket routing docs, and ran an 8-second live probe of all four endpoints to see
  the real payload shapes before writing any parser;
* wrote `collector/` (config, schema, streams, writer, health, check), `tests/` and the collector README;
* ran the unit tests, a 40 s live run into a scratch directory, and a 120 s live smoke test into `data/raw`;
* created the placeholder `research/` modules and notebook skeleton. No modelling code was written.
* Phase 2 (same session): diagnosed the TLS failure below, wrote `collector/quality.py` (the data-quality report)
  and its tests, fixed a supervisor bug that logged clean stops as `failed`, and installed the McAwake menu-bar
  app via Homebrew at my request.
* Phase 3 (same session):
  * wrote `collector/book.py` (venue-specific order-book sync) and `collector/depth.py` (a separate depth
    process), with deterministic tests and an end-to-end test against a local server and a mocked REST endpoint;
  * cross-checked the reconstructed spot book against the live bookTicker;
  * started the depth collector as a detached process, with my permission.
* Bybit (same session, at my request): probed seven other exchanges' public feeds live, recommended Bybit as the
  closest like-for-like venue, recorded 45 s of raw Bybit messages to check their shape before writing parsers,
  then wrote `collector/bybit.py` with tests on those recorded payloads, ran a 45 s live test into a scratch
  directory, and started it as a detached process.
* Exploration (same session, at my request): wrote `research/data.py` (loaders that read the capture file by file
  and refuse to read the frozen holdout once the capture end is set) with tests, and
  `notebooks/01_explore_binance.ipynb` (raw-row tables; coverage and gaps; prices and basis; spreads; trade flow and
  sizes; a 15-second close-up; latency; the scale of 5 s / 30 s returns). The agent executed the notebook and
  looked at every chart, and fixed misleading ones before handing it over: a basis line drawn across the sleep gap,
  clipped returns piling up into fake spikes at the histogram edges, and an unreadable 60-second close-up.
* Audit at 17:10 UTC (same session, at my request, "check if anything was missed"):
  * Data: re-checked all three captures. From the 14:01 wake to 17:10 UTC there were no missed trade ids, no
    reconnects and no gap over 10 s.
  * Quality report: regenerated it. The agent found that it counted the 11:18 smoke test as part of the capture,
    producing a false 31-minute gap and about 28k "missed" ids. It added `--start` to exclude the smoke test.
  * Power: found the Mac had been on battery since 16:18 UTC.
  * Docs: updated stale wording and added dated engineering entries to DECISIONS.md.

* 2 Dec (same session, at my request "build the ridge regression benchmark now", then a detailed Stage 1 brief):
  * The agent wrote the research pipeline: `research/grid.py`, `labels.py`, `features.py` (10 baseline features),
    `validation.py`, `models.py`, `evaluate.py` and `baseline.py`. It also wrote `tests/test_grid_labels.py`: 10
    tests for alignment, the causality of features, purging and the holdout guard.
  * It also added an earliest-holdout guard to `research/data.py`.
  * When my Stage 1 brief arrived, saying no models yet, it stopped before running any fit. No ridge result exists
    yet.
  * It computed descriptive data facts (label distribution, spreads, rates, feature correlations) and wrote
    `docs/stage1_feature_consultation.md`. That document contains the feature catalogue, configurations, selection
    methods, and a *draft* of my hypothesis for me to edit.
  * At my request it installed scikit-learn, LightGBM, XGBoost, CatBoost and PyTorch into `.venv` (pinned in
    requirements.txt). LightGBM and XGBoost failed to load: they needed `libomp`, which is not installed system-wide.
    The agent pointed both at the OpenMP copy bundled with PyTorch inside the venv, rather than running a system
    `brew install`, and smoke-tested all five libraries.
  * After I chose the feature families, it implemented them (104 features) with event-level book flows, inferred
    cancellations, the 10-level book, Bybit, a 100 ms grid and signature areas. It also added
    `tests/test_features_full.py`: hand-worked cases, a brute-force check of the signature computation, and
    causality of the whole feature set. It built the features on development data and wrote a descriptive report.
    From that report it found and fixed two problems: float noise in the perp spread, and an exploding
    normalisation in one signature area.
  * Stage 3, after I approved the search plan:
    * The agent wrote `research/selection.py` (in-fold screening and the multilevel-OFI PCA), the tree wrappers
      in `research/models.py`, the paired block-bootstrap test in `research/evaluate.py`, and
      `research/tabular.py`, plus tests.
    * It ran six models walk-forward on development data.
    * Before accepting ridge's unexpectedly high R² it checked for leakage with a feature-delay test, and the
      signal decayed smoothly.
  * Stage 4, after I approved it: the agent wrote `research/residual.py` (ridge plus boosting on ridge's
    out-of-fold errors, with gamma chosen on the inner validation block), a purged k-fold splitter with a test,
    and extended the report. It ran the three libraries at both horizons. Because three variants were tested, it
    also checked the one passing result with a Bonferroni-adjusted interval and longer bootstrap blocks.
  * H1 attribution, after I approved it: the agent wrote `research/attribution.py`. It wrote down the depth group before computing any importance, and ran grouped permutation importance, SHAP and ablations. It then noticed the top feature was missing from basic ridge, and showed that a single linear term matches the residual model. It flagged that this was found on the test folds.
  * After I decided to add Bybit perp queue imbalance to the reference ridge, the agent added `ridge_ref` and an anchor option for the residual models, reran residual LightGBM and the depth check on it, and tested the narrow result with longer bootstrap blocks.
  * Then, at my request, it ran XGBoost and CatBoost on the reference ridge's errors and checked LightGBM's narrow pass with a Bonferroni-adjusted interval.
  * Full rerun, after I approved it: the agent rebuilt the features up to the holdout bound and reran every model, both residual anchors and both attributions. It kept the preliminary outputs for comparison, repeated the feature-delay leakage check, and applied the entry 1 rule to the final numbers.
  * Redundancy study, from a brief I wrote and a proposal I approved:
    * The agent read the code first and found several problems:
      * an exact linear dependency among enhanced ridge's inputs, which the pairwise Spearman screen cannot see;
      * basic ridge not being a subset of enhanced ridge;
      * screening fitted outside the inner tuning split;
      * a bootstrap whose blocks crossed gaps and fold boundaries.
    * It wrote the pre-registration into DECISIONS.md before running anything: arms, the 8 primary tests,
      Bonferroni level, equivalence margins and predictions. Before running, it made three loose points precise
      there.
    * It wrote `research/redundancy.py`, the gap-aware bootstrap, a PCA ridge and 14 tests.
    * Implementation checks (reproducing the stored ridges, and invariance under a full PCA rotation) must pass
      before the report tabulates any result.

Things the agent's probe found that the docs pages it read did not answer:
* Spot `bookTicker` has no exchange timestamp, which confirmed the brief's warning.
* Perp `aggTrade` carries undocumented fields (`nq`, `st`). `nq` is stored as-is, not interpreted.

## Where I chose not to use AI

_To fill in honestly. Planned: the interpretation of results and the README findings will be my own. The
hypothesis in DECISIONS.md entry 1 was drafted by the agent from my research direction; I accepted it on 2 Dec, after
removing volatility from it, and may still revise it._

## A time the AI led me wrong, and how I caught it

**Draft for me to check and rewrite in my own words. It describes what actually happened on 30 Nov.** The agent
reported Phase 1 as working and told me to start the long capture. When I ran its command in my own terminal,
every connection failed with `SSL: CERTIFICATE_VERIFY_FAILED`, and nothing was recorded for the first ~10+
minutes of the "long run". The agent had tested only inside its own shell. That shell set `SSL_CERT_FILE`; my
terminal did not, and my python.org Python has an empty CA store. I caught it because the collector's own alerts
said `zero messages` and `no durable Parquet write yet`. The fix was to pin the `certifi` CA bundle in code. The
lesson: "tested" has to mean tested in the environment where the code will actually run.

## How I check what I submit

_To fill in. I need to be able to explain every line in the walkthrough; I will note here which parts I reviewed
line by line and which tests I ran myself._


### 2026-12-03 — Codex audit and cleanup

The user asked Codex to audit and repair the project against the Raven PDF.
Codex inspected the collector, research pipeline, tests, notebooks and existing
uncommitted redundancy changes; read the brief as requirements; checked primary
library/exchange documentation; implemented fixes and added regression cases.
Changes include depth availability/invalidity, chronological residual targets,
inner preprocessing, XGBoost early stopping, gap-aware uncertainty, artifact
provenance, writer draining and cleanup of unused code/dependencies. The detailed
findings and commands are recorded in docs/AUDIT.md.

An important failure of the earlier AI-assisted implementation: its tests accepted
exchange-millisecond cancellation matching as causal because the final matched
quantity was assigned a late timestamp. That did not test whether a later arrival
could rewrite an earlier feature. The audit added the missing prefix counterexample
and removed that implementation. Similarly, the earlier passing tests did not catch
validation labels entering residual fitting through bidirectional cross-fits.
These are findings by the assistant; this log does not claim the user independently
verified or caught them. The user still needs to review and be able to explain the
submitted changes. No AI-generated hypothesis success, final holdout result,
identity, CV, commit, submission or human review was fabricated.


### 2026-12-03 — submission cleanup

At the user's request, Codex produced the ordered completion plan in README.md and
removed superseded derived outputs/reports, duplicate presentation material and
reproducible scratch files. It replaced the feature-planning draft with a concise
reference to the implemented code. It preserved the dated logs rather than
rewriting the claimed experiment chronology, retained raw capture and live logs,
and did not evaluate the holdout or select a final model. References above to
removed exploratory files describe work performed earlier, not files still
included in the submission.


### 2026-12-04: final experiment and single-use holdout evaluator (Claude Code)

At my request ("rest go", after the agent listed what was left), the agent:
* filled in my name and email in the README;
* restricted the final experiment to best bid/ask inputs;
* made the four required Binance streams alone decide which rows are eligible;
* split the per-fold fitting into shared functions;
* wrote `research/final.py` with selection, rehearsal and a single-use holdout evaluation, and
  `tests/test_final.py` with 9 synthetic-data tests;
* rehearsed the whole final path on development data only (the last 20% as a stand-in holdout). The rehearsal
  crashed on rows from before the Bybit collector started; the agent set the four Bybit features to 0 there,
  added a test and recorded the change in DECISIONS.md;
* checked on real development data that features computed on a shorter window equal those computed on a longer
  one, which the evaluator relies on;
* wrote the protocol into DECISIONS.md before running anything;
* added `scripts/final_dev.sh` and `scripts/make_sample.py`.

It did not stop the capture, set `CAPTURE_END`, read the holdout or commit.


### 2026-12-04 (later): capture stop and final development run (Claude Code)

At my request ("i think we can stop capture now"), the agent:
* stopped the three collectors with SIGTERM;
* set `CAPTURE_END` from the last files' Parquet statistics, without reading holdout values;
* regenerated the quality report;
* ran `scripts/final_dev.sh`.

When the pooled R² came out far below the earlier figures, it checked whether 3 December's data were faulty. It
looked at return sizes, message rates and spreads, found a genuine high-activity period, and updated the README
and DECISIONS. It did not read the holdout or commit.

### 2026-12-05: commit and spline ridge test (Claude Code)

At my request the agent committed the frozen state on a local branch, then tried another model. While checking its
inputs it found that its own 4 Dec conclusion ("not a data error") was incomplete: some rows came from feeds delivered
seconds late. It corrected the README and DECISIONS, fixed the test's design in DECISIONS before running it, and wrote
`scripts/spline_candidate.py`. It did not read the holdout.

### 2026-12-06: submission audit, final protocol and holdout (Claude Code)

I asked the agent to check the whole repository against the brief before submission. It ran the tests and the
sample, checked that the evaluator's code fingerprint still matched the frozen specification, and listed what was
missing:
* the holdout had never been evaluated;
* the notebook and README still described the 3 Dec audit state;
* there was no cost curve;
* there was no `CV.pdf`;
* three sections of this file were still placeholders for me.

It asked me three questions before doing anything irreversible. I chose to adopt the late-delivery rule and
`spline_lean1` before reading the holdout (it had recommended evaluating the 4 Dec freeze as committed), to add the
cost curve, and to let it commit. It then:
* wrote the amendment into DECISIONS.md before changing any code;
* moved both pieces into `research/` (`lateness.py`, `tabular.py`, `final.py`) with tests;
* reran `scripts/final_dev.sh`, wrote `scripts/cost_curve.py` and `scripts/export_evidence.py`;
* regenerated the notebook from the versioned evidence and rewrote the README.

One test it wrote passed or failed depending on the random draw. It used tiny random noise to stand for "no
improvement". It caught this when the test failed after the candidate list changed, and replaced the noise with
exact ties. It also corrected two claims about the collector in its README draft after checking them against
the code.

After the single holdout run, the agent drafted the holdout entry in DECISIONS.md, the notebook's conclusion (§9) and
the README's findings from the evidence files. The holdout numbers in them are copied from
`docs/evidence/final_holdout.md`; nothing was refitted after the evaluation.
