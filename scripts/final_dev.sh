#!/usr/bin/env bash
# Final development experiment (DECISIONS.md, 4 Dec, amended 6 Dec): best bid/ask features, the five candidates, the H1
# attribution at both horizons, the report, the frozen selection and the regenerated sample/baseline evidence.
# Run only after CAPTURE_END is set in research/data.py. Never reads the frozen holdout (the loaders refuse it).
# Any edit under research/ afterwards invalidates these outputs (artifact code fingerprints).
set -euo pipefail
cd "$(dirname "$0")/.."
P=.venv/bin/python
$P -c "from research import data as D; assert D.CAPTURE_END is not None, 'set CAPTURE_END first'"
$P -m pytest -q
echo "== start $(date -u)"
$P -m research.build_features
echo "== features done $(date -u)"
for m in zero ridge_basic ridge_ref spline_lean1 ridge_full; do $P -m research.tabular run --model "$m"; done
$P -m research.residual run --lib lgbm
echo "== models done $(date -u)"
$P -m research.attribution --h 5
$P -m research.attribution --h 30
$P -m research.tabular report
$P -m research.baseline --out docs/evidence/baseline_ridge
$P scripts/make_sample.py
$P -m research.sample
$P -m research.final select --replace  # supersedes an earlier spec; refused once the holdout is opened
echo "== all done $(date -u)"
