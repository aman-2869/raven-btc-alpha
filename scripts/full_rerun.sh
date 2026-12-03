#!/bin/zsh
# Rebuild features on all development data and rerun every model, both residual anchors, both attributions and the report.
# About 70 min on an M5. Never reads the frozen holdout (the loaders refuse it).
set -e
cd "$(dirname "$0")/.."
P=.venv/bin/python
echo "== start $(date -u)"
$P -m research.build_features
echo "== features done $(date -u)"
$P -m research.tabular run --model all
echo "== stage 3 done $(date -u)"
$P -m research.residual run --lib all
echo "== stage 4 basic done $(date -u)"
$P -m research.residual run --lib all --anchor ref
echo "== stage 4 ref done $(date -u)"
$P -m research.attribution
$P -m research.attribution --model resref_lgbm
$P -m research.tabular report
echo "== all done $(date -u)"
