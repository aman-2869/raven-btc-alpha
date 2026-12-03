"""Research pipeline (features, labels, validation, models, evaluation).

Status (2 Dec 2026): ``data``, ``grid`` (1 s and 100 ms), ``labels``, ``features``
(the 10 baseline features and the full approved set), ``build_features``,
``validation``, ``models`` (ridge), ``evaluate`` and ``baseline`` are implemented and
unit-tested. No model has been fitted or scored yet. The research question is in
DECISIONS.md entry 1. ``economics`` is still a placeholder.

Hard rules every module must obey (brief §3.3, §5.2):
* A feature for y(t) may use only rows with ts_local <= t (receive time, never
  exchange time).
* No scaler/imputer/selector fitted on data outside the training fold.
* The final 20% of the capture (by time) is a frozen holdout, evaluated once,
  as the last substantive commit.
"""
