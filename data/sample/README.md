# Derived development sample

`development_grid.parquet` contains one-second Binance spot/perpetual BBO and
trade grid values for **2 December 2026, 12:00:00–13:00:00 UTC**, aggregated from
this project's own live capture. It is development data, before the conservative
holdout boundary. It is a derived sample, not raw event data, historical backfill,
or evidence of 72 hours of capture.

Run `python -m research.sample` from the repository root. This computes the ten
baseline features, exact 5 s and 30 s labels, purged expanding validation,
training-only preprocessing and metrics. It writes no model outputs. Sample
scores are smoke-test diagnostics, not headline experiment results.

The sample omits one eligibility rule of the full experiment: removing seconds built from messages
delivered more than 1 s late (`research/lateness.py`). That rule needs the raw exchange timestamps,
which a derived grid does not carry.

The Parquet metadata records the research source fingerprint, package versions,
source window and derivation. The executable sample refuses artifacts generated
by different research code. Regenerate it after a code change from the same
bounded live-development window. Raw message parsing, aggregation, timestamp
edges and book reconstruction are additionally exercised with deterministic
fixtures in `tests/`.

The full raw capture remains local and git-ignored. Source: Binance public market
data, captured by the repository's collector. This project is a private research
submission; check source redistribution terms before any later public release.
