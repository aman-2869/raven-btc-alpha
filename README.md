<!-- Fill in before submission: full name and email must be the first lines (brief §6). -->
**Name:** _<Full Name>_  
**Email:** _<email>_

# BTC Short-Horizon Alpha (Raven Trading challenge)

Live capture of Binance BTCUSDT spot and USDⓈ-M perpetual market data, followed (later) by forecasts of the spot
mid-price log return 5 s and 30 s ahead, with an honest evaluation.

**Status (30 Nov 2026, 14:50 UTC):**
* Mandatory BBO/trade capture has been running since 11:51:36 UTC (run `20261130T115136Z-ad73`). An earlier run
  starting at 11:23 UTC captured nothing because of a TLS trust-store bug; that bug is fixed and documented.
* The optional depth capture (spot and perp local books) has been running since 12:01:36 UTC.
* An optional Bybit capture (BTCUSDT spot and perp, best bid/ask and trades) has been running since 14:46:47 UTC,
  for cross-exchange comparison. It is not part of the required dataset.
* As of 3 Dec 2026, modelling has been done on development data only (everything before 2 Dec 23:06 UTC). Results
  for ridge, LightGBM, XGBoost, CatBoost and ridge + residual boosting are in DECISIONS.md, and a full account for
  reviewers is in [docs/review_dossier.md](docs/review_dossier.md). **The frozen holdout has not been read.** The
  GRU stage (the H2 test) has not been run.
* Git history starts on 3 Dec 2026, after the tabular models were run. DECISIONS.md entry 1 (the hypothesis and
  its falsification rules) was accepted on 2 Dec before any Stage 3 model was fitted, but the history cannot show
  that ordering.

## Repository layout

| Path | What |
|---|---|
| `collector/` | live WebSocket → Parquet collector; runbook and design notes in [collector/README.md](collector/README.md) |
| `tests/` | unit tests (no network): parsers (Binance and Bybit), routing, atomic writes, reconnect/silence watchdog, depth books, quality report, research data loader |
| `research/` | importable research pipeline: loader with a frozen-holdout guard, 1 s and 100 ms grids, labels, the 10 baseline features and the full approved set of 104 (`python -m research.build_features`), purged walk-forward, ridge, LightGBM, XGBoost and CatBoost, residual boosting, metrics, attribution
(`python -m research.tabular`, `research.residual`, `research.attribution`; `scripts/full_rerun.sh` runs everything).
Tested. |
| `docs/` | `stage1_feature_consultation.md`: feature catalogue and modelling plan awaiting decisions |
| `notebooks/` | `01_explore_binance.ipynb`: exploration of the Binance capture (tables and charts, no modelling) · `btc_short_horizon.ipynb`: narrative notebook (skeleton) |
| `data/raw/` | captured Binance data (git-ignored); `data/depth/` and `data/bybit/` hold the optional captures · `data/sample/`: small committed sample (to come) |
| `logs/` | runtime logs, health and event journals (git-ignored) |
| `DECISIONS.md`, `AI_USAGE.md` | decision log and AI-usage log |

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
caffeinate -i .venv/bin/python -m collector --output data/raw     # long capture (macOS)
python -m collector.check --input data/raw --last-hours 1          # is data still arriving?
python -m collector.depth --output data/depth --log-dir logs/depth # optional depth books, separate process
python -m collector.check --input data/depth --depth --last-hours 1
python -m collector.bybit --output data/bybit --log-dir logs/bybit # optional Bybit spot+perp, separate process
python -m collector.check --input data/bybit --bybit --last-hours 1
python -m collector.quality --input data/raw --logs logs --output reports/data_quality.md \
    --start 2026-11-30T11:51:36.5Z  # long run only (see below)
```

On macOS, LightGBM and XGBoost need the OpenMP runtime: run `brew install libomp`, or (as on this machine, to
avoid a system-wide install) point them at the copy PyTorch ships inside the venv:

```bash
S=.venv/lib/python3.12/site-packages
for L in $S/lightgbm/lib/lib_lightgbm.dylib $S/xgboost/lib/libxgboost.dylib; do
  install_name_tool -add_rpath @loader_path/../../torch/lib "$L" && codesign --force -s - "$L"; done
```

`data/raw` also holds the 2-minute smoke test from 11:18 UTC, and `logs/events.jsonl` records the failed TLS run
shutting down at 11:51:36.17. `--start` excludes both, so the report covers only the long run, which started at
11:51:36.69. Without it, the report shows a false 31-minute "gap" (11:20–11:51) and 11,117 spot plus 17,022 perp
aggTrade ids "missed" between the two runs.

## Capture

Machine: personal MacBook (macOS 27.3, arm64), with sleep prevented by `caffeinate -i` and, since 14:47 UTC,
`pmset disablesleep` (see below). It must stay on mains power: on battery it keeps running until the battery is
empty, then shuts down. The long run started at **2026-11-30 11:51:36 UTC**.

Known gaps:

1. **2026-11-30 13:19:19 → 14:01:06 UTC (~42 min), machine sleep**, on both collectors. The lid was closed while on
   battery and macOS entered "Clamshell Sleep" (pmset log); `caffeinate -i` prevents idle sleep only, not lid-close
   sleep. Both processes survived, detected the wall-clock jump and reconnected about 2 s after wake. Missed
   aggTrade ids: 35,627 spot, 71,437 perp. Fix: `sudo pmset -a disablesleep 1`, confirmed active at 14:47 UTC with
   the Mac on mains power. Undo it with `sudo pmset -a disablesleep 0` once the capture is finished.
2. **2026-12-01 08:25:32 → 08:59:42 UTC (~34 min), loss of internet on this machine**, on all three collectors
   (Binance and Bybit together, so not an exchange outage). The Mac had switched to battery at 08:20:39 and did not
   sleep. Receives stalled at 08:23:28 and 08:24:47, then from 08:26 to 08:59 every reconnect failed with a DNS error
   (`gaierror: nodename nor servname provided`). All collectors reconnected on their own at 08:59 UTC. Missed aggTrade
   ids: 35,741 spot, 43,237 perp. The stalls of 10–30 s just before (08:23, 08:24) and after (09:03) skipped no
   trade ids: the data arrived late but was not lost.
3. **2026-12-01 10:50 → 11:45 UTC, intermittent internet on this machine** (Mac on battery, tethered to a phone
   hotspot, then on another network). The same DNS failures hit all three collectors, and each recovered on its own.
   Outages, all four Binance streams:

   | Outage (UTC) | Length |
   |---|---|
   | 10:50:23 → 10:51:49 | 1.4 min |
   | 10:53:00 → 10:55:27 | 2.5 min |
   | 10:59:33 → 11:01:00 | 1.5 min |
   | 11:01:44 → 11:04:44 | about 2 min (perp best bid/ask only) |
   | 11:04:46 → 11:08:02 | 3.3 min |
   | 11:12:42 → 11:44:56 | 32.2 min |

   Missed aggTrade ids: 21,766 spot, 43,426 perp.

Target: 72 h of *captured* time, so lost time is added to the end. At 11:45 UTC on 1 Dec, the quality report
counted 2 h 00 m 41 s with at least one Binance stream in a gap (coverage 91.6% of 23 h 54 m). The earliest stop is
therefore **2026-12-03 13:55 UTC**; 72 h elapsed would be 11:51 UTC. Any further gap pushes it later again. The
capture is not complete until it has been verified with `collector.quality`.

## Data-quality summary

_To come from `reports/data_quality.md` (Phase 2 quality report): volume, uptime, gaps, message rates, anomalies._

## Findings and headline metrics

_Not started._

## What I would do with another week (ranked)

_To come._

## What I'd change about what I did

_To come._
