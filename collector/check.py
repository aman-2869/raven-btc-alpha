"""Quick operational check of captured data: ``python -m collector.check``.

Reads only completed Parquet files (temp files start with '.' and are ignored)
and prints, per stream: file count, rows, first/last receive time, null
exchange-time count, and the age of the newest persisted row. Use it right
after starting the collector and periodically during the capture. It reads the
whole dataset, so on multi-day captures use ``--last-hours`` to bound it.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.dataset as ds

STREAMS = [
    ("bookTicker", "binance_spot"),
    ("aggTrade", "binance_spot"),
    ("bookTicker", "binance_um"),
    ("aggTrade", "binance_um"),
]
DEPTH_STREAMS = [
    ("depthDiff", "binance_spot"),
    ("bookTop", "binance_spot"),
    ("depthDiff", "binance_um"),
    ("bookTop", "binance_um"),
]
BYBIT_STREAMS = [
    ("bbo", "bybit_spot"),
    ("trade", "bybit_spot"),
    ("bbo", "bybit_linear"),
    ("trade", "bybit_linear"),
]


def _fmt(us):
    return "-" if us is None else datetime.fromtimestamp(us / 1e6, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def check(root: Path, last_hours: float | None, max_age_s: float, streams=STREAMS) -> int:
    now_us = time.time_ns() // 1000
    ok = True
    print(f"{'stream':26} {'files':>6} {'rows':>11} {'first_ts_local (UTC)':>24} {'last_ts_local (UTC)':>24} {'null_ts_exch':>12} {'age_s':>7}")
    for channel, venue in streams:
        base = root / channel / f"venue={venue}"
        files = sorted(base.rglob("part-*.parquet")) if base.exists() else []
        if last_hours is not None:
            cutoff = datetime.now(timezone.utc) - timedelta(hours=last_hours + 1)
            keep = []
            for f in files:
                parts = dict(p.split("=", 1) for p in f.parts if "=" in p)
                dt = datetime.strptime(f"{parts['date']} {parts['hour']}", "%Y-%m-%d %H").replace(tzinfo=timezone.utc)
                if dt >= cutoff:
                    keep.append(f)
            files = keep
        key = f"{venue}.{channel}"
        if not files:
            print(f"{key:26} {'0':>6}  NO DATA")
            ok = False
            continue
        cols = ["ts_local", "ts_exchange"] + (["book_valid"] if channel == "bookTop" else [])
        t = ds.dataset([str(f) for f in files], format="parquet").to_table(columns=cols)
        if not t.num_rows:
            print(f"{key:26} {len(files):>6}  NO ROWS")
            ok = False
            continue
        mm = pc.min_max(t["ts_local"]).as_py()
        age = (now_us - mm["max"]) / 1e6
        print(
            f"{key:26} {len(files):>6} {t.num_rows:>11,} {_fmt(mm['min']):>24} {_fmt(mm['max']):>24} "
            f"{t['ts_exchange'].null_count:>12,} {age:>7.0f}"
        )
        if channel == "bookTop":
            n_valid = pc.sum(t["book_valid"]).as_py() or 0
            print(f"{'':26} book_valid rows: {n_valid:,} of {t.num_rows:,}")
        if t.num_rows == 0 or age > max_age_s:
            ok = False
    print(f"OK: all {len(streams)} streams have recent persisted data" if ok else "PROBLEM: a stream is missing or stale (see above)")
    return 0 if ok else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m collector.check", description=__doc__.splitlines()[0])
    p.add_argument("--input", type=Path, default=Path("data/raw"))
    p.add_argument("--last-hours", type=float, default=None, help="only scan partitions from roughly the last N hours")
    p.add_argument("--max-age", type=float, default=120.0, help="seconds after which the newest row counts as stale")
    which = p.add_mutually_exclusive_group()
    which.add_argument("--depth", action="store_true", help="check the depth datasets (use with --input data/depth)")
    which.add_argument("--bybit", action="store_true", help="check the Bybit datasets (use with --input data/bybit)")
    a = p.parse_args(argv)
    streams = DEPTH_STREAMS if a.depth else BYBIT_STREAMS if a.bybit else STREAMS
    return check(a.input, a.last_hours, a.max_age, streams)


if __name__ == "__main__":
    sys.exit(main())
