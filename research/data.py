"""Load captured Binance Parquet into pandas, without touching the frozen holdout.

Two entry points:

* ``load(channel, venue, start, end)`` returns raw rows as captured, one row per
  message (one row per aggregate trade), sorted by ``(ts_local, recv_seq)``. Use it for
  short windows: the perp bookTicker alone is ~1,000 rows/s (~86M rows/day).
* ``per_second(channel, venue, start, end)`` returns one row per second of *receive*
  time, built file by file, so memory stays small for multi-day ranges. Seconds
  with no messages are absent (not filled); callers decide how to treat gaps.

Times: every integer timestamp is microseconds since the Unix epoch (UTC). A
``time`` column (pandas UTC datetime of ``ts_local``) is added for plotting.
Seconds are bucketed on ``ts_local``: the receive time is the time at which
the data was known (see research/__init__.py).

Holdout: the final ``HOLDOUT_FRACTION`` of the capture is frozen. Both loaders
refuse to read past ``holdout_start()`` unless ``allow_holdout=True`` is passed
explicitly. Until ``CAPTURE_END`` is set (when the long capture stops),
``holdout_start()`` is the earliest time the holdout could start, computed from
``EARLIEST_CAPTURE_END``.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from collector.quality import list_files

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

CAPTURE_START = pd.Timestamp("2026-11-30 11:51:36", tz="UTC")  # start of the long run (README)
# The long capture was stopped with SIGTERM at 17:33:50.38 UTC on 4 Dec. All four required streams have data up to
# 17:33:50.1-.4, so the capture end is that whole second.
CAPTURE_END: pd.Timestamp | None = pd.Timestamp("2026-12-04 17:33:50", tz="UTC")
HOLDOUT_FRACTION = 0.2
# The capture may not stop before this time (72 h captured plus the lost time, README "Target").
# Until CAPTURE_END is set, the holdout cannot start before
# CAPTURE_START + 80% x (EARLIEST_CAPTURE_END - CAPTURE_START), about 2 Dec 23:06 UTC, so the loaders refuse
# anything after that. A later stop only moves the true holdout start later, so this bound stays safe.
EARLIEST_CAPTURE_END = pd.Timestamp("2026-12-03 13:55", tz="UTC")

STREAMS = [
    ("bookTicker", "binance_spot"),
    ("aggTrade", "binance_spot"),
    ("bookTicker", "binance_um"),
    ("aggTrade", "binance_um"),
]
TICK = {"binance_spot": 0.01, "binance_um": 0.1}  # BTCUSDT price tick sizes

_PART = re.compile(r"date=(\d{4}-\d{2}-\d{2})/hour=(\d{2})/")


def holdout_start() -> pd.Timestamp:
    """Start of the frozen holdout; before the capture ends, the earliest time it could start."""
    end = CAPTURE_END if CAPTURE_END is not None else EARLIEST_CAPTURE_END
    return CAPTURE_START + (end - CAPTURE_START) * (1 - HOLDOUT_FRACTION)


def _to_us(t) -> int | None:
    if t is None:
        return None
    ts = pd.Timestamp(t)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.value // 1000)


def _window(start, end, allow_holdout: bool) -> tuple[int, int]:
    s = _to_us(start if start is not None else CAPTURE_START)
    e = _to_us(end) if end is not None else time.time_ns() // 1000 + 1
    h = holdout_start()
    if not allow_holdout and e > _to_us(h):
        if end is not None:
            raise ValueError(f"end {pd.Timestamp(end)} is inside the frozen holdout (starts {h}); "
                             "pass allow_holdout=True only for the final evaluation")
        e = _to_us(h)
    if e <= s:
        raise ValueError(f"empty window: start {start} is not before end {end}")
    return s, e


def files(channel: str, venue: str, start_us: int, end_us: int, root: Path = RAW) -> list[Path]:
    """Completed part files whose hour partition overlaps [start_us, end_us), oldest first."""
    out = []
    for f in list_files(root, venue, channel):
        if "symbol=BTCUSDT" not in f.parts:
            continue
        m = _PART.search(f.as_posix())
        if m is None:
            continue
        h0 = _to_us(f"{m.group(1)} {m.group(2)}:00")
        if h0 < end_us and h0 + 3_600_000_000 > start_us:
            out.append(f)
    return out


def _with_time(df: pd.DataFrame, col: str = "ts_local", name: str = "time") -> pd.DataFrame:
    df.insert(0, name, pd.to_datetime(df[col], unit="us", utc=True))
    return df


def load(channel: str, venue: str, start=None, end=None, columns: list[str] | None = None,
         root: Path = RAW, allow_holdout: bool = False) -> pd.DataFrame:
    """Raw rows with start <= ts_local < end, sorted by (ts_local, recv_seq)."""
    s, e = _window(start, end, allow_holdout)
    fs = files(channel, venue, s, e, root)
    if not fs:
        raise FileNotFoundError(f"no {venue} {channel} files between {pd.Timestamp(s, unit='us')} and "
                                f"{pd.Timestamp(e, unit='us')} under {root}")
    cols = None if columns is None else list(dict.fromkeys(["ts_local", "recv_seq", *columns]))
    t = ds.dataset([str(f) for f in fs], format="parquet").to_table(
        columns=cols, filter=(pc.field("ts_local") >= s) & (pc.field("ts_local") < e))
    df = t.sort_by([("ts_local", "ascending"), ("recv_seq", "ascending")]).to_pandas()
    return _with_time(df).reset_index(drop=True)


def _bbo_seconds(t: pd.DataFrame) -> pd.DataFrame:
    g = t.groupby("sec", sort=True)
    out = g[["bid_px", "bid_qty", "ask_px", "ask_qty"]].last()
    out["updates"] = g.size()
    return out


def _trade_seconds(t: pd.DataFrame) -> pd.DataFrame:
    t = t.assign(notional=t["price"] * t["qty"],
                 buy_qty=t["qty"].where(~t["is_buyer_maker"], 0.0),  # aggressor bought
                 sell_qty=t["qty"].where(t["is_buyer_maker"], 0.0))  # aggressor sold
    g = t.groupby("sec", sort=True)
    out = g[["qty", "buy_qty", "sell_qty", "notional"]].sum()
    out["trades"] = g.size()
    out["last_px"] = g["price"].last()
    return out


_AGG = {
    "bookTicker": (["ts_local", "recv_seq", "bid_px", "bid_qty", "ask_px", "ask_qty"], _bbo_seconds,
                   {"bid_px": "last", "bid_qty": "last", "ask_px": "last", "ask_qty": "last", "updates": "sum"}),
    "aggTrade": (["ts_local", "recv_seq", "price", "qty", "is_buyer_maker"], _trade_seconds,
                 {"qty": "sum", "buy_qty": "sum", "sell_qty": "sum", "notional": "sum", "trades": "sum",
                  "last_px": "last"}),
}


def per_second(channel: str, venue: str, start=None, end=None, root: Path = RAW,
               allow_holdout: bool = False) -> pd.DataFrame:
    """One row per receive-time second that had at least one message.

    bookTicker: last bid/ask (price and size) received in the second, and the
    number of updates. ``mid`` and ``spread`` are derived from those last quotes.
    aggTrade: traded quantity (BTC), taker-buy and taker-sell quantity, notional
    (USDT), number of aggregate trades, and the last trade price.
    The index is the start of the second (UTC).
    """
    s, e = _window(start, end, allow_holdout)
    cols, fn, merge = _AGG[channel]
    parts = []
    for f in files(channel, venue, s, e, root):
        t = pq.read_table(f, columns=cols).to_pandas()
        t = t[(t["ts_local"] >= s) & (t["ts_local"] < e)]
        if t.empty:
            continue
        t = t.sort_values(["ts_local", "recv_seq"], kind="stable")
        parts.append(fn(t.assign(sec=t["ts_local"] // 1_000_000)))
    if not parts:
        raise FileNotFoundError(f"no {venue} {channel} rows in the window under {root}")
    # A second can straddle two files (flush boundary): merge, keeping file order for "last".
    df = pd.concat(parts).groupby(level=0, sort=True).agg(merge)
    df.index = pd.to_datetime(df.index * 1_000_000, unit="us", utc=True)
    df.index.name = "time"
    if channel == "bookTicker":
        df["mid"] = (df["bid_px"] + df["ask_px"]) / 2
        df["spread"] = df["ask_px"] - df["bid_px"]
    return df


def gaps(index: pd.DatetimeIndex, min_seconds: float = 10.0) -> pd.DataFrame:
    """Intervals longer than ``min_seconds`` between consecutive seconds that had data."""
    d = index.to_series().diff().dt.total_seconds()
    big = d[d > min_seconds]
    return pd.DataFrame({"from": index[index.get_indexer(big.index) - 1], "to": big.index,
                         "seconds": big.values}).reset_index(drop=True)
