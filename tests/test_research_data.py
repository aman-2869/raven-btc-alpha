"""research.data on synthetic Parquet written through the collector's own writer helpers (never real capture)."""

import pandas as pd
import pytest

from collector.config import StreamSpec
from collector.schema import build_table
from collector.writer import HOUR_US, partition_dir, write_parquet_atomic
from research import data as D

T0 = 1_796_036_400_000_000  # 2026-11-30 10:20:00 UTC, in µs


def bbo(ts, bid, seq):
    return (ts, None, None, seq, bid, 1.0, bid + 0.01, 2.0, 1, seq, 0)


def write(root, rows, name):
    spec = StreamSpec("binance_spot", "bookTicker", "btcusdt@bookTicker", "BTCUSDT")
    d = partition_dir(root, spec, rows[0][0] // HOUR_US)
    d.mkdir(parents=True, exist_ok=True)
    t = build_table("bookTicker", rows, symbol="BTCUSDT", venue="binance_spot", run_id="20261130T000000Z-test")
    write_parquet_atomic(t, d / f"part-20261130T000000Z-test-{name:06d}.parquet", compression="zstd", metadata={}, fsync=False)


def test_per_second_merges_a_second_split_across_files_and_keeps_gaps(tmp_path):
    # second T0 is split over two files; the last quote of that second is in the second file
    write(tmp_path, [bbo(T0 + 100_000, 100.00, 1), bbo(T0 + 400_000, 100.05, 2)], 1)
    write(tmp_path, [bbo(T0 + 900_000, 100.10, 3), bbo(T0 + 1_200_000, 100.20, 4), bbo(T0 + 30_000_000, 99.0, 5)], 2)
    start, end = pd.Timestamp(T0, unit="us", tz="UTC"), pd.Timestamp(T0 + 60_000_000, unit="us", tz="UTC")
    s = D.per_second("bookTicker", "binance_spot", start, end, root=tmp_path)
    assert list(s["updates"]) == [3, 1, 1]
    assert s["bid_px"].iloc[0] == 100.10  # last quote of the split second, not the last of the first file
    assert s["spread"].round(4).tolist() == [0.01, 0.01, 0.01]
    g = D.gaps(s.index, min_seconds=10)
    assert len(g) == 1 and g["seconds"].iloc[0] == 29.0
    raw = D.load("bookTicker", "binance_spot", start, end, root=tmp_path)
    assert raw["recv_seq"].tolist() == [1, 2, 3, 4, 5] and str(raw["time"].dt.tz) == "UTC"


def test_holdout_is_refused_once_capture_end_is_set(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "CAPTURE_START", pd.Timestamp("2026-11-01 00:00", tz="UTC"))  # a capture that ended in the past
    monkeypatch.setattr(D, "CAPTURE_END", pd.Timestamp("2026-11-02 00:00", tz="UTC"))
    assert D.holdout_start() == pd.Timestamp("2026-11-01 19:12", tz="UTC")  # last 20% of 24 h
    with pytest.raises(ValueError, match="holdout"):
        D.per_second("bookTicker", "binance_spot", end="2026-11-01 20:00", root=tmp_path)
    s, e = D._window(None, None, allow_holdout=False)  # open-ended windows stop at the holdout start
    assert e == D._to_us(D.holdout_start())
