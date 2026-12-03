"""The quality report must recover known, planted defects from synthetic files."""

import json

from collector import quality as Q
from collector.config import StreamSpec
from collector.schema import build_table
from collector.writer import HOUR_US, partition_dir, write_parquet_atomic

T0 = (1_796_036_400_000_000 // HOUR_US) * HOUR_US  # exact UTC hour
SEC = 1_000_000


def _write(root, spec, rows, run_id, seq):
    t = build_table(spec.channel, rows, symbol="BTCUSDT", venue=spec.venue, run_id=run_id)
    path = partition_dir(root, spec, rows[0][0] // HOUR_US) / f"part-{run_id}-{seq:06d}.parquet"
    write_parquet_atomic(t, path, compression="zstd", metadata={}, fsync=False)


def bbo(ts, uid, bid=100.0, ask=100.1, ex=True):
    return (ts, ts - 100_000 if ex else None, None, uid, bid, 1.0, ask, 1.0, 1, uid, 0)


def trade(ts, aid):
    return (ts, ts - 120_000, ts - 121_000, aid, 100.0, 0.5, False, aid, aid, None, 1, aid, 0)


def build_fixture(root):
    spot_bbo = StreamSpec("binance_spot", "bookTicker", "btcusdt@bookTicker", "BTCUSDT")
    um_trd = StreamSpec("binance_um", "aggTrade", "btcusdt@aggTrade", "BTCUSDT")
    # spot BBO: 1 msg/s for 0..59 s, then a 30 s hole, then 90..119 s; one crossed, one duplicate id.
    rows = [bbo(T0 + i * SEC, 1000 + i, ex=False) for i in range(60)]
    rows[10] = bbo(T0 + 10 * SEC, 1010, bid=100.2, ask=100.1, ex=False)  # crossed
    rows[20] = bbo(T0 + 20 * SEC, 1019, ex=False)  # duplicate of previous id
    _write(root, spot_bbo, rows, "20261130T110000Z-aaaa", 1)
    _write(root, spot_bbo, [bbo(T0 + i * SEC, 1000 + i, ex=False) for i in range(90, 120)], "20261130T110000Z-aaaa", 2)
    # perp trades: ids 1..50 then (across a file seam) jump to 55 => 4 missing; one jump of 2 inside.
    a = [trade(T0 + i * SEC, i + 1) for i in range(50)]
    _write(root, um_trd, a, "20261130T110000Z-aaaa", 3)
    b = [trade(T0 + (50 + i) * SEC, 55 + i) for i in range(30)]
    b[10] = trade(T0 + 60 * SEC, 66)  # previous is 64 => 1 missing
    b = b[:11] + [trade(T0 + (50 + i) * SEC, 56 + i) for i in range(11, 30)]
    _write(root, um_trd, b, "20261130T110000Z-aaaa", 4)
    # a corrupt file must be reported, not crash the report
    bad = partition_dir(root, um_trd, T0 // HOUR_US) / "part-20261130T110000Z-aaaa-000099.parquet"
    bad.write_bytes(b"PAR1 not really parquet")


def test_report_recovers_planted_defects(tmp_path):
    build_fixture(tmp_path)
    s = Q.scan_stream(tmp_path, "binance_spot", "bookTicker", None, None, 10.0)
    assert s.rows == 90 and s.files == 2
    assert len(s.gaps) == 1 and s.gaps[0] == (T0 + 59 * SEC, T0 + 90 * SEC)  # seam across files
    assert s.crossed == 1 and s.duplicate_ids == 1
    assert s.null_ts_exchange == 90 and not s.latency_ms
    assert s.gap_hist[">30s"] == 1 and s.gap_hist[">60s"] == 0

    t = Q.scan_stream(tmp_path, "binance_um", "aggTrade", None, None, 10.0)
    assert t.rows == 80 and len(t.corrupt) == 1
    assert t.agg_ids_missing == 4 + 1
    assert Q._hist_quantiles(t.latency_ms)["p50"] == 120  # ms
    assert t.negative_latency == 0


def test_window_filter_and_missing_streams(tmp_path):
    build_fixture(tmp_path)
    s = Q.scan_stream(tmp_path, "binance_spot", "bookTicker", T0 + 90 * SEC, None, 10.0)
    assert s.rows == 30 and not s.gaps
    report, stats = Q.run_report(tmp_path, None, None, None, 10.0)
    assert "binance_um.bookTicker | 0 |" in report  # absent stream shown as zero coverage
    assert "Corrupt / unreadable files" in report
    spot = next(x for x in stats if x.key == "binance_spot.bookTicker")
    assert spot.rows == 90


def test_union_length():
    assert Q._union_length([(0, 10), (5, 15), (20, 25)]) == 20
    assert Q._union_length([]) == 0


def test_events_summary(tmp_path):
    ev = [
        {"ts_utc": "2026-11-30T11:00:00.000+00:00", "event": "run_start", "run_id": "r1"},
        {"ts_utc": "2026-11-30T11:00:05.000+00:00", "event": "disconnected", "connection": "spot",
         "reason": "SSLCertVerificationError: [SSL] bad"},
        {"ts_utc": "2026-11-30T11:00:06.000+00:00", "event": "first_message", "stream": "binance_spot.aggTrade",
         "gap_since_previous_message_s": 1.5, "agg_ids_missing": 3},
    ]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(e) for e in ev) + "\n")
    out = Q.summarize_events(tmp_path, None, None)
    assert out["counts"]["run_start"] == 1
    assert out["disconnect_reasons"][("spot", "SSLCertVerificationError")] == 1
    assert out["seams"][0][2] == 1.5
