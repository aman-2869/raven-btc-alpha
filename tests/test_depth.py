"""End-to-end depth session against a local WebSocket server and a mocked REST snapshot.

Planted defect: a sequence gap mid-stream. Expected: valid states, then an
invalid marker naming the gap, a second snapshot, and valid states again with
a new sync_id. No internet needed.
"""

import asyncio
import functools
import json

import httpx
import pyarrow.dataset as ds
import websockets

from collector import depth as D
from collector import streams as ST
from collector.config import Config, StreamSpec
from collector.health import Health
from collector.schema import parse_depth_diff
from collector.writer import ParquetSink

BIDS = [[f"{100 - i}.00", "1.0"] for i in range(20)]
ASKS = [[f"{101 + i}.00", "1.0"] for i in range(20)]


def diff(U, u, E=1_796_036_938_000):
    return {"e": "depthUpdate", "E": E, "s": "BTCUSDT", "U": U, "u": u, "b": [["99.50", "2.0"]], "a": []}


def test_parse_depth_diff_keeps_wire_strings_and_typed_lists():
    row, d = parse_depth_diff(
        {"e": "depthUpdate", "E": 1_796_036_938_000, "T": 1_796_036_937_999, "s": "BTCUSDT", "U": 5, "u": 9, "pu": 4,
         "b": [["59711.10", "0.000"]], "a": [["59711.20", "1.5"]]},
        symbol="BTCUSDT", ts_local=1_796_036_938_100_000, recv_seq=1, session_id=1,
    )
    assert d.bids == [("59711.10", "0.000")] and d.pu == 4
    assert row[3:6] == (5, 9, 4) and row[6] == [59711.1] and row[7] == [0.0]


async def test_depth_session_resyncs_after_gap(tmp_path):
    cfg = Config(output=tmp_path / "data", log_dir=tmp_path / "logs", first_message_timeout=5, silence_warn=4,
                 silence_reconnect=5, backoff_min=0.05, backoff_max=0.1)
    (tmp_path / "data").mkdir()

    async def server(ws):
        # contiguous 99..120, then a gap (next U should be 121), then contiguous from 200
        seq = [(99, 101)] + [(i, i) for i in range(102, 121)] + [(200, 205)] + [(i, i) for i in range(206, 260)]
        for U, u in seq:
            await ws.send(json.dumps(diff(U, u)))
            await asyncio.sleep(0.01)
        await asyncio.sleep(3)

    calls = {"n": 0}

    def rest(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        L = 100 if calls["n"] == 1 else 210
        return httpx.Response(200, json={"lastUpdateId": L, "bids": BIDS, "asks": ASKS})

    async with websockets.serve(server, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        sym = "BTCUSDT"
        v = D.DepthVenue(
            "binance_spot", "spot", f"ws://127.0.0.1:{port}/ws", "http://rest.test/api/v3/depth",
            diff=StreamSpec("binance_spot", "depthDiff", "btcusdt@depth@100ms", sym),
            snapshot=StreamSpec("binance_spot", "depthSnapshot", "rest:depth", sym),
            book=StreamSpec("binance_spot", "bookTop", "derived:bookTop", sym),
        )
        health = Health([v.diff], run_id="t", log_dir=cfg.log_dir, output=cfg.output)
        sink = ParquetSink(cfg.output, "t", flush_rows=10_000, flush_seconds=60, max_pending_rows=100_000,
                           on_persisted=health.on_persisted, fsync=False)
        ctx = ST.Context(cfg=cfg, sink=sink, health=health, stop=asyncio.Event())
        opts = D.DepthOptions(min_snapshot_interval=0.05, snapshot_delay=0.05)
        async with httpx.AsyncClient(transport=httpx.MockTransport(rest)) as http:
            task = asyncio.create_task(
                ST.run_connection(ctx, v.conn, session_fn=functools.partial(D.depth_session, v=v, opts=opts, http=http))
            )
            await asyncio.sleep(1.5)
            ctx.stop.set()
            await asyncio.wait_for(task, 5)
        await sink.close()
        health.close()

    book = ds.dataset(cfg.output / "bookTop", partitioning="hive").to_table().sort_by("recv_seq").to_pylist()
    valid = [r for r in book if r["book_valid"]]
    invalid = [r for r in book if not r["book_valid"]]
    assert calls["n"] == 2  # initial snapshot + one resync
    assert any("sequence gap" in (r["invalid_reason"] or "") for r in invalid)
    assert {r["sync_id"] for r in valid} == {1, 2}
    assert all(r["ts_available"] >= r["ts_local"] for r in valid)
    assert valid[0]["bid_px_1"] == 100.0 and valid[0]["bid_px_2"] == 99.5  # diff level applied on top of snapshot
    # after the resync the first state must come from diffs bridging L=210 (U<=211<=u)
    first_after = min(r["update_id"] for r in valid if r["sync_id"] == 2)
    assert first_after == 211
    diffs = ds.dataset(cfg.output / "depthDiff", partitioning="hive").to_table()
    snaps = ds.dataset(cfg.output / "depthSnapshot", partitioning="hive").to_table()
    assert diffs.num_rows == 1 + 19 + 1 + 54 and snaps.num_rows == 2
    events = [json.loads(x) for x in (cfg.log_dir / "events.jsonl").read_text().splitlines()]
    assert [e["sync_id"] for e in events if e["event"] == "book_synced"] == [1, 2]
