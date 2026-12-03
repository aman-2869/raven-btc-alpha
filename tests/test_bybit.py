"""Bybit parsers (on real recorded payloads) and an end-to-end session against a local server."""

import asyncio
import copy
import functools
import json
from pathlib import Path

import pyarrow.dataset as ds
import pytest

from collector import bybit as B
from collector import streams as ST
from collector.config import Config
from collector.health import Health
from collector.schema import (
    FLAG_CROSSED,
    FLAG_DUPLICATE_ID,
    FLAG_EXCHANGE_AFTER_LOCAL,
    FLAG_ID_GAP,
    FLAG_ID_REGRESSION,
    ParseError,
)
from collector.writer import ParquetSink

FX = json.loads((Path(__file__).parent / "fixtures" / "bybit_payloads.json").read_text())
SYM = "BTCUSDT"


def kw(ts_local, state=None, **extra):
    return dict(symbol=SYM, ts_local=ts_local, recv_seq=7, session_id=1, state=state or B.BybitStreamState(), **extra)


def late(msg, ms=110):
    """A receive time `ms` after the message's own timestamp."""
    return (msg["ts"] + ms) * 1000


# --------------------------------------------------------------------------- bbo
def test_bbo_real_spot_payload_columns_and_exchange_times():
    m = FX["spot_bbo"][0]
    rows, missing = B.parse_bbo(m, **kw(late(m)))
    (row,) = rows
    r = dict(zip(B.ROW_FIELDS["bbo"], row))
    assert r["ts_exchange"] == m["ts"] * 1000 and r["ts_trade"] == m["cts"] * 1000  # ms -> µs exactly once
    assert r["update_id"] == m["data"]["u"] and r["seq"] == m["data"]["seq"]
    assert r["bid_px"] == float(m["data"]["b"][0][0]) and r["ask_qty"] == float(m["data"]["a"][0][1])
    assert r["flags"] == 0 and missing == 0


def test_bbo_consecutive_real_messages_have_no_flags():
    st = B.BybitStreamState()
    for cat in ("spot", "linear"):
        st = B.BybitStreamState()
        for m in FX[f"{cat}_bbo"]:
            (row,), missing = B.parse_bbo(m, **kw(late(m), st))
            assert row[-1] == 0 and missing == 0
        assert st.prev_id == FX[f"{cat}_bbo"][-1]["data"]["u"]


def test_bbo_resend_gap_and_restart_are_flagged():
    m = FX["spot_bbo"][0]
    u = m["data"]["u"]
    st = B.BybitStreamState(prev_id=u)
    (row,), _ = B.parse_bbo(m, **kw(late(m), st))  # 3-second resend: same u
    assert row[-1] & FLAG_DUPLICATE_ID
    gap = copy.deepcopy(m)
    gap["data"]["u"] = u + 5
    (row,), missing = B.parse_bbo(gap, **kw(late(m), st))
    assert row[-1] & FLAG_ID_GAP and missing == 4 and st.prev_id == u + 5
    restart = copy.deepcopy(m)
    restart["data"]["u"] = 1
    (row,), _ = B.parse_bbo(restart, **kw(late(m), st))
    assert row[-1] & FLAG_ID_REGRESSION and st.prev_id == u + 5


def test_bbo_crossed_and_clock_flags():
    m = copy.deepcopy(FX["linear_bbo"][0])
    m["data"]["b"][0][0] = str(float(m["data"]["a"][0][0]) + 1)
    (row,), _ = B.parse_bbo(m, **kw(m["ts"] * 1000 - 5_000))  # received 5 ms *before* Bybit's ts
    assert row[-1] & FLAG_CROSSED and row[-1] & FLAG_EXCHANGE_AFTER_LOCAL


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.update(type="delta"),
        lambda m: m["data"].update(s="ETHUSDT"),
        lambda m: m["data"].update(b=[]),
        lambda m: m["data"].update(a=[["1", "1"], ["2", "1"]]),
        lambda m: m["data"].update(b=[["abc", "1"]]),
        lambda m: m["data"].pop("u"),
        lambda m: m.pop("ts"),
        lambda m: m.update(ts=1796049675),  # seconds, not ms
    ],
)
def test_bbo_rejects_bad_payloads_without_touching_state(mutate):
    m = copy.deepcopy(FX["spot_bbo"][0])
    mutate(m)
    st = B.BybitStreamState(prev_id=5)
    with pytest.raises(ParseError):
        B.parse_bbo(m, **kw(late(FX["spot_bbo"][0]), st))
    assert st.prev_id == 5


# --------------------------------------------------------------------------- trades
def test_spot_trades_real_payload():
    m = FX["spot_trade_multi"]
    rows, missing = B.parse_trades(m, **kw(late(m)))
    assert len(rows) == len(m["data"]) and missing == 0
    for pos, (row, t) in enumerate(zip(rows, m["data"])):
        r = dict(zip(B.ROW_FIELDS["trade"], row))
        assert r["trade_id"] == t["i"] and r["trade_id_num"] == int(t["i"])
        assert r["ts_trade"] == t["T"] * 1000 and r["ts_exchange"] == m["ts"] * 1000
        assert r["is_buyer_maker"] == (t["S"] == "Sell")  # taker sold <=> buyer was maker
        assert r["msg_pos"] == pos and r["flags"] == 0 and r["recv_seq"] == 7


def test_spot_trade_id_gap_counts_exact_loss():
    m = copy.deepcopy(FX["spot_trade_multi"])
    first = int(m["data"][0]["i"])
    st = B.BybitStreamState(prev_id=first - 4)  # 3 trades (first-3 .. first-1) were never received
    rows, missing = B.parse_trades(m, **kw(late(m), st))
    assert missing == 3 and rows[0][-1] & FLAG_ID_GAP and not rows[1][-1] & FLAG_ID_GAP
    assert st.prev_id == int(m["data"][-1]["i"])


def test_linear_trades_uuid_ids_use_seq_regression():
    m = FX["linear_trade_multi"]
    rows, missing = B.parse_trades(m, **kw(late(m)))
    r = dict(zip(B.ROW_FIELDS["trade"], rows[0]))
    assert r["trade_id_num"] is None and r["tick_direction"] == m["data"][0]["L"] and missing == 0
    assert all(row[-1] == 0 for row in rows)
    st = B.BybitStreamState(prev_seq=m["data"][0]["seq"] + 10**6)
    rows, _ = B.parse_trades(m, **kw(late(m), st))
    assert rows[0][-1] & FLAG_ID_REGRESSION


def test_trades_all_or_nothing():
    m = copy.deepcopy(FX["spot_trade_multi"])
    m["data"][-1]["S"] = "Maybe"
    st = B.BybitStreamState(prev_id=1, prev_seq=1)
    with pytest.raises(ParseError):
        B.parse_trades(m, **kw(late(m), st))
    assert (st.prev_id, st.prev_seq) == (1, 1)


# --------------------------------------------------------------------------- end to end
def _make(tmp_path, venue):
    cfg = Config(output=tmp_path / "data", log_dir=tmp_path / "logs", first_message_timeout=5, silence_warn=4,
                 silence_reconnect=5, backoff_min=0.05, backoff_max=0.1)
    (tmp_path / "data").mkdir()
    health = Health([venue.bbo, venue.trade], run_id="t", log_dir=cfg.log_dir, output=cfg.output)
    sink = ParquetSink(cfg.output, "t", flush_rows=10_000, flush_seconds=60, max_pending_rows=100_000,
                       on_persisted=health.on_persisted, fsync=False)
    return cfg, health, sink


async def test_session_subscribes_stores_rows_and_answers_pings(tmp_path):
    seen = {"sub": None, "pings": 0}

    async def server(ws):
        seen["sub"] = json.loads(await ws.recv())
        await ws.send(json.dumps(FX["spot_subscribe_ack"]))
        for m in FX["spot_bbo"]:
            await ws.send(json.dumps(m))
        await ws.send(json.dumps(FX["spot_trade_multi"]))
        async for raw in ws:  # count application pings, answer like Bybit
            if json.loads(raw).get("op") == "ping":
                seen["pings"] += 1
                await ws.send(json.dumps(FX["spot_pong"]))

    import websockets

    async with websockets.serve(server, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        (v, _) = B.bybit_venues(SYM, host=f"ws://127.0.0.1:{port}")
        cfg, health, sink = _make(tmp_path, v)
        ctx = ST.Context(cfg=cfg, sink=sink, health=health, stop=asyncio.Event())
        task = asyncio.create_task(ST.run_connection(
            ctx, v.conn, session_fn=functools.partial(B.bybit_session, v=v, app_ping_seconds=0.2)))
        await asyncio.sleep(0.8)
        ctx.stop.set()
        await asyncio.wait_for(task, 5)
        await sink.close()
        health.close()

    assert seen["sub"]["op"] == "subscribe" and seen["sub"]["args"] == ["orderbook.1.BTCUSDT", "publicTrade.BTCUSDT"]
    assert seen["pings"] >= 2
    bbo = ds.dataset(cfg.output / "bbo", partitioning="hive").to_table()
    trades = ds.dataset(cfg.output / "trade", partitioning="hive").to_table()
    assert bbo.num_rows == 3 and trades.num_rows == len(FX["spot_trade_multi"]["data"])
    assert bbo.schema.field("ts_trade").type == B.BYBIT_BBO_SCHEMA.field("ts_trade").type
    assert set(bbo.column("venue").to_pylist()) == {"bybit_spot"}
    assert health.unrouted == 0 and all(s.malformed == 0 for s in health.streams.values())
    events = [json.loads(x) for x in (cfg.log_dir / "events.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events].count("subscribed") == 1


async def test_rejected_subscription_reconnects_with_reason(tmp_path):
    async def server(ws):
        await ws.recv()
        await ws.send(json.dumps({"success": False, "ret_msg": "error:handler not found", "op": "subscribe"}))
        await asyncio.sleep(5)

    import websockets

    async with websockets.serve(server, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        (_, v) = B.bybit_venues(SYM, host=f"ws://127.0.0.1:{port}")
        cfg, health, sink = _make(tmp_path, v)
        ctx = ST.Context(cfg=cfg, sink=sink, health=health, stop=asyncio.Event())
        task = asyncio.create_task(ST.run_connection(ctx, v.conn, session_fn=functools.partial(B.bybit_session, v=v)))
        await asyncio.sleep(0.6)
        ctx.stop.set()
        await asyncio.wait_for(task, 5)
        await sink.close()
        health.close()
    events = [json.loads(x) for x in (cfg.log_dir / "events.jsonl").read_text().splitlines()]
    reasons = [e["reason"] for e in events if e["event"] == "disconnected"]
    assert len(reasons) >= 2 and "SubscribeRejected" in reasons[0] and "handler not found" in reasons[0]
