"""Routing, per-message handling and reconnect/watchdog behaviour.

The reconnect tests use a local websockets server on 127.0.0.1, so no
internet access is needed and the timing is deterministic enough to assert on.
"""

import asyncio
import copy
import json

import pytest
import websockets

from collector import streams as ST
from collector.config import Config, ConnectionSpec, default_connections
from collector.health import Health
from collector.writer import ParquetSink

SPOT, UM_PUBLIC, UM_MARKET = default_connections()


def test_default_routing_matches_current_binance_docs():
    assert SPOT.url == "wss://stream.binance.com:9443/stream?streams=btcusdt@bookTicker/btcusdt@aggTrade"
    assert UM_PUBLIC.url == "wss://fstream.binance.com/public/ws/btcusdt@bookTicker"
    assert UM_MARKET.url == "wss://fstream.binance.com/market/ws/btcusdt@aggTrade"  # aggTrade is NOT on /public
    assert {s.key for c in (SPOT, UM_PUBLIC, UM_MARKET) for s in c.streams} == {
        "binance_spot.bookTicker",
        "binance_spot.aggTrade",
        "binance_um.bookTicker",
        "binance_um.aggTrade",
    }


def test_route_wrapped_by_stream_name_even_without_event_type(payloads):
    kind, spec, data = ST.route(SPOT, payloads["spot_book_ticker_wrapped"])
    assert kind == "data" and spec.key == "binance_spot.bookTicker" and "e" not in data
    kind, spec, _ = ST.route(SPOT, payloads["spot_agg_trade_wrapped"])
    assert kind == "data" and spec.key == "binance_spot.aggTrade"
    assert ST.route(SPOT, {"stream": "btcusdt@depth", "data": {}})[0] == "unrouted"


def test_route_raw_and_reject_mismatched_event(payloads):
    assert ST.route(UM_PUBLIC, payloads["um_book_ticker"])[0:2] == ("data", UM_PUBLIC.streams[0])
    assert ST.route(UM_PUBLIC, payloads["um_agg_trade"])[0] == "unrouted"  # wrong channel on this socket
    assert ST.route(UM_MARKET, {"result": None, "id": 1})[0] == "control"
    assert ST.route(UM_MARKET, {"e": "serverShutdown", "E": 1, "T": 2})[0] == "shutdown"
    assert ST.route(SPOT, [1, 2])[0] == "unrouted"


@pytest.fixture
def ctx(tmp_path):
    cfg = Config(output=tmp_path / "data", log_dir=tmp_path / "logs")
    specs = [s for c in default_connections() for s in c.streams]
    (tmp_path / "data").mkdir()
    health = Health(specs, run_id="t", log_dir=cfg.log_dir, output=cfg.output)
    sink = ParquetSink(cfg.output, "t", flush_rows=100, flush_seconds=60, max_pending_rows=1000, fsync=False)
    c = ST.Context(cfg=cfg, sink=sink, health=health, stop=asyncio.Event())
    yield c
    health.close()
    sink._executor.shutdown()


def feed(ctx, conn, obj, ts, seq, session=1, seen=None):
    seen = set() if seen is None else seen
    ST.handle_message(ctx, conn, json.dumps(obj), ts, 0.0, seq, session, {}, seen)
    return seen


def test_handle_counts_parsed_malformed_and_unrouted(ctx, payloads):
    seen = feed(ctx, UM_PUBLIC, payloads["um_book_ticker"], 1_796_036_938_000_000, 1)
    bad = copy.deepcopy(payloads["um_book_ticker"])
    bad["b"] = "NaN"
    feed(ctx, UM_PUBLIC, bad, 1_796_036_938_000_001, 2, seen=seen)
    ST.handle_message(ctx, UM_PUBLIC, "not json", 1, 0.0, 3, 1, {}, seen)
    st = ctx.health.streams["binance_um.bookTicker"]
    assert (st.received, st.parsed, st.malformed) == (2, 1, 1)
    assert ctx.health.unrouted == 1 and len(st.malformed_samples) == 1
    assert ctx.sink.accepted_rows == 1


def test_agg_id_seam_across_reconnect_is_quantified(ctx, payloads):
    t = copy.deepcopy(payloads["um_agg_trade"])
    feed(ctx, UM_MARKET, t, 1_796_036_938_000_000, 1, session=1)
    t2 = dict(t, a=t["a"] + 4)  # 3 aggregate trades missed while reconnecting
    feed(ctx, UM_MARKET, t2, 1_796_036_940_000_000, 2, session=2)  # new session => new seen-set
    st = ctx.health.streams["binance_um.aggTrade"]
    assert st.id_gap_missing == 3 and st.gaps == 1 and st.gap_max_us == 2_000_000
    assert st.flag_counts["id_gap"] == 1


def test_server_shutdown_notice_triggers_reconnect(ctx):
    with pytest.raises(ST.ServerShutdown):
        feed(ctx, UM_MARKET, {"e": "serverShutdown", "E": 1, "T": 2}, 1, 1)


# --- reconnect / watchdog with a local server ---------------------------------
BBO_MSG = {"stream": "btcusdt@bookTicker", "data": {"u": 1, "s": "BTCUSDT", "b": "1.0", "B": "1", "a": "1.1", "A": "1"}}


async def _run_against(server_handler, ctx, conn, seconds):
    async with websockets.serve(server_handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        conn = ConnectionSpec(conn.name, f"ws://127.0.0.1:{port}/x", conn.streams, conn.wrapped)
        task = asyncio.create_task(ST.run_connection(ctx, conn))
        await asyncio.sleep(seconds)
        ctx.stop.set()
        await asyncio.wait_for(task, 5)


def _fast(ctx, **kw):
    ctx.cfg.first_message_timeout = kw.get("first", 1.0)
    ctx.cfg.silence_warn = kw.get("warn", 0.5)
    ctx.cfg.silence_reconnect = kw.get("silence", 1.5)
    ctx.cfg.backoff_min = 0.05
    ctx.cfg.backoff_max = 0.1


def _events(ctx):
    return [json.loads(line) for line in ctx.health.events.path.read_text().splitlines()]


async def test_silent_stream_on_busy_combined_socket_forces_reconnect(ctx):
    """bookTicker flows constantly, aggTrade never arrives: must not be masked."""
    _fast(ctx)
    sessions = []

    async def handler(ws):
        sessions.append(1)
        try:
            while True:
                await ws.send(json.dumps(BBO_MSG))
                await asyncio.sleep(0.02)
        except websockets.ConnectionClosed:
            pass

    await _run_against(handler, ctx, SPOT, 3.0)
    ev = _events(ctx)
    reasons = [e["reason"] for e in ev if e["event"] == "disconnected"]
    assert any("binance_spot.aggTrade: no first message" in r for r in reasons)
    assert len(sessions) >= 2  # it reconnected
    assert ctx.health.streams["binance_spot.bookTicker"].parsed > 10


async def test_stream_going_silent_after_data_forces_reconnect(ctx):
    _fast(ctx, first=5.0)
    conn = ConnectionSpec("one", "x", (SPOT.streams[0],), True)

    async def handler(ws):
        await ws.send(json.dumps(BBO_MSG))
        await asyncio.sleep(10)  # then silence, but keep the socket open

    await _run_against(handler, ctx, conn, 2.5)
    ev = _events(ctx)
    assert any("silent for" in e.get("reason", "") for e in ev if e["event"] == "disconnected")
    assert any(e["event"] == "stream_silence_warning" for e in ev)


async def test_reconnects_after_server_drops_connection(ctx):
    _fast(ctx, first=5.0, silence=5.0, warn=4.0)
    conn = ConnectionSpec("one", "x", (SPOT.streams[0],), True)
    count = {"n": 0}

    async def handler(ws):
        count["n"] += 1
        await ws.send(json.dumps(BBO_MSG))
        await ws.close(code=1001, reason="going away")  # like Binance's 24h rotation

    await _run_against(handler, ctx, conn, 1.0)
    assert count["n"] >= 2
    firsts = [e for e in _events(ctx) if e["event"] == "first_message"]
    assert firsts[0]["gap_since_previous_message_s"] is None
    assert firsts[1]["gap_since_previous_message_s"] is not None  # seam recorded


def test_tls_verification_is_on_and_uses_certifi():
    import certifi

    ctx = ST.make_ssl_context()
    assert ctx.verify_mode == ST.ssl.CERT_REQUIRED and ctx.check_hostname
    assert ctx.cert_store_stats()["x509_ca"] > 0  # bundle loaded even if Python's own store is empty
    assert certifi.where().endswith("cacert.pem")
