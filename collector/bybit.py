"""Optional Bybit collector for cross-exchange comparison: ``python -m collector.bybit --help``.

Runs as a **separate process** with its own output root (default ``data/bybit``),
log directory and lock, so it can be started, stopped or crash without touching
the mandatory Binance capture. It reuses the same writer, health monitor,
reconnect loop and silence watchdog.

Venues (Bybit v5 public WebSocket, no authentication):

* ``bybit_spot``   ``wss://stream.bybit.com/v5/public/spot``    BTCUSDT spot
* ``bybit_linear`` ``wss://stream.bybit.com/v5/public/linear``  BTCUSDT USDT perpetual

Per venue, one connection subscribed to two topics:

* ``orderbook.1.BTCUSDT`` -> channel ``bbo``: best bid/ask. Every message is a
  full top-of-book snapshot (verified live: 3,516 of 3,516 messages were
  ``type=snapshot`` with exactly one bid and one ask). Anything else is
  rejected as malformed and counted, never half-applied.
* ``publicTrade.BTCUSDT`` -> channel ``trade``: one row per trade; a message can
  carry many trades (up to 46 seen live).

Timestamps (all int64 microseconds since epoch, UTC)
----------------------------------------------------
* ``ts_local``    our receive time, stamped before JSON decoding (as for Binance).
  The only time at which the data was *known to us*: use it for as-of joins.
* ``ts_exchange`` Bybit message time ``ts`` (when Bybit's system produced the
  push). Same meaning as Binance's event time ``E``.
* ``ts_trade``    Bybit matching-engine time: ``cts`` for the book, ``T`` for
  trades. Same meaning as Binance's transaction time ``T``. Use these to line
  up the two exchanges on *their own* clocks, free of our network delay.
  Measured live: ``ts`` is ~2 ms after ``cts``/``T``; our receipt is ~110 ms
  after ``ts`` (Binance: ~130 ms), which includes any offset between our clock
  and Bybit's.

Ids and anomaly flags (same bitmask as the Binance datasets)
------------------------------------------------------------
* ``bbo.update_id`` = ``u``. Equal IDs can be expected unchanged snapshots.
  Regressions are flagged; u=1 resets the high-water mark after a service
  restart. Jumps are not counted as definite lost messages: the level-1 API
  does not promise every internal update is delivered.
* ``trade``: spot trade ids are numeric and consecutive (verified live), stored
  in ``trade_id_num`` and checked for gaps exactly like Binance aggTrade ids.
  Perpetual trade ids are UUIDs: no gap detection is possible, only ``seq``
  (Bybit's cross sequence) regressions are flagged.
* ``is_buyer_maker`` is derived from Bybit's taker side ``S``: ``Sell`` (the
  aggressor sold) <=> buyer was maker <=> True, matching Binance's ``m``.

Keepalive: the library's protocol pings, plus Bybit's recommended application
ping ``{"op":"ping"}`` every 20 s. A rejected subscription raises
``SubscribeRejected`` and the connection is retried with backoff.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import logging
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
from websockets.exceptions import WebSocketException

from .app import Job, launch
from .config import Config, ConnectionSpec, StreamSpec
from .health import utc_iso
from .schema import (
    CONST_FIELDS,
    FLAG_CROSSED,
    FLAG_EXCHANGE_AFTER_LOCAL,
    FLAG_ID_GAP,
    FLAG_ID_REGRESSION,
    FLAG_LOCAL_CLOCK_REGRESSION,
    FLAG_ZERO_QTY,
    FLAG_ZERO_SPREAD,
    ROW_FIELDS,
    SCHEMAS,
    ParseError,
    _COMMON_HEAD,
    _COMMON_TAIL,
    _id_flags,
    _ts_ms_to_us,
)
from .streams import Context, _watchdog, run_connection, ws_connect

log = logging.getLogger(__name__)

BYBIT_HOST = "wss://stream.bybit.com"
APP_PING_SECONDS = 20.0

# ---------------------------------------------------------------------------
# Schemas (registered in the shared SCHEMAS registry so the writer can build tables)
# ---------------------------------------------------------------------------
BYBIT_BBO_SCHEMA = pa.schema(
    _COMMON_HEAD
    + [
        pa.field("update_id", pa.int64(), nullable=False),  # u
        pa.field("seq", pa.int64(), nullable=True),  # Bybit cross sequence
        pa.field("bid_px", pa.float64(), nullable=False),
        pa.field("bid_qty", pa.float64(), nullable=False),
        pa.field("ask_px", pa.float64(), nullable=False),
        pa.field("ask_qty", pa.float64(), nullable=False),
    ]
    + _COMMON_TAIL
)

BYBIT_TRADE_SCHEMA = pa.schema(
    _COMMON_HEAD
    + [
        pa.field("trade_id", pa.string(), nullable=False),  # as sent (numeric on spot, UUID on linear)
        pa.field("trade_id_num", pa.int64(), nullable=True),  # numeric ids only
        pa.field("seq", pa.int64(), nullable=True),
        pa.field("price", pa.float64(), nullable=False),
        pa.field("qty", pa.float64(), nullable=False),
        pa.field("is_buyer_maker", pa.bool_(), nullable=False),
        pa.field("tick_direction", pa.string(), nullable=True),  # L (linear only)
        pa.field("block_trade", pa.bool_(), nullable=True),  # BT
        pa.field("rpi", pa.bool_(), nullable=True),  # RPI: retail price improvement order
        pa.field("msg_pos", pa.int16(), nullable=False),  # position within the message
    ]
    + _COMMON_TAIL
)

SCHEMAS.update({"bbo": BYBIT_BBO_SCHEMA, "trade": BYBIT_TRADE_SCHEMA})
for _ch in ("bbo", "trade"):
    ROW_FIELDS[_ch] = tuple(f.name for f in SCHEMAS[_ch] if f.name not in CONST_FIELDS)

_INT64_MAX = 2**63 - 1


# ---------------------------------------------------------------------------
# Parsing (pure apart from the explicit state object)
# ---------------------------------------------------------------------------
@dataclass
class BybitStreamState:
    """Per-stream continuity state that survives reconnects within one run."""

    prev_id: int | None = None  # bbo: u; spot trades: numeric trade id
    prev_seq: int | None = None  # trades without numeric ids: cross sequence


def _num(v: Any, name: str, *, positive: bool) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ParseError(f"non-numeric {name}: {v!r}") from None
    if not math.isfinite(x) or (x <= 0 if positive else x < 0):
        raise ParseError(f"invalid {name}={x!r}")
    return x


def _level(side: Any, name: str) -> tuple[float, float]:
    if not (isinstance(side, list) and len(side) == 1 and isinstance(side[0], list) and len(side[0]) >= 2):
        raise ParseError(f"expected exactly one {name} level, got {side!r}")
    return _num(side[0][0], f"{name}_px", positive=True), _num(side[0][1], f"{name}_qty", positive=False)


def _opt_int(d: dict, key: str) -> int | None:
    v = d.get(key)
    if v is None:
        return None
    if type(v) is not int:
        raise ParseError(f"non-integer {key!r}: {v!r}")
    return v


def _opt_bool(d: dict, key: str) -> bool | None:
    v = d.get(key)
    if v is None or isinstance(v, bool):
        return v
    raise ParseError(f"non-boolean {key!r}: {v!r}")


def _local_flags(ts_local: int, prev_ts_local: int | None, *exchange_times: int | None) -> int:
    flags = 0
    if any(t is not None and t > ts_local for t in exchange_times):
        flags |= FLAG_EXCHANGE_AFTER_LOCAL
    if prev_ts_local is not None and ts_local < prev_ts_local:
        flags |= FLAG_LOCAL_CLOCK_REGRESSION
    return flags


def parse_bbo(
    msg: dict[str, Any],
    *,
    symbol: str,
    ts_local: int,
    recv_seq: int,
    session_id: int,
    state: BybitStreamState,
    prev_ts_local: int | None = None,
) -> tuple[list[tuple], int]:
    """orderbook.1 message -> ([row], ids_missing). Updates ``state`` only on success."""
    if msg.get("type") != "snapshot":
        raise ParseError(f"unexpected orderbook.1 type {msg.get('type')!r} (only snapshots expected at depth 1)")
    d = msg.get("data")
    if not isinstance(d, dict):
        raise ParseError("missing data object")
    if d.get("s") != symbol:
        raise ParseError(f"unexpected symbol {d.get('s')!r} (want {symbol!r})")
    ts_exchange = _ts_ms_to_us(msg, "ts")
    if ts_exchange is None:
        raise ParseError("missing field 'ts'")
    ts_engine = _ts_ms_to_us(msg, "cts")
    u = _opt_int(d, "u")
    if u is None:
        raise ParseError("missing field 'u'")
    seq = _opt_int(d, "seq")
    bid_px, bid_qty = _level(d.get("b"), "bid")
    ask_px, ask_qty = _level(d.get("a"), "ask")

    flags = _local_flags(ts_local, prev_ts_local, ts_exchange, ts_engine)
    if bid_px > ask_px:
        flags |= FLAG_CROSSED
    elif bid_px == ask_px:
        flags |= FLAG_ZERO_SPREAD
    if bid_qty == 0 or ask_qty == 0:
        flags |= FLAG_ZERO_QTY
    # Level-1 update IDs are ordered, but the API does not promise that every
    # internal update is pushed. A jump is not a count of lost messages.
    flags |= _id_flags(u, state.prev_id, consecutive=False)
    missing = 0

    row = (ts_local, ts_exchange, ts_engine, u, seq, bid_px, bid_qty, ask_px, ask_qty, session_id, recv_seq, flags)
    if state.prev_id is None or u > state.prev_id or u == 1:
        state.prev_id = u
    return [row], missing


def parse_trades(
    msg: dict[str, Any],
    *,
    symbol: str,
    ts_local: int,
    recv_seq: int,
    session_id: int,
    state: BybitStreamState,
    prev_ts_local: int | None = None,
) -> tuple[list[tuple], int]:
    """publicTrade message -> (rows, trade ids missing). All-or-nothing; state updated only on success."""
    data = msg.get("data")
    if not isinstance(data, list) or not data:
        raise ParseError("missing or empty trade list")
    ts_exchange = _ts_ms_to_us(msg, "ts")
    if ts_exchange is None:
        raise ParseError("missing field 'ts'")
    if len(data) > 32767:
        raise ParseError(f"implausible trade count {len(data)}")
    prev_id, prev_seq = state.prev_id, state.prev_seq
    rows, missing = [], 0
    base_flags = _local_flags(ts_local, prev_ts_local, ts_exchange)
    for pos, t in enumerate(data):
        if not isinstance(t, dict):
            raise ParseError(f"trade entry is not an object: {t!r}")
        if t.get("s") != symbol:
            raise ParseError(f"unexpected symbol {t.get('s')!r} (want {symbol!r})")
        ts_trade = _ts_ms_to_us(t, "T")
        if ts_trade is None:
            raise ParseError("missing field 'T'")
        tid = t.get("i")
        if not isinstance(tid, str) or not tid:
            raise ParseError(f"invalid trade id {tid!r}")
        tid_num = int(tid) if tid.isdigit() and int(tid) <= _INT64_MAX else None
        side = t.get("S")
        if side not in ("Buy", "Sell"):
            raise ParseError(f"invalid taker side {side!r}")
        price = _num(t.get("p"), "price", positive=True)
        qty = _num(t.get("v"), "qty", positive=False)
        seq = _opt_int(t, "seq")
        tick = t.get("L")
        if tick is not None and not isinstance(tick, str):
            raise ParseError(f"invalid tick direction {tick!r}")

        flags = base_flags | (FLAG_EXCHANGE_AFTER_LOCAL if ts_trade > ts_local else 0)
        if qty == 0:
            flags |= FLAG_ZERO_QTY
        if tid_num is not None:
            idf = _id_flags(tid_num, prev_id, consecutive=True)
            flags |= idf
            if idf & FLAG_ID_GAP:
                missing += tid_num - prev_id - 1
            if prev_id is None or tid_num > prev_id:
                prev_id = tid_num
        elif seq is not None:
            if prev_seq is not None and seq < prev_seq:
                flags |= FLAG_ID_REGRESSION
        if seq is not None and (prev_seq is None or seq > prev_seq):
            prev_seq = seq
        rows.append((
            ts_local, ts_exchange, ts_trade, tid, tid_num, seq, price, qty, side == "Sell", tick,
            _opt_bool(t, "BT"), _opt_bool(t, "RPI"), pos, session_id, recv_seq, flags,
        ))
    state.prev_id, state.prev_seq = prev_id, prev_seq
    return rows, missing


PARSERS = {"bbo": parse_bbo, "trade": parse_trades}


# ---------------------------------------------------------------------------
# Venues and connection sessions
# ---------------------------------------------------------------------------
class SubscribeRejected(WebSocketException):
    """Bybit answered a subscribe/ping request with success=false."""


@dataclass(frozen=True)
class BybitVenue:
    venue: str
    category: str  # "spot" | "linear"
    url: str
    bbo: StreamSpec
    trade: StreamSpec

    @property
    def conn(self) -> ConnectionSpec:
        return ConnectionSpec(self.venue, self.url, (self.bbo, self.trade), wrapped=False)

    @property
    def by_topic(self) -> dict[str, StreamSpec]:
        return {self.bbo.wire_name: self.bbo, self.trade.wire_name: self.trade}


def bybit_venues(symbol: str = "BTCUSDT", host: str = BYBIT_HOST) -> list[BybitVenue]:
    return [
        BybitVenue(
            venue,
            category,
            f"{host}/v5/public/{category}",
            bbo=StreamSpec(venue, "bbo", f"orderbook.1.{symbol}", symbol),
            trade=StreamSpec(venue, "trade", f"publicTrade.{symbol}", symbol),
        )
        for venue, category in (("bybit_spot", "spot"), ("bybit_linear", "linear"))
    ]


def handle_message(
    ctx: Context,
    v: BybitVenue,
    raw: str | bytes,
    ts_local: int,
    mono: float,
    recv_seq: int,
    session_id: int,
    session_last: dict[str, float],
    first_seen: set[str],
) -> None:
    """Decode, route, parse and buffer one Bybit message. Raises SubscribeRejected on a rejected request."""
    health = ctx.health
    try:
        obj = json.loads(raw)
    except ValueError as e:
        health.on_malformed(None, raw, e)
        return
    if not isinstance(obj, dict):
        health.on_malformed(None, raw, ValueError(f"unrouted message on {v.conn.name}"))
        return
    topic = obj.get("topic")
    if topic is None:
        if "op" in obj:  # subscribe ack, pong, or error reply
            if obj.get("success") is False:
                raise SubscribeRejected(f"op={obj.get('op')!r} rejected: {obj.get('ret_msg')!r}")
            if obj.get("op") == "subscribe":
                health.events.emit("subscribed", connection=v.conn.name, session_id=session_id,
                                   conn_id=obj.get("conn_id"))
            return
        health.on_malformed(None, raw, ValueError(f"unrouted message on {v.conn.name}"))
        return
    spec = v.by_topic.get(topic)
    if spec is None:
        health.on_malformed(None, raw, ValueError(f"unexpected topic {topic!r} on {v.conn.name}"))
        return

    st = health.streams[spec.key]
    prev_last_us = st.last_recv_us
    health.on_message(st, ts_local, mono)
    session_last[spec.key] = mono
    state = ctx.stream_state.setdefault(spec.key, BybitStreamState())
    try:
        rows, missing = PARSERS[spec.channel](
            obj, symbol=spec.symbol, ts_local=ts_local, recv_seq=recv_seq, session_id=session_id,
            state=state, prev_ts_local=ctx.last_ts_local,
        )
    except ParseError as e:
        health.on_malformed(st, raw, e)
        return
    if spec.key not in first_seen:
        # First message of this stream in this session: log the seam with its gap and lost ids.
        first_seen.add(spec.key)
        gap_us = None if prev_last_us is None else ts_local - prev_last_us
        if gap_us is not None:
            st.gaps += 1
            st.gap_total_us += gap_us
            st.gap_max_us = max(st.gap_max_us, gap_us)
        health.events.emit(
            "first_message", connection=v.conn.name, stream=spec.key, session_id=session_id,
            ts_local_utc=utc_iso(ts_local),
            gap_since_previous_message_s=None if gap_us is None else round(gap_us / 1e6, 3),
            ids_missing=missing if gap_us is not None else None,
        )
    st.id_gap_missing += missing
    ctx.last_ts_local = ts_local if ctx.last_ts_local is None else max(ctx.last_ts_local, ts_local)
    for row in rows:
        health.on_parsed(st, row[-1], ts_local, row[1])
        ctx.sink.add(spec, row)


async def _reader(ws, ctx: Context, v: BybitVenue, session_id: int, session_last, first_seen) -> str:
    async for raw in ws:
        ts_local = time.time_ns() // 1000  # <- receive timestamp, before any parsing
        mono = time.monotonic()
        seq = next(ctx.recv_seq)
        handle_message(ctx, v, raw, ts_local, mono, seq, session_id, session_last, first_seen)
        if not ctx.sink.has_capacity:
            await ctx.sink.wait_capacity()
    return "server closed connection"


async def _app_pinger(ws, interval: float) -> None:
    while True:
        await asyncio.sleep(interval)
        await ws.send(json.dumps({"op": "ping", "req_id": "keepalive"}))


async def bybit_session(ctx: Context, conn: ConnectionSpec, session_id: int, *, v: BybitVenue,
                        app_ping_seconds: float = APP_PING_SECONDS) -> tuple[str, float, int]:
    """One connection session: connect, subscribe, then read until error, silence or stop."""
    session_last: dict[str, float] = {}
    first_seen: set[str] = set()
    t0 = time.monotonic()
    async with ws_connect(conn, ctx.cfg) as ws:
        ctx.health.connections[conn.name] = {"state": "connected", "session_id": session_id,
                                             "connected_utc": utc_iso(time.time_ns() // 1000)}
        ctx.health.events.emit("connected", connection=conn.name, session_id=session_id, url=conn.url)
        await ws.send(json.dumps({"op": "subscribe", "req_id": f"sub-{session_id}",
                                  "args": [s.wire_name for s in conn.streams]}))
        tasks = {
            asyncio.create_task(_reader(ws, ctx, v, session_id, session_last, first_seen), name="reader"),
            asyncio.create_task(_watchdog(ctx, conn, time.monotonic(), session_last), name="watchdog"),
            asyncio.create_task(_app_pinger(ws, app_ping_seconds), name="pinger"),
            asyncio.create_task(ctx.stop.wait(), name="stop"),
        }
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        task = done.pop()
        if task.get_name() == "stop":
            reason = "shutdown requested"
        else:
            exc = task.exception()
            if exc is not None:
                raise exc
            reason = task.result()
    return reason, time.monotonic() - t0, len(first_seen)


def bybit_job(cfg: Config, host: str = BYBIT_HOST) -> Job:
    venues = bybit_venues(cfg.symbol, host)
    return Job(
        specs=[s for v in venues for s in (v.bbo, v.trade)],
        make_workers=lambda ctx: {
            f"conn:{v.conn.name}": run_connection(ctx, v.conn, session_fn=functools.partial(bybit_session, v=v))
            for v in venues
        },
        start_info={"mode": "bybit", "connections": {v.conn.name: v.url for v in venues},
                    "topics": {v.conn.name: list(v.by_topic) for v in venues}},
    )


def main(argv: list[str] | None = None) -> int:
    d = Config()
    p = argparse.ArgumentParser(prog="python -m collector.bybit", description=__doc__.splitlines()[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--output", type=Path, default=Path("data/bybit"), help="separate root from the Binance capture")
    p.add_argument("--log-dir", type=Path, default=Path("logs/bybit"))
    p.add_argument("--duration", type=float, default=None, help="stop after N seconds (default: run until stopped)")
    p.add_argument("--symbol", default=d.symbol)
    p.add_argument("--flush-seconds", type=float, default=d.flush_seconds)
    p.add_argument("--flush-rows", type=int, default=d.flush_rows)
    p.add_argument("--heartbeat-seconds", type=float, default=d.heartbeat_seconds)
    p.add_argument("--log-level", default=d.log_level, choices=["DEBUG", "INFO", "WARNING"])
    a = p.parse_args(argv)
    cfg = Config(output=a.output, log_dir=a.log_dir, duration=a.duration, symbol=a.symbol,
                 flush_seconds=a.flush_seconds, flush_rows=a.flush_rows, heartbeat_seconds=a.heartbeat_seconds,
                 log_level=a.log_level)
    cfg.validate()
    return launch(cfg, bybit_job(cfg))


if __name__ == "__main__":
    sys.exit(main())
