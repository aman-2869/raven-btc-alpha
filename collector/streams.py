"""WebSocket receive loops: timestamping, routing, parsing, reconnect, liveness.

One asyncio task per connection runs ``run_connection``:

    while not stopping:
        connect -> (reader task  ||  silence watchdog  ||  stop signal)
        whichever finishes first ends the session -> log reason -> backoff -> retry

Receive timestamp
-----------------
``ts_local = time.time_ns() // 1000`` is taken on the line immediately after
the websockets library hands us a complete message, before JSON decoding,
routing, logging or enqueueing. It is *application* receive time (the message
may have sat briefly in the library/kernel buffers), not NIC arrival time.
``recv_seq`` is a process-wide counter assigned at the same moment; it orders
messages that share a microsecond and lets us spot reordering later.

Keepalive
---------
Binance sends ping frames (spot every 20 s, futures every 3 min) and drops the
connection if no pong arrives in time; the websockets library answers pings
automatically. We additionally send our own pings (``ping_interval``) so a
half-dead TCP connection is detected within ``ping_interval + ping_timeout``.
Neither guarantees data flows, so a per-stream watchdog also reconnects when a
stream delivers no first message within ``first_message_timeout`` or goes
silent for ``silence_reconnect`` seconds, each stream judged independently so
a busy stream cannot mask a silent one on the same combined socket.

Binance closes every connection after 24 h by design; that surfaces here as a
normal disconnect followed by an immediate reconnect, and the seam is logged as
a gap with its duration (and, for aggTrade, the number of skipped agg ids).
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import random
import ssl
import time
from dataclasses import dataclass, field
from typing import Any

import certifi
import websockets
from websockets.exceptions import ConnectionClosed, WebSocketException

from .config import Config, ConnectionSpec, StreamSpec
from .health import Health, StreamHealth, utc_iso
from .schema import EVENT_TYPES, FLAG_ID_GAP, PARSERS, ParseError
from .writer import ParquetSink

log = logging.getLogger(__name__)


def make_ssl_context() -> ssl.SSLContext:
    """TLS context that verifies against certifi's CA bundle.

    Python's default trust store depends on how Python was installed and on
    the shell environment (python.org builds ship an empty store until
    "Install Certificates.command" is run; conda sets SSL_CERT_FILE). Pinning
    certifi makes certificate verification identical in every terminal.
    Verification stays fully on: we never disable it.
    """
    return ssl.create_default_context(cafile=certifi.where())


SSL_CONTEXT = make_ssl_context()


class ServerShutdown(Exception):
    """Binance announced an upcoming server shutdown; reconnect proactively."""


class SilentStream(Exception):
    """Watchdog: a stream missed its first-message deadline or went silent."""


@dataclass
class StreamState:
    """Per-stream state that survives reconnects within one run."""

    prev_id: int | None = None


@dataclass
class Context:
    cfg: Config
    sink: ParquetSink
    health: Health
    stop: asyncio.Event
    recv_seq: itertools.count = field(default_factory=itertools.count)
    stream_state: dict[str, StreamState] = field(default_factory=dict)
    last_ts_local: int | None = None  # process-wide, for clock-regression flag


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------
def route(conn: ConnectionSpec, obj: Any) -> tuple[str, StreamSpec | None, Any]:
    """Classify a decoded message.

    Returns (kind, spec, payload) with kind in {"data", "control", "shutdown",
    "unrouted"}. Combined streams are routed by the wrapper's ``stream`` name;
    raw single-stream connections route everything to their one stream, but a
    payload whose ``e`` contradicts the expected channel is rejected.
    """
    if not isinstance(obj, dict):
        return "unrouted", None, obj
    if "result" in obj and "id" in obj:  # reply to a control request
        return "control", None, obj
    if conn.wrapped:
        stream, data = obj.get("stream"), obj.get("data")
        if isinstance(data, dict) and data.get("e") == "serverShutdown":
            return "shutdown", None, data
        for spec in conn.streams:
            if spec.wire_name == stream:
                return ("data", spec, data) if isinstance(data, dict) else ("unrouted", None, obj)
        if obj.get("e") == "serverShutdown":
            return "shutdown", None, obj
        return "unrouted", None, obj
    if obj.get("e") == "serverShutdown":
        return "shutdown", None, obj
    if len(conn.streams) != 1:
        return "unrouted", None, obj
    spec = conn.streams[0]
    e = obj.get("e")
    if e is not None and e != EVENT_TYPES[spec.channel]:
        return "unrouted", None, obj
    return "data", spec, obj


# ---------------------------------------------------------------------------
# Per-message handling
# ---------------------------------------------------------------------------
def handle_message(
    ctx: Context,
    conn: ConnectionSpec,
    raw: str | bytes,
    ts_local: int,
    mono: float,
    recv_seq: int,
    session_id: int,
    session_last: dict[str, float],
    session_first_seen: set[str],
) -> None:
    """Decode, route, parse and buffer one message. Never raises ParseError."""
    health = ctx.health
    try:
        obj = json.loads(raw)
    except ValueError as e:
        health.on_malformed(None, raw, e)
        return
    kind, spec, data = route(conn, obj)
    if kind == "control":
        return
    if kind == "shutdown":
        health.events.emit("server_shutdown_notice", logging.WARNING, connection=conn.name, payload=data)
        raise ServerShutdown(str(data))
    if kind == "unrouted" or spec is None:
        health.on_malformed(None, raw, ValueError(f"unrouted message on {conn.name}"))
        return

    st: StreamHealth = health.streams[spec.key]
    prev_last_us = st.last_recv_us
    health.on_message(st, ts_local, mono)
    session_last[spec.key] = mono

    state = ctx.stream_state.setdefault(spec.key, StreamState())
    try:
        row, new_id = PARSERS[spec.channel](
            data,
            symbol=spec.symbol,
            ts_local=ts_local,
            recv_seq=recv_seq,
            session_id=session_id,
            prev_id=state.prev_id,
            prev_ts_local=ctx.last_ts_local,
        )
    except ParseError as e:
        health.on_malformed(st, raw, e)
        return
    flags = row[-1]
    if spec.key not in session_first_seen:
        # First message of this stream in this connection session: log the seam.
        session_first_seen.add(spec.key)
        gap_us = None if prev_last_us is None else ts_local - prev_last_us
        missing = None
        if flags & FLAG_ID_GAP and state.prev_id is not None:
            missing = new_id - state.prev_id - 1
        if gap_us is not None:
            st.gaps += 1
            st.gap_total_us += gap_us
            st.gap_max_us = max(st.gap_max_us, gap_us)
        health.events.emit(
            "first_message",
            connection=conn.name,
            stream=spec.key,
            session_id=session_id,
            ts_local_utc=utc_iso(ts_local),
            gap_since_previous_message_s=None if gap_us is None else round(gap_us / 1e6, 3),
            agg_ids_missing=missing,
        )
    if flags & FLAG_ID_GAP and state.prev_id is not None:
        st.id_gap_missing += new_id - state.prev_id - 1
    if state.prev_id is None or new_id > state.prev_id:
        state.prev_id = new_id
    ctx.last_ts_local = ts_local if ctx.last_ts_local is None else max(ctx.last_ts_local, ts_local)
    health.on_parsed(st, flags, ts_local, row[1])
    ctx.sink.add(spec, row)


# ---------------------------------------------------------------------------
# Session and reconnect loop
# ---------------------------------------------------------------------------
async def _reader(ws, ctx: Context, conn: ConnectionSpec, session_id: int, session_last, session_first_seen) -> str:
    async for raw in ws:
        ts_local = time.time_ns() // 1000  # <- receive timestamp, before any parsing
        mono = time.monotonic()
        seq = next(ctx.recv_seq)
        handle_message(ctx, conn, raw, ts_local, mono, seq, session_id, session_last, session_first_seen)
        if not ctx.sink.has_capacity:
            await ctx.sink.wait_capacity()
    return "server closed connection"


async def _watchdog(ctx: Context, conn: ConnectionSpec, connected_mono: float, session_last: dict[str, float]) -> str:
    cfg = ctx.cfg
    warned: set[str] = set()
    while True:
        await asyncio.sleep(1.0)
        now = time.monotonic()
        for spec in conn.streams:
            last = session_last.get(spec.key)
            if last is None:
                if now - connected_mono > cfg.first_message_timeout:
                    raise SilentStream(f"{spec.key}: no first message within {cfg.first_message_timeout:.0f}s")
                continue
            silent = now - last
            if silent > cfg.silence_reconnect:
                raise SilentStream(f"{spec.key}: silent for {silent:.0f}s")
            if silent > cfg.silence_warn and spec.key not in warned:
                warned.add(spec.key)
                ctx.health.events.emit(
                    "stream_silence_warning", logging.WARNING, stream=spec.key, silent_s=round(silent, 1)
                )
            elif silent <= cfg.silence_warn:
                warned.discard(spec.key)


def ws_connect(conn: ConnectionSpec, cfg: Config):
    """Open a WebSocket with the collector's keepalive, size and TLS settings."""
    return websockets.connect(
        conn.url,
        open_timeout=15,
        ping_interval=cfg.ping_interval,
        ping_timeout=cfg.ping_timeout,
        close_timeout=2,
        max_queue=4096,
        max_size=2**22,
        compression=None,
        ssl=SSL_CONTEXT if conn.url.startswith("wss://") else None,
    )


async def _session(ctx: Context, conn: ConnectionSpec, session_id: int) -> tuple[str, float, int]:
    """Run one connection session. Returns (reason, duration_s, streams_that_delivered)."""
    cfg = ctx.cfg
    session_last: dict[str, float] = {}
    session_first_seen: set[str] = set()
    t0 = time.monotonic()
    async with ws_connect(conn, cfg) as ws:
        ctx.health.connections[conn.name] = {
            "state": "connected",
            "session_id": session_id,
            "connected_utc": utc_iso(time.time_ns() // 1000),
        }
        ctx.health.events.emit("connected", connection=conn.name, session_id=session_id, url=conn.url)
        tasks = {
            asyncio.create_task(_reader(ws, ctx, conn, session_id, session_last, session_first_seen), name="reader"),
            asyncio.create_task(_watchdog(ctx, conn, time.monotonic(), session_last), name="watchdog"),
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
    return reason, time.monotonic() - t0, len(session_first_seen)


async def run_connection(ctx: Context, conn: ConnectionSpec, session_fn=None) -> None:
    """Reconnect forever (until stop) with capped exponential backoff + jitter.

    ``session_fn(ctx, conn, session_id) -> (reason, duration_s, streams_seen)``
    runs one connection session; the depth collector supplies its own.
    """
    session_fn = session_fn or _session
    cfg = ctx.cfg
    backoff = cfg.backoff_min
    session_id = 0
    while not ctx.stop.is_set():
        session_id += 1
        t0 = time.monotonic()
        streams_seen = 0
        try:
            reason, _, streams_seen = await session_fn(ctx, conn, session_id)
        except (SilentStream, ServerShutdown) as e:
            reason = f"{type(e).__name__}: {e}"
        except ConnectionClosed as e:
            reason = f"connection closed: code={e.rcvd.code if e.rcvd else None} reason={e.rcvd.reason if e.rcvd else ''}"
        except ssl.SSLCertVerificationError as e:
            # Almost always local trust-store config, or TLS interception by a
            # proxy/VPN/antivirus. Retrying cannot fix it, but we keep retrying
            # (with backoff) so capture resumes by itself once it is fixed.
            reason = f"SSLCertVerificationError: {e} (check the CA bundle, proxy, VPN or antivirus TLS inspection)"
        except (OSError, WebSocketException, asyncio.TimeoutError) as e:
            reason = f"{type(e).__name__}: {e}"
        except asyncio.CancelledError:
            raise
        except Exception as e:  # never let an unexpected error kill capture silently
            log.exception("unexpected error on connection %s", conn.name)
            reason = f"unexpected {type(e).__name__}: {e}"
        lived = time.monotonic() - t0
        ctx.health.connections[conn.name] = {
            "state": "disconnected",
            "session_id": session_id,
            "last_reason": reason,
            "disconnected_utc": utc_iso(time.time_ns() // 1000),
        }
        if ctx.stop.is_set():
            ctx.health.events.emit("disconnected", connection=conn.name, session_id=session_id, reason=reason)
            break
        if lived >= cfg.healthy_after and streams_seen > 0:
            backoff = cfg.backoff_min
        delay = backoff * random.uniform(0.5, 1.0)
        ctx.health.events.emit(
            "disconnected",
            logging.WARNING,
            connection=conn.name,
            session_id=session_id,
            reason=reason,
            session_s=round(lived, 1),
            reconnect_in_s=round(delay, 2),
        )
        backoff = min(backoff * 2, cfg.backoff_max)
        try:
            await asyncio.wait_for(ctx.stop.wait(), timeout=delay)
        except asyncio.TimeoutError:
            pass
