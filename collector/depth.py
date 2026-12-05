"""Optional order-book depth collector: ``python -m collector.depth --help``.

Runs as a **separate process** with its own output root (default ``data/depth``)
and lock, so it can be started, stopped or crash without ever touching the
mandatory BBO/trade capture.

Per venue (spot, USD-M), one reconnecting WebSocket session:

    diff stream (btcusdt@depth@100ms) --> ts_local stamped --> raw diff row (always stored)
                                                          \\-> BookSync.on_diff
    REST snapshot (when BookSync needs one) --> snapshot row (stored) --> BookSync.on_snapshot
    BookSync output --> bookTop rows: valid top-10 states, or an invalid marker on any failure

Datasets written (``<output>/<channel>/venue=../symbol=../date=../hour=..``):

* ``depthDiff``     every diff exactly as received (typed lists), enough to replay the book
* ``depthSnapshot`` every REST snapshot with request and response receipt times
* ``bookTop``       reconstructed top-10 per side after each applied diff, with
                    ``ts_available`` (use it for as-of joins), ``book_valid`` and ``sync_id``

Routing: spot ``wss://stream.binance.com:9443/ws/<sym>@depth@100ms``; USD-M depth
is high-frequency public data => ``wss://fstream.binance.com/public/ws/<sym>@depth@100ms``.
Snapshots: spot ``https://api.binance.com/api/v3/depth`` (limit 1000 = weight 50),
USD-M ``https://fapi.binance.com/fapi/v1/depth`` (limit 1000 = weight 20).
Snapshot requests are rate-limited (``--min-snapshot-interval``, exponential
backoff on errors, Retry-After honoured on HTTP 418/429).
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from .app import Job, launch
from .book import BookState, BookSync, Invalid, NeedSnapshot
from .config import SPOT_HOSTS, UM_HOST, Config, ConnectionSpec, StreamSpec
from .health import utc_iso
from .schema import ParseError, book_row, parse_depth_diff, parse_depth_snapshot
from .streams import SSL_CONTEXT, Context, ServerShutdown, _watchdog, route, run_connection, ws_connect

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DepthVenue:
    venue: str
    rule: str  # "spot" | "um" (see book.py)
    ws_url: str
    rest_url: str
    diff: StreamSpec
    snapshot: StreamSpec
    book: StreamSpec

    @property
    def conn(self) -> ConnectionSpec:
        return ConnectionSpec(f"{self.venue}_depth", self.ws_url, (self.diff,), wrapped=False)


def depth_venues(symbol: str = "BTCUSDT", spot_host: str = "primary") -> list[DepthVenue]:
    sym = symbol.lower()
    wire = f"{sym}@depth@100ms"
    out = []
    for venue, rule, ws_url, rest in (
        ("binance_spot", "spot", f"{SPOT_HOSTS[spot_host]}/ws/{wire}", "https://api.binance.com/api/v3/depth"),
        ("binance_um", "um", f"{UM_HOST}/public/ws/{wire}", "https://fapi.binance.com/fapi/v1/depth"),
    ):
        out.append(
            DepthVenue(
                venue,
                rule,
                ws_url,
                rest,
                diff=StreamSpec(venue, "depthDiff", wire, symbol),
                snapshot=StreamSpec(venue, "depthSnapshot", "rest:depth", symbol),
                book=StreamSpec(venue, "bookTop", "derived:bookTop", symbol),
            )
        )
    return out


@dataclass
class DepthOptions:
    levels: int = 10
    snapshot_limit: int = 1000
    min_snapshot_interval: float = 5.0
    snapshot_delay: float = 1.0  # wait after the first buffered diff before requesting
    max_snapshot_backoff: float = 300.0

    def __post_init__(self):
        if self.levels != 10:
            raise ValueError("the persisted book schema requires exactly 10 levels")
        if self.snapshot_limit not in (100, 500, 1000):
            raise ValueError("snapshot_limit must be 100, 500 or 1000 for both venues")
        if self.min_snapshot_interval <= 0 or self.snapshot_delay < 0:
            raise ValueError("snapshot intervals must be positive (delay may be zero)")


class _VenueRuntime:
    """Per-session glue between the socket, BookSync, the snapshot fetcher and the sink."""

    def __init__(self, ctx: Context, v: DepthVenue, opts: DepthOptions, http: httpx.AsyncClient, session_id: int):
        self.ctx, self.v, self.opts, self.http, self.session_id = ctx, v, opts, http, session_id
        self.sync = BookSync(v.rule, depth=opts.levels)
        self.snap_task: asyncio.Task | None = None
        self.last_request_mono = -1e9
        self.backoff = opts.min_snapshot_interval
        self.states = 0
        self.closed = False
        self._last_sync_id = 0
        self._status()

    def _status(self) -> None:
        s = self.sync
        self.ctx.health.connections[f"book:{self.v.venue}"] = {
            "state": s.state,
            "session_id": self.session_id,
            "sync_id": s.sync_id,
            "resyncs": s.resyncs,
            "diffs_applied": s.applied,
            "diffs_dropped_stale": s.dropped_stale,
            "states_emitted": self.states,
            "last_invalid_reason": s.last_invalid_reason,
        }

    def handle(self, events: list) -> None:
        if self.sync.sync_id != self._last_sync_id:  # a (re)synchronisation just completed
            self._last_sync_id = self.sync.sync_id
            self.backoff = self.opts.min_snapshot_interval
            self.ctx.health.events.emit("book_synced", venue=self.v.venue, session_id=self.session_id,
                                        sync_id=self.sync.sync_id, update_id=self.sync.book_id)
        for e in events:
            if isinstance(e, BookState):
                self.ctx.sink.add(self.v.book, book_row(e, session_id=self.session_id, levels=self.opts.levels))
                self.states += 1
            elif isinstance(e, Invalid):
                self.ctx.sink.add(self.v.book, book_row(invalid=e, session_id=self.session_id, levels=self.opts.levels))
                self.ctx.health.events.emit(
                    "book_invalid", logging.WARNING, venue=self.v.venue, session_id=self.session_id,
                    reason=e.reason, ts_local_utc=utc_iso(e.ts_local),
                )
            elif isinstance(e, NeedSnapshot):
                pass  # handled by maybe_snapshot()
        self.maybe_snapshot()
        self._status()

    def maybe_snapshot(self) -> None:
        if self.closed:
            return
        if self.sync.state == "buffering" and self.sync.buffer and (self.snap_task is None or self.snap_task.done()):
            self.snap_task = asyncio.create_task(self._snapshot(), name=f"snapshot:{self.v.venue}")

    async def _snapshot(self) -> None:
        wait = max(self.opts.snapshot_delay, self.last_request_mono + self.backoff - time.monotonic())
        await asyncio.sleep(wait)
        self.last_request_mono = time.monotonic()
        ts_request = time.time_ns() // 1000
        try:
            r = await self.http.get(self.v.rest_url, params={"symbol": self.v.diff.symbol, "limit": self.opts.snapshot_limit})
            ts_local = time.time_ns() // 1000  # receipt of the full response
            if r.status_code in (418, 429):
                retry = float(r.headers.get("Retry-After", self.backoff * 2))
                self.backoff = min(max(retry, self.backoff * 2), self.opts.max_snapshot_backoff)
                raise RuntimeError(f"rate limited HTTP {r.status_code}; backing off {self.backoff:.0f}s")
            r.raise_for_status()
            row, snap = parse_depth_snapshot(
                r.json(), ts_request=ts_request, ts_local=ts_local,
                recv_seq=next(self.ctx.recv_seq), session_id=self.session_id,
            )
        except (httpx.HTTPError, ValueError, ParseError, RuntimeError) as e:
            self.backoff = min(self.backoff * 2, self.opts.max_snapshot_backoff)
            self.ctx.health.events.emit(
                "snapshot_failed", logging.WARNING, venue=self.v.venue, error=f"{type(e).__name__}: {e}",
                next_attempt_after_s=round(self.backoff, 1),
            )
            self.maybe_snapshot_later()
            return
        self.ctx.sink.add(self.v.snapshot, row)
        self.ctx.health.events.emit(
            "snapshot", venue=self.v.venue, last_update_id=snap.last_update_id,
            request_ms=round((ts_local - ts_request) / 1000, 1), buffered_diffs=len(self.sync.buffer),
        )
        events = self.sync.on_snapshot(snap)
        self.snap_task = None
        self.handle(events)

    def maybe_snapshot_later(self) -> None:
        # Called from inside the failing task: schedule a fresh task after it returns.
        asyncio.get_running_loop().call_soon(self._retry)

    def _retry(self) -> None:
        self.snap_task = None
        self.maybe_snapshot()

    def close(self, reason: str) -> None:
        self.closed = True
        if self.snap_task is not None:
            self.snap_task.cancel()
        if self.sync.sync_id > 0 or self.sync.state != "buffering":
            self.handle([Invalid(time.time_ns() // 1000, f"session ended: {reason}", self.sync.sync_id)])


async def _depth_reader(ws, rt: _VenueRuntime, conn: ConnectionSpec, session_last: dict, first_seen: set) -> str:
    ctx, v = rt.ctx, rt.v
    st = ctx.health.streams[v.diff.key]
    async for raw in ws:
        ts_local = time.time_ns() // 1000  # receive timestamp, before parsing
        mono = time.monotonic()
        seq = next(ctx.recv_seq)
        try:
            obj = json.loads(raw)
        except ValueError as e:
            ctx.health.on_malformed(None, raw, e)
            continue
        kind, spec, data = route(conn, obj)
        if kind == "control":
            continue
        if kind == "shutdown":
            ctx.health.events.emit("server_shutdown_notice", logging.WARNING, connection=conn.name, payload=data)
            raise ServerShutdown(str(data))
        if kind != "data":
            ctx.health.on_malformed(None, raw, ValueError(f"unrouted message on {conn.name}"))
            continue
        prev_last = st.last_recv_us
        ctx.health.on_message(st, ts_local, mono)
        session_last[v.diff.key] = mono
        try:
            row, diff = parse_depth_diff(data, symbol=v.diff.symbol, ts_local=ts_local, recv_seq=seq,
                                         session_id=rt.session_id)
        except ParseError as e:
            ctx.health.on_malformed(st, raw, e)
            continue
        if v.diff.key not in first_seen:
            first_seen.add(v.diff.key)
            gap = None if prev_last is None else round((ts_local - prev_last) / 1e6, 3)
            if gap is not None:
                st.gaps += 1
                st.gap_total_us += ts_local - prev_last
                st.gap_max_us = max(st.gap_max_us, ts_local - prev_last)
            ctx.health.events.emit("first_message", connection=conn.name, stream=v.diff.key,
                                   session_id=rt.session_id, ts_local_utc=utc_iso(ts_local),
                                   gap_since_previous_message_s=gap)
        ctx.health.on_parsed(st, row[-1], ts_local, row[1])
        ctx.sink.add(v.diff, row)
        rt.handle(rt.sync.on_diff(diff))
        if not ctx.sink.has_capacity:
            await ctx.sink.wait_capacity()
    return "server closed connection"


async def depth_session(ctx: Context, conn: ConnectionSpec, session_id: int, *, v: DepthVenue,
                        opts: DepthOptions, http: httpx.AsyncClient) -> tuple[str, float, int]:
    """One WebSocket session for one venue. A fresh BookSync per session: never resume a stale book."""
    session_last: dict[str, float] = {}
    first_seen: set[str] = set()
    t0 = time.monotonic()
    rt: _VenueRuntime | None = None
    reason = "unknown"
    try:
        async with ws_connect(conn, ctx.cfg) as ws:
            ctx.health.connections[conn.name] = {"state": "connected", "session_id": session_id,
                                                 "connected_utc": utc_iso(time.time_ns() // 1000)}
            ctx.health.events.emit("connected", connection=conn.name, session_id=session_id, url=conn.url)
            rt = _VenueRuntime(ctx, v, opts, http, session_id)
            tasks = {
                asyncio.create_task(_depth_reader(ws, rt, conn, session_last, first_seen), name="reader"),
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
                    reason = f"{type(exc).__name__}: {exc}"
                    raise exc
                reason = task.result()
    finally:
        if rt is not None:
            rt.close(reason)
    return reason, time.monotonic() - t0, len(first_seen)


async def depth_worker(ctx: Context, v: DepthVenue, opts: DepthOptions) -> None:
    async with httpx.AsyncClient(verify=SSL_CONTEXT, timeout=10.0, headers={"User-Agent": "btc-depth-collector"}) as http:
        await run_connection(ctx, v.conn, session_fn=functools.partial(depth_session, v=v, opts=opts, http=http))


def depth_job(cfg: Config, opts: DepthOptions) -> Job:
    venues = depth_venues(cfg.symbol, cfg.spot_host)
    return Job(
        specs=[v.diff for v in venues],
        make_workers=lambda ctx: {f"depth:{v.venue}": depth_worker(ctx, v, opts) for v in venues},
        start_info={
            "mode": "depth",
            "connections": {v.conn.name: v.ws_url for v in venues},
            "snapshot_urls": {v.venue: v.rest_url for v in venues},
            "depth_options": vars(opts),
        },
    )


def main(argv: list[str] | None = None) -> int:
    d, o = Config(), DepthOptions()
    p = argparse.ArgumentParser(prog="python -m collector.depth", description=__doc__.splitlines()[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--output", type=Path, default=Path("data/depth"), help="separate root from the BBO/trade capture")
    p.add_argument("--log-dir", type=Path, default=Path("logs/depth"))
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--symbol", default=d.symbol)
    p.add_argument("--spot-host", choices=sorted(SPOT_HOSTS), default=d.spot_host)
    p.add_argument("--levels", type=int, default=o.levels)
    p.add_argument("--snapshot-limit", type=int, default=o.snapshot_limit)
    p.add_argument("--min-snapshot-interval", type=float, default=o.min_snapshot_interval)
    p.add_argument("--flush-seconds", type=float, default=d.flush_seconds)
    p.add_argument("--flush-rows", type=int, default=d.flush_rows)
    p.add_argument("--heartbeat-seconds", type=float, default=d.heartbeat_seconds)
    p.add_argument("--log-level", default=d.log_level, choices=["DEBUG", "INFO", "WARNING"])
    a = p.parse_args(argv)
    cfg = Config(output=a.output, log_dir=a.log_dir, duration=a.duration, symbol=a.symbol, spot_host=a.spot_host,
                 flush_seconds=a.flush_seconds, flush_rows=a.flush_rows, heartbeat_seconds=a.heartbeat_seconds,
                 log_level=a.log_level)
    cfg.validate()
    opts = DepthOptions(levels=a.levels, snapshot_limit=a.snapshot_limit, min_snapshot_interval=a.min_snapshot_interval)
    return launch(cfg, depth_job(cfg, opts))


if __name__ == "__main__":
    sys.exit(main())
