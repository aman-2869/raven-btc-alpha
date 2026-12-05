"""Validated endpoints and run parameters.

Routing (verified against official Binance docs and a live probe on 2026-11-30;
references in collector/README.md):

* Spot: one combined connection carrying both streams. Combined-stream
  messages are wrapped as {"stream": "<name>", "data": {...}} so we route on
  the wrapper's ``stream`` field, never on the payload's ``e`` field (spot
  bookTicker payloads have no ``e`` and no ``E``).
* USD-M futures: since the 2026 routing change, high-frequency public data
  (bookTicker, depth) lives under ``/public`` and regular market data
  (aggTrade, markPrice) under ``/market``. A connection without a routed path
  only receives *public* data, so aggTrade on the wrong path silently delivers
  nothing. Each futures stream therefore gets its own raw connection on the
  correct path, and the payload is routed to the single configured stream.
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = 1

SPOT_HOSTS = {
    # Primary endpoint from the brief / docs.
    "primary": "wss://stream.binance.com:9443",
    # Market-data-only mirror documented by Binance.
    "mirror": "wss://data-stream.binance.vision",
}
UM_HOST = "wss://fstream.binance.com"


@dataclass(frozen=True)
class StreamSpec:
    """One logical dataset: a (venue, channel) pair for one symbol."""

    venue: str  # "binance_spot" | "binance_um"
    channel: str  # "bookTicker" | "aggTrade"
    wire_name: str  # Binance stream name, e.g. "btcusdt@bookTicker"
    symbol: str  # upper-case, e.g. "BTCUSDT"

    @property
    def key(self) -> str:
        return f"{self.venue}.{self.channel}"


@dataclass(frozen=True)
class ConnectionSpec:
    """One WebSocket connection and the streams it is expected to deliver."""

    name: str
    url: str
    streams: tuple[StreamSpec, ...]
    wrapped: bool  # True for combined-stream format {"stream":..,"data":..}


def default_connections(symbol: str = "BTCUSDT", spot_host: str = "primary") -> tuple[ConnectionSpec, ...]:
    sym = symbol.lower()
    spot_bbo = StreamSpec("binance_spot", "bookTicker", f"{sym}@bookTicker", symbol)
    spot_trd = StreamSpec("binance_spot", "aggTrade", f"{sym}@aggTrade", symbol)
    um_bbo = StreamSpec("binance_um", "bookTicker", f"{sym}@bookTicker", symbol)
    um_trd = StreamSpec("binance_um", "aggTrade", f"{sym}@aggTrade", symbol)
    return (
        ConnectionSpec(
            name="spot",
            url=f"{SPOT_HOSTS[spot_host]}/stream?streams={spot_bbo.wire_name}/{spot_trd.wire_name}",
            streams=(spot_bbo, spot_trd),
            wrapped=True,
        ),
        ConnectionSpec(
            name="um_public",
            url=f"{UM_HOST}/public/ws/{um_bbo.wire_name}",
            streams=(um_bbo,),
            wrapped=False,
        ),
        ConnectionSpec(
            name="um_market",
            url=f"{UM_HOST}/market/ws/{um_trd.wire_name}",
            streams=(um_trd,),
            wrapped=False,
        ),
    )


@dataclass
class Config:
    output: Path = Path("data/raw")
    log_dir: Path = Path("logs")
    duration: float | None = None  # seconds; None = run until signalled
    symbol: str = "BTCUSDT"
    spot_host: str = "primary"
    # Writer
    flush_seconds: float = 30.0
    flush_rows: int = 25_000
    max_pending_rows: int = 2_000_000  # memory bound; above this, receive loops apply backpressure
    compression: str = "zstd"
    # Health / liveness
    heartbeat_seconds: float = 30.0
    first_message_timeout: float = 30.0
    silence_warn: float = 20.0
    silence_reconnect: float = 60.0
    # Reconnect backoff
    backoff_min: float = 1.0
    backoff_max: float = 60.0
    healthy_after: float = 60.0  # a session this long with traffic resets the backoff
    # WebSocket keepalive (client pings; server pings are answered automatically)
    ping_interval: float = 20.0
    ping_timeout: float = 20.0
    # Disk
    min_free_gb_warn: float = 20.0
    min_free_gb_stop: float = 2.0
    log_level: str = "INFO"

    def connections(self) -> tuple[ConnectionSpec, ...]:
        return default_connections(self.symbol, self.spot_host)

    def validate(self) -> None:
        positive = ("flush_seconds", "flush_rows", "max_pending_rows", "heartbeat_seconds",
                    "first_message_timeout", "silence_warn", "silence_reconnect", "backoff_min", "backoff_max",
                    "healthy_after", "ping_interval", "ping_timeout", "min_free_gb_stop", "min_free_gb_warn")
        for name in positive:
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.duration is not None and not math.isfinite(self.duration):
            raise ValueError("duration must be finite")
        if self.backoff_max < self.backoff_min or self.min_free_gb_warn < self.min_free_gb_stop:
            raise ValueError("backoff and disk warning bounds are inverted")
        if self.duration is not None and self.duration <= 0:
            raise ValueError("--duration must be positive")
        if self.flush_seconds <= 0 or self.flush_rows <= 0:
            raise ValueError("flush thresholds must be positive")
        if self.max_pending_rows < self.flush_rows * 4:
            raise ValueError("--max-pending-rows must be at least 4x --flush-rows")
        if not (0 < self.silence_warn < self.silence_reconnect):
            raise ValueError("need 0 < --silence-warn < --silence-reconnect")
        if self.spot_host not in SPOT_HOSTS:
            raise ValueError(f"--spot-host must be one of {sorted(SPOT_HOSTS)}")
        if not re.fullmatch(r"[A-Z0-9]+", self.symbol):
            raise ValueError("--symbol must be upper-case, e.g. BTCUSDT")


def build_arg_parser() -> argparse.ArgumentParser:
    d = Config()
    p = argparse.ArgumentParser(
        prog="python -m collector",
        description="Live Binance BTCUSDT spot + USD-M perpetual bookTicker/aggTrade collector writing partitioned Parquet.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--output", type=Path, default=d.output, help="data root for Parquet datasets")
    p.add_argument("--log-dir", type=Path, default=d.log_dir, help="directory for logs, health and event journals")
    p.add_argument("--duration", type=float, default=None, help="stop cleanly after this many seconds (default: run until Ctrl-C/SIGTERM)")
    p.add_argument("--symbol", default=d.symbol)
    p.add_argument("--spot-host", choices=sorted(SPOT_HOSTS), default=d.spot_host)
    p.add_argument("--flush-seconds", type=float, default=d.flush_seconds)
    p.add_argument("--flush-rows", type=int, default=d.flush_rows)
    p.add_argument("--max-pending-rows", type=int, default=d.max_pending_rows)
    p.add_argument("--compression", choices=["zstd", "snappy"], default=d.compression)
    p.add_argument("--heartbeat-seconds", type=float, default=d.heartbeat_seconds)
    p.add_argument("--first-message-timeout", type=float, default=d.first_message_timeout)
    p.add_argument("--silence-warn", type=float, default=d.silence_warn)
    p.add_argument("--silence-reconnect", type=float, default=d.silence_reconnect)
    p.add_argument("--backoff-max", type=float, default=d.backoff_max)
    p.add_argument("--min-free-gb-warn", type=float, default=d.min_free_gb_warn)
    p.add_argument("--min-free-gb-stop", type=float, default=d.min_free_gb_stop)
    p.add_argument("--log-level", default=d.log_level, choices=["DEBUG", "INFO", "WARNING"])
    return p


def config_from_args(argv: list[str] | None = None) -> Config:
    a = build_arg_parser().parse_args(argv)
    cfg = Config(
        output=a.output,
        log_dir=a.log_dir,
        duration=a.duration,
        symbol=a.symbol,
        spot_host=a.spot_host,
        flush_seconds=a.flush_seconds,
        flush_rows=a.flush_rows,
        max_pending_rows=a.max_pending_rows,
        compression=a.compression,
        heartbeat_seconds=a.heartbeat_seconds,
        first_message_timeout=a.first_message_timeout,
        silence_warn=a.silence_warn,
        silence_reconnect=a.silence_reconnect,
        backoff_max=a.backoff_max,
        min_free_gb_warn=a.min_free_gb_warn,
        min_free_gb_stop=a.min_free_gb_stop,
        log_level=a.log_level,
    )
    cfg.validate()
    return cfg
