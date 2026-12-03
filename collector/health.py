"""Per-stream counters, heartbeat summaries, operational event journal, run manifest.

Three persistent outputs (all append-only / atomically replaced, never mixed
with market data):

* ``logs/events.jsonl``  - operational events: run start/stop, connects,
  disconnects with reason, first message after (re)connect with the gap since
  the previous message, silence warnings, clock jumps, write failures.
* ``logs/health.jsonl``  - one structured summary every heartbeat interval.
* ``<output>/_runs/<run_id>.json`` - run manifest, rewritten atomically every
  heartbeat; on restart the previous manifest tells us when the last durable
  write happened, which bounds the downtime (crash tails labelled unknown).

Monotonic time is used for ages/rates/timeouts; wall-clock time only for
human-readable UTC stamps. The two are compared every heartbeat to detect
wall-clock jumps (NTP steps, sleep/wake).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import StreamSpec
from .schema import FLAG_NAMES

log = logging.getLogger(__name__)

MAX_MALFORMED_SAMPLES = 5


def utc_iso(ts_us: int | float | None) -> str | None:
    if ts_us is None:
        return None
    return datetime.fromtimestamp(ts_us / 1e6, tz=timezone.utc).isoformat(timespec="milliseconds")


def _quantiles(values: list[int], qs=(0.5, 0.9, 0.99)) -> dict[str, float] | None:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    return {f"p{int(q * 100)}": s[min(n - 1, int(q * n))] / 1000.0 for q in qs}  # ms


@dataclass
class StreamHealth:
    spec: StreamSpec
    received: int = 0  # routed to this stream (before parsing)
    parsed: int = 0
    malformed: int = 0
    persisted: int = 0
    flag_counts: Counter = field(default_factory=Counter)
    first_recv_us: int | None = None
    last_recv_us: int | None = None
    last_recv_mono: float | None = None
    last_persisted_ts_local: int | None = None
    malformed_samples: list = field(default_factory=list)
    gaps: int = 0  # reconnect seams observed (first message after a reconnect)
    gap_total_us: int = 0
    gap_max_us: int = 0
    id_gap_missing: int = 0  # aggTrade ids skipped (sum of jump-1)
    # window state (reset each heartbeat)
    win_count: int = 0
    win_latency_us: list = field(default_factory=list)


class EventLog:
    """Append-only JSONL journal, flushed per line."""

    def __init__(self, path: Path, run_id: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.run_id = run_id
        self._fh = open(path, "a", buffering=1, encoding="utf-8")

    def emit(self, event: str, level: int = logging.INFO, **fields: Any) -> None:
        rec = {"ts_utc": utc_iso(time.time_ns() // 1000), "run_id": self.run_id, "event": event, **fields}
        self._fh.write(json.dumps(rec, default=str) + "\n")
        log.log(level, "%s %s", event, json.dumps(fields, default=str))

    def close(self) -> None:
        self._fh.close()


class Health:
    def __init__(self, specs: list[StreamSpec], *, run_id: str, log_dir: Path, output: Path):
        self.run_id = run_id
        self.output = output
        self.streams: dict[str, StreamHealth] = {s.key: StreamHealth(s) for s in specs}
        self.connections: dict[str, dict[str, Any]] = {}
        self.unrouted = 0
        self.derived_persisted: Counter = Counter()
        self.unrouted_samples: list[str] = []
        self.events = EventLog(log_dir / "events.jsonl", run_id)
        self._health_fh = open(log_dir / "health.jsonl", "a", buffering=1, encoding="utf-8")
        self.started_wall = time.time()
        self.started_mono = time.monotonic()
        self._last_hb_wall = self.started_wall
        self._last_hb_mono = self.started_mono
        self.manifest_path = output / "_runs" / f"{run_id}.json"

    # ---- receive-path hooks (cheap) ---------------------------------------
    def on_message(self, st: StreamHealth, ts_local: int, mono: float) -> None:
        st.received += 1
        st.win_count += 1
        if st.first_recv_us is None:
            st.first_recv_us = ts_local
        st.last_recv_us = ts_local
        st.last_recv_mono = mono

    def on_parsed(self, st: StreamHealth, row_flags: int, ts_local: int, ts_exchange: int | None) -> None:
        st.parsed += 1
        if row_flags:
            for bit in FLAG_NAMES:
                if row_flags & bit:
                    st.flag_counts[FLAG_NAMES[bit]] += 1
        if ts_exchange is not None:
            st.win_latency_us.append(ts_local - ts_exchange)

    def on_malformed(self, st: StreamHealth | None, raw: str | bytes, err: Exception) -> None:
        sample = {"error": str(err), "raw": (raw if isinstance(raw, str) else repr(raw))[:500]}
        if st is None:
            self.unrouted += 1
            if len(self.unrouted_samples) < MAX_MALFORMED_SAMPLES:
                self.unrouted_samples.append(sample)
                self.events.emit("unrouted_message", logging.WARNING, **sample)
            return
        st.malformed += 1
        if len(st.malformed_samples) < MAX_MALFORMED_SAMPLES:
            st.malformed_samples.append(sample)
            self.events.emit("malformed_message", logging.WARNING, stream=st.spec.key, **sample)

    def on_persisted(self, spec: StreamSpec, res) -> None:
        st = self.streams.get(spec.key)
        if st is None:  # derived datasets (e.g. depth snapshots / book states) are not liveness-monitored
            self.derived_persisted[spec.key] += res.rows
            return
        st.persisted += res.rows
        if st.last_persisted_ts_local is None or res.max_ts_local > st.last_persisted_ts_local:
            st.last_persisted_ts_local = res.max_ts_local

    # ---- heartbeat -----------------------------------------------------------
    def heartbeat(self, sink, *, silence_warn: float, min_free_gb_warn: float, final: bool = False) -> dict[str, Any]:
        """Emit one health summary. ``final=True`` (after shutdown) skips liveness alerts."""
        now_wall, now_mono = time.time(), time.monotonic()
        dt_wall, dt_mono = now_wall - self._last_hb_wall, now_mono - self._last_hb_mono
        if abs(dt_wall - dt_mono) > 1.0:
            self.events.emit(
                "wall_clock_jump", logging.WARNING, wall_delta_s=round(dt_wall, 3), mono_delta_s=round(dt_mono, 3)
            )
        self._last_hb_wall, self._last_hb_mono = now_wall, now_mono
        free_gb = shutil.disk_usage(self.output).free / 1e9

        streams = {}
        alerts = []
        for key, st in self.streams.items():
            age = None if st.last_recv_mono is None else now_mono - st.last_recv_mono
            rate = st.win_count / dt_mono if dt_mono > 0 else 0.0
            streams[key] = {
                "received": st.received,
                "parsed": st.parsed,
                "malformed": st.malformed,
                "persisted": st.persisted,
                "rate_per_s": round(rate, 1),
                "last_recv_utc": utc_iso(st.last_recv_us),
                "age_s": None if age is None else round(age, 2),
                "apparent_latency_ms": _quantiles(st.win_latency_us),
                "flags": dict(st.flag_counts),
                "reconnect_gaps": st.gaps,
                "gap_max_s": round(st.gap_max_us / 1e6, 3),
                "agg_ids_missing": st.id_gap_missing,
            }
            if final:
                pass
            elif st.win_count == 0:
                alerts.append(f"{key}: zero messages in last {dt_mono:.0f}s")
            elif age is not None and age > silence_warn:
                alerts.append(f"{key}: silent for {age:.0f}s")
            st.win_count = 0
            st.win_latency_us = []
        if sink.last_write_wall is None:
            if now_wall - self.started_wall > 3 * sink.flush_seconds:
                alerts.append("no durable Parquet write yet")
        elif now_wall - sink.last_write_wall > 3 * sink.flush_seconds:
            alerts.append(f"no durable write for {now_wall - sink.last_write_wall:.0f}s")
        if free_gb < min_free_gb_warn:
            alerts.append(f"low disk: {free_gb:.1f} GB free")

        summary = {
            "ts_utc": utc_iso(now_wall * 1e6),
            "run_id": self.run_id,
            "uptime_s": round(now_mono - self.started_mono, 1),
            "streams": streams,
            "connections": self.connections,
            "writer": {
                "accepted": sink.accepted_rows,
                "persisted": sink.persisted_rows,
                "pending": sink.pending_rows,
                "pending_high_water": sink.pending_high_water,
                "files": sink.files_written,
                "bytes": sink.bytes_written,
                "write_errors": sink.write_errors,
                "backpressure_waits": sink.backpressure_waits,
            },
            "unrouted": self.unrouted,
            "derived_persisted": dict(self.derived_persisted),
            "disk_free_gb": round(free_gb, 2),
            "alerts": alerts,
        }
        self._health_fh.write(json.dumps(summary, default=str) + "\n")
        self._log_summary(summary)
        return summary

    def _log_summary(self, s: dict[str, Any]) -> None:
        parts = []
        for key, v in s["streams"].items():
            lat = v["apparent_latency_ms"]
            lat_s = f" lat_p50={lat['p50']:.0f}ms" if lat else ""
            parts.append(f"{key}: {v['rate_per_s']}/s n={v['parsed']} persisted={v['persisted']}{lat_s}")
        w = s["writer"]
        log.info(
            "HEALTH up=%.0fs | %s | pending=%d files=%d %.1fMB free=%.0fGB",
            s["uptime_s"],
            " | ".join(parts),
            w["pending"],
            w["files"],
            w["bytes"] / 1e6,
            s["disk_free_gb"],
        )
        for a in s["alerts"]:
            log.warning("ALERT %s", a)

    # ---- manifest --------------------------------------------------------------
    def write_manifest(self, status: str, extra: dict[str, Any] | None = None) -> None:
        m = {
            "run_id": self.run_id,
            "status": status,
            "started_utc": utc_iso(self.started_wall * 1e6),
            "updated_utc": utc_iso(time.time() * 1e6),
            "streams": {
                k: {
                    "received": st.received,
                    "parsed": st.parsed,
                    "malformed": st.malformed,
                    "persisted": st.persisted,
                    "first_recv_utc": utc_iso(st.first_recv_us),
                    "last_recv_utc": utc_iso(st.last_recv_us),
                    "last_persisted_ts_local": st.last_persisted_ts_local,
                    "last_persisted_utc": utc_iso(st.last_persisted_ts_local),
                    "flags": dict(st.flag_counts),
                    "reconnect_gaps": st.gaps,
                    "gap_total_s": round(st.gap_total_us / 1e6, 3),
                    "agg_ids_missing": st.id_gap_missing,
                }
                for k, st in self.streams.items()
            },
            **(extra or {}),
        }
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(m, indent=2, default=str))
        os.replace(tmp, self.manifest_path)

    def report_previous_run(self) -> None:
        """Log the downtime since the previous run's last durable row (if any)."""
        runs_dir = self.manifest_path.parent
        if not runs_dir.exists():
            return
        prev = sorted(p for p in runs_dir.glob("*.json") if p != self.manifest_path)
        if not prev:
            return
        try:
            m = json.loads(prev[-1].read_text())
        except (OSError, ValueError) as e:
            self.events.emit("previous_manifest_unreadable", logging.WARNING, path=str(prev[-1]), error=str(e))
            return
        now_us = time.time_ns() // 1000
        downtime = {}
        for key, s in m.get("streams", {}).items():
            last = s.get("last_persisted_ts_local")
            downtime[key] = None if last is None else round((now_us - last) / 1e6, 1)
        self.events.emit(
            "previous_run",
            logging.WARNING if m.get("status") != "stopped" else logging.INFO,
            previous_run_id=m.get("run_id"),
            previous_status=m.get("status"),
            note=(
                "previous run did not stop cleanly; rows received after its last durable write are lost (count unknown)"
                if m.get("status") != "stopped"
                else "previous run stopped cleanly"
            ),
            downtime_since_last_persisted_s=downtime,
        )

    def close(self) -> None:
        self.events.close()
        self._health_fh.close()
