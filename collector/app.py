"""Task supervisor shared by the BBO/trade collector and the depth collector.

Supervision model
-----------------
Tasks: one ``run_connection`` per WebSocket connection, one Parquet flusher,
one heartbeat. The supervisor waits until either a stop is requested
(SIGINT/SIGTERM, ``--duration`` elapsed, critically low disk) or *any* task
exits. Connection tasks never exit on their own (they reconnect forever), so a
task exiting means something fatal - most importantly a dead writer - and the
collector stops with a non-zero exit code instead of leaving healthy-looking
readers feeding a writer that is not persisting anything.

Shutdown order: stop ingress (cancel readers) -> drain/flush all buffers ->
stop writer thread -> final manifest -> exit.
"""

from __future__ import annotations

import asyncio
import fcntl
import logging
import os
import platform
import secrets
import shutil
import signal
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Coroutine

import pyarrow
import websockets

from .config import SCHEMA_VERSION, Config, StreamSpec
from .health import Health
from .streams import Context, run_connection
from .writer import ParquetSink, quarantine_temp_files

log = logging.getLogger("collector")


def make_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(2)


def setup_logging(cfg: Config, run_id: str) -> Path:
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.log_dir / f"collector-{run_id}.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    fmt.converter = time.gmtime  # log timestamps in UTC
    root = logging.getLogger()
    root.setLevel(cfg.log_level)
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path)):
        h.setFormatter(fmt)
        root.addHandler(h)
    logging.getLogger("websockets").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per REST request is noise
    return path


def acquire_lock(output: Path):
    """Exclusive lock on the output root so two collectors never write it concurrently."""
    output.mkdir(parents=True, exist_ok=True)
    fh = open(output / ".collector.lock", "a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise SystemExit(f"another collector is already writing to {output} (lock held); refusing to start")
    fh.seek(0)
    fh.truncate()
    fh.write(f"{os.getpid()}\n")
    fh.flush()
    return fh


async def heartbeat_loop(ctx: Context, stop_reason: list[str]) -> None:
    cfg = ctx.cfg
    while True:
        await asyncio.sleep(cfg.heartbeat_seconds)
        summary = ctx.health.heartbeat(ctx.sink, silence_warn=cfg.silence_warn, min_free_gb_warn=cfg.min_free_gb_warn)
        ctx.health.write_manifest("running", {"writer": summary["writer"]})
        if summary["disk_free_gb"] < cfg.min_free_gb_stop:
            ctx.health.events.emit("disk_critical_stop", logging.CRITICAL, free_gb=summary["disk_free_gb"])
            stop_reason.append("disk_critical")
            ctx.stop.set()
            return


def fatal_exits(done, *, stopper, stop_requested: bool) -> list:
    """Which finished tasks indicate a fatal problem?

    A task that raised is always fatal (e.g. the flusher after a failed write).
    A task that returned normally is fine if a stop had been requested: the
    connection loops and heartbeat exit cleanly once ``stop`` is set, and they
    can complete in the same wake-up as the stop signal itself. A normal return
    *without* a stop request is unexpected (those loops run forever) => fatal.
    """
    fatal = []
    for t in done:
        if t is stopper:
            continue
        exc = t.exception() if not t.cancelled() else None
        if exc is None and stop_requested:
            continue
        fatal.append(t)
    return fatal


@dataclass
class Job:
    """What a collector process runs: the streams Health monitors and the worker coroutines."""

    specs: list[StreamSpec]
    make_workers: Callable[[Context], dict[str, Coroutine]]  # task name -> coroutine
    start_info: dict[str, Any] = field(default_factory=dict)


def default_job(cfg: Config) -> Job:
    conns = cfg.connections()
    return Job(
        specs=[s for c in conns for s in c.streams],
        make_workers=lambda ctx: {f"conn:{c.name}": run_connection(ctx, c) for c in conns},
        start_info={"connections": {c.name: c.url for c in conns}},
    )


async def run(cfg: Config, run_id: str, job: Job | None = None) -> int:
    job = job or default_job(cfg)
    health = Health(job.specs, run_id=run_id, log_dir=cfg.log_dir, output=cfg.output)
    sink = ParquetSink(
        cfg.output,
        run_id,
        flush_rows=cfg.flush_rows,
        flush_seconds=cfg.flush_seconds,
        max_pending_rows=cfg.max_pending_rows,
        compression=cfg.compression,
        on_persisted=health.on_persisted,
    )
    stop = asyncio.Event()
    ctx = Context(cfg=cfg, sink=sink, health=health, stop=stop)
    stop_reason: list[str] = []

    loop = asyncio.get_running_loop()

    def request_stop(signame: str) -> None:
        if stop.is_set():
            log.warning("%s received again; already stopping (flushing buffers)", signame)
            return
        stop_reason.append(signame)
        health.events.emit("stop_requested", reason=signame)
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, request_stop, sig.name)

    moved = quarantine_temp_files(cfg.output)
    health.events.emit(
        "run_start",
        run_id=run_id,
        pid=os.getpid(),
        output=str(cfg.output.resolve()),
        duration_s=cfg.duration,
        **job.start_info,
        quarantined_temp_files=[str(p) for p in moved],
        python=platform.python_version(),
        websockets=websockets.__version__,
        pyarrow=pyarrow.__version__,
        platform=platform.platform(),
        schema_version=SCHEMA_VERSION,
    )
    health.report_previous_run()
    health.write_manifest("running", {"config": {k: str(v) for k, v in vars(cfg).items()}})

    tasks = [asyncio.create_task(coro, name=name) for name, coro in job.make_workers(ctx).items()]
    flusher = asyncio.create_task(sink.run_flusher(), name="flusher")
    heart = asyncio.create_task(heartbeat_loop(ctx, stop_reason), name="heartbeat")
    stopper = asyncio.create_task(stop.wait(), name="stop")
    if cfg.duration is not None:
        loop.call_later(cfg.duration, request_stop, "duration_elapsed")

    exit_code = 0
    done, _ = await asyncio.wait([*tasks, flusher, heart, stopper], return_when=asyncio.FIRST_COMPLETED)
    for t in fatal_exits(done, stopper=stopper, stop_requested=stop.is_set()):
        exc = t.exception() if not t.cancelled() else None
        health.events.emit("fatal_task_exit", logging.CRITICAL, task=t.get_name(), error=repr(exc))
        stop_reason.append(f"fatal:{t.get_name()}")
        exit_code = 1
    stop.set()

    # 1. stop ingress
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    # Do not cancel a flush: its buffers have already been detached, and a
    # running executor write cannot be cancelled safely.
    sink.stop_flusher()
    for t in (heart, stopper):
        t.cancel()
    endings = await asyncio.gather(flusher, heart, stopper, return_exceptions=True)
    if isinstance(endings[0], BaseException):
        exit_code = 1
    # 2. drain buffers and stop the writer thread
    try:
        await sink.close()
    except Exception as e:
        health.events.emit("final_flush_failed", logging.CRITICAL, error=repr(e), unpersisted_rows=sink.pending_rows)
        exit_code = 1
    if sink.pending_rows:
        exit_code = 1
    if sink.failed is not None:
        exit_code = 1
    # 3. final health + manifest
    summary = health.heartbeat(sink, silence_warn=cfg.silence_warn, min_free_gb_warn=cfg.min_free_gb_warn, final=True)
    status = "stopped" if exit_code == 0 else "failed"
    health.write_manifest(status, {"writer": summary["writer"], "stop_reason": stop_reason})
    health.events.emit(
        "run_stop",
        status=status,
        stop_reason=stop_reason,
        accepted=sink.accepted_rows,
        persisted=sink.persisted_rows,
        unpersisted=sink.pending_rows,
        files=sink.files_written,
        bytes=sink.bytes_written,
    )
    health.close()
    return exit_code


def launch(cfg: Config, job: Job | None = None) -> int:
    """Logging, output-root lock, disk check, then run the job until stopped."""
    run_id = make_run_id()
    log_path = setup_logging(cfg, run_id)
    lock = acquire_lock(cfg.output)
    free_gb = shutil.disk_usage(cfg.output).free / 1e9
    log.info("run %s starting; log=%s output=%s free=%.0fGB", run_id, log_path, cfg.output.resolve(), free_gb)
    if free_gb < cfg.min_free_gb_stop:
        log.critical("only %.1f GB free (< %.1f); refusing to start", free_gb, cfg.min_free_gb_stop)
        return 2
    try:
        return asyncio.run(run(cfg, run_id, job))
    finally:
        lock.close()
