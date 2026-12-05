"""Bounded in-memory buffering and atomic, partitioned Parquet writes.

Data flow
---------
receive loops --add()--> per-(stream, UTC hour) row buffers --flusher task-->
single writer thread --> temp file --> fsync --> footer check --> os.replace

* Buffers are keyed by the *local receive* UTC hour, so a buffer never spans an
  hour boundary and every file lands in exactly one ``date=/hour=`` partition.
* A buffer is flushed when it reaches ``flush_rows``, is ``flush_seconds`` old,
  or belongs to an hour that has already ended.
* Compression and disk I/O run in one dedicated thread (ThreadPoolExecutor with
  one worker) so they never block the asyncio receive loops. Writes are
  sequential, which keeps ordering simple and memory predictable.
* ``pending_rows`` counts rows accepted but not yet durably persisted. If it
  exceeds ``max_pending_rows`` the receive loops await ``wait_capacity()``
  (backpressure: we stop reading the socket rather than silently dropping).
* A write that fails twice is fatal: the flusher raises, the supervisor stops
  the collector with a non-zero exit, and the number of unpersisted rows is
  logged. Nothing is silently discarded.
* Files are written as ``.part-*.parquet.tmp`` (dot prefix: pyarrow datasets
  ignore it) in the destination directory (same filesystem => atomic rename),
  then renamed to ``part-<run_id>-<seq>.parquet``. Completed files are never
  reopened or overwritten.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pyarrow.compute as pc
import pyarrow.parquet as pq

from .config import SCHEMA_VERSION, StreamSpec
from .schema import build_table

log = logging.getLogger(__name__)

HOUR_US = 3_600_000_000
TMP_SUFFIX = ".parquet.tmp"


def partition_dir(root: Path, spec: StreamSpec, hour_bucket: int) -> Path:
    dt = datetime.fromtimestamp(hour_bucket * 3600, tz=timezone.utc)
    return (
        root
        / spec.channel
        / f"venue={spec.venue}"
        / f"symbol={spec.symbol}"
        / f"date={dt:%Y-%m-%d}"
        / f"hour={dt:%H}"
    )


@dataclass
class WriteResult:
    path: Path
    rows: int
    bytes: int
    min_ts_local: int
    max_ts_local: int


def write_parquet_atomic(
    table, final_path: Path, *, compression: str, metadata: dict[str, str], fsync: bool = True
) -> WriteResult:
    """Write ``table`` to ``final_path`` atomically. Runs in the writer thread."""
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = final_path.with_name("." + final_path.stem + TMP_SUFFIX)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), **metadata})
    try:
        pq.write_table(table, tmp, compression=compression, write_statistics=True)
        if fsync:
            fd = os.open(tmp, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        # Validate the footer before publishing: a truncated file fails here.
        md = pq.read_metadata(tmp)
        if md.num_rows != table.num_rows:
            raise IOError(f"footer row count {md.num_rows} != {table.num_rows} for {tmp}")
        if final_path.exists():  # unique names make this impossible; refuse to overwrite anyway
            raise FileExistsError(final_path)
        os.replace(tmp, final_path)
        if fsync:
            dfd = os.open(final_path.parent, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    mm = pc.min_max(table.column("ts_local")).as_py()
    return WriteResult(final_path, table.num_rows, final_path.stat().st_size, mm["min"], mm["max"])


def quarantine_temp_files(root: Path) -> list[Path]:
    """Move interrupted temp files from a previous crash into ``_quarantine``.

    They are never deleted (they may hold a partially written batch worth
    inspecting) and never published as data.
    """
    moved = []
    if not root.exists():
        return moved
    qdir = root / "_quarantine"
    for p in root.rglob("*" + TMP_SUFFIX):
        if qdir in p.parents:
            continue
        qdir.mkdir(parents=True, exist_ok=True)
        dest = qdir / f"{int(time.time())}-{p.name}"
        shutil.move(str(p), dest)
        moved.append(dest)
    return moved


@dataclass
class _Buffer:
    spec: StreamSpec
    hour_bucket: int
    rows: list = field(default_factory=list)
    created_mono: float = field(default_factory=time.monotonic)


class ParquetSink:
    def __init__(
        self,
        root: Path,
        run_id: str,
        *,
        flush_rows: int,
        flush_seconds: float,
        max_pending_rows: int,
        compression: str = "zstd",
        on_persisted: Callable[[StreamSpec, WriteResult], None] | None = None,
        fsync: bool = True,
    ):
        self.root = root
        self.run_id = run_id
        self.flush_rows = flush_rows
        self.flush_seconds = flush_seconds
        self.max_pending_rows = max_pending_rows
        self.compression = compression
        self.on_persisted = on_persisted
        self.fsync = fsync
        self._buffers: dict[tuple[str, int], _Buffer] = {}
        self._file_seq = 0
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="parquet-writer")
        self._capacity = asyncio.Event()
        self._capacity.set()
        self._flush_now = asyncio.Event()
        # Accounting (all mutated on the event-loop thread only)
        self.accepted_rows = 0
        self.persisted_rows = 0
        self.pending_rows = 0
        self.pending_high_water = 0
        self.files_written = 0
        self.bytes_written = 0
        self.write_errors = 0
        self.last_write_wall: float | None = None
        self.backpressure_waits = 0
        self.failed: BaseException | None = None
        self._stop_flusher = False

    # ---- called from receive loops (event-loop thread) --------------------
    def add(self, spec: StreamSpec, row: tuple) -> None:
        if self.failed is not None:
            raise RuntimeError("writer has failed; refusing new rows") from self.failed
        hour = row[0] // HOUR_US  # row[0] is ts_local
        key = (spec.key, hour)
        buf = self._buffers.get(key)
        if buf is None:
            buf = self._buffers[key] = _Buffer(spec, hour)
        buf.rows.append(row)
        self.accepted_rows += 1
        self.pending_rows += 1
        if self.pending_rows > self.pending_high_water:
            self.pending_high_water = self.pending_rows
        if len(buf.rows) >= self.flush_rows:
            self._flush_now.set()
        if self.pending_rows >= self.max_pending_rows:
            self._capacity.clear()

    @property
    def has_capacity(self) -> bool:
        return self._capacity.is_set()

    async def wait_capacity(self) -> None:
        if not self._capacity.is_set():
            self.backpressure_waits += 1
            log.warning("writer backpressure: %d rows pending; pausing receive loops", self.pending_rows)
            await self._capacity.wait()

    # ---- flushing ----------------------------------------------------------
    def _due(self, now_mono: float, now_hour: int, force: bool) -> list[_Buffer]:
        due = []
        for key, buf in list(self._buffers.items()):
            if not buf.rows:
                continue
            if (
                force
                or len(buf.rows) >= self.flush_rows
                or now_mono - buf.created_mono >= self.flush_seconds
                or buf.hour_bucket < now_hour
            ):
                due.append(self._buffers.pop(key))
        return due

    async def _write(self, buf: _Buffer) -> None:
        spec = buf.spec
        self._file_seq += 1
        name = f"part-{self.run_id}-{self._file_seq:06d}.parquet"
        path = partition_dir(self.root, spec, buf.hour_bucket) / name
        meta = {
            "schema_version": str(SCHEMA_VERSION),
            "run_id": self.run_id,
            "stream": spec.key,
            "wire_name": spec.wire_name,
        }
        loop = asyncio.get_running_loop()
        rows = buf.rows
        last_exc: BaseException | None = None
        for attempt in (1, 2):
            try:
                def persist():
                    table = build_table(spec.channel, rows, symbol=spec.symbol, venue=spec.venue, run_id=self.run_id)
                    return write_parquet_atomic(table, path, compression=self.compression, metadata=meta,
                                                fsync=self.fsync)
                res = await loop.run_in_executor(
                    self._executor,
                    persist,
                )
                break
            except Exception as e:  # disk full, permission, schema bug...
                last_exc = e
                self.write_errors += 1
                log.error("parquet write failed (attempt %d) for %s: %r", attempt, path, e)
                if attempt == 1:
                    await asyncio.sleep(1.0)
        else:
            self.failed = last_exc
            self._capacity.set()  # release waiters so they observe the failure
            raise RuntimeError(
                f"writer failed persisting {len(rows)} rows of {spec.key}; "
                f"{self.pending_rows} rows accepted but not persisted"
            ) from last_exc
        self.pending_rows -= res.rows
        self.persisted_rows += res.rows
        self.files_written += 1
        self.bytes_written += res.bytes
        self.last_write_wall = time.time()
        if self.pending_rows < self.max_pending_rows // 2:
            self._capacity.set()
        if self.on_persisted is not None:
            self.on_persisted(spec, res)

    async def flush(self, force: bool = False) -> int:
        """Flush due buffers sequentially. Returns number of files written."""
        now_hour = time.time_ns() // 1000 // HOUR_US
        due = self._due(time.monotonic(), now_hour, force)
        for buf in due:
            await self._write(buf)
        return len(due)

    async def run_flusher(self, tick: float = 1.0) -> None:
        """Background task: flush due buffers until cancelled. Raises on writer failure."""
        while not self._stop_flusher:
            try:
                await asyncio.wait_for(self._flush_now.wait(), timeout=tick)
            except asyncio.TimeoutError:
                pass
            self._flush_now.clear()
            await self.flush()

    def stop_flusher(self) -> None:
        """Finish the current write batch before exiting; cancellation loses detached buffers."""
        self._stop_flusher = True
        self._flush_now.set()

    async def close(self) -> None:
        """Final drain on shutdown: flush everything, then stop the thread."""
        try:
            if self.failed is None:
                await self.flush(force=True)
        finally:
            self._executor.shutdown(wait=True)

    def buffered_rows(self) -> int:
        return sum(len(b.rows) for b in self._buffers.values())
