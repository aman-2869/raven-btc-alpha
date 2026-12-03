import asyncio
from unittest import mock

import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

from collector import writer as W
from collector.config import StreamSpec
from collector.schema import BBO_SCHEMA, build_table

SPEC = StreamSpec("binance_um", "bookTicker", "btcusdt@bookTicker", "BTCUSDT")
H = W.HOUR_US
BASE = 1_796_036_400_000_000 - (1_796_036_400_000_000 % H)  # an exact UTC hour boundary


def row(ts_local, seq=0):
    return (ts_local, None, None, seq, 100.0, 1.0, 100.1, 2.0, 1, seq, 0)


def make_sink(tmp_path, **kw):
    params = dict(flush_rows=1000, flush_seconds=3600, max_pending_rows=10_000, fsync=False)
    params.update(kw)
    persisted = []
    sink = W.ParquetSink(tmp_path, "run1", on_persisted=lambda s, r: persisted.append(r), **params)
    return sink, persisted


def test_partition_path_uses_utc_receive_hour(tmp_path):
    p = W.partition_dir(tmp_path, SPEC, BASE // H)
    assert p.relative_to(tmp_path).as_posix().startswith("bookTicker/venue=binance_um/symbol=BTCUSDT/date=2026-")
    assert p.name.startswith("hour=")


async def test_buffers_split_at_hour_boundary_and_files_are_readable(tmp_path):
    sink, persisted = make_sink(tmp_path)
    for i, ts in enumerate([BASE - 2, BASE - 1, BASE, BASE + 1, BASE + 2]):
        sink.add(SPEC, row(ts, i))
    await sink.close()
    assert [r.rows for r in persisted] == [2, 3]
    assert persisted[0].path.parent != persisted[1].path.parent  # different hour partitions
    assert sink.pending_rows == 0 and sink.persisted_rows == 5
    t = ds.dataset(tmp_path / "bookTicker", format="parquet", partitioning="hive").to_table()
    assert t.num_rows == 5
    md = pq.read_metadata(persisted[0].path)
    assert md.schema.to_arrow_schema().remove_metadata().equals(BBO_SCHEMA)
    assert md.metadata[b"run_id"] == b"run1" and md.metadata[b"schema_version"] == b"1"


async def test_flush_on_row_threshold_and_unique_names(tmp_path):
    sink, persisted = make_sink(tmp_path, flush_rows=3, max_pending_rows=100)
    now = BASE + 10  # any hour; ensure buffers are "current" by patching the clock
    with mock.patch("collector.writer.time.time_ns", return_value=now * 1000):
        for i in range(7):
            sink.add(SPEC, row(now + i, i))
        await sink.flush()  # one buffer per (stream, hour); it reached the 3-row threshold
        assert sink.persisted_rows == 7  # whole buffer (7 rows) flushed because it reached the threshold
        sink.add(SPEC, row(now + 100, 100))
        await sink.flush()
        assert sink.persisted_rows == 7  # 1 row, below threshold, not yet old: stays buffered
        await sink.close()
    names = [r.path.name for r in persisted]
    assert len(names) == len(set(names)) == 2
    assert sink.persisted_rows == 8


def test_atomic_write_leaves_no_temp_and_refuses_overwrite(tmp_path):
    t = build_table("bookTicker", [row(BASE)], symbol="BTCUSDT", venue="binance_um", run_id="r")
    final = tmp_path / "x" / "part-a.parquet"
    W.write_parquet_atomic(t, final, compression="zstd", metadata={}, fsync=True)
    assert final.exists() and not list(final.parent.glob("*.tmp"))
    with pytest.raises(FileExistsError):
        W.write_parquet_atomic(t, final, compression="zstd", metadata={})
    assert not list(final.parent.glob(".*.tmp"))  # temp cleaned up on failure


def test_interrupted_temp_files_are_quarantined_not_deleted(tmp_path):
    d = tmp_path / "bookTicker" / "venue=x" / "hour=01"
    d.mkdir(parents=True)
    tmp = d / (".part-r-000001" + W.TMP_SUFFIX)
    tmp.write_bytes(b"partial")
    moved = W.quarantine_temp_files(tmp_path)
    assert len(moved) == 1 and moved[0].read_bytes() == b"partial" and not tmp.exists()
    assert W.quarantine_temp_files(tmp_path) == []  # idempotent


async def test_writer_failure_is_surfaced_not_swallowed(tmp_path):
    sink, _ = make_sink(tmp_path)
    sink.add(SPEC, row(BASE))
    with mock.patch("collector.writer.write_parquet_atomic", side_effect=OSError(28, "No space left on device")):
        with pytest.raises(RuntimeError, match="writer failed"):
            await sink.flush(force=True)
    assert sink.failed is not None and sink.write_errors == 2 and sink.persisted_rows == 0
    with pytest.raises(RuntimeError):
        sink.add(SPEC, row(BASE + 1))  # refuses new rows once failed
    sink._executor.shutdown()


async def test_backpressure_blocks_until_drained(tmp_path):
    sink, _ = make_sink(tmp_path, flush_rows=2, max_pending_rows=8)
    for i in range(8):
        sink.add(SPEC, row(BASE + i, i))
    assert not sink.has_capacity and sink.pending_high_water == 8
    waiter = asyncio.create_task(sink.wait_capacity())
    await asyncio.sleep(0)
    assert not waiter.done()
    await sink.flush(force=True)
    await asyncio.wait_for(waiter, 1)
    assert sink.has_capacity and sink.backpressure_waits == 1
    await sink.close()
