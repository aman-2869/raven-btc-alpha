"""Clean stops must not be classified as fatal; real task failures must be."""

import asyncio

from collector.app import fatal_exits


async def _done(coro):
    t = asyncio.create_task(coro)
    await asyncio.gather(t, return_exceptions=True)
    return t


async def _ok():
    return None


async def _boom():
    raise RuntimeError("writer failed")


async def test_clean_stop_with_tasks_finishing_together_is_not_fatal():
    stopper, conn, heart = await _done(_ok()), await _done(_ok()), await _done(_ok())
    assert fatal_exits({stopper, conn, heart}, stopper=stopper, stop_requested=True) == []


async def test_raised_task_is_fatal_even_during_stop():
    stopper, flusher = await _done(_ok()), await _done(_boom())
    assert fatal_exits({stopper, flusher}, stopper=stopper, stop_requested=True) == [flusher]


async def test_unexpected_normal_return_without_stop_is_fatal():
    stopper = asyncio.create_task(asyncio.sleep(10))
    conn = await _done(_ok())
    assert fatal_exits({conn}, stopper=stopper, stop_requested=False) == [conn]
    stopper.cancel()
