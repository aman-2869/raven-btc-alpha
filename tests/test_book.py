"""Deterministic tests of the venue-specific book synchronisation rules."""

import pytest

from collector.book import SPOT, UM, BookState, BookSync, Diff, Invalid, NeedSnapshot, Snapshot

BIDS = [(f"{100 - i}.00", "1.0") for i in range(15)]  # 100 .. 86
ASKS = [(f"{101 + i}.00", "1.0") for i in range(15)]  # 101 .. 115


def snap(L, ts=1_000):
    return Snapshot(last_update_id=L, bids=BIDS, asks=ASKS, ts_local=ts)


def d(U, u, pu=None, bids=(), asks=(), ts=500):
    return Diff(U=U, u=u, pu=pu, bids=list(bids), asks=list(asks), ts_local=ts, recv_seq=u)


def kinds(events):
    return [type(e).__name__ for e in events]


# ---------------------------------------------------------------- spot rules
def test_spot_bridge_drops_old_and_applies_bridging_event():
    b = BookSync(SPOT)
    assert b.on_diff(d(90, 95)) == []  # buffered, u <= L => dropped later
    b.on_diff(d(96, 105, bids=[("100.00", "5.0")], ts=600))  # U <= L+1 <= u: bridges L=100
    b.on_diff(d(106, 110, asks=[("101.00", "0")], ts=700))  # removes best ask
    out = b.on_snapshot(snap(100, ts=1_000))
    assert kinds(out) == ["BookState"]
    st: BookState = out[0]
    assert b.valid and st.update_id == 110 and b.dropped_stale == 1
    assert st.bids[0] == (100.0, 5.0) and st.asks[0] == (102.0, 1.0)
    # information boundary: buffered diffs are not back-dated before the snapshot receipt
    assert st.ts_local == 700 and st.ts_available == 1_000
    assert len(st.bids) == len(st.asks) == 10 and st.valid


def test_spot_bridge_exactly_at_L_plus_1():
    b = BookSync(SPOT)
    b.on_diff(d(101, 104))
    assert kinds(b.on_snapshot(snap(100))) == ["BookState"]


def test_spot_snapshot_too_old_requests_new_snapshot_and_keeps_buffer():
    b = BookSync(SPOT)
    b.on_diff(d(105, 110))  # first U=105 > L+1=101: snapshot older than the stream
    out = b.on_snapshot(snap(100))
    assert kinds(out) == ["Invalid", "NeedSnapshot"] and not b.valid
    assert [x.U for x in b.buffer] == [105]  # retained for the next snapshot
    assert kinds(b.on_snapshot(snap(107))) == ["BookState"]  # newer snapshot bridges


def test_spot_gap_invalidates_and_stale_event_ignored():
    b = BookSync(SPOT)
    b.on_diff(d(99, 101))
    b.on_snapshot(snap(100))
    assert b.on_diff(d(95, 99)) == [] and b.dropped_stale == 1  # u < book_id: stale, ignored
    out = b.on_diff(d(103, 105, ts=2_000))  # expected U=102: gap
    assert kinds(out) == ["Invalid", "NeedSnapshot"] and out[0].ts_local == 2_000
    assert not b.valid and b.resyncs == 1 and [x.U for x in b.buffer] == [103]


def test_spot_live_continuation_after_sync_is_available_at_its_own_receipt():
    b = BookSync(SPOT)
    b.on_diff(d(99, 101))
    b.on_snapshot(snap(100, ts=1_000))
    st = b.on_diff(d(102, 103, bids=[("100.50", "2")], ts=1_500))[0]
    assert st.ts_available == 1_500 and st.bids[0] == (100.5, 2.0)


# ------------------------------------------------------------------ um rules
def test_um_bridge_requires_U_le_L_le_u():
    b = BookSync(UM)
    b.on_diff(d(80, 99, pu=79))  # u < L: dropped
    b.on_diff(d(100, 100, pu=99))  # U <= 100 <= u: bridge (boundary U == L == u)
    b.on_diff(d(101, 120, pu=100))
    out = b.on_snapshot(snap(100))
    assert kinds(out) == ["BookState"] and out[0].update_id == 120


def test_um_u_equal_L_is_not_dropped_but_bridges():
    b = BookSync(UM)
    b.on_diff(d(90, 100, pu=89))
    assert kinds(b.on_snapshot(snap(100))) == ["BookState"]


def test_um_first_event_after_L_fails_bridge():
    b = BookSync(UM)
    b.on_diff(d(101, 110, pu=100))  # U > L: snapshot too old
    assert kinds(b.on_snapshot(snap(100))) == ["Invalid", "NeedSnapshot"]


def test_um_pu_break_invalidates():
    b = BookSync(UM)
    b.on_diff(d(95, 105, pu=94))
    b.on_snapshot(snap(100))
    assert kinds(b.on_diff(d(106, 110, pu=105))) == ["BookState"]
    out = b.on_diff(d(112, 115, pu=111))  # previous u was 110
    assert kinds(out) == ["Invalid", "NeedSnapshot"] and "pu=111" in out[0].reason


def test_um_waits_for_bridge_when_snapshot_newer_than_buffer():
    b = BookSync(UM)
    b.on_diff(d(80, 90, pu=79))
    assert b.on_snapshot(snap(100)) == []  # everything dropped; still bridging
    assert b.state == "bridging"
    assert kinds(b.on_diff(d(95, 104, pu=90, ts=2_000))) == ["BookState"]


# ------------------------------------------------------------- book content
def test_zero_qty_removes_level_and_unknown_removal_is_harmless():
    b = BookSync(SPOT)
    b.on_diff(d(101, 101, bids=[("100.00", "0"), ("50.00", "0")]))
    st = b.on_snapshot(snap(100))[0]
    assert st.bids[0][0] == 99.0


def test_exact_decimal_price_keys():
    b = BookSync(SPOT)
    b.on_diff(d(101, 101, bids=[("100.0", "7")]))  # same price as "100.00" in the snapshot
    st = b.on_snapshot(snap(100))[0]
    assert st.bids[0] == (100.0, 7.0) and st.bids[1][0] == 99.0


def test_crossed_book_invalidates():
    b = BookSync(SPOT)
    b.on_diff(d(101, 101, bids=[("101.50", "1")]))  # bid above best ask 101
    out = b.on_snapshot(snap(100))
    assert kinds(out) == ["Invalid", "NeedSnapshot"] and "crossed" in out[0].reason


def test_top_levels_outside_snapshot_band_invalidate():
    b = BookSync(SPOT)
    # remove 10 of the 15 snapshot bids: the 10th best bid would come from outside the band
    b.on_diff(d(101, 101, bids=[(f"{100 - i}.00", "0") for i in range(10)] + [("10.00", "1")]))
    out = b.on_snapshot(snap(100))
    assert kinds(out) == ["Invalid", "NeedSnapshot"] and "band" in out[0].reason


def test_insufficient_depth_flagged_not_invented():
    b = BookSync(SPOT, depth=20)  # snapshot has only 15 levels
    b.on_diff(d(101, 101))
    st = b.on_snapshot(snap(100))[0]
    assert not st.valid and st.flags & 1 and len(st.bids) == 15


def test_buffer_overflow_requests_snapshot():
    b = BookSync(SPOT, max_buffer=3)
    for i in range(3):
        assert b.on_diff(d(i, i)) == []
    out = b.on_diff(d(3, 3))
    assert kinds(out) == ["NeedSnapshot"] and len(b.buffer) == 1


def test_late_snapshot_after_sync_is_ignored():
    b = BookSync(SPOT)
    b.on_diff(d(101, 101))
    b.on_snapshot(snap(100))
    assert b.on_snapshot(snap(90)) == [] and b.valid


def test_bad_level_invalidates():
    b = BookSync(SPOT)
    b.on_diff(d(101, 101, bids=[("abc", "1")]))
    out = b.on_snapshot(snap(100))
    assert isinstance(out[0], Invalid) and isinstance(out[1], NeedSnapshot)


def test_unknown_rule_rejected():
    with pytest.raises(ValueError):
        BookSync("coin_m")
