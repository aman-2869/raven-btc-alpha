"""Local order book reconstruction: venue-specific snapshot + diff synchronisation.

Pure logic, no I/O: ``BookSync`` consumes diff events and REST snapshots (each
already stamped with its local receive time) and returns output events. That
keeps every sequencing rule unit-testable with hand-written fixtures.

Binance rules implemented (official docs, checked 2026-11-30):

Spot (``/api/v3/depth`` + ``<symbol>@depth@100ms``)
  1. Buffer diffs; fetch snapshot (lastUpdateId = L).
  2. Drop buffered diffs with ``u <= L``.
  3. The first remaining diff must satisfy ``U <= L + 1`` (L+1 falls within
     [U, u]); otherwise the snapshot is too old / events were missed: restart.
  4. Thereafter: ignore a diff with ``u < book_id`` (stale); a diff with
     ``U > book_id + 1`` means a gap: restart. Else apply and set book_id = u.

USD-M futures (``/fapi/v1/depth`` + ``<symbol>@depth@100ms`` on /public)
  1. Buffer diffs; fetch snapshot (L).
  2. Drop diffs with ``u < L``.
  3. The first processed diff must satisfy ``U <= L <= u``; otherwise restart.
  4. Thereafter each diff's ``pu`` must equal the previous diff's ``u``;
     otherwise restart.

Both: quantities are absolute; quantity 0 removes the level (removing an
unknown level is normal). Prices are keyed by exact ``Decimal`` parsed from
the wire string, never by float, so equal prices always collide.

Validity and the information boundary
-------------------------------------
* A book state is emitted only after the bridge diff has been applied.
* ``ts_available = max(ts_local of the last applied diff, ts_local of the
  snapshot response)``: a reconstructed state cannot be known before *both* the
  snapshot and every diff used have been received. Diffs buffered before the
  snapshot arrived are therefore never back-dated to their own arrival time.
* The book is only trustworthy inside the price band covered by the snapshot
  (diffs only report changed levels). If any of the top-N levels falls outside
  that band, or the book crosses, the state is invalidated and resynchronised.
* Any failure emits an ``invalid`` event immediately (so downstream as-of joins
  never carry a stale book forward), resets the book and asks for a new
  snapshot. A reconnect is handled by the caller creating a fresh ``BookSync``.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

SPOT = "spot"
UM = "um"

# flags for book states (int32 bitmask, separate namespace from trade/BBO flags)
BOOK_INSUFFICIENT_DEPTH = 1  # fewer than N levels known on a side
# (crossed books and top levels outside the snapshot band are not flagged:
#  they invalidate the book and trigger a resync instead)


class BookError(ValueError):
    pass


def to_price(s: str) -> Decimal:
    try:
        p = Decimal(s)
    except (InvalidOperation, TypeError):
        raise BookError(f"bad price {s!r}") from None
    if not p.is_finite() or p <= 0:
        raise BookError(f"bad price {s!r}")
    return p


def to_qty(s: str) -> float:
    try:
        q = float(s)
    except (TypeError, ValueError):
        raise BookError(f"bad qty {s!r}") from None
    if q != q or q < 0 or q == float("inf"):
        raise BookError(f"bad qty {s!r}")
    return q


@dataclass
class Diff:
    U: int
    u: int
    pu: int | None
    bids: list  # [(price_str, qty_str), ...]
    asks: list
    ts_local: int
    ts_exchange: int | None = None
    ts_trade: int | None = None
    recv_seq: int = 0


@dataclass
class Snapshot:
    last_update_id: int
    bids: list
    asks: list
    ts_local: int  # receipt of the REST response
    ts_request: int = 0


@dataclass
class BookState:
    ts_local: int  # receive time of the last diff applied
    ts_available: int  # earliest time this state could be known (see module doc)
    ts_exchange: int | None
    ts_trade: int | None
    update_id: int
    sync_id: int
    valid: bool
    flags: int
    bids: list  # [(price_float, qty), ...] best first, up to N
    asks: list
    recv_seq: int


@dataclass
class Invalid:
    ts_local: int
    reason: str
    sync_id: int


@dataclass
class NeedSnapshot:
    reason: str


@dataclass
class BookSync:
    rule: str  # SPOT | UM
    depth: int = 10
    max_buffer: int = 6000

    state: str = "buffering"  # buffering -> bridging -> synced
    bids: dict = field(default_factory=dict)  # Decimal -> qty
    asks: dict = field(default_factory=dict)
    book_id: int | None = None  # spot: last applied u ; um: last applied u
    snapshot: Snapshot | None = None
    band: tuple | None = None  # (lowest snapshot bid, highest snapshot ask)
    buffer: list = field(default_factory=list)
    sync_id: int = 0  # increments on every successful (re)synchronisation
    # counters
    applied: int = 0
    dropped_stale: int = 0
    resyncs: int = 0
    last_invalid_reason: str | None = None

    def __post_init__(self):
        if self.rule not in (SPOT, UM):
            raise ValueError(self.rule)

    @property
    def valid(self) -> bool:
        return self.state == "synced"

    # ------------------------------------------------------------------
    def on_diff(self, d: Diff) -> list:
        if self.state == "buffering":
            self.buffer.append(d)
            if len(self.buffer) > self.max_buffer:
                self.buffer = [d]
                return [NeedSnapshot("diff buffer overflow while waiting for snapshot")]
            return []
        if self.state == "bridging":
            return self._bridge([d])
        return self._apply_synced(d)

    def on_snapshot(self, s: Snapshot) -> list:
        """Install a snapshot and bridge the buffered diffs onto it."""
        if self.state == "synced":
            return []  # stale request completing after a successful sync
        try:
            bids = {to_price(p): to_qty(q) for p, q in s.bids}
            asks = {to_price(p): to_qty(q) for p, q in s.asks}
        except BookError as e:
            return self._fail(s.ts_local, f"bad snapshot: {e}")
        if not bids or not asks:
            return self._fail(s.ts_local, "empty snapshot")
        self.bids = {p: q for p, q in bids.items() if q > 0}
        self.asks = {p: q for p, q in asks.items() if q > 0}
        self.band = (min(bids), max(asks))
        self.snapshot = s
        self.book_id = s.last_update_id
        self.state = "bridging"
        buffered, self.buffer = self.buffer, []
        events = self._bridge(buffered)
        for event in events:
            if isinstance(event, Invalid):
                event.ts_local = max(event.ts_local, s.ts_local)
        return events

    # ------------------------------------------------------------------
    def _bridge(self, diffs: list) -> list:
        L = self.snapshot.last_update_id
        out: list = []
        last_applied = None
        for i, d in enumerate(diffs):
            if self.state == "synced":
                res = self._apply_synced(d, emit=False)
                if res:  # failure inside the buffered diffs: keep the rest for the next sync
                    self.buffer = list(diffs[i:])
                    return out + res
                last_applied = d
                continue
            if self.rule == SPOT:
                if d.u <= L:
                    self.dropped_stale += 1
                    continue
                ok = d.U <= L + 1
            else:
                if d.u < L:
                    self.dropped_stale += 1
                    continue
                ok = d.U <= L <= d.u
            if not ok:
                # the snapshot is older than the first usable diff, or diffs are missing
                self.buffer = list(diffs[i:])
                return out + self._fail(d.ts_local, f"no diff bridges snapshot {L} (first usable U={d.U}, u={d.u})", keep_buffer=True)
            err = self._apply_levels(d)
            if err:
                return out + self._fail(d.ts_local, err)
            self.book_id = d.u
            self.state = "synced"
            self.sync_id += 1
            last_applied = d
        if self.state == "synced" and last_applied is not None:
            out += self._emit(last_applied)
        return out

    def _apply_synced(self, d: Diff, emit: bool = True) -> list:
        if self.rule == SPOT:
            if d.u < self.book_id:
                self.dropped_stale += 1
                return []
            if d.U > self.book_id + 1:
                return self._fail(d.ts_local, f"sequence gap: U={d.U} > book_id+1={self.book_id + 1}", restart_with=d)
        else:
            if d.pu != self.book_id:
                return self._fail(d.ts_local, f"sequence break: pu={d.pu} != previous u={self.book_id}", restart_with=d)
        err = self._apply_levels(d)
        if err:
            return self._fail(d.ts_local, err)
        self.book_id = d.u
        return self._emit(d) if emit else []

    def _apply_levels(self, d: Diff) -> str | None:
        try:
            for side, levels in ((self.bids, d.bids), (self.asks, d.asks)):
                for p, q in levels:
                    price, qty = to_price(p), to_qty(q)
                    if qty == 0:
                        side.pop(price, None)
                    else:
                        side[price] = qty
        except BookError as e:
            return f"bad diff level: {e}"
        self.applied += 1
        return None

    def _emit(self, d: Diff) -> list:
        n = self.depth
        top_b = heapq.nlargest(n, self.bids)
        top_a = heapq.nsmallest(n, self.asks)
        flags = 0
        if len(top_b) < n or len(top_a) < n:
            flags |= BOOK_INSUFFICIENT_DEPTH
        if top_b and top_a and top_b[0] >= top_a[0]:
            return self._fail(d.ts_local, f"crossed book: bid {top_b[0]} >= ask {top_a[0]}")
        lo, hi = self.band
        if (top_b and top_b[-1] < lo) or (top_a and top_a[-1] > hi):
            return self._fail(d.ts_local, "top levels moved outside the snapshot price band")
        state = BookState(
            ts_local=d.ts_local,
            ts_available=max(d.ts_local, self.snapshot.ts_local),
            ts_exchange=d.ts_exchange,
            ts_trade=d.ts_trade,
            update_id=self.book_id,
            sync_id=self.sync_id,
            valid=not (flags & BOOK_INSUFFICIENT_DEPTH),
            flags=flags,
            bids=[(float(p), self.bids[p]) for p in top_b],
            asks=[(float(p), self.asks[p]) for p in top_a],
            recv_seq=d.recv_seq,
        )
        return [state]

    def _fail(self, ts_local: int, reason: str, *, keep_buffer: bool = False, restart_with: Diff | None = None) -> list:
        self.bids, self.asks = {}, {}
        self.book_id = None
        self.snapshot = None
        self.band = None
        self.state = "buffering"
        if not keep_buffer:
            self.buffer = [restart_with] if restart_with is not None else []
        self.resyncs += 1
        self.last_invalid_reason = reason
        # Always emit the invalid marker, even if no valid state was emitted yet:
        # it is cheap and makes every failure visible in the output dataset.
        return [Invalid(ts_local, reason, self.sync_id), NeedSnapshot(reason)]
