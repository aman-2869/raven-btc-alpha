"""Explicit Arrow schemas and pure payload parsers.

Design rules
------------
* Every column has an explicit Arrow type, so the schema never varies by batch.
* Timestamps are int64 microseconds since the Unix epoch (UTC).
  - ``ts_local``: our receive time, stamped by the receive loop *before* JSON
    decoding (see streams.py). Never null.
  - ``ts_exchange``: Binance event time ``E`` (milliseconds on the wire,
    multiplied by 1000 exactly once here). Null when the payload has no ``E``
    (spot bookTicker): we never substitute local time or zero.
  - ``ts_trade``: Binance transaction/trade time ``T`` when present, else null.
* Parsers are pure functions: payload dict in, row tuple out, or ParseError.
  They validate (symbol, finite positive prices, non-negative sizes, plausible
  timestamps) and *flag* anomalies such as crossed books instead of fixing them.
* Constant columns (symbol, venue, run_id) are not stored per row in memory;
  the writer fills them at flush time. Row tuples hold only the varying
  columns, in the order given by ``*_ROW_FIELDS``.
"""

from __future__ import annotations

import math
from typing import Any

import pyarrow as pa

# ---------------------------------------------------------------------------
# Anomaly flags (bitmask in the int32 ``flags`` column)
# ---------------------------------------------------------------------------
FLAG_CROSSED = 1  # bid_px > ask_px
FLAG_ZERO_SPREAD = 2  # bid_px == ask_px
FLAG_ZERO_QTY = 4  # a quoted/traded size of exactly zero
FLAG_EXCHANGE_AFTER_LOCAL = 8  # ts_exchange > ts_local: negative apparent latency => clock skew
FLAG_DUPLICATE_ID = 16  # same update/agg id as the previous message of this stream
FLAG_ID_REGRESSION = 32  # id lower than the previous message of this stream
FLAG_ID_GAP = 64  # aggTrade only: agg id jumped by more than 1 (trades missed)
FLAG_LOCAL_CLOCK_REGRESSION = 128  # ts_local lower than the previous ts_local in this process

FLAG_NAMES = {
    FLAG_CROSSED: "crossed",
    FLAG_ZERO_SPREAD: "zero_spread",
    FLAG_ZERO_QTY: "zero_qty",
    FLAG_EXCHANGE_AFTER_LOCAL: "exchange_after_local",
    FLAG_DUPLICATE_ID: "duplicate_id",
    FLAG_ID_REGRESSION: "id_regression",
    FLAG_ID_GAP: "id_gap",
    FLAG_LOCAL_CLOCK_REGRESSION: "local_clock_regression",
}


def flag_names(flags: int) -> list[str]:
    return [name for bit, name in FLAG_NAMES.items() if flags & bit]


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
_COMMON_HEAD = [
    pa.field("ts_local", pa.int64(), nullable=False),
    pa.field("ts_exchange", pa.int64(), nullable=True),
    pa.field("ts_trade", pa.int64(), nullable=True),
    pa.field("symbol", pa.string(), nullable=False),
    pa.field("venue", pa.string(), nullable=False),
]
_COMMON_TAIL = [
    pa.field("run_id", pa.string(), nullable=False),
    pa.field("session_id", pa.int32(), nullable=False),  # connection attempt number within the run
    pa.field("recv_seq", pa.int64(), nullable=False),  # process-wide receive counter: orders same-µs ties
    pa.field("flags", pa.int32(), nullable=False),
]

BBO_SCHEMA = pa.schema(
    _COMMON_HEAD
    + [
        pa.field("update_id", pa.int64(), nullable=False),
        pa.field("bid_px", pa.float64(), nullable=False),
        pa.field("bid_qty", pa.float64(), nullable=False),
        pa.field("ask_px", pa.float64(), nullable=False),
        pa.field("ask_qty", pa.float64(), nullable=False),
    ]
    + _COMMON_TAIL
)

TRADE_SCHEMA = pa.schema(
    _COMMON_HEAD
    + [
        pa.field("agg_id", pa.int64(), nullable=False),
        pa.field("price", pa.float64(), nullable=False),
        pa.field("qty", pa.float64(), nullable=False),
        # True => buyer was the maker => the aggressor SOLD. Stored as sent.
        pa.field("is_buyer_maker", pa.bool_(), nullable=False),
        pa.field("first_trade_id", pa.int64(), nullable=True),
        pa.field("last_trade_id", pa.int64(), nullable=True),
        # USD-M payloads carry "nq" (and "st"), not described in the docs we
        # read. Stored verbatim (nullable) so nothing is lost; not interpreted.
        pa.field("nq", pa.float64(), nullable=True),
    ]
    + _COMMON_TAIL
)

CONST_FIELDS = ("symbol", "venue", "run_id")

SCHEMAS = {"bookTicker": BBO_SCHEMA, "aggTrade": TRADE_SCHEMA}
ROW_FIELDS = {
    channel: tuple(f.name for f in schema if f.name not in CONST_FIELDS) for channel, schema in SCHEMAS.items()
}
BBO_ROW_FIELDS = ROW_FIELDS["bookTicker"]
TRADE_ROW_FIELDS = ROW_FIELDS["aggTrade"]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
class ParseError(ValueError):
    """Payload is unusable (missing/invalid field). Counted, never written."""


# Plausible exchange time window in ms: 2017-01-01 .. 2100-01-01.
_MIN_TS_MS = 1_483_228_800_000
_MAX_TS_MS = 4_102_444_800_000


def _price(d: dict, key: str) -> float:
    try:
        v = float(d[key])
    except KeyError:
        raise ParseError(f"missing field {key!r}") from None
    except (TypeError, ValueError):
        raise ParseError(f"non-numeric {key!r}: {d.get(key)!r}") from None
    if not math.isfinite(v) or v <= 0:
        raise ParseError(f"invalid price {key!r}={v!r}")
    return v


def _qty(d: dict, key: str) -> float:
    try:
        v = float(d[key])
    except KeyError:
        raise ParseError(f"missing field {key!r}") from None
    except (TypeError, ValueError):
        raise ParseError(f"non-numeric {key!r}: {d.get(key)!r}") from None
    if not math.isfinite(v) or v < 0:
        raise ParseError(f"invalid quantity {key!r}={v!r}")
    return v


def _int(d: dict, key: str, *, required: bool = True) -> int | None:
    v = d.get(key)
    if v is None:
        if required:
            raise ParseError(f"missing field {key!r}")
        return None
    if type(v) is not int:  # rejects bool, float, str
        raise ParseError(f"non-integer {key!r}: {v!r}")
    return v


def _ts_ms_to_us(d: dict, key: str) -> int | None:
    """Exchange millisecond timestamp -> microseconds, or None if absent."""
    v = _int(d, key, required=False)
    if v is None:
        return None
    if not (_MIN_TS_MS <= v <= _MAX_TS_MS):
        raise ParseError(f"implausible timestamp {key!r}={v!r} (expected epoch ms)")
    return v * 1000


def _check_symbol(d: dict, symbol: str) -> None:
    s = d.get("s")
    if s != symbol:
        raise ParseError(f"unexpected symbol {s!r} (want {symbol!r})")


def _id_flags(new_id: int, prev_id: int | None, *, consecutive: bool) -> int:
    if prev_id is None:
        return 0
    if new_id == prev_id:
        return FLAG_DUPLICATE_ID
    if new_id < prev_id:
        return FLAG_ID_REGRESSION
    if consecutive and new_id > prev_id + 1:
        return FLAG_ID_GAP
    return 0


def parse_book_ticker(
    d: dict[str, Any],
    *,
    symbol: str,
    ts_local: int,
    recv_seq: int,
    session_id: int,
    prev_id: int | None,
    prev_ts_local: int | None = None,
) -> tuple[tuple, int]:
    """Return (row, update_id). Row order matches BBO_ROW_FIELDS.

    Spot payload: {"u","s","b","B","a","A"} (no E/T).
    USD-M payload: {"e":"bookTicker","u","s","b","B","a","A","T","E",...}.
    Update IDs are NOT consecutive for bookTicker, so jumps are not flagged.
    """
    _check_symbol(d, symbol)
    update_id = _int(d, "u")
    bid_px, ask_px = _price(d, "b"), _price(d, "a")
    bid_qty, ask_qty = _qty(d, "B"), _qty(d, "A")
    ts_exchange = _ts_ms_to_us(d, "E")
    ts_trade = _ts_ms_to_us(d, "T")

    flags = _id_flags(update_id, prev_id, consecutive=False)
    if bid_px > ask_px:
        flags |= FLAG_CROSSED
    elif bid_px == ask_px:
        flags |= FLAG_ZERO_SPREAD
    if bid_qty == 0 or ask_qty == 0:
        flags |= FLAG_ZERO_QTY
    if ts_exchange is not None and ts_exchange > ts_local:
        flags |= FLAG_EXCHANGE_AFTER_LOCAL
    if prev_ts_local is not None and ts_local < prev_ts_local:
        flags |= FLAG_LOCAL_CLOCK_REGRESSION

    row = (ts_local, ts_exchange, ts_trade, update_id, bid_px, bid_qty, ask_px, ask_qty, session_id, recv_seq, flags)
    return row, update_id


def parse_agg_trade(
    d: dict[str, Any],
    *,
    symbol: str,
    ts_local: int,
    recv_seq: int,
    session_id: int,
    prev_id: int | None,
    prev_ts_local: int | None = None,
) -> tuple[tuple, int]:
    """Return (row, agg_id). Row order matches TRADE_ROW_FIELDS.

    Both venues: {"e":"aggTrade","E","s","a","p","q","f","l","T","m",...}.
    Aggregate trade IDs are consecutive per symbol, so a jump > 1 is flagged
    as FLAG_ID_GAP (diagnostic of trades missed, e.g. across a reconnect).
    """
    _check_symbol(d, symbol)
    agg_id = _int(d, "a")
    price = _price(d, "p")
    qty = _qty(d, "q")
    m = d.get("m")
    if type(m) is not bool:
        raise ParseError(f"invalid is_buyer_maker 'm': {m!r}")
    ts_exchange = _ts_ms_to_us(d, "E")
    ts_trade = _ts_ms_to_us(d, "T")
    first_id = _int(d, "f", required=False)
    last_id = _int(d, "l", required=False)
    nq = _qty(d, "nq") if "nq" in d else None

    flags = _id_flags(agg_id, prev_id, consecutive=True)
    if qty == 0:
        flags |= FLAG_ZERO_QTY
    if ts_exchange is not None and ts_exchange > ts_local:
        flags |= FLAG_EXCHANGE_AFTER_LOCAL
    if prev_ts_local is not None and ts_local < prev_ts_local:
        flags |= FLAG_LOCAL_CLOCK_REGRESSION

    row = (ts_local, ts_exchange, ts_trade, agg_id, price, qty, m, first_id, last_id, nq, session_id, recv_seq, flags)
    return row, agg_id


PARSERS = {"bookTicker": parse_book_ticker, "aggTrade": parse_agg_trade}
# Expected payload "e" value per channel, used only when "e" is present.
EVENT_TYPES = {"bookTicker": "bookTicker", "aggTrade": "aggTrade", "depthDiff": "depthUpdate"}


def build_table(channel: str, rows: list[tuple], *, symbol: str, venue: str, run_id: str) -> pa.Table:
    """Assemble an Arrow table with the explicit schema from row tuples."""
    schema = SCHEMAS[channel]
    names = ROW_FIELDS[channel]
    n = len(rows)
    cols = list(zip(*rows)) if rows else [()] * len(names)
    by_name: dict[str, pa.Array] = {}
    for name, values in zip(names, cols):
        by_name[name] = pa.array(values, type=schema.field(name).type)
    by_name["symbol"] = pa.array([symbol] * n, type=pa.string())
    by_name["venue"] = pa.array([venue] * n, type=pa.string())
    by_name["run_id"] = pa.array([run_id] * n, type=pa.string())
    return pa.Table.from_arrays([by_name[f.name] for f in schema], schema=schema)


# ---------------------------------------------------------------------------
# Depth (Phase 3): raw diffs, REST snapshots, reconstructed top-N book states
# ---------------------------------------------------------------------------
# Prices/quantities in list columns are float64. A float64 parsed from a
# Binance decimal string (< 16 significant digits) round-trips exactly through
# repr(), so Decimal(repr(x)) recovers the wire value for book replay.
_F64_LIST = pa.list_(pa.float64())
BOOK_LEVELS = 10

DEPTH_DIFF_SCHEMA = pa.schema(
    _COMMON_HEAD
    + [
        pa.field("first_update_id", pa.int64(), nullable=False),  # U
        pa.field("final_update_id", pa.int64(), nullable=False),  # u
        pa.field("prev_final_update_id", pa.int64(), nullable=True),  # pu (USD-M only)
        pa.field("bid_px", _F64_LIST, nullable=False),
        pa.field("bid_qty", _F64_LIST, nullable=False),
        pa.field("ask_px", _F64_LIST, nullable=False),
        pa.field("ask_qty", _F64_LIST, nullable=False),
    ]
    + _COMMON_TAIL
)

DEPTH_SNAPSHOT_SCHEMA = pa.schema(
    _COMMON_HEAD  # ts_local = receipt of the REST response
    + [
        pa.field("ts_request", pa.int64(), nullable=False),  # local time the request was sent
        pa.field("last_update_id", pa.int64(), nullable=False),
        pa.field("bid_px", _F64_LIST, nullable=False),
        pa.field("bid_qty", _F64_LIST, nullable=False),
        pa.field("ask_px", _F64_LIST, nullable=False),
        pa.field("ask_qty", _F64_LIST, nullable=False),
    ]
    + _COMMON_TAIL
)

BOOK_TOP_SCHEMA = pa.schema(
    _COMMON_HEAD  # ts_local = receipt of the last diff applied (or of the failure)
    + [
        # Earliest local time this state was knowable: max(diff receipt, snapshot receipt).
        # Use THIS column (not ts_local) for as-of joins.
        pa.field("ts_available", pa.int64(), nullable=False),
        pa.field("update_id", pa.int64(), nullable=True),
        pa.field("sync_id", pa.int32(), nullable=False),
        pa.field("book_valid", pa.bool_(), nullable=False),
        pa.field("invalid_reason", pa.string(), nullable=True),
    ]
    + [pa.field(f"{side}_{kind}_{i}", pa.float64(), nullable=True)
       for side in ("bid", "ask") for i in range(1, BOOK_LEVELS + 1) for kind in ("px", "qty")]
    + _COMMON_TAIL
)

SCHEMAS.update({"depthDiff": DEPTH_DIFF_SCHEMA, "depthSnapshot": DEPTH_SNAPSHOT_SCHEMA, "bookTop": BOOK_TOP_SCHEMA})
ROW_FIELDS.update({ch: tuple(f.name for f in SCHEMAS[ch] if f.name not in CONST_FIELDS)
                   for ch in ("depthDiff", "depthSnapshot", "bookTop")})


def _levels(d: dict, key: str) -> tuple[list, list, list]:
    """Validate a [[price_str, qty_str], ...] list. Returns (raw pairs, px floats, qty floats)."""
    raw = d.get(key)
    if not isinstance(raw, list):
        raise ParseError(f"missing/invalid levels {key!r}")
    pxs, qtys = [], []
    for lvl in raw:
        if not (isinstance(lvl, list) and len(lvl) >= 2):
            raise ParseError(f"bad level in {key!r}: {lvl!r}")
        px, qty = _price({"p": lvl[0]}, "p"), _qty({"q": lvl[1]}, "q")
        pxs.append(px)
        qtys.append(qty)
    return [(lvl[0], lvl[1]) for lvl in raw], pxs, qtys


def parse_depth_diff(d: dict, *, symbol: str, ts_local: int, recv_seq: int, session_id: int):
    """Return (row, book.Diff). Spot: {e,E,s,U,u,b,a}; USD-M adds T and pu."""
    from .book import Diff  # local import: book.py has no dependency on schema.py

    _check_symbol(d, symbol)
    U, u = _int(d, "U"), _int(d, "u")
    pu = _int(d, "pu", required=False)
    if u < U:
        raise ParseError(f"u={u} < U={U}")
    ts_exchange, ts_trade = _ts_ms_to_us(d, "E"), _ts_ms_to_us(d, "T")
    braw, bpx, bq = _levels(d, "b")
    araw, apx, aq = _levels(d, "a")
    flags = FLAG_EXCHANGE_AFTER_LOCAL if ts_exchange is not None and ts_exchange > ts_local else 0
    row = (ts_local, ts_exchange, ts_trade, U, u, pu, bpx, bq, apx, aq, session_id, recv_seq, flags)
    diff = Diff(U=U, u=u, pu=pu, bids=braw, asks=araw, ts_local=ts_local, ts_exchange=ts_exchange,
                ts_trade=ts_trade, recv_seq=recv_seq)
    return row, diff


def parse_depth_snapshot(d: dict, *, ts_request: int, ts_local: int, recv_seq: int, session_id: int):
    """Return (row, book.Snapshot) from a REST depth response."""
    from .book import Snapshot

    L = _int(d, "lastUpdateId")
    ts_exchange, ts_trade = _ts_ms_to_us(d, "E"), _ts_ms_to_us(d, "T")
    braw, bpx, bq = _levels(d, "bids")
    araw, apx, aq = _levels(d, "asks")
    row = (ts_local, ts_exchange, ts_trade, ts_request, L, bpx, bq, apx, aq, session_id, recv_seq, 0)
    return row, Snapshot(last_update_id=L, bids=braw, asks=araw, ts_local=ts_local, ts_request=ts_request)


def book_row(state=None, *, invalid=None, session_id: int, levels: int = BOOK_LEVELS) -> tuple:
    """Row for BOOK_TOP_SCHEMA from a book.BookState or a book.Invalid."""
    empty = [None] * (4 * levels)
    if invalid is not None:
        return (invalid.ts_local, None, None, invalid.ts_local, None, invalid.sync_id, False, invalid.reason,
                *empty, session_id, 0, 0)
    vals = []
    for side in (state.bids, state.asks):
        for i in range(levels):
            px, qty = side[i] if i < len(side) else (None, None)
            vals += [px, qty]
    return (state.ts_local, state.ts_exchange, state.ts_trade, state.ts_available, state.update_id, state.sync_id,
            state.valid, None, *vals, session_id, state.recv_seq, state.flags)
