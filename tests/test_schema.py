import copy

import pyarrow as pa
import pytest

from collector import schema as S

TS = 1_796_036_938_200_000  # a µs local receive time just after the fixture events


def bbo(d, prev_id=None, ts_local=TS, prev_ts_local=None):
    return S.parse_book_ticker(
        d, symbol="BTCUSDT", ts_local=ts_local, recv_seq=7, session_id=1, prev_id=prev_id, prev_ts_local=prev_ts_local
    )


def trade(d, prev_id=None, ts_local=TS):
    return S.parse_agg_trade(d, symbol="BTCUSDT", ts_local=ts_local, recv_seq=8, session_id=1, prev_id=prev_id)


def as_dict(row, channel):
    return dict(zip(S.ROW_FIELDS[channel], row))


def test_spot_bbo_has_null_exchange_time(payloads):
    row, uid = bbo(payloads["spot_book_ticker_wrapped"]["data"])
    r = as_dict(row, "bookTicker")
    assert r["ts_exchange"] is None and r["ts_trade"] is None  # never invented
    assert r["ts_local"] == TS
    assert uid == r["update_id"] == 103972244268
    assert (r["bid_px"], r["bid_qty"], r["ask_px"], r["ask_qty"]) == (59742.62, 4.32864, 59742.63, 0.69804)
    assert r["flags"] == 0


def test_um_bbo_converts_ms_to_us_exactly_once(payloads):
    r = as_dict(bbo(payloads["um_book_ticker"])[0], "bookTicker")
    assert r["ts_exchange"] == 1796036937557 * 1000
    assert r["ts_trade"] == 1796036937557 * 1000


def test_trades_both_venues(payloads):
    spot = as_dict(trade(payloads["spot_agg_trade_wrapped"]["data"])[0], "aggTrade")
    assert spot["ts_exchange"] == 1796036938095000 and spot["ts_trade"] == 1796036938094000
    assert spot["is_buyer_maker"] is False and spot["nq"] is None
    assert (spot["first_trade_id"], spot["last_trade_id"]) == (6931299316, 6931299316)
    um = as_dict(trade(payloads["um_agg_trade"])[0], "aggTrade")
    assert um["is_buyer_maker"] is True and um["nq"] == 0.001 and um["agg_id"] == 3558219663


@pytest.mark.parametrize(
    "mutate, msg",
    [
        (lambda d: d.pop("b"), "missing"),
        (lambda d: d.update(b="abc"), "non-numeric"),
        (lambda d: d.update(b="nan"), "invalid price"),
        (lambda d: d.update(a="0"), "invalid price"),
        (lambda d: d.update(B="-1"), "invalid quantity"),
        (lambda d: d.update(s="ETHUSDT"), "unexpected symbol"),
        (lambda d: d.update(u="12"), "non-integer"),
        (lambda d: d.update(E=1796036937557000), "implausible"),  # µs where ms expected
        (lambda d: d.update(E=True), "non-integer"),
    ],
)
def test_bbo_malformed_rejected(payloads, mutate, msg):
    d = copy.deepcopy(payloads["um_book_ticker"])
    mutate(d)
    with pytest.raises(S.ParseError, match=msg):
        bbo(d)


def test_trade_bad_side_rejected(payloads):
    d = copy.deepcopy(payloads["um_agg_trade"])
    d["m"] = "true"
    with pytest.raises(S.ParseError):
        trade(d)


def test_crossed_and_zero_spread_flagged_not_corrected(payloads):
    d = copy.deepcopy(payloads["um_book_ticker"])
    d.update(b="100.5", a="100.0")
    r = as_dict(bbo(d)[0], "bookTicker")
    assert r["flags"] & S.FLAG_CROSSED and (r["bid_px"], r["ask_px"]) == (100.5, 100.0)
    d.update(b="100.0", a="100.0", B="0")
    f = as_dict(bbo(d)[0], "bookTicker")["flags"]
    assert f & S.FLAG_ZERO_SPREAD and f & S.FLAG_ZERO_QTY and not f & S.FLAG_CROSSED


def test_bbo_id_jumps_are_not_gaps_but_duplicates_and_regressions_are(payloads):
    d = payloads["um_book_ticker"]
    u = d["u"]
    assert bbo(d, prev_id=u - 500)[0][-1] == 0  # bookTicker ids are not consecutive
    assert bbo(d, prev_id=u)[0][-1] & S.FLAG_DUPLICATE_ID
    assert bbo(d, prev_id=u + 1)[0][-1] & S.FLAG_ID_REGRESSION


def test_agg_id_gap_flagged(payloads):
    d = payloads["um_agg_trade"]
    a = d["a"]
    assert trade(d, prev_id=a - 1)[0][-1] == 0
    assert trade(d, prev_id=a - 5)[0][-1] & S.FLAG_ID_GAP
    assert trade(d, prev_id=a)[0][-1] & S.FLAG_DUPLICATE_ID


def test_clock_flags(payloads):
    d = payloads["um_book_ticker"]
    early_local = d["E"] * 1000 - 1  # local clock behind exchange
    assert bbo(d, ts_local=early_local)[0][-1] & S.FLAG_EXCHANGE_AFTER_LOCAL
    assert bbo(d, prev_ts_local=TS + 1)[0][-1] & S.FLAG_LOCAL_CLOCK_REGRESSION


def test_build_table_schema_is_explicit_and_stable(payloads):
    r1 = bbo(payloads["spot_book_ticker_wrapped"]["data"])[0]
    r2 = bbo(payloads["um_book_ticker"])[0]
    for rows in ([r1], [r1, r2]):  # all-null ts_exchange batch must not change the type
        t = S.build_table("bookTicker", rows, symbol="BTCUSDT", venue="binance_um", run_id="r")
        assert t.schema.equals(S.BBO_SCHEMA)
        assert t.schema.field("ts_exchange").type == pa.int64()
    assert t.column("venue").to_pylist() == ["binance_um", "binance_um"]


def test_same_microsecond_rows_keep_recv_seq_order(payloads):
    d = payloads["um_book_ticker"]
    a = S.parse_book_ticker(d, symbol="BTCUSDT", ts_local=TS, recv_seq=1, session_id=1, prev_id=None)[0]
    b = S.parse_book_ticker(d, symbol="BTCUSDT", ts_local=TS, recv_seq=2, session_id=1, prev_id=None)[0]
    fa, fb = as_dict(a, "bookTicker"), as_dict(b, "bookTicker")
    assert fa["ts_local"] == fb["ts_local"] and fa["recv_seq"] < fb["recv_seq"]


def test_flag_names():
    assert S.flag_names(S.FLAG_CROSSED | S.FLAG_ID_GAP) == ["crossed", "id_gap"]
