"""Clock grids on receive time (brief §3.2, Appendix A): the 1-second headline grid and a 100 ms grid.

Grid point k, with a step of ``step_us`` microseconds, carries the state known at
time k·step: for each best bid/ask stream, the last quote with ``ts_local <= k·step``;
for flows, the sum over receive times in ((k−1)·step, k·step]. Every message is
keyed by the first grid point that "sees" it, ``ceil(ts_local / step)``. A message
received exactly at t belongs to t; one received 1 µs later belongs to the next point.

The grid is complete: every step between start and end is present, including steps
inside capture gaps. A stream is *stale* at k when its last message is older than
its staleness limit (``STALE_S``, or ``DEPTH_STALE_S`` for the 10-level book), or
when nothing has been received yet. The grid marks this per stream and never fills
it; callers decide what to drop (``research.labels.usable``).

Per-event quantities computed before aggregation (each is reset after a silence
longer than STALE_S, because a difference across a disconnect is not order flow):

* **Book flows at the best level.** For consecutive quotes n−1, n on the bid side:
  bid improved: replenishment q_n; bid unchanged: replenishment max(q_n − q_{n−1}, 0)
  and depletion max(q_{n−1} − q_n, 0); bid worsened: depletion q_{n−1} (the whole
  queue is gone). The ask side mirrors this. The brief's OFI event (Appendix A;
  Cont, Kukanov & Stoikov 2014) is exactly
  (repl_bid − depl_bid) − (repl_ask − depl_ask).
* **Unmatched depletion proxies.** On each venue, trades already received
  between the preceding and current quote are matched to the preceding touch
  price. Unmatched depletion is max(depletion - matched execution, 0). Separate
  connections and coalesced updates make this an imperfect proxy, not identified
  cancellation volume. Future arrivals cannot revise an earlier proxy.
* **Trades.** ``is_buyer_maker`` True means the seller was the taker. Runs are
  consecutive aggTrades on the same taker side. A trade is "large" when its size
  exceeds the 95th percentile of the *previous* hour's trade sizes (causal).
* **10-level book** (depth collector, valid rows only). Shape features per row, and
  per-level OFI between consecutive valid rows of the same sync (Xu, Gould & Howison
  2018).
"""

from __future__ import annotations

import re
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from research import data as D
from research import artifacts as A
from collector.schema import FLAG_DUPLICATE_ID, FLAG_ID_REGRESSION, FLAG_LOCAL_CLOCK_REGRESSION

STALE_S = 10.0  # same threshold as the quality report's gap list
DEPTH_STALE_S = 1.0  # the book arrives every 100 ms; older than 1 s means a resync or a gap
US = 1_000_000
LEVELS = 10
LARGE_Q = 0.95  # quantile of the previous hour's trade sizes that defines a "large" trade

DEPTH_ROOT = D.ROOT / "data" / "depth"
BYBIT_ROOT = D.ROOT / "data" / "bybit"
BBO_STREAMS = {"spot": "binance_spot", "perp": "binance_um"}
BYBIT_STREAMS = {"bybit_spot": "bybit_spot", "bybit_perp": "bybit_linear"}
DEPTH_STREAMS = {"depth_spot": "binance_spot", "depth_perp": "binance_um"}
REQUIRED = ("spot", "spot_trade", "perp", "perp_trade")  # the brief's four streams; they alone decide eligibility
TICK = {"binance_spot": 0.01, "binance_um": 0.1}

_HOUR = re.compile(r"date=(\d{4}-\d{2}-\d{2})/hour=(\d{2})/")
_QUOTE = ["bid_px", "bid_qty", "ask_px", "ask_qty"]

# Columns per stream kind: carried forward (state) or summed (flows).
KINDS = {
    "bbo": (["bid_px", "bid_qty", "ask_px", "ask_qty", "last_ts", "chg_ts", "quote_valid"],
            ["ofi", "ofi_pos", "ofi_neg", "updates", "depl_bid", "repl_bid", "depl_ask", "repl_ask",
             "cancel_bid", "cancel_ask"], STALE_S),
    "trade": (["last_ts", "run"], ["buy_qty", "sell_qty", "trades", "n_buy", "n_sell", "notional", "large_net"],
              STALE_S),
    "depth": (["last_ts", "book_valid", "dimb1", "dimb3", "dimb10", "dimbw", "conc_bid", "conc_ask", "slope_bid", "slope_ask",
               "span_bid", "span_ask", "fairdev", "avgdepth"], [f"mlofi_{k}" for k in range(1, LEVELS + 1)],
              DEPTH_STALE_S),
}


def grid_second(ts_local_us, step_us: int = US) -> np.ndarray:
    """ceil(ts_local / step): the first grid point at which the message is known (in units of the step)."""
    if type(step_us) is not int or step_us <= 0:
        raise ValueError("step_us must be a positive integer")
    ts = np.asarray(ts_local_us, dtype=np.int64)
    return -((-ts) // step_us)


def _shift(x: np.ndarray, first) -> np.ndarray:
    """x shifted one place later, with ``first`` in front (the previous chunk's last value)."""
    return np.concatenate([[first], x[:-1]])


def _reset_mask(ts: np.ndarray, prev_ts) -> np.ndarray:
    pts = _shift(ts, prev_ts)
    return np.isnan(pts) | (ts - pts > STALE_S * US)


def book_flows(bid_px, bid_qty, ask_px, ask_qty, ts_local, prev: dict | None = None) -> dict:
    """Per-update depletion and replenishment at the best bid and ask (see module docstring)."""
    bp, bq, ap, aq, ts = (np.asarray(x, dtype=float) for x in (bid_px, bid_qty, ask_px, ask_qty, ts_local))
    p = prev or {}
    pbp, pbq = _shift(bp, p.get("bid_px", np.nan)), _shift(bq, p.get("bid_qty", np.nan))
    pap, paq = _shift(ap, p.get("ask_px", np.nan)), _shift(aq, p.get("ask_qty", np.nan))
    out = {
        "repl_bid": np.where(bp > pbp, bq, np.where(bp == pbp, np.maximum(bq - pbq, 0), 0.0)),
        "depl_bid": np.where(bp < pbp, pbq, np.where(bp == pbp, np.maximum(pbq - bq, 0), 0.0)),
        "repl_ask": np.where(ap < pap, aq, np.where(ap == pap, np.maximum(aq - paq, 0), 0.0)),
        "depl_ask": np.where(ap > pap, paq, np.where(ap == pap, np.maximum(paq - aq, 0), 0.0)),
    }
    reset = _reset_mask(ts, p.get("ts_local", np.nan))
    valid = (bp < ap) & (bq > 0) & (aq > 0)
    prior_valid = (pbp < pap) & (pbq > 0) & (paq > 0)
    reset |= ~valid | ~prior_valid
    for v in out.values():
        v[reset] = 0.0
    return out


def ofi_events(bid_px, bid_qty, ask_px, ask_qty, ts_local, prev: dict | None = None) -> np.ndarray:
    """OFI contribution of each quote update (Appendix A) = (repl_bid − depl_bid) − (repl_ask − depl_ask)."""
    f = book_flows(bid_px, bid_qty, ask_px, ask_qty, ts_local, prev)
    return f["repl_bid"] - f["depl_bid"] - f["repl_ask"] + f["depl_ask"]


def quote_events(df: pd.DataFrame, prev: dict | None = None, step_us: int = US) -> pd.DataFrame:
    """Per-update table: grid key, quote, book flows, OFI and mid-change time."""
    f = book_flows(df["bid_px"], df["bid_qty"], df["ask_px"], df["ask_qty"], df["ts_local"], prev)
    e = f["repl_bid"] - f["depl_bid"] - f["repl_ask"] + f["depl_ask"]
    ts = df["ts_local"].to_numpy()
    mid = (df["bid_px"].to_numpy() + df["ask_px"].to_numpy()) / 2
    p = prev or {}
    pmid = _shift(mid, (p.get("bid_px", np.nan) + p.get("ask_px", np.nan)) / 2)
    ev = pd.DataFrame({"sec": grid_second(ts, step_us), **{c: df[c].to_numpy() for c in _QUOTE},
                       "last_ts": ts, "ofi": e, "ofi_pos": np.maximum(e, 0), "ofi_neg": np.minimum(e, 0), **f,
                       "chg_ts": np.where(mid != pmid, ts.astype(float), np.nan)})
    ev.loc[np.isnan(pmid), "chg_ts"] = np.nan  # the first quote has no predecessor to compare with
    ev["quote_valid"] = (df["bid_px"].to_numpy() < df["ask_px"].to_numpy()) & (
        df["bid_qty"].to_numpy() > 0) & (df["ask_qty"].to_numpy() > 0)
    return ev


def _aggregate(ev: pd.DataFrame, last: list[str], sums: list[str], count: str | None = None,
               maxes: list[str] = ()) -> pd.DataFrame:
    g = ev.groupby("sec", sort=True)
    parts = [g[[c for c in last if c in ev]].last()]
    s = [c for c in sums if c in ev]
    if s:
        parts.append(g[s].sum())
    m = [c for c in maxes if c in ev]
    if m:
        parts.append(g[m].max())
    out = pd.concat(parts, axis=1)
    if count:
        out[count] = g.size()
    return out


def bbo_seconds(df: pd.DataFrame, prev: dict | None = None, step_us: int = US) -> pd.DataFrame:
    """Quotes sorted by (ts_local, recv_seq) -> one row per grid point that had updates."""
    ev = quote_events(df, prev, step_us)
    return _aggregate(ev, _QUOTE + ["last_ts", "quote_valid"], ["ofi", "ofi_pos", "ofi_neg", "depl_bid", "repl_bid", "depl_ask",
                                                  "repl_ask"], count="updates", maxes=["chg_ts"])


def trade_events(df: pd.DataFrame, state: dict | None = None, step_us: int = US) -> tuple[pd.DataFrame, dict]:
    """Per-trade table (taker side, run, large flag); returns the state to carry into the next chunk."""
    st = dict(state or {})
    qty = df["qty"].to_numpy(dtype=float)
    sign = np.where(df["is_buyer_maker"].to_numpy(), -1, 1)  # buyer was maker -> seller aggressed
    n = len(sign)
    ts = df["ts_local"].to_numpy()
    new_run = (sign != _shift(sign, st.get("run_sign", 0))) | _reset_mask(ts, st.get("last_ts", np.nan))
    sessions = None
    if "run_id" in df and "session_id" in df:
        sessions = df["run_id"].astype(str) + ":" + df["session_id"].astype(str)
        new_run |= sessions.ne(sessions.shift(fill_value=st.get("session"))).to_numpy()
    run_start = np.maximum.accumulate(np.where(new_run, np.arange(n), 0)) if n else np.zeros(0, dtype=int)
    pos = np.arange(n) - run_start + 1
    if n and not new_run[0]:  # the first run continues the previous chunk's run
        pos[np.cumsum(new_run) == 0] += st.get("run_len", 0)
    thr = st.get("thr", np.nan)
    large = qty > thr if np.isfinite(thr) else np.zeros(len(qty), dtype=bool)
    price = df["price"].to_numpy(dtype=float) if "price" in df else np.full(len(qty), np.nan)
    ev = pd.DataFrame({"sec": grid_second(df["ts_local"], step_us), "buy_qty": np.where(sign > 0, qty, 0.0),
                       "sell_qty": np.where(sign < 0, qty, 0.0), "n_buy": (sign > 0).astype(float),
                       "n_sell": (sign < 0).astype(float), "notional": price * qty, "run": sign * pos,
                       "large_net": np.where(large, sign * qty, 0.0), "last_ts": df["ts_local"].to_numpy()})
    if len(sign):
        st["run_sign"], st["run_len"] = int(sign[-1]), int(pos[-1])
        st["last_ts"] = int(ts[-1])
        if sessions is not None:
            st["session"] = sessions.iloc[-1]
        st["thr"] = float(np.quantile(qty, LARGE_Q))  # used for the *next* chunk only
    return ev, st


def trade_seconds(df: pd.DataFrame, state: dict | None = None, step_us: int = US) -> pd.DataFrame:
    """Trades sorted by ts_local -> taker flow per grid point (BTC, counts, notional, run, large trades)."""
    ev, _ = trade_events(df, state, step_us)
    out = _aggregate(ev, ["run"], ["buy_qty", "sell_qty", "n_buy", "n_sell", "notional", "large_net"],
                     count="trades", maxes=["last_ts"])
    return out


def cancels_by_receive_order(qev: pd.DataFrame, q_seq: np.ndarray, trades: pd.DataFrame,
                             prev_quote: dict | None) -> pd.DataFrame:
    """Spot: attribute each trade to the next quote update in receive order; cancellation = depletion − execution."""
    n = len(qev)
    idx = np.searchsorted(q_seq, trades["recv_seq"].to_numpy(), side="left")  # first quote received after the trade
    keep = idx < n  # trades after the chunk's last quote are not attributed
    idx, tr = idx[keep], trades[keep]
    p = prev_quote or {}
    bid_before = np.concatenate([[p.get("bid_px", np.nan)], qev["bid_px"].to_numpy()[:-1]])[idx]
    ask_before = np.concatenate([[p.get("ask_px", np.nan)], qev["ask_px"].to_numpy()[:-1]])[idx]
    sell = tr["is_buyer_maker"].to_numpy(dtype=bool)
    px, q = tr["price"].to_numpy(dtype=float), tr["qty"].to_numpy(dtype=float)
    ex_bid = np.bincount(idx, weights=np.where(sell & (px == bid_before), q, 0.0), minlength=n)
    ex_ask = np.bincount(idx, weights=np.where(~sell & (px == ask_before), q, 0.0), minlength=n)
    out = pd.DataFrame({"sec": qev["sec"].to_numpy(),
                        "cancel_bid": np.maximum(qev["depl_bid"].to_numpy() - ex_bid, 0),
                        "cancel_ask": np.maximum(qev["depl_ask"].to_numpy() - ex_ask, 0)})
    return out.groupby("sec", sort=True).sum()


def depth_row_features(df: pd.DataFrame, tick: float) -> pd.DataFrame:
    """Shape of the 10-level book per row (valid rows only)."""
    bp = df[[f"bid_px_{k}" for k in range(1, LEVELS + 1)]].to_numpy(float)
    bq = df[[f"bid_qty_{k}" for k in range(1, LEVELS + 1)]].to_numpy(float)
    ap = df[[f"ask_px_{k}" for k in range(1, LEVELS + 1)]].to_numpy(float)
    aq = df[[f"ask_qty_{k}" for k in range(1, LEVELS + 1)]].to_numpy(float)
    mid = (bp[:, 0] + ap[:, 0]) / 2

    def imb(k):
        b, a = bq[:, :k].sum(1), aq[:, :k].sum(1)
        return (b - a) / (b + a)

    w = 1.0 / np.arange(1, LEVELS + 1)  # rank weights: nearer levels count more (no tuned distance scale)
    bw, aw = bq @ w, aq @ w

    def slope(px, q):  # OLS slope of cumulative size on distance from the mid (ticks), per row
        x = np.abs(px - mid[:, None]) / tick
        y = np.cumsum(q, axis=1)
        xc, yc = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
        return (xc * yc).sum(1) / (xc ** 2).sum(1)

    bvw, avw = (bp * bq).sum(1) / bq.sum(1), (ap * aq).sum(1) / aq.sum(1)
    qb, qa = bq.sum(1), aq.sum(1)
    fair = (bvw * qa + avw * qb) / (qa + qb)  # micro-price with depth-weighted level prices (opposite-side weights)
    return pd.DataFrame({
        "dimb1": imb(1), "dimb3": imb(3), "dimb10": imb(LEVELS), "dimbw": (bw - aw) / (bw + aw),
        "conc_bid": bq[:, 0] / qb, "conc_ask": aq[:, 0] / qa,
        "slope_bid": slope(bp, bq), "slope_ask": slope(ap, aq),
        "span_bid": (bp[:, 0] - bp[:, -1]) / tick, "span_ask": (ap[:, -1] - ap[:, 0]) / tick,
        "fairdev": 1e4 * np.log(fair / mid), "avgdepth": (qb + qa) / (2 * LEVELS)}, index=df.index)


def multilevel_ofi(df: pd.DataFrame, prev: pd.Series | None) -> np.ndarray:
    """Per-level OFI between consecutive valid book rows of the same sync, at most DEPTH_STALE_S apart."""
    out = np.zeros((len(df), LEVELS))
    sync = df["sync_id"].to_numpy()
    ts = df["ts_local"].to_numpy(float)
    psync = _shift(sync.astype(object), None if prev is None else prev["sync_id"])
    pts = _shift(ts, np.nan if prev is None else float(prev["ts_local"]))
    ok = (psync == sync) & (ts - pts <= DEPTH_STALE_S * US)
    for k in range(1, LEVELS + 1):
        cols = [f"bid_px_{k}", f"bid_qty_{k}", f"ask_px_{k}", f"ask_qty_{k}"]
        pr = None if prev is None else {"bid_px": float(prev[cols[0]]), "bid_qty": float(prev[cols[1]]),
                                        "ask_px": float(prev[cols[2]]), "ask_qty": float(prev[cols[3]]),
                                        "ts_local": float(prev["ts_local"])}
        e = ofi_events(df[cols[0]], df[cols[1]], df[cols[2]], df[cols[3]], df["ts_local"], pr)
        out[:, k - 1] = np.where(ok, e, 0.0)
    return out


def _hour_groups(fs: list[Path]) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = defaultdict(list)
    for f in fs:
        m = _HOUR.search(f.as_posix())
        groups[f"{m.group(1)} {m.group(2)}" if m else ""].append(f)
    return groups


def _read(fs: list[Path], cols: list[str], s: int, e: int, time_col: str = "ts_local") -> pd.DataFrame:
    if not fs:
        return pd.DataFrame(columns=cols)
    # Filter in Arrow before converting to pandas: a boundary-hour file may also
    # contain holdout rows. Never materialise those rows in the research frame.
    t = ds.dataset([str(f) for f in fs], format="parquet").to_table(
        columns=cols, filter=(ds.field(time_col) >= s) & (ds.field(time_col) < e)).to_pandas()
    return t.sort_values([time_col, "recv_seq"], kind="stable").reset_index(drop=True)


def _merge(parts: list[pd.DataFrame], kind: str) -> pd.DataFrame:
    last, sums, _ = KINDS[kind]
    df = pd.concat(parts)
    agg = {c: "last" for c in last if c in df}
    agg.update({c: "sum" for c in sums + ["updates", "trades"] if c in df})
    agg.update({c: "max" for c in ("chg_ts",) if c in df})
    if kind == "trade":
        agg["last_ts"] = "max"
    if kind == "depth":
        # An invalid row deliberately contains null state. Do not skip over it.
        states = df[[c for c in last if c in df]].groupby(level=0, sort=True).last(skipna=False)
        return states.join(df[[c for c in sums if c in df]].groupby(level=0, sort=True).sum())
    return df.groupby(level=0, sort=True).agg(agg)


def read_venue(venue: str, s: int, e: int, root: Path = D.RAW, step_us: int = US, trades_channel="aggTrade",
               quote_channel="bookTicker", attribution: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Per-grid-point quote table (with book flows and inferred cancellations) and trade table for one venue."""
    qcols = ["ts_local", "recv_seq", "run_id", "session_id", "update_id", "flags", *_QUOTE]
    tcols = ["ts_local", "recv_seq", "run_id", "session_id", "agg_id", "flags", "price", "qty", "is_buyer_maker"]
    qg = _hour_groups(D.files(quote_channel, venue, s, e, root))
    tg = _hour_groups(D.files(trades_channel, venue, s, e, root)) if trades_channel else {}
    qparts, tparts, cparts = [], [], []
    prev_q, tstate, pending_trades = None, {}, None
    for hour in sorted(set(qg) | set(tg)):
        q = _read(qg.get(hour, []), qcols, s, e)
        t = _read(tg.get(hour, []), tcols, s, e) if trades_channel else None
        # Raw events are immutable. Downstream, replayed/older Binance IDs must
        # not double-count volume or rewind the quote state. ID high-water flags
        # were recorded by the collector across files and reconnects.
        if quote_channel == "bookTicker":
            bad_flags = FLAG_DUPLICATE_ID | FLAG_ID_REGRESSION | FLAG_LOCAL_CLOCK_REGRESSION
            q = q[(q["flags"].astype(np.int64) & bad_flags) == 0].reset_index(drop=True)
        if t is not None:
            bad_flags = FLAG_DUPLICATE_ID | FLAG_ID_REGRESSION | FLAG_LOCAL_CLOCK_REGRESSION
            t = t[(t["flags"].astype(np.int64) & bad_flags) == 0].reset_index(drop=True)
        if len(q):
            # A reconnect/run boundary resets differenced flows even if it lasted
            # less than the silence threshold. recv_seq is scoped to a run.
            sessions = q["run_id"].astype(str) + ":" + q["session_id"].astype(str)
            prior_session = None if prev_q is None else prev_q.get("session")
            reset = sessions.ne(sessions.shift(fill_value=prior_session)).to_numpy(copy=True)
            qev = quote_events(q, prev_q, step_us)
            reset |= _reset_mask(q["ts_local"].to_numpy(), (prev_q or {}).get("ts_local", np.nan))
            qev.loc[reset, "chg_ts"] = q.loc[reset, "ts_local"].to_numpy()
            for c in ("ofi", "ofi_pos", "ofi_neg", "depl_bid", "repl_bid", "depl_ask", "repl_ask"):
                qev.loc[reset, c] = 0.0
            qparts.append(_aggregate(qev, _QUOTE + ["last_ts", "quote_valid"], KINDS["bbo"][1], count="updates", maxes=["chg_ts"]))
            if t is not None and attribution:
                chunks = [x for x in (pending_trades, t) if x is not None and not x.empty]
                all_t = pd.concat(chunks, ignore_index=True) if chunks else t
                for run, qi in q.groupby("run_id", sort=False).groups.items():
                    trun = all_t[all_t["run_id"] == run]
                    # Match only trades already received when the quote arrived.
                    cparts.append(cancels_by_receive_order(qev.loc[qi], q.loc[qi, "recv_seq"].to_numpy(),
                                                         trun, prev_q if run == (prev_q or {}).get("run_id") else None))
                tail = all_t[(all_t["run_id"] == q.iloc[-1]["run_id"]) &
                             (all_t["recv_seq"] > q.iloc[-1]["recv_seq"])]
                pending_trades = tail
            prev_q = q.iloc[-1][[*_QUOTE, "ts_local"]].astype(float).to_dict()
            prev_q.update(run_id=q.iloc[-1]["run_id"], session=sessions.iloc[-1])
        elif t is not None and len(t):
            pending_trades = pd.concat([x for x in (pending_trades, t) if x is not None], ignore_index=True)
        if t is not None and len(t):
            tev, tstate = trade_events(t, tstate, step_us)
            tparts.append(_aggregate(tev, ["run"], KINDS["trade"][1], count="trades", maxes=["last_ts"]))
    if not qparts:
        raise FileNotFoundError(f"no {venue} {quote_channel} rows in the window under {root}")
    quotes = _merge(qparts, "bbo")
    if cparts:
        c = pd.concat(cparts).groupby(level=0, sort=True).sum()
        quotes = quotes.join(c, how="left")
    trades = _merge(tparts, "trade") if tparts else None
    if trades_channel is not None and trades is None:
        raise FileNotFoundError(f"no {venue} {trades_channel} rows in the window under {root}")
    return quotes, trades


def read_depth(venue: str, s: int, e: int, root: Path = DEPTH_ROOT, step_us: int = US) -> pd.DataFrame:
    """Per-grid-point 10-level book features (last valid row) and summed per-level OFI."""
    lv = [f"{side}_{x}_{k}" for k in range(1, LEVELS + 1) for side in ("bid", "ask") for x in ("px", "qty")]
    cols = ["ts_local", "ts_available", "recv_seq", "run_id", "session_id", "book_valid", "sync_id", *lv]
    parts, prev = [], None
    # bookTop is partitioned by diff receipt, which can precede availability.
    # Include earlier partitions and filter by availability before materialisation.
    for hour, fs in sorted(_hour_groups(D.files("bookTop", venue, 0, e, root)).items()):
        b = _read(fs, cols, s, e, time_col="ts_available")
        if b.empty:
            continue
        b["ts_local"] = b["ts_available"]
        b["sync_id"] = (b["run_id"].astype(str) + ":" + b["session_id"].astype(str) + ":" + b["sync_id"].astype(str))
        valid = b["book_valid"].astype(bool) & b[lv].notna().all(axis=1)
        # Invalid markers remain in the time series and break the OFI chain.
        f = depth_row_features(b, TICK[venue])
        f.loc[~valid] = np.nan
        ml = multilevel_ofi(b, prev)
        previous_valid = np.r_[False if prev is None else bool(prev["book_valid"]), valid.to_numpy()[:-1]]
        ml[~(valid.to_numpy() & previous_valid)] = 0.0
        f[[f"mlofi_{k}" for k in range(1, LEVELS + 1)]] = ml
        f["book_valid"] = valid.to_numpy()
        f["sec"], f["last_ts"] = grid_second(b["ts_local"], step_us), b["ts_local"].to_numpy()
        last, sums, _ = KINDS["depth"]
        states = f.groupby("sec")[last].last(skipna=False)
        parts.append(states.join(f.groupby("sec")[sums].sum()))
        prev = b.iloc[-1]
    if not parts:
        raise FileNotFoundError(f"no valid {venue} bookTop rows in the window under {root}")
    return _merge(parts, "depth")


def complete(seconds: pd.DataFrame, start_s: int, end_s: int, kind: str, step_us: int = US) -> pd.DataFrame:
    """Reindex a per-step table onto every grid point in [start_s, end_s] (units of the step).

    State columns are carried forward (last value received at or before the point);
    flow columns are 0 at points without messages. ``age_s`` is the time since the last
    message; ``stale`` is age_s above the stream's limit, or no message yet.
    """
    last, sums, stale_s = KINDS[kind]
    idx = np.arange(start_s, end_s + 1, dtype=np.int64)
    g = seconds.reindex(idx)
    lc = [c for c in last if c in g]
    g[lc] = g[lc].ffill()
    sc = [c for c in dict.fromkeys(sums + ["updates", "trades"]) if c in g]
    g[sc] = g[sc].fillna(0.0)
    g["age_s"] = (idx * step_us - g["last_ts"].to_numpy()) / US
    g["stale"] = ~(g["age_s"] <= stale_s)  # NaN age (nothing received yet) is stale
    if kind == "depth":
        g["stale"] |= ~g["book_valid"].eq(True)
    if kind == "bbo" and "quote_valid" in g:
        g["stale"] |= ~g["quote_valid"].eq(True)
    g.index.name = "t"
    return g


def assemble(streams: dict[str, tuple[str, pd.DataFrame]], start_s: int, end_s: int,
             step_us: int = US) -> pd.DataFrame:
    """Combine per-step tables {name: (kind, table)} into one complete grid with prefixed columns.

    ``valid`` is True where none of the four required Binance streams (spot and perp best
    bid/ask and trades) is stale, so the eligible rows are the baseline's whatever optional
    feeds are loaded. ``optional_ok`` covers the optional best bid/ask feeds (Bybit); their
    values are carried forward, as known at t, and never select rows. ``depth_ok`` is True
    where every 10-level book is fresh; it is applied at t only (research.labels.usable).
    """
    cols = []
    for name, (kind, table) in streams.items():
        g = complete(table, start_s, end_s, kind, step_us)
        if kind == "bbo":
            g["mid"] = (g["bid_px"] + g["ask_px"]) / 2
        cols.append(g.add_prefix(f"{name}_"))
    grid = pd.concat(cols, axis=1).copy()
    core = [n for n in streams if n in REQUIRED]
    if not core:
        raise ValueError("the grid needs the required Binance streams")
    optional = [n for n, (k, _) in streams.items() if k != "depth" and n not in REQUIRED]
    depth = [n for n, (k, _) in streams.items() if k == "depth"]
    grid["valid"] = ~np.logical_or.reduce([grid[f"{n}_stale"].to_numpy() for n in core])
    grid["optional_ok"] = (~np.logical_or.reduce([grid[f"{n}_stale"].to_numpy() for n in optional])) if optional else True
    grid["depth_ok"] = (~np.logical_or.reduce([grid[f"{n}_stale"].to_numpy() for n in depth])) if depth else True
    return grid


def build_grid(start=None, end=None, root: Path = D.RAW, cache_dir: Path | None = None, step_us: int = US,
               full: bool = True, depth: bool = True, allow_holdout: bool = False) -> pd.DataFrame:
    """Complete grid from the captured Parquet, clipped by the frozen-holdout guard in research.data.

    full=True: Binance spot and perp best bid/ask and trades, Bybit spot and perp best
    bid/ask, and (if ``depth``) both 10-level books. full=False: the four Binance streams
    only (used for the 100 ms grid, stored as float32 to keep it small).

    ``allow_holdout`` is only for research.final's single holdout evaluation. Such a grid is
    never cached: derived artifacts must stay before the holdout (research.artifacts).
    """
    s, e = D._window(start, end, allow_holdout=allow_holdout)
    if allow_holdout:
        cache_dir = None
    depth = full and depth
    start_s, end_s = -((-s) // step_us), (e - 1) // step_us
    path = None
    if cache_dir is not None:
        inventory = []
        inputs = [(root, venue, ch) for venue in BBO_STREAMS.values() for ch in ("bookTicker", "aggTrade")]
        if full:
            inputs += [(BYBIT_ROOT, venue, "bbo") for venue in BYBIT_STREAMS.values()]
            inputs += [(DEPTH_ROOT, venue, "bookTop") for venue in DEPTH_STREAMS.values()] if depth else []
        for source, venue, channel in inputs:
            for file in D.files(channel, venue, 0 if channel == "bookTop" else s, e, source):
                st = file.stat()
                inventory.append((str(file.resolve()), st.st_size, st.st_mtime_ns))
        fingerprint = hashlib.sha256(repr(inventory).encode()).hexdigest()[:16]
        path = Path(cache_dir) / f"grid_v3_{step_us}us_{('full' if depth else 'bbo') if full else 'binance'}_{start_s}_{end_s}_{fingerprint}.parquet"
        if path.exists():
            try:
                return A.read_frame(path, "grid", step_us=step_us)
            except ValueError:
                pass  # a changed implementation invalidates this cache
    streams = {}
    for name, venue in BBO_STREAMS.items():
        attr = "receive_order"
        quotes, trades = read_venue(venue, s, e, root, step_us, attribution=attr)
        streams[name] = ("bbo", quotes)
        streams[f"{name}_trade"] = ("trade", trades)
    if full:
        for name, venue in BYBIT_STREAMS.items():
            quotes, _ = read_venue(venue, s, e, BYBIT_ROOT, step_us, trades_channel=None, quote_channel="bbo")
            streams[name] = ("bbo", quotes)
        for name, venue in (DEPTH_STREAMS.items() if depth else ()):
            streams[name] = ("depth", read_depth(venue, s, e, DEPTH_ROOT, step_us))
    grid = assemble(streams, start_s, end_s, step_us)
    if step_us < US:
        keep64 = [c for c in grid if c.endswith(("_last_ts", "_chg_ts"))]
        grid = grid.drop(columns=keep64)
        # float32 at BTC prices loses sub-cent/tick moves and distorts returns.
        f64 = [c for c in grid.select_dtypes("float64").columns if not c.endswith(("_px", "_mid"))]
        grid[f64] = grid[f64].astype(np.float32)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        A.write_frame(path, grid, "grid", step_us=step_us, raw_fingerprint=fingerprint)
    return grid


def time_index(grid: pd.DataFrame, step_us: int = US) -> pd.DatetimeIndex:
    """Grid points as UTC datetimes (for plotting and reports)."""
    return pd.to_datetime(grid.index.to_numpy() * step_us, unit="us", utc=True)
