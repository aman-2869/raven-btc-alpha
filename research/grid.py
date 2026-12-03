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
* **Inferred cancellations.** A depletion is executions plus cancellations, and the
  quote stream cannot tell them apart. We infer:
  * Spot, by receive order (quotes and trades share one connection and one receive
    counter): taker sells received between quotes n−1 and n, at quote n−1's bid
    price, count as executions at the bid.
  * Perp, by Binance's transaction time T per millisecond (quotes and trades arrive
    on separate connections, but both carry T): taker sells in the same millisecond
    count as executions at the bid.

  In both cases cancellation = max(depletion − execution, 0). Using T only *orders*
  messages; a quantity is assigned to the grid point at which all its messages had
  been received (max ts_local), so the information boundary is still receive time.
* **Trades.** ``is_buyer_maker`` True means the seller was the taker. Runs are
  consecutive aggTrades on the same taker side. A trade is "large" when its size
  exceeds the 95th percentile of the *previous* hour's trade sizes (causal).
* **10-level book** (depth collector, valid rows only). Shape features per row, and
  per-level OFI between consecutive valid rows of the same sync (Xu, Gould & Howison
  2018).
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from research import data as D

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
TICK = {"binance_spot": 0.01, "binance_um": 0.1}

_HOUR = re.compile(r"date=(\d{4}-\d{2}-\d{2})/hour=(\d{2})/")
_QUOTE = ["bid_px", "bid_qty", "ask_px", "ask_qty"]

# Columns per stream kind: carried forward (state) or summed (flows).
KINDS = {
    "bbo": (["bid_px", "bid_qty", "ask_px", "ask_qty", "last_ts", "chg_ts"],
            ["ofi", "ofi_pos", "ofi_neg", "updates", "depl_bid", "repl_bid", "depl_ask", "repl_ask",
             "cancel_bid", "cancel_ask"], STALE_S),
    "trade": (["last_ts", "run"], ["buy_qty", "sell_qty", "trades", "n_buy", "n_sell", "notional", "large_net"],
              STALE_S),
    "depth": (["last_ts", "dimb1", "dimb3", "dimb10", "dimbw", "conc_bid", "conc_ask", "slope_bid", "slope_ask",
               "span_bid", "span_ask", "fairdev", "avgdepth"], [f"mlofi_{k}" for k in range(1, LEVELS + 1)],
              DEPTH_STALE_S),
}


def grid_second(ts_local_us, step_us: int = US) -> np.ndarray:
    """ceil(ts_local / step): the first grid point at which the message is known (in units of the step)."""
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
    return _aggregate(ev, _QUOTE + ["last_ts"], ["ofi", "ofi_pos", "ofi_neg", "depl_bid", "repl_bid", "depl_ask",
                                                  "repl_ask"], count="updates", maxes=["chg_ts"])


def trade_events(df: pd.DataFrame, state: dict | None = None, step_us: int = US) -> tuple[pd.DataFrame, dict]:
    """Per-trade table (taker side, run, large flag); returns the state to carry into the next chunk."""
    st = dict(state or {})
    qty = df["qty"].to_numpy(dtype=float)
    sign = np.where(df["is_buyer_maker"].to_numpy(), -1, 1)  # buyer was maker -> seller aggressed
    n = len(sign)
    new_run = sign != _shift(sign, st.get("run_sign", 0))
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
    sell = tr["is_buyer_maker"].to_numpy()
    px, q = tr["price"].to_numpy(), tr["qty"].to_numpy()
    ex_bid = np.bincount(idx, weights=np.where(sell & (px == bid_before), q, 0.0), minlength=n)
    ex_ask = np.bincount(idx, weights=np.where(~sell & (px == ask_before), q, 0.0), minlength=n)
    out = pd.DataFrame({"sec": qev["sec"].to_numpy(),
                        "cancel_bid": np.maximum(qev["depl_bid"].to_numpy() - ex_bid, 0),
                        "cancel_ask": np.maximum(qev["depl_ask"].to_numpy() - ex_ask, 0)})
    return out.groupby("sec", sort=True).sum()


def cancels_by_exchange_ms(qev: pd.DataFrame, q_T: np.ndarray, trades: pd.DataFrame, step_us: int) -> pd.DataFrame:
    """Perp: per transaction-time millisecond, cancellation = depletion − taker volume on that side.

    The result is keyed by the grid point at which every message of that millisecond had been received.
    """
    q = pd.DataFrame({"T": q_T, "depl_bid": qev["depl_bid"].to_numpy(), "depl_ask": qev["depl_ask"].to_numpy(),
                      "ts": qev["last_ts"].to_numpy()}).groupby("T").agg(
        depl_bid=("depl_bid", "sum"), depl_ask=("depl_ask", "sum"), ts_q=("ts", "max"))
    sell = trades["is_buyer_maker"].to_numpy()
    t = pd.DataFrame({"T": trades["ts_trade"].to_numpy(), "ex_bid": np.where(sell, trades["qty"], 0.0),
                      "ex_ask": np.where(~sell, trades["qty"], 0.0), "ts": trades["ts_local"].to_numpy()}).groupby(
        "T").agg(ex_bid=("ex_bid", "sum"), ex_ask=("ex_ask", "sum"), ts_t=("ts", "max"))
    m = q.join(t, how="left")
    known = np.fmax(m["ts_q"].to_numpy(), m["ts_t"].to_numpy())
    out = pd.DataFrame({"sec": grid_second(known.astype(np.int64), step_us),
                        "cancel_bid": np.maximum(m["depl_bid"] - m["ex_bid"].fillna(0), 0).to_numpy(),
                        "cancel_ask": np.maximum(m["depl_ask"] - m["ex_ask"].fillna(0), 0).to_numpy()})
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


def _read(fs: list[Path], cols: list[str], s: int, e: int) -> pd.DataFrame:
    if not fs:
        return pd.DataFrame(columns=cols)
    t = pd.concat([pq.read_table(f, columns=cols).to_pandas() for f in fs], ignore_index=True)
    t = t[(t["ts_local"] >= s) & (t["ts_local"] < e)]
    return t.sort_values(["ts_local", "recv_seq"], kind="stable").reset_index(drop=True)


def _merge(parts: list[pd.DataFrame], kind: str) -> pd.DataFrame:
    last, sums, _ = KINDS[kind]
    df = pd.concat(parts)
    agg = {c: "last" for c in last if c in df}
    agg.update({c: "sum" for c in sums + ["updates", "trades"] if c in df})
    agg.update({c: "max" for c in ("chg_ts",) if c in df})
    if kind == "trade":
        agg["last_ts"] = "max"
    return df.groupby(level=0, sort=True).agg(agg)


def read_venue(venue: str, s: int, e: int, root: Path = D.RAW, step_us: int = US, trades_channel="aggTrade",
               quote_channel="bookTicker", attribution: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Per-grid-point quote table (with book flows and inferred cancellations) and trade table for one venue."""
    qcols = ["ts_local", "recv_seq", *_QUOTE] + (["ts_trade"] if attribution == "exchange_ms" else [])
    tcols = ["ts_local", "recv_seq", "price", "qty", "is_buyer_maker"] + (
        ["ts_trade"] if attribution == "exchange_ms" else [])
    qg = _hour_groups(D.files(quote_channel, venue, s, e, root))
    tg = _hour_groups(D.files(trades_channel, venue, s, e, root)) if trades_channel else {}
    qparts, tparts, cparts = [], [], []
    prev_q, tstate = None, {}
    for hour in sorted(set(qg) | set(tg)):
        q = _read(qg.get(hour, []), qcols, s, e)
        t = _read(tg.get(hour, []), tcols, s, e) if trades_channel else None
        if len(q):
            qev = quote_events(q, prev_q, step_us)
            qparts.append(_aggregate(qev, _QUOTE + ["last_ts"], KINDS["bbo"][1], count="updates", maxes=["chg_ts"]))
            if t is not None and len(t) and attribution == "receive_order":
                cparts.append(cancels_by_receive_order(qev, q["recv_seq"].to_numpy(), t, prev_q))
            elif t is not None and len(t) and attribution == "exchange_ms":
                cparts.append(cancels_by_exchange_ms(qev, q["ts_trade"].to_numpy(), t, step_us))
            prev_q = q.iloc[-1][[*_QUOTE, "ts_local"]].astype(float).to_dict()
        if t is not None and len(t):
            tev, tstate = trade_events(t, tstate, step_us)
            tparts.append(_aggregate(tev, ["run"], KINDS["trade"][1], count="trades", maxes=["last_ts"]))
    if not qparts:
        raise FileNotFoundError(f"no {venue} {quote_channel} rows in the window under {root}")
    quotes = _merge(qparts, "bbo")
    if cparts:
        c = pd.concat(cparts).groupby(level=0, sort=True).sum()
        quotes = quotes.join(c, how="outer")  # a millisecond can complete at a point with no quote update
    trades = _merge(tparts, "trade") if tparts else None
    return quotes, trades


def read_depth(venue: str, s: int, e: int, root: Path = DEPTH_ROOT, step_us: int = US) -> pd.DataFrame:
    """Per-grid-point 10-level book features (last valid row) and summed per-level OFI."""
    lv = [f"{side}_{x}_{k}" for k in range(1, LEVELS + 1) for side in ("bid", "ask") for x in ("px", "qty")]
    cols = ["ts_local", "recv_seq", "book_valid", "sync_id", *lv]
    parts, prev = [], None
    for hour, fs in sorted(_hour_groups(D.files("bookTop", venue, s, e, root)).items()):
        b = _read(fs, cols, s, e)
        b = b[b["book_valid"].astype(bool)].dropna(subset=lv).reset_index(drop=True)
        if b.empty:
            continue
        f = depth_row_features(b, TICK[venue])
        ml = multilevel_ofi(b, prev)
        f[[f"mlofi_{k}" for k in range(1, LEVELS + 1)]] = ml
        f["sec"], f["last_ts"] = grid_second(b["ts_local"], step_us), b["ts_local"].to_numpy()
        last, sums, _ = KINDS["depth"]
        parts.append(_aggregate(f, last, sums))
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
    g.index.name = "t"
    return g


def assemble(streams: dict[str, tuple[str, pd.DataFrame]], start_s: int, end_s: int,
             step_us: int = US) -> pd.DataFrame:
    """Combine per-step tables {name: (kind, table)} into one complete grid with prefixed columns.

    ``valid`` is True where no best-bid/ask or trade stream is stale. ``depth_ok`` is True
    where every 10-level book is fresh. They are kept apart because book resyncs are
    short and frequent, so they are applied at t only, not over a lookback window.
    """
    cols = []
    for name, (kind, table) in streams.items():
        g = complete(table, start_s, end_s, kind, step_us)
        if kind == "bbo":
            g["mid"] = (g["bid_px"] + g["ask_px"]) / 2
        cols.append(g.add_prefix(f"{name}_"))
    grid = pd.concat(cols, axis=1)
    core = [n for n, (k, _) in streams.items() if k != "depth"]
    depth = [n for n, (k, _) in streams.items() if k == "depth"]
    grid["valid"] = ~np.logical_or.reduce([grid[f"{n}_stale"].to_numpy() for n in core])
    grid["depth_ok"] = (~np.logical_or.reduce([grid[f"{n}_stale"].to_numpy() for n in depth])) if depth else True
    return grid


def build_grid(start=None, end=None, root: Path = D.RAW, cache_dir: Path | None = None, step_us: int = US,
               full: bool = True) -> pd.DataFrame:
    """Complete grid from the captured Parquet, clipped by the frozen-holdout guard in research.data.

    full=True: Binance spot and perp best bid/ask and trades, Bybit spot and perp best
    bid/ask, and both 10-level books. full=False: the four Binance streams only (used
    for the 100 ms grid, stored as float32 to keep it small).
    """
    s, e = D._window(start, end, allow_holdout=False)
    start_s, end_s = -((-s) // step_us), e // step_us
    path = None
    if cache_dir is not None:
        path = Path(cache_dir) / f"grid_v2_{step_us}us_{'full' if full else 'binance'}_{start_s}_{end_s}.parquet"
        if path.exists():
            return pd.read_parquet(path)
    streams = {}
    for name, venue in BBO_STREAMS.items():
        attr = "receive_order" if name == "spot" else "exchange_ms"
        quotes, trades = read_venue(venue, s, e, root, step_us, attribution=attr)
        streams[name] = ("bbo", quotes)
        streams[f"{name}_trade"] = ("trade", trades)
    if full:
        for name, venue in BYBIT_STREAMS.items():
            quotes, _ = read_venue(venue, s, e, BYBIT_ROOT, step_us, trades_channel=None, quote_channel="bbo")
            streams[name] = ("bbo", quotes)
        for name, venue in DEPTH_STREAMS.items():
            streams[name] = ("depth", read_depth(venue, s, e, DEPTH_ROOT, step_us))
    grid = assemble(streams, start_s, end_s, step_us)
    if step_us < US:
        keep64 = [c for c in grid if c.endswith(("_last_ts", "_chg_ts"))]
        grid = grid.drop(columns=keep64)
        f64 = grid.select_dtypes("float64").columns
        grid[f64] = grid[f64].astype(np.float32)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        grid.to_parquet(path)
    return grid


def time_index(grid: pd.DataFrame, step_us: int = US) -> pd.DatetimeIndex:
    """Grid points as UTC datetimes (for plotting and reports)."""
    return pd.to_datetime(grid.index.to_numpy() * step_us, unit="us", utc=True)
