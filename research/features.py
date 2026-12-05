"""Causal microstructure features on the 1-second grid; each uses only ts_local <= t.

Every feature at grid second t is a function of grid rows at or before t (the
grid itself only holds data received at or before each second, see
research/grid.py). Windowed sums over w seconds cover receive times in
(t - w, t]. No feature looks forward and no transformation is fitted here;
scaling is fitted inside each training fold (research/models.py).

The baseline set (one line of mechanism each):

* ``qi_spot``, ``qi_perp``: best-level queue imbalance (Q_bid - Q_ask)/(Q_bid + Q_ask).
  A thin queue on one side is more likely to be depleted next, moving the mid
  that way (Cont, Stoikov & Talreja 2010; Gould & Bonart 2016).
* ``ofi_spot_5s``: spot order-flow imbalance at the best level over 5 s, in BTC
  (Cont, Kukanov & Stoikov 2014). Net pressure on the book, including cancels.
* ``flow_spot_5s``, ``flow_spot_30s``, ``flow_perp_5s``: taker buy minus taker
  sell quantity (BTC). Trade signs are persistent (Lillo & Farmer 2004), so
  recent aggression tends to continue.
* ``ret_spot_5s``, ``ret_spot_30s``: past spot mid return (bp). Captures short
  continuation or reversal.
* ``ret_perp_5s``: past perp mid return (bp). Tests whether the perp leads spot.
* ``basis_dev``: perp/spot basis (bp) minus its mean over the last 300 s.
  If the two markets are tied together, a basis that is unusually wide should
  close, partly by spot moving.

The micro-price (size-weighted mid, Appendix A) is not included: with a one-tick
spread its deviation from the mid is the queue imbalance times a near-constant
half-spread, so it would duplicate ``qi_spot``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.labels import check_clock

BASIS_LOOKBACK = 300
FEATURES = ["qi_spot", "qi_perp", "ofi_spot_5s", "flow_spot_5s", "flow_spot_30s", "flow_perp_5s",
            "ret_spot_5s", "ret_spot_30s", "ret_perp_5s", "basis_dev"]
LOOKBACK = BASIS_LOOKBACK  # longest window any feature reads, in seconds


def queue_imbalance(bid_qty: pd.Series, ask_qty: pd.Series) -> pd.Series:
    return (bid_qty - ask_qty) / (bid_qty + ask_qty)


def window_sum(x: pd.Series, w: int) -> pd.Series:
    """Sum over grid seconds t-w+1 .. t, i.e. receive times in (t-w, t]."""
    return x.rolling(w, min_periods=w).sum()


def past_return(mid: pd.Series, w: int) -> pd.Series:
    """1e4 * ln(m(t) / m(t-w)) on the complete grid."""
    lm = np.log(mid)
    return 1e4 * (lm - lm.shift(w))


def build(grid: pd.DataFrame) -> pd.DataFrame:
    """The baseline feature matrix, one row per grid second (NaN where a window is not yet full)."""
    check_clock(grid.index)
    g = grid
    f = pd.DataFrame(index=g.index)
    f["qi_spot"] = queue_imbalance(g["spot_bid_qty"], g["spot_ask_qty"])
    f["qi_perp"] = queue_imbalance(g["perp_bid_qty"], g["perp_ask_qty"])
    f["ofi_spot_5s"] = window_sum(g["spot_ofi"], 5)
    spot_flow = g["spot_trade_buy_qty"] - g["spot_trade_sell_qty"]
    perp_flow = g["perp_trade_buy_qty"] - g["perp_trade_sell_qty"]
    f["flow_spot_5s"] = window_sum(spot_flow, 5)
    f["flow_spot_30s"] = window_sum(spot_flow, 30)
    f["flow_perp_5s"] = window_sum(perp_flow, 5)
    f["ret_spot_5s"] = past_return(g["spot_mid"], 5)
    f["ret_spot_30s"] = past_return(g["spot_mid"], 30)
    f["ret_perp_5s"] = past_return(g["perp_mid"], 5)
    basis = 1e4 * np.log(g["perp_mid"] / g["spot_mid"])
    f["basis_dev"] = basis - basis.rolling(BASIS_LOOKBACK, min_periods=BASIS_LOOKBACK).mean()
    return f[FEATURES]


# ---------------------------------------------------------------------------------------------
# Full approved feature set (DECISIONS.md, 2 Dec: F1 c, F2 c, F3 c, F4 c, F5 c, F6 c, F10 b).
# Catalogue numbers refer to docs/stage1_feature_consultation.md. Heavy-tailed flows get a
# signed square root, and non-negative counts and volumes log(1+x): both are fixed, monotone
# transforms (no fitting), so they cannot leak and do not change what trees can split on.
# ---------------------------------------------------------------------------------------------

SIG_WINDOWS = {"10s": 10, "30s": 30}  # path-signature windows, in seconds


def ss(x):
    """Signed square root."""
    return np.sign(x) * np.sqrt(np.abs(x))


def wmean(x: pd.Series, w: int) -> pd.Series:
    """Mean of the grid values at t-w+1 .. t."""
    return x.rolling(w, min_periods=w).mean()


def _imb(a: pd.Series, b: pd.Series) -> pd.Series:
    """(a - b) / (a + b), 0 when both are 0."""
    tot = a + b
    return ((a - b) / tot.where(tot > 0)).where(tot != 0, 0.0)


def levy_area(x: np.ndarray, y: np.ndarray, w: int) -> np.ndarray:
    """Lévy area of the 2-d path (x, y) over the last w steps, at every step (NaN for the first w).

    A = 1/2 * sum_{n=s+1..e} [(x_{n-1} - x_s) dy_n - (y_{n-1} - y_s) dx_n], with s = e - w.
    Positive when x moved first and y followed. Computed with prefix sums in O(N).
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if not valid.any():
        return np.full(len(x), np.nan)
    # Missing prefixes must not be backfilled from a future quote. Prefix sums
    # use zero placeholders, then windows touching a missing point are masked.
    first = np.flatnonzero(valid)[0]
    x = np.where(valid, x - x[first], 0.0)
    y = np.where(valid, y - y[first], 0.0)
    dx, dy = np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])
    P = np.cumsum(np.concatenate([[0.0], x[:-1]]) * dy)  # sum of x_{n-1} dy_n
    Q = np.cumsum(np.concatenate([[0.0], y[:-1]]) * dx)
    out = np.full(len(x), np.nan)
    e = np.arange(w, len(x))
    s = e - w
    out[e] = 0.5 * ((P[e] - P[s]) - x[s] * (y[e] - y[s]) - (Q[e] - Q[s]) + y[s] * (x[e] - x[s]))
    bad = np.r_[0, np.cumsum(~valid)]
    out[e[(bad[e + 1] - bad[s]) != 0]] = np.nan
    return out


def fine_features(g100: pd.DataFrame, steps_per_second: int = 10) -> pd.DataFrame:
    """Features that need the 100 ms path, sampled at the 1 s grid points (each uses steps <= t only).

    * area_ps_{w}: Lévy area of (perp log-mid, spot log-mid) in bp; > 0 means the perp moved first.
    * area_os_{w}: Lévy area of (cumulative spot OFI / trailing 10 s mean best-level depth, spot log-mid);
      > 0 means flow came first.
    * corr_ps_30s: correlation of 100 ms perp and spot mid returns over the last 30 s.
    """
    xs = 1e4 * np.log(g100["spot_mid"].astype(float).ffill().to_numpy())
    xp = 1e4 * np.log(g100["perp_mid"].astype(float).ffill().to_numpy())
    d1 = (g100["spot_bid_qty"] + g100["spot_ask_qty"]).astype(float).ffill()
    d1m = d1.rolling(10 * steps_per_second, min_periods=1).mean().to_numpy()  # trailing 10 s mean: a near-empty
    co = np.cumsum(np.nan_to_num(g100["spot_ofi"].astype(float).to_numpy() / d1m))  # queue must not explode the ratio
    out = pd.DataFrame(index=g100.index)
    for name, sec in SIG_WINDOWS.items():
        w = sec * steps_per_second
        out[f"area_ps_{name}"] = levy_area(xp, xs, w)
        out[f"area_os_{name}"] = levy_area(co, xs, w)
    rs, rp = pd.Series(np.diff(xs, prepend=np.nan)), pd.Series(np.diff(xp, prepend=np.nan))
    out["corr_ps_30s"] = rp.rolling(30 * steps_per_second).corr(rs).to_numpy()
    out["corr_ps_30s"] = out["corr_ps_30s"].replace([np.inf, -np.inf], np.nan).fillna(0.0)  # no movement -> 0
    sec_index = out.index[out.index % steps_per_second == 0]
    res = out.loc[sec_index]
    res.index = (sec_index // steps_per_second).astype(np.int64)
    res.index.name = "t"
    return res


def build_all(g: pd.DataFrame, g100: pd.DataFrame | None = None) -> pd.DataFrame:
    """The full approved feature set on the 1 s grid (see FAMILY for the family of each column)."""
    check_clock(g.index)
    f = pd.DataFrame(index=g.index)
    d1s, d1p = g["spot_bid_qty"] + g["spot_ask_qty"], g["perp_bid_qty"] + g["perp_ask_qty"]
    d1s5, d1p5 = wmean(d1s, 5), wmean(d1p, 5)
    sec = pd.Series(g.index.to_numpy(dtype=float), index=g.index)

    # F1 book state
    f["qi_spot"] = queue_imbalance(g["spot_bid_qty"], g["spot_ask_qty"])
    f["qi_perp"] = queue_imbalance(g["perp_bid_qty"], g["perp_ask_qty"])
    f["logd1_spot"], f["logd1_perp"] = np.log(d1s), np.log(d1p)
    for v in ("spot", "perp"):
        f[f"tmid_{v}"] = np.log1p(sec - g[f"{v}_chg_ts"] / 1e6)  # seconds since the mid last changed
        f[f"dqi_{v}_5s"] = f[f"qi_{v}"] - f[f"qi_{v}"].shift(5)
        f[f"dlogd1_{v}_5s"] = f[f"logd1_{v}"] - f[f"logd1_{v}"].shift(5)
        f[f"age_{v}"] = np.log1p(1e3 * g[f"{v}_age_s"].clip(lower=0))  # ms since the last quote
    f["spread_perp"] = np.log(np.round((g["perp_ask_px"] - g["perp_bid_px"]) / 0.1).clip(lower=1))  # log ticks

    # F2 order-flow imbalance
    for w in (1, 5, 30):
        f[f"ofi_spot_{w}s"] = ss(window_sum(g["spot_ofi"], w))
    ofi5 = window_sum(g["spot_ofi"], 5)
    f["ofi_depth_spot_5s"] = ofi5 / d1s5
    f["ofi_pos_spot_5s"] = ss(window_sum(g["spot_ofi_pos"], 5))
    f["ofi_neg_spot_5s"] = ss(window_sum(g["spot_ofi_neg"], 5))
    for w in (1, 5):
        f[f"ofi_perp_{w}s"] = ss(window_sum(g["perp_ofi"], w))
    vol5 = window_sum(g["spot_trade_buy_qty"] + g["spot_trade_sell_qty"], 5)
    f["ofi_per_vol_spot_5s"] = ofi5 / np.maximum(vol5, 0.01)
    book = "depth_spot_avgdepth" in g  # the reconstructed 10-level books are optional (BOOK_FAMILIES)
    if book:
        avgd = wmean(g["depth_spot_avgdepth"], 5)
        for k in range(1, 11):  # per-level OFI from the 10-level book, depth-normalised (Xu, Gould & Howison 2018)
            f[f"mlofi_{k}_5s"] = window_sum(g[f"depth_spot_mlofi_{k}"], 5) / avgd

    # F3 trade flow
    sflow = g["spot_trade_buy_qty"] - g["spot_trade_sell_qty"]
    pflow = g["perp_trade_buy_qty"] - g["perp_trade_sell_qty"]
    f["flow_spot_5s"], f["flow_spot_30s"] = ss(window_sum(sflow, 5)), ss(window_sum(sflow, 30))
    f["flow_perp_5s"] = ss(window_sum(pflow, 5))
    for w in (5, 30):
        f[f"vimb_spot_{w}s"] = _imb(window_sum(g["spot_trade_buy_qty"], w), window_sum(g["spot_trade_sell_qty"], w))
        f[f"cimb_spot_{w}s"] = _imb(window_sum(g["spot_trade_n_buy"], w), window_sum(g["spot_trade_n_sell"], w))
        f[f"ntr_spot_{w}s"] = np.log1p(window_sum(g["spot_trade_trades"], w))
        q = window_sum(g["spot_trade_buy_qty"] + g["spot_trade_sell_qty"], w)
        vwap = window_sum(g["spot_trade_notional"], w) / q.where(q > 0)
        f[f"vwapdev_spot_{w}s"] = (1e4 * np.log(vwap / g["spot_mid"])).fillna(0.0)
    f["vimb_perp_5s"] = _imb(window_sum(g["perp_trade_buy_qty"], 5), window_sum(g["perp_trade_sell_qty"], 5))
    f["ntr_perp_5s"] = np.log1p(window_sum(g["perp_trade_trades"], 5))
    f["aggr_depth_spot_5s"] = window_sum(sflow, 5) / d1s5
    f["run_spot"] = ss(g["spot_trade_run"])
    f["large_net_spot_30s"] = ss(window_sum(g["spot_trade_large_net"], 30))
    q30 = window_sum(g["spot_trade_buy_qty"] + g["spot_trade_sell_qty"], 30)
    f["avgsize_spot_30s"] = np.log(q30 / window_sum(g["spot_trade_trades"], 30).where(lambda x: x > 0))

    # F4 liquidity dynamics (inferred cancellations: see research/grid.py)
    for v, d5 in (("spot", d1s5), ("perp", d1p5)):
        for c in ("depl_bid", "depl_ask", "repl_bid", "repl_ask", "cancel_bid", "cancel_ask"):
            f[f"{c}_{v}_5s"] = np.log1p(window_sum(g[f"{v}_{c}"], 5))
        f[f"upd_{v}_5s"] = np.log1p(window_sum(g[f"{v}_updates"], 5))
        f[f"deplimb_{v}_5s"] = (window_sum(g[f"{v}_depl_ask"], 5) - window_sum(g[f"{v}_depl_bid"], 5)) / d5
    f["disagree_spot"] = -f["qi_spot"] * f["vimb_spot_5s"]  # > 0 when book state and taker flow point opposite ways
    f["logd1_std_spot_30s"] = np.log(d1s).rolling(30, min_periods=30).std()
    f["resil_spot_5s"] = np.log1p(window_sum(g["spot_repl_bid"] + g["spot_repl_ask"], 5) / np.maximum(vol5, 0.01))

    # F5 10-level book (last valid book row at or before t)
    if book:
        for c in ("dimb3", "dimb10", "dimbw", "conc_bid", "conc_ask", "fairdev"):
            f[f"{c}_spot"] = g[f"depth_spot_{c}"]
        for c in ("slope_bid", "slope_ask", "span_bid", "span_ask"):
            f[f"{c}_spot"] = np.log(g[f"depth_spot_{c}"].clip(lower=1e-9))
        for c in ("dimb3", "dimb10", "fairdev"):
            f[f"{c}_perp"] = g[f"depth_perp_{c}"]

    # F6 spot-perp price discovery (and Bybit)
    lms, lmp = np.log(g["spot_mid"]), np.log(g["perp_mid"])
    f["ret_spot_1s"], f["ret_spot_5s"], f["ret_spot_30s"] = (1e4 * (lms - lms.shift(w)) for w in (1, 5, 30))
    f["ret_perp_1s"], f["ret_perp_30s"] = 1e4 * (lmp - lmp.shift(1)), 1e4 * (lmp - lmp.shift(30))
    f["ret_perp_lag1_2"] = 1e4 * (lmp.shift(1) - lmp.shift(2))
    f["ret_perp_lag2_5"] = 1e4 * (lmp.shift(2) - lmp.shift(5))
    basis = 1e4 * (lmp - lms)
    f["dbasis_5s"] = basis - basis.shift(5)  # = ret_perp_5s - ret_spot_5s exactly
    bm = basis.rolling(BASIS_LOOKBACK, min_periods=BASIS_LOOKBACK)
    f["basis_dev"] = basis - bm.mean()
    f["basis_z"] = f["basis_dev"] / bm.std()
    f["pflow_sdepth_5s"] = window_sum(pflow, 5) / d1s5
    f["ofi_perp_lag1_2"] = ss(g["perp_ofi"].shift(1))
    f["ofi_perp_lag2_5"] = ss(window_sum(g["perp_ofi"], 3).shift(2))
    for v in ("bybit_spot", "bybit_perp"):
        # Bybit is optional and does not select rows. Before its first quote (its collector started about
        # 3 h after the Binance capture) nothing is known: 0 means no move and a balanced queue.
        lm = np.log(g[f"{v}_mid"])
        f[f"ret_{v}_5s"] = (1e4 * (lm - lm.shift(5))).fillna(0.0)
        f[f"qi_{v}"] = queue_imbalance(g[f"{v}_bid_qty"], g[f"{v}_ask_qty"]).fillna(0.0)
    f["relint_30s"] = np.log((window_sum(g["perp_trade_trades"], 30) + 1) / (window_sum(g["spot_trade_trades"], 30) + 1))

    # F10 path signatures (and the 100 ms correlation, F6), from the 100 ms grid
    if g100 is not None:
        f = f.join(fine_features(g100), how="left")
    return f[[c for c in FULL_FEATURES if c in f]]


FAMILY = {}
for _fam, _cols in {
    "F1_book": ["qi_spot", "qi_perp", "logd1_spot", "logd1_perp", "tmid_spot", "tmid_perp", "dqi_spot_5s",
                "dqi_perp_5s", "dlogd1_spot_5s", "dlogd1_perp_5s", "age_spot", "age_perp", "spread_perp"],
    "F2_ofi": ["ofi_spot_1s", "ofi_spot_5s", "ofi_spot_30s", "ofi_depth_spot_5s", "ofi_pos_spot_5s", "ofi_neg_spot_5s",
               "ofi_perp_1s", "ofi_perp_5s", "ofi_per_vol_spot_5s"],
    "F2_mlofi": [f"mlofi_{k}_5s" for k in range(1, 11)],
    "F3_trades": ["flow_spot_5s", "flow_spot_30s", "flow_perp_5s", "vimb_spot_5s", "vimb_spot_30s", "cimb_spot_5s",
                  "cimb_spot_30s", "ntr_spot_5s", "ntr_spot_30s", "vwapdev_spot_5s", "vwapdev_spot_30s",
                  "vimb_perp_5s", "ntr_perp_5s", "aggr_depth_spot_5s", "run_spot", "large_net_spot_30s",
                  "avgsize_spot_30s"],
    "F4_liquidity": [f"{c}_{v}_5s" for v in ("spot", "perp") for c in
                     ("depl_bid", "depl_ask", "repl_bid", "repl_ask", "cancel_bid", "cancel_ask", "upd", "deplimb")]
                    + ["disagree_spot", "logd1_std_spot_30s", "resil_spot_5s"],
    "F5_depth": ["dimb3_spot", "dimb10_spot", "dimbw_spot", "conc_bid_spot", "conc_ask_spot", "fairdev_spot",
                 "slope_bid_spot", "slope_ask_spot", "span_bid_spot", "span_ask_spot", "dimb3_perp", "dimb10_perp",
                 "fairdev_perp"],
    "F6_crossmarket": ["ret_spot_1s", "ret_spot_5s", "ret_spot_30s", "ret_perp_1s", "ret_perp_30s", "ret_perp_lag1_2",
                       "ret_perp_lag2_5", "dbasis_5s", "basis_dev", "basis_z", "pflow_sdepth_5s", "ofi_perp_lag1_2",
                       "ofi_perp_lag2_5", "ret_bybit_spot_5s", "qi_bybit_spot", "ret_bybit_perp_5s", "qi_bybit_perp",
                       "relint_30s", "corr_ps_30s"],
    "F10_signature": [f"area_{p}_{w}" for w in SIG_WINDOWS for p in ("ps", "os")],
}.items():
    FAMILY.update({c: _fam for c in _cols})
FULL_FEATURES = list(FAMILY)
MLOFI = [c for c, fam in FAMILY.items() if fam == "F2_mlofi"]  # reduced by PCA inside each training fold
# Families that need the reconstructed 10-level books (optional depth collector). The final experiment
# (DECISIONS.md, 4 Dec) leaves them out: their historical invalid markers could not be audited in time.
BOOK_FAMILIES = ("F2_mlofi", "F5_depth")
BBO_FEATURES = [c for c in FULL_FEATURES if FAMILY[c] not in BOOK_FAMILIES]
