"""Event-level book flows, inferred cancellations, trade runs, 10-level book features, signatures and causality of the
full feature set. Synthetic data only."""

import numpy as np
import pandas as pd
import pytest

from research import features as F
from research import grid as G

US = G.US
T0 = 1_796_036_400  # 2026-11-30 10:20:00 UTC, in seconds


def test_book_flows_decompose_ofi_exactly():
    rng = np.random.default_rng(0)
    n = 500
    bp = 100 + np.cumsum(rng.choice([-0.01, 0, 0.01], n))
    ap = bp + rng.choice([0.01, 0.02], n)
    bq, aq = rng.uniform(0.1, 5, n), rng.uniform(0.1, 5, n)
    ts = np.arange(n) * 1000
    f = G.book_flows(bp, bq, ap, aq, ts)
    e = G.ofi_events(bp, bq, ap, aq, ts)
    assert np.allclose(e, f["repl_bid"] - f["depl_bid"] - f["repl_ask"] + f["depl_ask"])
    assert all((v >= 0).all() for v in f.values())


def test_book_flows_cases():
    # 0: start; 1: bid queue 5 -> 3 at same price; 2: bid worsens (old queue 3 gone); 3: ask improves (new queue 4)
    f = G.book_flows([100, 100, 99.99, 99.99], [5, 3, 7, 7], [100.01, 100.01, 100.01, 100.0], [2, 2, 2, 4],
                     [0, 1, 2, 3])
    assert f["depl_bid"].tolist() == [0, 2, 3, 0]
    assert f["repl_bid"].tolist() == [0, 0, 0, 0]
    assert f["repl_ask"].tolist() == [0, 0, 0, 4]


def test_trade_runs_continue_across_chunks_and_large_uses_previous_chunk():
    t1 = pd.DataFrame({"ts_local": [1, 2, 3], "price": [1.0] * 3, "qty": [1.0, 1.0, 9.0],
                       "is_buyer_maker": [False, False, True]})
    ev1, st = G.trade_events(t1)
    assert ev1["run"].tolist() == [1, 2, -1]
    assert ev1["large_net"].eq(0).all()  # no previous chunk -> no threshold yet
    t2 = pd.DataFrame({"ts_local": [4, 5], "price": [1.0, 1.0], "qty": [20.0, 0.5], "is_buyer_maker": [True, False]})
    ev2, _ = G.trade_events(t2, st)
    assert ev2["run"].tolist() == [-2, 1]  # the sell run continues from chunk 1
    assert ev2["large_net"].tolist() == [-20.0, 0.0]  # 20 > previous chunk's 95th percentile, 0.5 is not


def test_cancels_by_receive_order():
    q = pd.DataFrame({"ts_local": [10, 30], "recv_seq": [1, 3], "bid_px": [100.0, 100.0], "bid_qty": [5.0, 2.0],
                      "ask_px": [100.01, 100.01], "ask_qty": [1.0, 1.0]})
    tr = pd.DataFrame({"ts_local": [20], "recv_seq": [2], "price": [100.0], "qty": [2.0], "is_buyer_maker": [True]})
    qev = G.quote_events(q)
    c = G.cancels_by_receive_order(qev, q["recv_seq"].to_numpy(), tr, None)
    assert c["cancel_bid"].sum() == pytest.approx(1.0)  # depletion 3, of which 2 executed -> 1 cancelled
    # a trade at a different price (deeper level) is not counted as an execution at the best bid
    tr2 = tr.assign(price=[99.99])
    assert G.cancels_by_receive_order(qev, q["recv_seq"].to_numpy(), tr2, None)["cancel_bid"].sum() == 3.0


def test_late_trade_cannot_rewrite_an_earlier_cancellation_proxy():
    q = pd.DataFrame({"ts_local": [T0 * US - 900_000, T0 * US - 100_000], "recv_seq": [1, 2],
                      "bid_px": [100.0, 100.0], "bid_qty": [5.0, 2.0], "ask_px": [100.1, 100.1],
                      "ask_qty": [1.0, 1.0]})
    late = pd.DataFrame({"ts_local": [T0 * US + 50_000], "recv_seq": [3], "price": [100.0], "qty": [2.0],
                         "is_buyer_maker": [True]})
    ev = G.quote_events(q)
    full = G.cancels_by_receive_order(ev, q['recv_seq'].to_numpy(), late, None)
    prefix = G.cancels_by_receive_order(ev, q['recv_seq'].to_numpy(), late.iloc[:0], None)
    pd.testing.assert_frame_equal(full, prefix)
    assert full['cancel_bid'].sum() == 3.0  # unmatched depletion, not an identified cancellation


def test_levy_area_matches_brute_force_and_sign():
    rng = np.random.default_rng(3)
    x, y = np.cumsum(rng.normal(size=400)), np.cumsum(rng.normal(size=400))
    w = 50
    a = F.levy_area(x, y, w)
    for e in (w, 123, 399):
        s = e - w
        brute = 0.5 * sum((x[n - 1] - x[s]) * (y[n] - y[n - 1]) - (y[n - 1] - y[s]) * (x[n] - x[n - 1])
                          for n in range(s + 1, e + 1))
        assert a[e] == pytest.approx(brute)
    lead = F.levy_area(np.array([0, 1, 1.0]), np.array([0, 0, 1.0]), 2)  # x moves first, then y
    assert lead[2] > 0


def test_depth_features_on_a_toy_book():
    row = {}
    for k in range(1, 11):
        row[f"bid_px_{k}"], row[f"ask_px_{k}"] = 100 - 0.01 * k, 100 + 0.01 * (k - 1) + 0.01
        row[f"bid_qty_{k}"], row[f"ask_qty_{k}"] = (3.0 if k == 1 else 1.0), 1.0
    f = G.depth_row_features(pd.DataFrame([row]), 0.01).iloc[0]
    assert f["dimb1"] == pytest.approx(0.5)  # (3 - 1) / (3 + 1)
    assert f["dimb10"] == pytest.approx((12 - 10) / 22)
    assert f["conc_bid"] == pytest.approx(3 / 12)
    assert f["span_bid"] == pytest.approx(9.0)
    assert f["fairdev"] > 0  # bid-heavy book -> fair price above the mid


def test_multilevel_ofi_resets_across_resync():
    rows = []
    for i, sync in enumerate(["a", "a", "b"]):
        r = {"ts_local": i * 100_000, "sync_id": sync}
        for k in range(1, 11):
            r.update({f"bid_px_{k}": 100 - 0.01 * k, f"bid_qty_{k}": 1.0 + i, f"ask_px_{k}": 100 + 0.01 * k,
                      f"ask_qty_{k}": 1.0})
        rows.append(r)
    ml = G.multilevel_ofi(pd.DataFrame(rows), None)
    assert (ml[1] == 1.0).all()  # bid queues grew by 1 at every level
    assert (ml[2] == 0.0).all()  # new sync -> no flow across the resync


def full_synthetic_grid(n=900, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.Index(np.arange(T0, T0 + n), name="t")
    g = {}
    for v, px in (("spot", 90_000.0), ("perp", 90_030.0), ("bybit_spot", 90_001.0), ("bybit_perp", 90_031.0)):
        mid = px * np.exp(np.cumsum(rng.normal(0, 1e-5, n)))
        g[f"{v}_bid_px"], g[f"{v}_ask_px"], g[f"{v}_mid"] = mid - 0.05, mid + 0.05, mid
        for c in ("bid_qty", "ask_qty", "updates", "depl_bid", "repl_bid", "depl_ask", "repl_ask", "cancel_bid",
                  "cancel_ask", "ofi_pos"):
            g[f"{v}_{c}"] = rng.uniform(0.1, 3, n)
        g[f"{v}_ofi_neg"] = -rng.uniform(0.1, 3, n)
        g[f"{v}_ofi"] = g[f"{v}_ofi_pos"] + g[f"{v}_ofi_neg"]
        g[f"{v}_chg_ts"] = (idx.to_numpy() - rng.uniform(0, 3, n)) * 1e6
        g[f"{v}_age_s"] = rng.uniform(0, 0.5, n)
    for v in ("spot_trade", "perp_trade"):
        for c in ("buy_qty", "sell_qty", "n_buy", "n_sell", "trades", "large_net", "run"):
            g[f"{v}_{c}"] = rng.uniform(0.1, 3, n)
        g[f"{v}_notional"] = (g[f"{v}_buy_qty"] + g[f"{v}_sell_qty"]) * 90_000
    for v in ("depth_spot", "depth_perp"):
        for c in G.KINDS["depth"][0] + G.KINDS["depth"][1]:
            g[f"{v}_{c}"] = rng.uniform(0.1, 3, n)
    g100 = pd.DataFrame(index=pd.Index(np.arange(T0 * 10, (T0 + n) * 10), name="t"))
    for v, px in (("spot", 90_000.0), ("perp", 90_030.0)):
        g100[f"{v}_mid"] = px * np.exp(np.cumsum(rng.normal(0, 3e-6, len(g100))))
    g100["spot_bid_qty"], g100["spot_ask_qty"] = rng.uniform(0.1, 3, len(g100)), rng.uniform(0.1, 3, len(g100))
    g100["spot_ofi"] = rng.normal(size=len(g100))
    return pd.DataFrame(g, index=idx), g100


def test_full_feature_set_is_causal_and_complete():
    g, g100 = full_synthetic_grid()
    f1 = F.build_all(g, g100)
    assert list(f1.columns) == F.FULL_FEATURES
    t = T0 + 700
    g2, h2 = g.copy(), g100.copy()
    mutable = [c for c in g2 if not c.endswith(("_ts", "_valid"))]
    g2.loc[t + 1:, mutable] = g2.loc[t + 1:, mutable] * 1.3 + 0.7  # change everything after t ...
    h2.loc[(t * 10) + 1:] = h2.loc[(t * 10) + 1:] * 1.3 + 0.7  # ... on both grids
    f2 = F.build_all(g2, h2)
    pd.testing.assert_frame_equal(f1.loc[:t], f2.loc[:t])
    late = f1.loc[T0 + F.LOOKBACK + 30:t]
    assert late.notna().all().all(), late.columns[late.isna().any()].tolist()


def test_100ms_keys():
    assert G.grid_second([T0 * US + 1], 100_000)[0] == T0 * 10 + 1
    assert G.grid_second([T0 * US + 100_000], 100_000)[0] == T0 * 10 + 1
