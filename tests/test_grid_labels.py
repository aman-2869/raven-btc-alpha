"""Grid, labels, features, validation and ridge: alignment and leakage tests on synthetic data (no network, no capture)."""

import numpy as np
import pandas as pd
import pytest

from research import data as D
from research import features as F
from research import grid as G
from research import labels as L
from research.models import Ridge
from research.validation import inner_split, walk_forward

US = G.US
T0 = 1_796_036_400  # 2026-11-30 10:20:00 UTC, in seconds


def quotes(rows):
    """rows: (ts_local_us, bid_px, bid_qty, ask_px, ask_qty)."""
    df = pd.DataFrame(rows, columns=["ts_local", "bid_px", "bid_qty", "ask_px", "ask_qty"])
    df["recv_seq"] = np.arange(len(df))
    return df


def test_grid_second_includes_exact_time_and_excludes_one_microsecond_later():
    assert G.grid_second([T0 * US])[0] == T0
    assert G.grid_second([T0 * US + 1])[0] == T0 + 1
    assert G.grid_second([T0 * US - 1])[0] == T0


def test_bbo_grid_uses_last_quote_received_at_or_before_t():
    q = quotes([(T0 * US - 500_000, 100.0, 1, 100.02, 1),  # t-0.5 s
                (T0 * US, 100.01, 2, 100.02, 1),            # exactly t: included at t
                (T0 * US + 1, 100.05, 3, 100.06, 1)])       # 1 µs after t: only from t+1
    g = G.complete(G.bbo_seconds(q), T0 - 1, T0 + 2, "bbo")
    assert g.loc[T0, "bid_px"] == 100.01
    assert g.loc[T0 + 1, "bid_px"] == 100.05
    assert g.loc[T0 + 2, "bid_px"] == 100.05  # carried forward
    assert g.loc[T0 + 2, "age_s"] == pytest.approx(2 - 1e-6)


def test_ofi_matches_appendix_a_and_resets_after_silence():
    # bid up (new queue counts fully), then ask down (new ask queue counts negative)
    e = G.ofi_events([100, 101, 101, 101], [5, 2, 2, 2], [102, 102, 101.5, 101.5], [4, 4, 3, 3],
                     [0, 1, 2, 2 + int(11 * US)])
    assert e[0] == 0  # first update has no predecessor
    assert e[1] == 2 + 4 - 4  # bid up: +q_b,n ; ask unchanged: -q_a,n + q_a,n-1
    assert e[2] == 2 - 2 - 3  # bid unchanged: q_b,n - q_b,n-1 ; ask down: -q_a,n
    assert e[3] == 0  # 11 s silence -> reset


def test_trade_sign_from_is_buyer_maker():
    t = pd.DataFrame({"ts_local": [T0 * US - 10, T0 * US - 5], "qty": [1.0, 0.25],
                      "is_buyer_maker": [False, True], "recv_seq": [0, 1]})
    s = G.trade_seconds(t)
    assert s.loc[T0, "buy_qty"] == 1.0  # buyer was taker
    assert s.loc[T0, "sell_qty"] == 0.25  # buyer was maker -> seller aggressed


def synthetic_grid(n=2000, seed=0, gap=None):
    rng = np.random.default_rng(seed)
    idx = np.arange(T0, T0 + n)
    spot = 90_000 * np.exp(np.cumsum(rng.normal(0, 1e-5, n)))
    perp = spot * (1 + 3e-4 + rng.normal(0, 1e-5, n))
    g = pd.DataFrame(index=pd.Index(idx, name="t"))
    for name, mid in (("spot", spot), ("perp", perp)):
        g[f"{name}_bid_px"], g[f"{name}_ask_px"] = mid - 0.005, mid + 0.005
        g[f"{name}_mid"] = mid
        g[f"{name}_bid_qty"], g[f"{name}_ask_qty"] = rng.uniform(0.1, 3, n), rng.uniform(0.1, 3, n)
        g[f"{name}_ofi"] = rng.normal(0, 1, n)
        g[f"{name}_stale"] = False
        g[f"{name}_trade_buy_qty"], g[f"{name}_trade_sell_qty"] = rng.exponential(1, n), rng.exponential(1, n)
        g[f"{name}_trade_stale"] = False
    if gap is not None:
        for c in ("spot", "perp", "spot_trade", "perp_trade"):
            g.loc[gap[0]:gap[1], f"{c}_stale"] = True
    g["valid"] = ~g[["spot_stale", "perp_stale", "spot_trade_stale", "perp_trade_stale"]].any(axis=1)
    return g


def test_label_is_exact_forward_shift_on_the_complete_grid():
    g = synthetic_grid()
    y = L.labels(g, 5)
    t = T0 + 100
    assert y.loc[t] == pytest.approx(1e4 * np.log(g.loc[t + 5, "spot_mid"] / g.loc[t, "spot_mid"]))
    assert y.iloc[-5:].isna().all()


def test_label_touching_a_gap_is_dropped_and_usable_respects_lookback():
    g = synthetic_grid(gap=(T0 + 1000, T0 + 1009))
    y = L.labels(g, 5)
    assert y.loc[T0 + 994] == y.loc[T0 + 994]  # window ends at 999: defined
    assert np.isnan(y.loc[T0 + 995])  # window reaches 1000
    assert np.isnan(y.loc[T0 + 1009]) and not np.isnan(y.loc[T0 + 1010])
    u = L.usable(g, 5, F.LOOKBACK)
    assert not u.loc[T0 + 1010 + F.LOOKBACK - 1] and u.loc[T0 + 1010 + F.LOOKBACK]
    assert not u.loc[T0 + F.LOOKBACK - 1] and u.loc[T0 + F.LOOKBACK]


def test_features_are_causal():
    g = synthetic_grid()
    f1 = F.build(g)
    t = T0 + 1200
    g2 = g.copy()
    num = g2.select_dtypes(include="floating").columns
    g2.loc[t + 1:, num] = g2.loc[t + 1:, num] * 1.5 + 7  # change everything after t
    f2 = F.build(g2)
    pd.testing.assert_frame_equal(f1.loc[:t], f2.loc[:t])
    assert not f1.loc[t + 1:].equals(f2.loc[t + 1:])


def test_walk_forward_is_chronological_and_purged():
    t = np.arange(T0, T0 + 60_000)
    for h in (5, 30):
        for fo in walk_forward(t, h, 6):
            assert t[fo.train].max() + h < fo.test_start
            assert t[fo.test].min() >= fo.test_start and t[fo.test].max() < fo.test_end
        fit, val = inner_split(t, h)
        assert t[fit].max() + h < t[val].min()


def test_ridge_fits_preprocessing_on_training_rows_only():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1000, 3))
    y = X @ [1.0, 0.0, -0.5] + rng.normal(0, 0.1, 1000)
    m = Ridge(0.0).fit(X[:800], y[:800])
    before = (m.mean_.copy(), m.coef_.copy())
    m.predict(X[800:] * 100)  # predicting must not refit anything
    assert np.allclose(m.mean_, before[0]) and np.allclose(m.coef_, before[1])
    assert np.corrcoef(m.predict(X[800:]), y[800:])[0, 1] > 0.99
    assert np.abs(Ridge(1e6).fit(X, y).coef_).max() < 1e-3  # heavy penalty shrinks to zero


def test_loader_refuses_data_past_the_earliest_holdout_start(monkeypatch):
    monkeypatch.setattr(D, "CAPTURE_END", None)
    h = D.holdout_start()
    assert D.CAPTURE_END is None and h == D.CAPTURE_START + (D.EARLIEST_CAPTURE_END - D.CAPTURE_START) * 0.8
    with pytest.raises(ValueError, match="holdout"):
        D._window(None, h + pd.Timedelta(seconds=1), allow_holdout=False)
    assert D._window(None, None, allow_holdout=False)[1] <= D._to_us(h)
