"""research.lateness and spline_lean1: late-delivery flags, the on-time row rule and odd bends. Synthetic data."""

import numpy as np
import pandas as pd

from collector.config import StreamSpec
from collector.schema import build_table
from collector.writer import HOUR_US, partition_dir, write_parquet_atomic
from research import features as F
from research import lateness as LT
from research import tabular as T

US = 1_000_000
S0 = 1_796_036_400  # 2026-11-30 10:20:00 UTC, in seconds


def test_late_message_marks_the_first_grid_second_that_sees_it():
    ts_local = np.array([(S0 + 2) * US + 300_000,  # 1.5 s late, seen at S0 + 3
                         (S0 + 5) * US,  # 1.2 s late, received exactly on S0 + 5: seen there
                         (S0 + 7) * US + 1,  # on time
                         (S0 + 9) * US + 500_000])  # exactly 1.0 s late: not over the threshold
    ts_exchange = ts_local - np.array([1_500_000, 1_200_000, 50_000, 1_000_000])
    out = LT.late_mask(ts_local, ts_exchange, S0, 12)
    assert np.flatnonzero(out).tolist() == [3, 5]


def test_messages_outside_the_grid_are_ignored():
    ts_local = np.array([(S0 - 3) * US, (S0 + 20) * US])
    out = LT.late_mask(ts_local, ts_local - 5 * US, S0, 10)
    assert not out.any()


def test_on_time_excludes_the_lookback_and_the_label_window():
    n, h, lookback = 100, 5, 10
    late = {"spot": np.zeros(n, bool), "perp_trade": np.zeros(n, bool), "perp": np.zeros(n, bool)}
    late["perp"][50] = True  # an input stream: rows 50 .. 60 see it in their lookback
    ok = LT.on_time(late, h, lookback)
    assert not ok[50:61].any() and ok[49] and ok[61]
    late["perp"][50] = False
    late["spot"][50] = True  # spot: inputs of rows 50 .. 60 and labels of rows 45 .. 50
    ok = LT.on_time(late, h, lookback)
    assert not ok[45:61].any() and ok[44] and ok[61]


def test_late_seconds_reads_the_raw_capture_in_the_guarded_window(tmp_path):
    spec = StreamSpec("binance_um", "bookTicker", "btcusdt@bookTicker", "BTCUSDT")
    t0 = S0 * US
    rows = [(t0 + 1_100_000, t0 + 1_000_000, None, 1, 100.0, 1.0, 100.1, 1.0, 1, 1, 0),  # on time
            (t0 + 4_200_000, t0 + 1_900_000, None, 2, 100.0, 1.0, 100.1, 1.0, 1, 2, 0)]  # 2.3 s late -> S0 + 5
    d = partition_dir(tmp_path, spec, t0 // HOUR_US)
    d.mkdir(parents=True, exist_ok=True)
    table = build_table("bookTicker", rows, symbol="BTCUSDT", venue="binance_um", run_id="20261130T000000Z-test")
    write_parquet_atomic(table, d / "part-20261130T000000Z-test-000001.parquet", compression="zstd",
                         metadata={}, fsync=False)
    index = np.arange(S0, S0 + 10)
    start, end = pd.Timestamp(S0, unit="s", tz="UTC"), pd.Timestamp(S0 + 10, unit="s", tz="UTC")
    late = LT.late_seconds(index, start, end, root=tmp_path)
    assert set(late) == {"spot", "perp_trade", "perp"}
    assert np.flatnonzero(late["perp"]).tolist() == [5]
    assert not late["spot"].any() and not late["perp_trade"].any()


def _ref_inputs(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    Xbasic = rng.normal(size=(n, len(F.FEATURES)))
    Xfull = pd.DataFrame({c: rng.normal(size=n) for c in T.REF_EXTRA})
    return Xbasic, Xfull


def test_bends_are_odd_and_take_knots_from_the_fitting_rows_only():
    Xbasic, Xfull = _ref_inputs()
    X = T.ref_matrix(Xbasic, Xfull)
    fit, rest = X[:2000], X[2000:]
    B = T.bends(fit, rest)
    assert B.shape == (2000, X.shape[1] + len(T.BENT))
    assert np.allclose(T.bends(fit, -rest), -B)  # mirrored inputs give mirrored bends
    other = rest.copy()
    other[1:] *= 7  # changing the predicted rows changes nothing about row 0's bends
    assert np.allclose(T.bends(fit, other)[0], B[0])
    j = F.FEATURES.index(T.BENT[0])
    k = np.quantile(np.abs(fit[:, j]), T.KNOT_Q)
    assert ((np.abs(rest[:, j]) <= k) == (B[:, X.shape[1]] == 0)).all()


def test_spline_lean1_ignores_test_labels_and_recovers_a_kink():
    Xbasic, Xfull = _ref_inputs(n=12_000, seed=1)
    rng = np.random.default_rng(2)
    q = Xbasic[:, F.FEATURES.index("qi_spot")]
    y = 0.3 * q + 1.5 * np.sign(q) * np.maximum(np.abs(q) - 1.0, 0) + rng.normal(size=len(q))
    t = np.arange(len(q))
    tr, te = t < 9000, t >= 9000
    p1, meta = T.fit_fold("spline_lean1", 5, t, y, Xfull, Xbasic, tr, te)
    y2 = y.copy()
    y2[te] = 100.0
    p2, _ = T.fit_fold("spline_lean1", 5, t, y2, Xfull, Xbasic, tr, te)
    assert np.array_equal(p1, p2)  # predictions do not depend on test labels
    assert len(meta["coef"]) == 15 and set(meta["knots"]) == set(T.BENT)
    pr, _ = T.fit_fold("ridge_ref", 5, t, y, Xfull, Xbasic, tr, te)
    mse = lambda p: np.mean((y[te] - p) ** 2)  # noqa: E731
    assert mse(p1) < mse(pr)  # the planted kink is found
