"""Regression cases for the scientific and durability audit; no live data or network."""

import asyncio
import threading
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from collector import writer as W
from collector.book import BookState, Invalid
from collector.config import StreamSpec
from collector.schema import book_row, build_table
from research import artifacts as A
from research import data as D
from research import evaluate as E
from research import features as F
from research import grid as G
from research import labels as L
from research.models import Ridge, Tree
from research.residual import oof_ridge, prepare_fold
from research.selection import GroupPCA, Screen
from research.validation import inner_split, walk_forward
from tests.test_grid_labels import synthetic_grid
from tests.test_selection_eval import frame
from tests.test_writer import BASE, SPEC, make_sink, row


def test_depth_uses_availability_and_invalid_markers_survive_forward_fill(tmp_path):
    spec = StreamSpec('binance_spot', 'bookTop', '', 'BTCUSDT')
    def state(received, available, seq):
        return BookState(BASE + received, BASE + available, None, None, seq, 1, True, 0,
                         [(100 - k / 100, 2.0) for k in range(10)],
                         [(100.1 + k / 100, 1.0) for k in range(10)], seq)
    rows = [book_row(state(100_000, 1_100_000, 1), session_id=1),
            book_row(invalid=Invalid(BASE + 2_200_000, 'resync', 1), session_id=1),
            book_row(state(3_100_000, 3_100_000, 3), session_id=1)]
    path = W.partition_dir(tmp_path, spec, BASE // W.HOUR_US) / 'part-test-000001.parquet'
    table = build_table('bookTop', rows, symbol='BTCUSDT', venue=spec.venue, run_id='test')
    W.write_parquet_atomic(table, path, compression='zstd', metadata={}, fsync=False)
    points = G.read_depth(spec.venue, BASE, BASE + 5_000_000, root=tmp_path)
    t0 = BASE // G.US
    g = G.complete(points, t0, t0 + 5, 'depth')
    assert g.loc[t0 + 1, 'stale']  # diff received, snapshot not yet received
    assert not g.loc[t0 + 2, 'stale']
    assert g.loc[t0 + 3, 'stale']  # explicit invalid marker, only 0.8 s since valid book
    assert not g.loc[t0 + 4, 'stale']
    assert points.loc[t0 + 4, 'mlofi_1'] == 0  # no differencing over invalid state


def test_depth_last_invalid_row_in_same_bucket_wins(tmp_path):
    last, sums, _ = G.KINDS['depth']
    parts = pd.DataFrame({c: [1.0, np.nan] for c in last}, index=[10, 10])
    parts['book_valid'] = [True, False]
    for c in sums:
        parts[c] = 0.0
    merged = G._merge([parts], 'depth')
    assert not merged.loc[10, 'book_valid']
    assert np.isnan(merged.loc[10, 'dimb1'])


def test_labels_reject_compressed_clock_and_long_horizon_is_all_missing():
    g = synthetic_grid(20)
    with pytest.raises(ValueError, match='complete'):
        L.labels(g.drop(g.index[5]), 5)
    assert L.labels(g, 30).isna().all()
    with pytest.raises(ValueError, match='positive'):
        L.labels(g, 0)


def test_optional_future_feed_outage_does_not_select_current_predictions():
    g = synthetic_grid(1000)
    g.loc[g.index[700], 'valid'] = False  # perp or Bybit outage, spot target stays fresh
    assert L.usable(g, 30, 300).iloc[690]
    assert not L.usable(g, 30, 300).iloc[710]


def test_rank_deficient_unpenalised_ridge_has_finite_minimum_norm_solution():
    rng = np.random.default_rng(2)
    x = rng.normal(size=500)
    X = np.column_stack([x, x, np.ones(len(x))])
    model = Ridge(0, q=0).fit(X, 2 * x)
    assert np.isfinite(model.coef_).all()
    assert np.std(model.predict(X) - 2 * x) < 1e-12
    assert np.isnan(E.r2_zero(np.zeros(10), np.zeros(10)))


def test_xgboost_prediction_is_limited_to_selected_rounds():
    # This tests the native Booster call contract without depending on early-stop randomness.
    model = Tree('xgb', {}, best_rounds_=7, model_=mock.Mock())
    model.model_.predict.return_value = np.zeros(2)
    with mock.patch('xgboost.DMatrix', return_value='matrix'):
        model.predict(np.ones((2, 3)))
    model.model_.predict.assert_called_once_with('matrix', iteration_range=(0, 7))


def test_group_pca_retains_zero_sum_contrast_and_imputes_on_training_only():
    x = np.linspace(-2, 2, 200)
    X = pd.DataFrame({'a': x, 'b': -x})
    pca = GroupPCA(['a', 'b'], k=2).fit(X)
    assert np.linalg.norm(pca.comp_[0]) == pytest.approx(1)
    assert np.std(pca.transform(X)['mlofi_pc1']) > 1
    X.loc[0, 'a'] = np.nan
    pca.fit(X)
    fill = pca.fill_.copy()
    assert np.isfinite(pca.transform(X)).all().all()
    pd.testing.assert_series_equal(fill, pca.fill_)


def test_screen_imputation_and_refit_do_not_retain_old_state():
    X = frame(1000)
    X.loc[10, 'ret_spot_1s'] = np.inf
    screen = Screen(F.FULL_FEATURES).fit(X)
    assert np.isfinite(screen.transform(X)).all().all()
    screen.fit(frame(1000, seed=2))
    fresh = Screen(F.FULL_FEATURES).fit(frame(1000, seed=2))
    assert screen.kept == fresh.kept and screen.dropped == fresh.dropped


def test_chronological_residuals_cannot_depend_on_future_labels():
    rng = np.random.default_rng(0)
    t = np.arange(3600)
    X = rng.normal(size=(len(t), 3))
    y = X[:, 0] + rng.normal(size=len(t))
    a = oof_ridge(X, y, t, 5)
    changed = y.copy()
    changed[2400:] += 1000
    b = oof_ridge(X, changed, t, 5)
    np.testing.assert_allclose(a[:2400], b[:2400], equal_nan=True)
    assert np.isnan(a[:600]).all()  # warm-up block is not trained on future data


def test_inner_residual_fitting_is_independent_of_validation_labels():
    rng = np.random.default_rng(4)
    n = 3600
    t = np.arange(n)
    X = frame(n)
    basic = rng.normal(size=(n, 10))
    y = basic[:, 0] + rng.normal(size=n)
    a = prepare_fold(basic, X, y, t, 5)
    changed = y.copy()
    changed[a['val']] += 1000
    b = prepare_fold(basic, X, changed, t, 5)
    np.testing.assert_allclose(a['res'][a['fit']], b['res'][b['fit']])
    np.testing.assert_allclose(a['ridge_val'], b['ridge_val'])
    np.testing.assert_allclose(a['Xfit'], b['Xfit'])


def test_artifacts_reject_legacy_stale_and_holdout_frames(tmp_path, monkeypatch):
    path = tmp_path / 'frame.parquet'
    df = pd.DataFrame({'x': [1.0, 2.0]}, index=pd.Index([100, 101], name='t'))
    df.to_parquet(path)
    with pytest.raises(ValueError, match='unversioned'):
        A.read_frame(path, 'features')
    A.write_frame(path, df, 'features')
    pd.testing.assert_frame_equal(df, A.read_frame(path, 'features'))
    with monkeypatch.context() as m:
        m.setattr(A, 'source_signature', lambda: 'different')
        with pytest.raises(ValueError, match='stale'):
            A.read_frame(path, 'features')
    cutoff = D._to_us(D.holdout_start()) // G.US + 1
    df.index = [cutoff, cutoff + 1]
    with pytest.raises(ValueError, match='holdout'):
        A.write_frame(path, df, 'features')


def test_predictions_must_match_targets_and_folds_as_well_as_times():
    a = pd.DataFrame({'t': [1, 2], 'fold': [1, 1], 'y': [0.0, 1.0], 'yhat': [0.0, 0.0]})
    b = a.copy()
    b.loc[0, 'y'] = 2.0
    with pytest.raises(ValueError, match='targets'):
        A.align_predictions({'a': a, 'b': b})


def test_empty_validation_fails_with_actionable_error():
    with pytest.raises(ValueError, match='empty'):
        inner_split(np.arange(20), 30)
    with pytest.raises(ValueError, match='fold'):
        walk_forward(np.arange(50), 30)
    with pytest.raises(ValueError, match='increasing'):
        walk_forward(np.array([1, 2, 2, 3, 4, 5]), 1)


async def test_stopping_flusher_drains_all_detached_buffers(tmp_path):
    sink, persisted = make_sink(tmp_path, flush_rows=1)
    other = StreamSpec('binance_spot', 'bookTicker', '', 'BTCUSDT')
    sink.add(SPEC, row(BASE))
    sink.add(other, row(BASE + 1))
    started, release = threading.Event(), threading.Event()
    original = W.write_parquet_atomic
    def slow_write(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return original(*args, **kwargs)
    with mock.patch.object(W, 'write_parquet_atomic', side_effect=slow_write):
        task = asyncio.create_task(sink.run_flusher(tick=0.01))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            sink.stop_flusher()
            release.set()
            await asyncio.wait_for(task, 5)
            await sink.close()
        finally:
            release.set()
    assert sink.pending_rows == 0 and sink.persisted_rows == 2 and len(persisted) == 2


def test_fine_signature_missing_prefix_is_causal_and_recovers():
    x = np.r_[np.full(3, np.nan), np.arange(20, dtype=float)]
    y = np.r_[np.full(3, np.nan), np.arange(20, dtype=float) ** 2]
    area = F.levy_area(x, y, 5)
    assert np.isnan(area[:8]).all()
    np.testing.assert_allclose(area[8:], F.levy_area(x[3:], y[3:], 5)[5:])


def test_trade_run_resets_after_silence_and_process_restart():
    t = pd.DataFrame({'ts_local': [1, 2], 'price': [100.0, 100.0], 'qty': [1.0, 1.0],
                      'is_buyer_maker': [False, False], 'run_id': ['a', 'a'], 'session_id': [1, 1]})
    _, state = G.trade_events(t)
    late = t.iloc[:1].assign(ts_local=20 * G.US)
    ev, _ = G.trade_events(late, state)
    assert ev['run'].iloc[0] == 1
    new = t.iloc[:1].assign(ts_local=3, run_id='b')
    ev, _ = G.trade_events(new, state)
    assert ev['run'].iloc[0] == 1


@pytest.mark.parametrize('setting,value', [('heartbeat_seconds', 0), ('duration', np.nan),
                                          ('backoff_max', -1), ('symbol', '../BTCUSDT')])
def test_invalid_runtime_settings_fail_before_capture(setting, value):
    from collector.config import Config
    config = Config(**{setting: value})
    with pytest.raises(ValueError):
        config.validate()


def test_raw_hour_boundary_preserves_pending_trades_and_deduplicates(tmp_path):
    quote_spec = StreamSpec('binance_spot', 'bookTicker', '', 'BTCUSDT')
    trade_spec = StreamSpec('binance_spot', 'aggTrade', '', 'BTCUSDT')
    def persist(spec, rows, seq):
        table = build_table(spec.channel, rows, symbol=spec.symbol, venue=spec.venue, run_id='same-run')
        path = W.partition_dir(tmp_path, spec, rows[0][0] // W.HOUR_US) / f'part-test-{seq:06d}.parquet'
        W.write_parquet_atomic(table, path, compression='zstd', metadata={}, fsync=False)
    first = BASE + W.HOUR_US - G.US
    q1 = (first, None, None, 1, 100.0, 5.0, 100.1, 1.0, 1, 1, 0)
    q2 = (first + 1_100_000, None, None, 2, 100.0, 2.0, 100.1, 1.0, 1, 3, 0)
    trade = (first + 500_000, None, None, 1, 100.0, 2.0, True, None, None, None, 1, 2, 0)
    duplicate = (*trade[:-1], 16)
    persist(quote_spec, [q1], 1)
    persist(quote_spec, [q2], 2)
    persist(trade_spec, [trade, duplicate], 3)
    quotes, trades = G.read_venue('binance_spot', first, first + 3 * G.US, root=tmp_path,
                                 attribution='receive_order')
    assert quotes['cancel_bid'].sum() == pytest.approx(1.0)
    assert trades['sell_qty'].sum() == 2.0
    assert quotes['ofi'].sum() == -3.0
