"""In-fold screening, multilevel-OFI PCA, block bootstrap and the paired improvement test."""

import numpy as np
import pandas as pd

from research import evaluate as E
from research import features as F
from research.selection import Screen


def frame(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(F.FULL_FEATURES))), columns=F.FULL_FEATURES)
    X["aggr_depth_spot_5s"] = X["flow_spot_5s"] * 1.01 + 1e-3 * rng.normal(size=n)  # duplicate pair
    X["spread_perp"] = 0.0  # near-constant
    common = rng.normal(size=n)
    for c in F.MLOFI:
        X[c] = common + 0.3 * rng.normal(size=n)  # strongly correlated levels -> one dominant component
    return X


def test_screen_drops_duplicates_keeps_protected_and_constant():
    s = Screen(F.FULL_FEATURES).fit(frame())
    assert "aggr_depth_spot_5s" in s.kept and "flow_spot_5s" not in s.kept  # the H1 variable is protected
    assert "spread_perp" not in s.kept and "near-constant" in s.dropped["spread_perp"]
    assert not any(c in s.kept for c in F.MLOFI)
    assert s.pca.explained_[0] > 0.8 and "mlofi_pc1" in s.kept


def test_screen_is_fitted_on_training_rows_only():
    X = frame()
    s = Screen(F.FULL_FEATURES).fit(X.iloc[:2000])
    X2 = X.copy()
    X2.iloc[2000:] = X2.iloc[2000:] * 50 + 3  # test rows changed completely
    s2 = Screen(F.FULL_FEATURES).fit(X2.iloc[:2000])
    assert s.kept == s2.kept
    assert np.allclose(s.pca.comp_, s2.pca.comp_)
    out = s.transform(X2.iloc[2000:])
    assert list(out.columns) == s.kept


def test_block_bootstrap_covers_the_mean_and_detects_a_real_gain():
    rng = np.random.default_rng(0)
    noise = np.repeat(rng.normal(size=500), 60)  # strongly dependent in blocks of 60
    m, lo, hi = E.block_bootstrap_mean(noise, block=300)
    assert lo < m < hi
    y = rng.normal(size=30_000)
    good = 0.3 * y + rng.normal(scale=0.5, size=y.size) * 0.1
    c = E.improvement(y, np.zeros_like(y), good, np.repeat(np.arange(1, 6), 6000))
    assert c["improves"] and c["folds_positive"] == 5
    c0 = E.improvement(y, np.zeros_like(y), np.zeros_like(y), np.repeat(np.arange(1, 6), 6000))
    assert not c0["improves"]


def test_purged_kfold_has_no_overlapping_label_windows_and_covers_every_row():
    from research.validation import purged_kfold
    t = np.arange(10_000) * 1 + np.r_[np.zeros(5000, int), np.full(5000, 400)]  # a gap in the middle
    h = 30
    held_all = np.zeros(t.size, bool)
    for fit, held in purged_kfold(t, h, 5):
        assert not (fit & held).any()
        held_all |= held
        lo, hi = t[held].min(), t[held].max()
        f = t[fit]
        # every fitting row's label window [t, t+h] is disjoint from every held window [lo, hi+h]
        assert ((f + h < lo) | (f > hi + h)).all()
    assert held_all.all()
