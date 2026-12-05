"""Redundancy study: PCA-rotation invariance, inner-fitted preprocessing, gap-aware bootstrap, identities."""

import numpy as np
import pandas as pd
import pytest

from research import evaluate as E
from research import features as F
from research import redundancy as R
from research.models import PCARidge, Ridge
from research.tabular import ALPHAS
from research.validation import walk_forward


def correlated(n=4000, p=8, seed=0):
    rng = np.random.default_rng(seed)
    common = rng.normal(size=(n, 1))
    X = 0.8 * common + 0.6 * rng.normal(size=(n, p))
    X[:, 1] = X[:, 0] + 0.05 * rng.normal(size=n)  # a near-duplicate pair
    X[:5, 2] = 50.0  # outliers, so the clipping matters
    y = X @ rng.normal(size=p) * 0.1 + rng.normal(size=n)
    return X, y


@pytest.mark.parametrize("alpha", ALPHAS)
def test_full_pca_rotation_preserves_ridge_predictions(alpha):
    X, y = correlated()
    Xte, _ = correlated(seed=1)
    a = Ridge(alpha).fit(X, y).predict(Xte)
    m = PCARidge(alpha).fit(X, y)
    b = m.predict(Xte)
    assert m.V_.shape == (X.shape[1], X.shape[1])
    assert np.max(np.abs(a - b)) <= 1e-8 * np.max(np.abs(a))
    assert np.allclose(m.beta_, Ridge(alpha).fit(X, y).coef_, rtol=1e-7, atol=1e-10)


def test_rotation_with_an_exact_dependency_for_positive_alpha():
    X, y = correlated()
    X = np.column_stack([X, X[:, 3] - X[:, 4]])  # exact linear dependency
    for alpha in (1e-3, 0.1, 1.0):
        a = Ridge(alpha, q=0.0).fit(X, y).predict(X)
        m = PCARidge(alpha, q=0.0).fit(X, y)  # the zero component is dropped
        assert m.V_.shape[1] == X.shape[1] - 1
        assert np.max(np.abs(a - m.predict(X))) <= 1e-8 * np.max(np.abs(a))


def test_truncation_keeps_the_leading_components_and_paths_match_refits():
    X, y = correlated()
    Xv, yv = correlated(seed=2)
    sc = R.pca_path(X, y, Xv, yv, [2, None])
    for (k, a), v in sc.items():
        m = PCARidge(a, k=k).fit(X, y)
        assert abs(E.r2_zero(yv, m.predict(Xv)) - v) < 1e-10
        assert m.V_.shape[1] == (X.shape[1] if k is None else k)
    rp = R.ridge_path(X, y, Xv, yv)
    for a, v in rp.items():
        assert E.r2_zero(yv, Ridge(a).fit(X, y).predict(Xv)) == v  # bit-identical to a refit


def fake_data(n=6000, h=5, seed=0):
    rng = np.random.default_rng(seed)
    full = pd.DataFrame(rng.normal(size=(n, len(F.FULL_FEATURES))), columns=F.FULL_FEATURES)
    for c in F.MLOFI:
        full[c] = full[F.MLOFI[0]] + 0.3 * rng.normal(size=n)
    D = object.__new__(R.Data)
    D.h, D.t = h, np.arange(n, dtype=np.int64)
    D.y = full["qi_spot"].to_numpy() * 0.2 + rng.normal(size=n)
    D.full = full
    Xb = rng.normal(size=(n, len(F.FEATURES)))
    Xb[:, F.FEATURES.index("qi_spot")] = full["qi_spot"]
    D.basic = R.basic_frame(Xb, full)
    D.folds = walk_forward(D.t, h, 6)
    return D


def test_screen_and_pca_are_fitted_on_inner_fit_rows_only():
    D = fake_data()
    fo = D.folds[1]
    r1 = R.Runner(D)
    r1.F0(fo)
    tr, fi, va, te = r1.rows(fo)
    D2 = fake_data()
    D2.full.iloc[va] = D2.full.iloc[va] * 10 + 3  # change only the inner-validation rows
    r2 = R.Runner(D2)
    r2.F0(fo)
    s1, s2 = r1._screen[(fo.k, "inner")][0], r2._screen[(fo.k, "inner")][0]
    assert s1.kept == s2.kept
    assert np.array_equal(s1.pca.mean_, s2.pca.mean_) and np.array_equal(s1.pca.comp_, s2.pca.comp_)
    assert len(set(fi) & set(va)) == 0 and fi.max() < va.min() and va.max() < te.min()


def test_arms_run_and_checks_hold_on_synthetic_data():
    D = fake_data()
    r = R.Runner(D)
    fo = D.folds[2]
    p0, m0, _ = r.B0(fo)
    p2, m2, _ = r.B2(fo)
    assert m0["alpha"] == m2["alpha"] and np.max(np.abs(p0 - p2)) <= 1e-8 * np.max(np.abs(p0))
    pf, mf, _ = r.F0(fo)
    pf2, mf2, _ = r.F2(fo)
    assert mf["alpha"] == mf2["alpha"] and np.max(np.abs(pf - pf2)) <= 1e-8 * np.max(np.abs(pf))
    _, me, _ = r.BE10(fo)
    assert me["span_check_rel_diff"] < 1e-8
    _, m1, _ = r.B1(fo)
    assert len(m1["cols"]) <= 9
    _, mF1, _ = r.F1(fo)
    assert not set(mF1["cols"]) & {"logd1_spot", "tmid_spot"}
    _, md, _ = r.Fdir(fo)
    assert not set(md["cols"]) & set(R.DIRECTIONLESS)


def test_gap_aware_blocks_never_span_a_gap_or_a_fold_boundary():
    t = np.r_[np.arange(0, 700), np.arange(705, 1500), np.arange(1500, 2400)]
    folds = np.r_[np.full(700, 1), np.full(795, 1), np.full(900, 2)]
    b = E.block_ids(t, folds, 300)
    for i in np.unique(b):
        ti, fi = t[b == i], folds[b == i]
        assert np.all(np.diff(ti) == 1) and len(set(fi)) == 1 and len(ti) <= 300
    assert b[699] != b[700]  # gap
    assert b[1494] != b[1495]  # fold boundary with consecutive seconds
    rng = np.random.default_rng(0)
    d = rng.normal(0.1, 1, len(t))
    m, lo, hi = E.segment_block_bootstrap(d, t, folds, 300, 500)
    m2, lo2, hi2 = E.segment_block_bootstrap(d, t, folds, 300, 500, level=0.99)
    assert lo < m < hi and lo2 <= lo and hi2 >= hi and m == pytest.approx(d.mean())


def test_compare_decisions():
    rng = np.random.default_rng(0)
    n = 6000
    t, folds = np.arange(n), np.repeat(np.arange(1, 6), n // 5)
    y = rng.normal(size=n)
    good = 0.5 * y
    c = E.compare(y, np.zeros(n), good, t, folds, 0.99, delta=0.001, reps=300)
    assert c["improves"] and not c["worse"] and not c["within_delta"]
    same = E.compare(y, good, good + 1e-9, t, folds, 0.99, delta=0.001, reps=300)
    assert same["within_delta"] and not same["improves"]


def test_basis_change_identity_holds_on_a_synthetic_grid():
    from tests.test_features_full import full_synthetic_grid
    g, g100 = full_synthetic_grid()
    f = F.build_all(g, g100).dropna(subset=["dbasis_5s", "ret_perp_lag2_5"])
    rhs = f["ret_perp_1s"] + f["ret_perp_lag1_2"] + f["ret_perp_lag2_5"] - f["ret_spot_5s"]
    assert np.max(np.abs(f["dbasis_5s"] - rhs)) < 1e-9
    b = F.build(g).loc[f.index]
    assert np.max(np.abs(b["ret_perp_5s"] - b["ret_spot_5s"] - f["dbasis_5s"])) < 1e-9


def test_compact_candidates_are_linear_in_the_basic_columns():
    cols = {c for opts in R.B1_GROUPS.values() for v in opts.values() for c in v} | set(R.E10)
    assert cols <= set(R.LIN)
    assert all(set(R.LIN[c]) <= set(F.FEATURES) for c in cols)
    D = fake_data(n=500)
    for c in cols:
        lin = sum(w * D.basic[j] for j, w in R.LIN[c].items())
        assert np.allclose(D.basic[c], lin)
    assert len(R.Runner._b1_options()) == 48
    assert max(len(v) for v in R.Runner._b1_options().values()) == 9
