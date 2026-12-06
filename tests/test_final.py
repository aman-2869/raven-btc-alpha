"""Final stage: selection rule, purged refit, label isolation and the single-use holdout receipt. Synthetic data."""

import json

import numpy as np
import pandas as pd
import pytest

from research import artifacts as A
from research import data as D
from research import features as F
from research import final as FN
from research.build_features import BASIC_PREFIX

T0 = 1_796_000_000
RIDGES = ["ridge_basic", "ridge_ref", "spline_lean1", "ridge_full"]


def synthetic_frame(n=12_000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.Index(np.arange(T0, T0 + n, dtype=np.int64), name="t")
    cols = [c for c in F.BBO_FEATURES]
    df = pd.DataFrame(rng.normal(size=(n, len(cols))), index=idx, columns=cols)
    basic = pd.DataFrame(rng.normal(size=(n, len(F.FEATURES))), index=idx,
                         columns=[BASIC_PREFIX + c for c in F.FEATURES])
    df = df.join(basic)
    signal = basic.iloc[:, 0] * 0.5 + df["qi_bybit_perp"] * 0.3
    for h in (5, 30):
        df[f"y{h}"] = signal * (1 if h == 5 else 0.5) + rng.normal(size=n)
        df[f"usable{h}"] = True
        df.loc[idx[3000:3050], f"usable{h}"] = False  # a gap
    return df


@pytest.fixture
def capture(monkeypatch):
    n = 12_000
    monkeypatch.setattr(D, "CAPTURE_START", pd.Timestamp(T0, unit="s", tz="UTC"))
    monkeypatch.setattr(D, "CAPTURE_END", pd.Timestamp(T0 + n, unit="s", tz="UTC"))
    return n


def test_split_rows_purges_labels_reaching_the_holdout():
    t = np.arange(100, 200)
    tr, te = FN.split_rows(t, 5, 150 * FN.US)
    assert t[tr].max() == 144 and t[te].min() == 150
    assert not (tr & te).any() and not (tr | te)[(t >= 145) & (t < 150)].any()


def test_holdout_labels_and_features_cannot_change_the_fitted_models(capture):
    df = synthetic_frame()
    start = D._to_us(D.holdout_start())
    r1, p1 = FN.evaluate_frame(df, start, RIDGES, horizons=(5,))
    df2 = df.copy()
    hold = df2.index.to_numpy() * FN.US >= start
    df2.loc[hold, "y5"] = df2.loc[hold, "y5"] * 10 + 3
    r2, p2 = FN.evaluate_frame(df2, start, RIDGES, horizons=(5,))
    for m in RIDGES:
        assert np.array_equal(p1[m], p2[m])  # predictions do not depend on holdout labels
    feats = [c for c in df.columns if not c.startswith(("y", "usable"))]
    df3 = df.copy()
    df3.loc[hold, feats] = df3.loc[hold, feats] * 3 + 1
    r3, _ = FN.evaluate_frame(df3, start, RIDGES, horizons=(5,))
    for m in RIDGES:
        assert r3[5]["models"][m]["fit"]["coef"] == r1[5]["models"][m]["fit"]["coef"]
    assert r1[5]["n_test"] == int(hold.sum())
    assert r1[5]["models"]["ridge_ref"]["vs_baseline"]["r2_gain"] > 0  # the planted Bybit signal


def test_selection_rule_moves_only_on_an_entry_one_improvement():
    rng = np.random.default_rng(1)
    n = 5000
    t, fold = np.arange(n), np.repeat(np.arange(1, 6), n // 5)
    y = rng.normal(size=n)

    def frame(yhat):
        return pd.DataFrame({"t": t, "fold": fold, "y": y, "yhat": yhat})

    # exact ties with ridge_ref cannot pass: their gain is zero in every fold
    P = {"ridge_basic": frame(0.2 * y), "ridge_ref": frame(0.4 * y), "spline_lean1": frame(0.4 * y),
         "ridge_full": frame(0.4 * y + 0.3), "res_lgbm": frame(0.4 * y)}
    assert FN.CANDIDATES == ["ridge_basic", "ridge_ref", "spline_lean1", "ridge_full", "res_lgbm"]
    chosen, steps = FN.select_models(P)
    assert chosen == "ridge_ref"
    assert [s["vs"] for s in steps] == ["ridge_basic", "ridge_ref", "ridge_ref", "ridge_ref"]
    P["spline_lean1"] = frame(0.45 * y)
    chosen, steps = FN.select_models(P)
    assert chosen == "spline_lean1" and [s["vs"] for s in steps][-2:] == ["spline_lean1", "spline_lean1"]
    P["res_lgbm"] = frame(0.5 * y)
    assert FN.select_models(P)[0] == "res_lgbm"


def test_receipt_is_single_use(tmp_path):
    rec = tmp_path / "receipt.json"
    r = FN.claim_receipt(rec, "abc")
    with pytest.raises(SystemExit):
        FN.claim_receipt(rec, "abc")
    FN.finish_receipt(rec, r, "failed", error="boom")
    with pytest.raises(SystemExit, match="retry-reason"):
        FN.claim_receipt(rec, "abc")
    r = FN.claim_receipt(rec, "abc", retry_reason="out of memory")
    FN.finish_receipt(rec, r, "completed", result_sha256="x")
    saved = json.loads(rec.read_text())
    assert saved["status"] == "completed" and len(saved["attempts"]) == 2
    assert saved["attempts"][0]["error"] == "boom" and saved["attempts"][1]["retry_reason"] == "out of memory"
    with pytest.raises(SystemExit, match="once only"):
        FN.claim_receipt(rec, "abc", retry_reason="again")


def _setup(tmp_path, monkeypatch, df):
    monkeypatch.setattr(FN, "CANDIDATES", RIDGES)
    hs = D._to_us(D.holdout_start()) // FN.US
    dev = df.loc[: hs - 1].copy()
    for h in (5, 30):  # what the development build sees: no label reaches past its window
        late = dev.index > hs - 1 - h
        dev.loc[late, f"y{h}"] = np.nan
        dev.loc[late, f"usable{h}"] = False
    path = tmp_path / "dev_features.parquet"
    meta = A.write_frame(path, dev, "features")
    spec = {"code": A.source_signature(), "capture_start": str(D.CAPTURE_START), "capture_end": str(D.CAPTURE_END),
            "holdout_start": str(D.holdout_start()), "candidates": RIDGES, "baseline": "ridge_basic",
            "rule": FN.RULE, "selected": {"5": "ridge_ref", "30": "ridge_basic"},
            "features": {"path": str(path), "id": meta["id"],
                         "columns": [c for c in F.FULL_FEATURES if c in df]}}
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec))
    return sp, dict(spec_path=sp, receipt_path=tmp_path / "receipt.json", out=tmp_path / "final_holdout",
                    predictions=tmp_path / "pred.parquet")


def test_evaluate_runs_once_end_to_end(tmp_path, monkeypatch, capture):
    df = synthetic_frame()
    _, kw = _setup(tmp_path, monkeypatch, df)
    doc = FN.evaluate(build=lambda: df, **kw)
    assert set(doc["results"]) == {5, 30}
    assert json.loads(kw["receipt_path"].read_text())["status"] == "completed"
    md = kw["out"].with_suffix(".md").read_text()
    assert "**ridge_ref** (selected)" in md and (tmp_path / "final_holdout_h30.png").exists()
    assert len(pd.read_parquet(kw["predictions"])) == doc["results"][5]["n_test"] + doc["results"][30]["n_test"]
    with pytest.raises(SystemExit, match="once only"):
        FN.evaluate(build=lambda: df, **kw)


def test_evaluate_records_a_failure_when_development_rows_differ(tmp_path, monkeypatch, capture):
    df = synthetic_frame()
    _, kw = _setup(tmp_path, monkeypatch, df)
    bad = df.copy()
    bad.iloc[100, 0] += 1.0  # a development feature computed differently
    with pytest.raises(ValueError, match="differ from the frozen development features"):
        FN.evaluate(build=lambda: bad, **kw)
    r = json.loads(kw["receipt_path"].read_text())
    assert r["status"] == "failed" and "differ" in r["attempts"][0]["error"]
    with pytest.raises(SystemExit, match="retry-reason"):
        FN.evaluate(build=lambda: df, **kw)


def test_evaluate_refuses_a_changed_specification(tmp_path, monkeypatch, capture):
    df = synthetic_frame()
    sp, kw = _setup(tmp_path, monkeypatch, df)
    spec = json.loads(sp.read_text())
    sp.write_text(json.dumps({**spec, "code": "0" * 64}))
    with pytest.raises(SystemExit, match="research code changed"):
        FN.evaluate(build=lambda: df, **kw)
    sp.write_text(json.dumps(spec))
    monkeypatch.setattr(D, "CAPTURE_END", D.CAPTURE_END + pd.Timedelta("1h"))
    with pytest.raises(SystemExit, match="CAPTURE_END"):
        FN.evaluate(build=lambda: df, **kw)
    assert not kw["receipt_path"].exists()  # refused before claiming the holdout


def test_residual_candidate_runs_through_the_final_path(monkeypatch, capture):
    from research import models as M
    from research import residual as RS
    monkeypatch.setattr(M, "MAX_ROUNDS", 20)
    monkeypatch.setattr(M, "EARLY_STOP", 5)
    monkeypatch.setattr(RS, "TREE_GRIDS", {"lgbm": M.TREE_GRIDS["lgbm"][:1]})
    df = synthetic_frame()
    r, p = FN.evaluate_frame(df, D._to_us(D.holdout_start()), ["ridge_basic", "res_lgbm"], horizons=(5,))
    assert np.isfinite(p["res_lgbm"]).all() and "gamma" in r[5]["models"]["res_lgbm"]["fit"]


def test_optional_bybit_features_are_neutral_before_the_feed_starts():
    from tests.test_features_full import full_synthetic_grid
    g, g100 = full_synthetic_grid()
    late = g.index[200]
    for v in ("bybit_spot", "bybit_perp"):
        g.loc[:late, [f"{v}_mid", f"{v}_bid_qty", f"{v}_ask_qty"]] = np.nan  # the feed has not started
    f = F.build_all(g, g100)
    for c in ("ret_bybit_spot_5s", "qi_bybit_spot", "ret_bybit_perp_5s", "qi_bybit_perp"):
        assert f.loc[:late, c].eq(0).all() and f[c].notna().all()
