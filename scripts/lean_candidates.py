"""Development-only test of lean trees and lean splines (DECISIONS.md, 5 Dec). Never reads the frozen holdout.

    python scripts/lean_candidates.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import spline_candidate as SC  # noqa: E402
from research import artifacts as A, data as D, evaluate as E, features as F  # noqa: E402
from research import labels as L, residual as RS, tabular as T  # noqa: E402
from research.validation import inner_split, walk_forward  # noqa: E402

BENT = ["qi_spot", "qi_perp", "ofi_spot_5s", "basis_dev"]
STATE = ["ntr_spot_30s", "logd1_spot", "age_spot", "rv_60s"]
LEAN = {"spline_lean1": (0.8,), "spline_lean2": (0.5, 0.95)}
MODELS = ["ridge_basic", "ridge_ref", "spline_lean1", "spline_lean2", "spline_ridge", "lgbm_lean", "lgbm_wide"]
OUT = ROOT / "docs" / "evidence" / "lean_candidates"


def bends(fit_X, X, qs):
    """ridge_ref inputs plus sign(x) * max(|x| - k, 0) for BENT, with knots from fit_X only."""
    cols = [X]
    for c in BENT:
        j = F.FEATURES.index(c)
        for k in np.quantile(np.abs(fit_X[:, j]), qs):
            cols.append((np.sign(X[:, j]) * np.maximum(np.abs(X[:, j]) - k, 0))[:, None])
    return np.column_stack(cols)


def fit_predict(m, h, t, y, Xfull, Xbasic, rv, tr, te):
    X = T.ref_matrix(Xbasic, Xfull)
    if m in LEAN:
        Xt, (fit, val) = X[tr], inner_split(t[tr], h)
        inner = (bends(Xt[fit], Xt[fit], LEAN[m]), bends(Xt[fit], Xt[val], LEAN[m]))
        return T.fit_ridge(bends(Xt, Xt, LEAN[m]), y[tr], t[tr], h, bends(Xt, X[te], LEAN[m]), inner=inner)
    if m.startswith("lgbm"):
        Xtree = Xfull
        if m == "lgbm_lean":
            Xtree = pd.DataFrame(X, index=Xfull.index, columns=F.FEATURES + T.REF_EXTRA)
            for c in STATE[:-1]:
                Xtree[c] = Xfull[c]
            Xtree["rv_60s"] = rv
        pred, _, _, meta = RS.fit_fold("lgbm", h, t, y, Xtree, Xbasic, tr, te, anchor="ref")
        return pred, meta
    return SC.fit_predict(m, h, t, y, Xfull, Xbasic, tr, te)


def main():
    path = T.latest_features()
    df = A.read_frame(path, "features")
    L.check_clock(df.index)
    df_rv = np.sqrt((df["ret_spot_1s"] ** 2).rolling(60, min_periods=60).sum())
    late = SC.late_seconds(df.index.to_numpy())
    inputs_ok = L._all_ok_backward(~np.logical_or.reduce(list(late.values())), F.LOOKBACK)
    doc = {"features_id": A.metadata(path, "features")["id"], "results": {}}
    for h in (5, 30):
        clean = df[f"usable{h}"].to_numpy(bool) & inputs_ok & L._all_ok_forward(~late["spot"], h)
        t, y, Xfull, Xbasic = T.arrays(df[clean], h)
        rv = df_rv[clean].to_numpy()
        if (t[-1] + h) * SC.US >= D._to_us(D.holdout_start()):
            raise ValueError("labels reach the frozen holdout")
        P, info = {m: [] for m in MODELS}, {m: [] for m in MODELS}
        folds = walk_forward(t, h, T.N_BLOCKS)
        for fo in folds:
            for m in MODELS:
                p, meta = fit_predict(m, h, t, y, Xfull, Xbasic, rv, fo.train, fo.test)
                P[m].append(p)
                info[m].append({k: meta[k] for k in ("alpha", "gamma", "best", "features") if k in meta}
                               | ({"n_coef": len(meta["coef"])} if "coef" in meta else {}))
            print(f"h={h} fold {fo.k} done", flush=True)
        yy, tt = (np.concatenate([a[fo.test] for fo in folds]) for a in (y, t))
        kk = np.concatenate([np.full(fo.test.sum(), fo.k) for fo in folds])
        P = {m: np.concatenate(p) for m, p in P.items()}
        res = {"n_oos": len(yy), "models": {}, "vs_ridge_ref": {}, "vs_spline_ridge": {}, "spline_ridge_beats": {}}
        for m in MODELS:
            res["models"][m] = {**E.summary(yy, P[m], h), "r2_by_fold": [E.r2_zero(yy[kk == k], P[m][kk == k])
                                                                         for k in np.unique(kk)], "fit": info[m]}
        for m in MODELS[2:]:
            res["vs_ridge_ref"][m] = E.improvement(yy, P["ridge_ref"], P[m], kk, t=tt)
            if m != "spline_ridge":
                res["vs_spline_ridge"][m] = E.improvement(yy, P["spline_ridge"], P[m], kk, t=tt)
                res["spline_ridge_beats"][m] = E.improvement(yy, P[m], P["spline_ridge"], kk, t=tt)["improves"]
        res["lean_vs_wide_tree"] = E.improvement(yy, P["lgbm_wide"], P["lgbm_lean"], kk, t=tt)
        doc["results"][h] = res
        print(f"\nh={h}: {len(yy):,} rows")
        print(pd.DataFrame({m: [r["r2_zero"], r["ic"], *r["r2_by_fold"]] for m, r in res["models"].items()},
                           index=["R2", "IC", *[f"fold {k}" for k in np.unique(kk)]]).round(5).T.to_string())
        for ref in ("vs_ridge_ref", "vs_spline_ridge"):
            for m, c in res[ref].items():
                print(f"  {m} {ref}: dR2 {c['r2_gain']:+.5f}, CI [{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}], "
                      f"folds {c['folds_positive']}/5, improves {c['improves']}")
        c = res["lean_vs_wide_tree"]
        print(f"  lean tree vs wide tree: dR2 {c['r2_gain']:+.5f}, CI [{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}], "
              f"folds {c['folds_positive']}/5")
        print("  spline_ridge beats:", res["spline_ridge_beats"])
        for m in ("lgbm_lean", "lgbm_wide"):
            print(f"  {m} gamma/rounds/columns:", [(i["gamma"], i["best"]["rounds"], len(i["features"])) for i in info[m]])
    OUT.with_suffix(".json").write_text(json.dumps(doc, indent=1, default=str))


if __name__ == "__main__":
    main()
