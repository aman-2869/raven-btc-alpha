"""Stage 4: ridge plus gradient boosting on ridge's errors (M7a LightGBM, M7b XGBoost, M7c CatBoost).

    python -m research.residual run --lib all --h 5 30
    python -m research.residual run --lib lgbm --h 5
    python -m research.residual run --lib lgbm --anchor ref   # on the reference ridge (basic + Bybit perp QI)
    python -m research.tabular report          # the Stage 3 report picks up res_* models

Forecast: yhat = ridge_basic(x_basic) + gamma * tree(x_screened). This tests H1/H2 directly: does a
nonlinear model find anything in what the linear model leaves over?

Per outer fold (the same purged walk-forward folds as Stage 3):

1. Basic ridge: alpha chosen on the inner validation block exactly as in Stage 3, then refitted on
   all training rows. Its test predictions are therefore identical to ``ridge_basic``, so gamma = 0
   reproduces basic ridge exactly and the paired comparison isolates what the trees add.
2. Residual target: r = y - out-of-fold basic-ridge prediction on the training rows. The out-of-fold
   predictions come from a purged 5-fold split inside the training set
   (research.validation.purged_kfold). In-sample residuals would be slightly too small and would
   teach the trees the ridge's overfit.
3. Screening and the multilevel-OFI PCA are fitted on the training rows, as in Stage 3; the trees get
   that same screened set.
4. Tree hyperparameters (the Stage 3 grids) and early stopping use the last 20% of the training rows
   (purged), on the residual target.
5. gamma is chosen on that same inner validation block from GAMMAS. The least-squares gamma is
   reported but not used.
6. The tree is refitted on all training residuals with the best number of rounds and predicts the
   test block.

Outputs go to ``data/derived/oof/res_<lib>_h<h>.parquet`` and ``.json``.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from research import evaluate as E
from research import features as F
from research.models import TREE_GRIDS, Ridge, Tree
from research.selection import Screen
from research.tabular import N_BLOCKS, OOF, fit_ridge, load, ref_matrix
from research.validation import inner_split, purged_kfold, walk_forward

GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0)
INNER_K = 5
LIBS = ["lgbm", "xgb", "cat"]


def oof_ridge(X, y, t, h, alpha) -> np.ndarray:
    """Out-of-fold basic-ridge predictions on the training rows (purged k-fold, fixed alpha)."""
    out = np.full(len(y), np.nan)
    for fit, held in purged_kfold(t, h, INNER_K):
        out[held] = Ridge(alpha).fit(X[fit], y[fit]).predict(X[held])
    assert not np.isnan(out).any()
    return out


ANCHORS = {"basic": "res_", "ref": "resref_"}  # which ridge the trees correct, and the output prefix


def run(lib: str, h: int, anchor: str = "basic") -> None:
    t, y, Xfull, Xbasic = load(h)
    name = ANCHORS[anchor] + lib
    if anchor == "ref":
        Xbasic = ref_matrix(Xbasic, Xfull)  # the anchor ridge's inputs
    rows, info = [], []
    for fo in walk_forward(t, h, N_BLOCKS):
        tr, te = fo.train, fo.test
        t0 = time.time()
        ttr, ytr = t[tr], y[tr]
        ridge_te, rm = fit_ridge(Xbasic[tr], ytr, ttr, h, Xbasic[te])
        r_oof = oof_ridge(Xbasic[tr], ytr, ttr, h, rm["alpha"])
        res = ytr - r_oof

        scr = Screen(F.FULL_FEATURES).fit(Xfull[tr])
        Xtr = scr.transform(Xfull[tr]).to_numpy(np.float32)
        Xte = scr.transform(Xfull[te]).to_numpy(np.float32)

        fit, val = inner_split(ttr, h)
        tried = []
        for p in TREE_GRIDS[lib]:
            m = Tree(lib, p).fit(Xtr[fit], res[fit], Xtr[val], res[val])
            pv = m.predict(Xtr[val])
            tried.append({"params": p, "rounds": m.best_rounds_, "pred_val": pv,
                          "inner_r2_resid": E.r2_zero(res[val], pv)})
        best = max(tried, key=lambda r: r["inner_r2_resid"])
        pv = best["pred_val"]
        g_scores = {g: E.r2_zero(ytr[val], r_oof[val] + g * pv) for g in GAMMAS}
        gamma = max(g_scores, key=g_scores.get)
        gamma_ls = float(pv @ res[val] / (pv @ pv)) if pv @ pv > 0 else 0.0

        m = Tree(lib, best["params"])
        m.best_rounds_ = best["rounds"]
        m.refit(Xtr, res)
        tree_te = m.predict(Xte)
        pred = ridge_te + gamma * tree_te

        meta = {"fold": fo.k, "n_train": int(tr.sum()), "n_test": int(te.sum()), "alpha": rm["alpha"],
                "features": scr.kept, "best": {"params": best["params"], "rounds": best["rounds"],
                                               "inner_r2_resid": best["inner_r2_resid"]},
                "tried": [{k: v for k, v in r.items() if k != "pred_val"} for r in tried],
                "gamma": gamma, "gamma_ls": gamma_ls, "inner_r2_by_gamma": g_scores,
                "inner_r2_ridge_oof": E.r2_zero(ytr[val], r_oof[val]),
                "oof_vs_insample_ridge_r2": [E.r2_zero(ytr, r_oof),
                                             E.r2_zero(ytr, Ridge(rm["alpha"]).fit(Xbasic[tr], ytr)
                                                       .predict(Xbasic[tr]))],
                "test_r2_tree_alone_on_resid": E.r2_zero(y[te] - ridge_te, tree_te),
                "test_r2_gamma1": E.r2_zero(y[te], ridge_te + tree_te),
                "fold_s": round(time.time() - t0, 1)}
        info.append(meta)
        rows.append(pd.DataFrame({"t": t[te], "fold": fo.k, "y": y[te], "yhat": pred, "ridge": ridge_te,
                                  "tree": tree_te}))
        print(f"{name} h={h} fold {fo.k}: gamma {gamma} (LS {gamma_ls:+.2f}), {best['rounds']} rounds, "
              f"R2_zero {E.r2_zero(y[te], pred):+.5f} vs ridge {E.r2_zero(y[te], ridge_te):+.5f} "
              f"({meta['fold_s']} s)", flush=True)
    OOF.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_parquet(OOF / f"{name}_h{h}.parquet")
    (OOF / f"{name}_h{h}.json").write_text(json.dumps(info, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--lib", default="all", choices=LIBS + ["all"])
    r.add_argument("--h", type=int, nargs="*", default=[5, 30])
    r.add_argument("--anchor", default="basic", choices=list(ANCHORS))
    a = ap.parse_args(argv)
    for lib in (LIBS if a.lib == "all" else [a.lib]):
        for h in a.h:
            run(lib, h, a.anchor)


if __name__ == "__main__":
    main()
