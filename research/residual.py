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
2. Residual targets come from expanding chronological cross-fits with per-fit
   alpha tuning. The initial block is a warm-up and is not a residual target.
3. Inner preprocessing fits only on the residual-fitting rows. A separate
   ridge trained before the inner validation block supplies its anchor forecast.
4. Tree hyperparameters, early stopping and gamma use that untouched validation
   block. The chosen combination minimises the combined forecast loss.
5. Screening and the tree refit on valid outer-training residuals. The anchor
   ridge refits on the full outer training set. Neither sees outer-test labels.

Outputs go to ``data/derived/oof/res_<lib>_h<h>.parquet`` and ``.json``.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from research import evaluate as E
from research.models import TREE_GRIDS, Ridge, Tree
from research.selection import Screen
from research.tabular import N_BLOCKS, OOF, fit_ridge, load, ref_matrix
from research.validation import inner_split, walk_forward
from research import artifacts as A
from research.tabular import latest_features

GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0)
INNER_K = 5
LIBS = ["lgbm", "xgb", "cat"]


def oof_ridge(X, y, t, h) -> np.ndarray:
    """Chronological cross-fit predictions; the first block has no past fit and is NaN.

    Each cross-fit chooses its own alpha using earlier rows only. An alpha
    selected on all outer-training labels would leak into inner residual targets.
    """
    out = np.full(len(y), np.nan)
    for fold in walk_forward(t, h, INNER_K + 1):
        out[fold.test], _ = fit_ridge(X[fold.train], y[fold.train], t[fold.train], h, X[fold.test])
    return out


def prepare_fold(Xbasic, Xfull, y, t, h, *, features=None):
    """Residual targets and preprocessing with an untouched chronological inner block."""
    features = list(Xfull.columns) if features is None else [c for c in features if c in Xfull]
    fit, val = inner_split(t, h)
    oof = oof_ridge(Xbasic, y, t, h)
    valid = np.isfinite(oof)
    fit &= valid
    # The validation anchor is fitted before the entire inner validation block.
    # Cross-fit models that update within that block cannot validate gamma.
    before, _ = inner_split(t, h)
    ridge_val, _ = fit_ridge(Xbasic[before], y[before], t[before], h, Xbasic[val])
    residual = y - oof
    inner_screen = Screen(features).fit(Xfull.iloc[fit])
    screen = Screen(features).fit(Xfull.iloc[valid])
    return dict(res=residual, valid=valid, fit=fit, val=val, ridge_val=ridge_val,
                res_val=y[val] - ridge_val, screen=screen,
                Xfit=inner_screen.transform(Xfull.iloc[fit]).to_numpy(np.float32),
                Xval=inner_screen.transform(Xfull.iloc[val]).to_numpy(np.float32),
                Xtrain=screen.transform(Xfull.iloc[valid]).to_numpy(np.float32), oof=oof)


def select_residual(lib, params, prepared, y):
    """Choose params, stopping round and gamma by combined forecast loss on inner validation."""
    d = prepared
    tried = []
    for p in params:
        model = Tree(lib, p).fit(d['Xfit'], d['res'][d['fit']], d['Xval'], d['res_val'])
        pv = model.predict(d['Xval'])
        scores = {g: E.r2_zero(y[d['val']], d['ridge_val'] + g * pv) for g in GAMMAS}
        gamma = max(scores, key=scores.get)
        tried.append(dict(params=p, rounds=model.best_rounds_, gamma=gamma,
                          inner_r2=scores[gamma], inner_r2_resid=E.r2_zero(d['res_val'], pv),
                          inner_r2_by_gamma=scores,
                          gamma_ls=float(pv @ d['res_val'] / (pv @ pv)) if pv @ pv > 0 else 0.0))
    best = max(tried, key=lambda r: r['inner_r2'])
    return best, tried


ANCHORS = {"basic": "res_", "ref": "resref_"}  # which ridge the trees correct, and the output prefix


def fit_fold(lib: str, h: int, t, y, Xfull: pd.DataFrame, Xbasic, tr, te, anchor: str = "basic"):
    """Ridge + gamma * residual tree, tuned and fitted on rows ``tr`` only, predicting rows ``te``.

    Returns (prediction, ridge part, tree part, metadata). Shared by the walk-forward and research.final.
    """
    if anchor == "ref":
        Xbasic = ref_matrix(Xbasic, Xfull)  # the anchor ridge's inputs
    t0 = time.time()
    ttr, ytr = t[tr], y[tr]
    ridge_te, rm = fit_ridge(Xbasic[tr], ytr, ttr, h, Xbasic[te])
    prepared = prepare_fold(Xbasic[tr], Xfull.loc[tr], ytr, ttr, h)
    best, tried = select_residual(lib, TREE_GRIDS[lib], prepared, ytr)
    gamma, gamma_ls = best['gamma'], best['gamma_ls']
    scr = prepared['screen']
    m = Tree(lib, best['params'])
    m.best_rounds_ = best['rounds']
    m.refit(prepared['Xtrain'], prepared['res'][prepared['valid']])
    tree_te = m.predict(scr.transform(Xfull.loc[te]).to_numpy(np.float32))
    val = prepared['val']
    valid = prepared['valid']
    r_oof = prepared['oof']
    pred = ridge_te + gamma * tree_te
    meta = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "alpha": rm["alpha"],
            "features": scr.kept, "best": {"params": best["params"], "rounds": best["rounds"],
                                           "inner_r2_resid": best["inner_r2_resid"]},
            "tried": tried,
            "gamma": gamma, "gamma_ls": gamma_ls, "inner_r2_by_gamma": best["inner_r2_by_gamma"],
            "inner_r2_ridge_oof": E.r2_zero(ytr[val], prepared["ridge_val"]),
            "oof_vs_insample_ridge_r2": [E.r2_zero(ytr[valid], r_oof[valid]),
                                         E.r2_zero(ytr[valid], Ridge(rm["alpha"]).fit(Xbasic[tr], ytr)
                                                   .predict(Xbasic[tr][valid]))],
            "test_r2_tree_alone_on_resid": E.r2_zero(y[te] - ridge_te, tree_te),
            "test_r2_gamma1": E.r2_zero(y[te], ridge_te + tree_te),
            "fold_s": round(time.time() - t0, 1)}
    return pred, ridge_te, tree_te, meta


def run(lib: str, h: int, anchor: str = "basic") -> None:
    path = latest_features()
    t, y, Xfull, Xbasic = load(h, path)
    name = ANCHORS[anchor] + lib
    rows, info = [], []
    for fo in walk_forward(t, h, N_BLOCKS):
        tr, te = fo.train, fo.test
        pred, ridge_te, tree_te, meta = fit_fold(lib, h, t, y, Xfull, Xbasic, tr, te, anchor)
        meta = {"fold": fo.k, **meta}
        gamma, gamma_ls, best = meta["gamma"], meta["gamma_ls"], meta["best"]
        info.append(meta)
        rows.append(pd.DataFrame({"t": t[te], "fold": fo.k, "y": y[te], "yhat": pred, "ridge": ridge_te,
                                  "tree": tree_te}))
        print(f"{name} h={h} fold {fo.k}: gamma {gamma} (LS {gamma_ls:+.2f}), {best['rounds']} rounds, "
              f"R2_zero {E.r2_zero(y[te], pred):+.5f} vs ridge {E.r2_zero(y[te], ridge_te):+.5f} "
              f"({meta['fold_s']} s)", flush=True)
    OOF.mkdir(parents=True, exist_ok=True)
    A.write_frame(OOF / f"{name}_h{h}.parquet", pd.concat(rows), "oof",
                  input_id=A.metadata(path, "features")["id"], model=name, horizon=h, fold_info=info)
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
