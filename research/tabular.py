"""Stage 3: tabular models on the common development sample, with the same purged walk-forward for every model.

    python -m research.tabular run --model ridge_basic --h 5     # one model, one horizon
    python -m research.tabular run --model all                   # every model, both horizons
    python -m research.tabular report                            # assemble whatever has been run

Models:

* ``zero``: M0, the zero forecast.
* ``ridge_basic``: M1 basic, ridge on the 10 basic features (Configuration A).
* ``ridge_ref``: the reference ridge from 2 Dec: the 10 basic features plus ``REF_EXTRA`` (Bybit perp
  queue imbalance). Added after the H1 attribution found it on the test folds (DECISIONS.md), so its
  development score is optimistic; the holdout is its real test.
* ``spline_lean1``: ``ridge_ref`` plus one odd bend, sign(x) * max(|x| - k, 0), on each of ``BENT``, with
  k the ``KNOT_Q`` quantile of |x| in the fitting rows (15 coefficients; DECISIONS.md, 5 and 6 Dec). Found
  after fold 5 was seen, so its development score is optimistic; the holdout is its real test.
* ``ridge_full``: M1 enhanced, ridge on the full approved set after in-fold screening.
* ``lgbm``, ``xgb``, ``cat``: M2–M4, on the same screened set as ``ridge_full``.

Per outer fold:

1. The training rows are purged (t + h before the test block).
2. Screening, imputation and multilevel-OFI PCA fit on inner-fit rows during tuning.
3. Hyperparameters (ridge alpha, or the tree grid) are chosen on the last 20% of the training rows,
   purged; trees also early-stop there.
4. Preprocessing and the model refit on outer-training rows and predict the test block.

Test-block predictions go to ``data/derived/oof/<model>_h<h>.parquet``. The frozen holdout cannot be
read: the features come from research.build_features, which uses the guarded loaders.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from research import evaluate as E
from research import features as F
from research import artifacts as A
from research.build_features import BASIC_PREFIX, DERIVED
from research.models import TREE_GRIDS, Ridge, Tree
from research.selection import Screen
from research.validation import inner_split, walk_forward

ALPHAS = (0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
N_BLOCKS = 6
MODELS = ["zero", "ridge_basic", "ridge_ref", "spline_lean1", "ridge_full", "lgbm", "xgb", "cat"]
# Stage 4, research/residual.py, reported here when present: res_* on basic ridge, resref_* on ridge_ref
RESIDUAL = ["res_lgbm", "res_xgb", "res_cat", "resref_lgbm", "resref_xgb", "resref_cat"]
REF_EXTRA = ["qi_bybit_perp"]
BENT = ["qi_spot", "qi_perp", "ofi_spot_5s", "basis_dev"]  # spline_lean1's bent inputs
KNOT_Q = 0.8
ANCHOR = {"res_": "ridge_basic", "resref_": "ridge_ref"}
OOF = DERIVED / "oof"
REPORT = DERIVED.parents[1] / "reports" / "stage3_tabular"  # also holds Stage 4 once res_* exist


def latest_features() -> Path:
    fs = sorted(DERIVED.glob("features_*.parquet"), key=lambda p: p.stat().st_mtime)
    if not fs:
        raise FileNotFoundError("run python -m research.build_features first")
    return fs[-1]


def load(h: int, path: Path | None = None):
    if h not in (5, 30):
        raise ValueError("h must be 5 or 30 seconds")
    df = A.read_frame(path or latest_features(), "features")
    df = df[df[f"usable{h}"]]
    from research import data as D
    if len(df) and (df.index[-1] + h) * 1_000_000 >= D._to_us(D.holdout_start()):
        raise ValueError("usable labels reach the frozen holdout")
    return arrays(df, h)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Broad-set columns present in a feature frame, in catalogue order (no 10-level book unless built with it)."""
    return [c for c in F.FULL_FEATURES if c in df]


def arrays(df: pd.DataFrame, h: int):
    """(t, y, broad features, basic features) of the rows of ``df``; research.final uses it on holdout rows too."""
    basic = [BASIC_PREFIX + c for c in F.FEATURES]
    return df.index.to_numpy(), df[f"y{h}"].to_numpy(), df[feature_columns(df)], df[basic].to_numpy(float)


def ref_matrix(Xbasic: np.ndarray, Xfull: pd.DataFrame) -> np.ndarray:
    """Inputs of the reference ridge: the 10 basic features, then REF_EXTRA."""
    return np.column_stack([Xbasic, Xfull[REF_EXTRA].to_numpy(float)])


def bends(X_fit: np.ndarray, X: np.ndarray) -> np.ndarray:
    """spline_lean1 inputs: X (the ridge_ref matrix), then sign(x) * max(|x| - k, 0) for each BENT column.

    k is the KNOT_Q quantile of |x| in ``X_fit`` only, so knots never see the rows being predicted. The
    bends are odd functions: mirrored inputs give mirrored outputs.
    """
    cols = [X]
    for c in BENT:
        j = F.FEATURES.index(c)
        k = np.quantile(np.abs(X_fit[:, j]), KNOT_Q)
        cols.append((np.sign(X[:, j]) * np.maximum(np.abs(X[:, j]) - k, 0))[:, None])
    return np.column_stack(cols)


def split_res(m: str) -> tuple[str, str] | None:
    """('resref_', 'lgbm') for 'resref_lgbm'; None for a model that is not a residual model."""
    for pre in sorted(ANCHOR, key=len, reverse=True):
        if m.startswith(pre):
            return pre, m[len(pre):]
    return None


def choose_alpha(X, y, t, h, *, inner=None):
    fit, val = inner_split(t, h)
    Xfit, Xval = (X[fit], X[val]) if inner is None else inner
    scores = {a: E.r2_zero(y[val], Ridge(a).fit(Xfit, y[fit]).predict(Xval)) for a in ALPHAS}
    if not all(np.isfinite(s) for s in scores.values()):
        raise ValueError("inner validation has no return variation; cannot choose alpha")
    return max(scores, key=scores.get), scores


def fit_ridge(X, y, t, h, Xte, *, inner=None):
    alpha, scores = choose_alpha(X, y, t, h, inner=inner)
    m = Ridge(alpha).fit(X, y)
    return m.predict(Xte), {"alpha": alpha, "inner_r2": scores, "coef": m.coef_.tolist()}


def fit_tree(lib, X, y, t, h, Xte, *, inner=None):
    fit, val = inner_split(t, h)
    Xfit, Xval = (X[fit], X[val]) if inner is None else inner
    tried = []
    for p in TREE_GRIDS[lib]:
        t0 = time.time()
        m = Tree(lib, p).fit(Xfit, y[fit], Xval, y[val])
        tried.append({"params": p, "rounds": m.best_rounds_, "inner_r2": E.r2_zero(y[val], m.predict(Xval)),
                      "fit_s": round(time.time() - t0, 1)})
    best = max(tried, key=lambda r: r["inner_r2"])
    t0 = time.time()
    m = Tree(lib, best["params"])
    m.best_rounds_ = best["rounds"]
    m.refit(X, y)
    refit_s = time.time() - t0
    t0 = time.time()
    pred = m.predict(Xte)
    lat = (time.time() - t0) / max(len(Xte), 1)
    imp = None
    if lib == "lgbm":
        imp = m.model_.feature_importance("gain").tolist()
    elif lib == "xgb":
        sc = m.model_.get_score(importance_type="gain")
        imp = [sc.get(f"f{i}", 0.0) for i in range(X.shape[1])]
    elif lib == "cat":
        imp = m.model_.get_feature_importance().tolist()
    return pred, {"best": best, "tried": tried, "refit_s": round(refit_s, 1), "latency_us_per_row": lat * 1e6,
                  "importance": imp}


def fit_fold(model: str, h: int, t, y, Xfull: pd.DataFrame, Xbasic, tr, te) -> tuple[np.ndarray, dict]:
    """Tune on the training rows ``tr`` only (purged inner split), refit on them, predict rows ``te``.

    The walk-forward folds and the final holdout evaluation (research.final) both call this, so the
    frozen model is fitted exactly as it was in every development fold.
    """
    meta = {"n_train": int(tr.sum()), "n_test": int(te.sum())}
    if model == "zero":
        pred = np.zeros(te.sum())
    elif model == "ridge_basic":
        pred, m = fit_ridge(Xbasic[tr], y[tr], t[tr], h, Xbasic[te])
        meta.update(m, features=F.FEATURES)
    elif model == "ridge_ref":
        Xr = ref_matrix(Xbasic, Xfull)
        pred, m = fit_ridge(Xr[tr], y[tr], t[tr], h, Xr[te])
        meta.update(m, features=F.FEATURES + REF_EXTRA)
    elif model == "spline_lean1":
        Xr = ref_matrix(Xbasic, Xfull)
        Xt = Xr[tr]
        fit, val = inner_split(t[tr], h)
        inner = (bends(Xt[fit], Xt[fit]), bends(Xt[fit], Xt[val]))  # tuning: knots from inner-fit rows
        pred, m = fit_ridge(bends(Xt, Xt), y[tr], t[tr], h, bends(Xt, Xr[te]), inner=inner)
        knots = {c: float(np.quantile(np.abs(Xt[:, F.FEATURES.index(c)]), KNOT_Q)) for c in BENT}
        meta.update(m, features=F.FEATURES + REF_EXTRA + [f"bend_{c}" for c in BENT], knots=knots)
    else:
        cols = list(Xfull.columns)
        fit, val = inner_split(t[tr], h)
        Xraw = Xfull.loc[tr]
        inner_scr = Screen(cols).fit(Xraw.iloc[fit])
        inner = (inner_scr.transform(Xraw.iloc[fit]).to_numpy(np.float32),
                 inner_scr.transform(Xraw.iloc[val]).to_numpy(np.float32))
        scr = Screen(cols).fit(Xfull[tr])
        Xtr = scr.transform(Xfull[tr]).to_numpy(np.float32)
        Xte = scr.transform(Xfull[te]).to_numpy(np.float32)
        meta.update(features=scr.kept, dropped=scr.dropped,
                    pca_explained=scr.pca.explained_.tolist() if scr.pca is not None else None)
        if model == "ridge_full":
            pred, m = fit_ridge(Xtr.astype(float), y[tr], t[tr], h, Xte.astype(float), inner=inner)
        else:
            pred, m = fit_tree(model, Xtr, y[tr], t[tr], h, Xte, inner=inner)
        meta.update(m)
    return pred, meta


def run(model: str, h: int, path: Path | None = None) -> None:
    path = path or latest_features()
    t, y, Xfull, Xbasic = load(h, path)
    folds = walk_forward(t, h, N_BLOCKS)
    rows, info = [], []
    for fo in folds:
        tr, te = fo.train, fo.test
        t0 = time.time()
        pred, m = fit_fold(model, h, t, y, Xfull, Xbasic, tr, te)
        meta = {"fold": fo.k, **m}
        meta["fold_s"] = round(time.time() - t0, 1)
        info.append(meta)
        rows.append(pd.DataFrame({"t": t[te], "fold": fo.k, "y": y[te], "yhat": pred}))
        print(f"{model} h={h} fold {fo.k}: {E.summary(y[te], pred, h)['r2_zero']:+.5f} R2_zero "
              f"({meta['fold_s']} s)", flush=True)
    OOF.mkdir(parents=True, exist_ok=True)
    A.write_frame(OOF / f"{model}_h{h}.parquet", pd.concat(rows), "oof",
                  input_id=A.metadata(path, "features")["id"], model=model, horizon=h, fold_info=info)
    (OOF / f"{model}_h{h}.json").write_text(json.dumps(info, default=str))


def _f(x, nd=4):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{nd}f}"


def report() -> None:
    input_id = A.metadata(latest_features(), "features")["id"]
    out = ["# Stage 3: tabular models (development data, purged walk-forward)", "",
           f"Generated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by `python -m research.tabular report`. "
           f"Features: `{latest_features().name}`. The frozen holdout was not read.", ""]
    summary = {}
    for h in (5, 30):
        have = [m for m in MODELS + RESIDUAL if (OOF / f"{m}_h{h}.parquet").exists()]
        if not have:
            continue
        P = {m: A.read_frame(OOF / f"{m}_h{h}.parquet", "oof", input_id=input_id, horizon=h) for m in have}
        J = {m: A.metadata(OOF / f"{m}_h{h}.parquet", "oof")["fold_info"] for m in have}
        base = A.align_predictions(P)
        y, folds = base["y"].to_numpy(), base["fold"].to_numpy()
        th = E.HEADLINE_THETA[h]
        out += [f"## h = {h} s", "", f"{len(y):,} out-of-sample rows (folds 1–{N_BLOCKS - 1}), identical "
                "timestamps for every model.", "",
                f"| model | R²_zero | IC | rank IC | dir. acc. \\|y\\| > {th:g} bp | RMSE bp | MAE bp | "
                "folds with R²_zero > 0 |", "|---|---|---|---|---|---|---|---|"]
        summary[h] = {}
        for m in have:
            yh = P[m]["yhat"].to_numpy()
            s = E.summary(y, yh, h)
            s["mae_bp"] = float(np.mean(np.abs(y - yh)))
            fr = [E.r2_zero(y[folds == k], yh[folds == k]) for k in np.unique(folds)]
            s["r2_by_fold"] = fr
            summary[h][m] = s
            out.append(f"| {m} | {_f(s['r2_zero'], 5)} | {_f(s['ic'])} | {_f(s['rank_ic'])} | "
                       f"{s[f'dir_acc_{th:g}bp']:.3f} | {s['rmse_bp']:.4f} | {s['mae_bp']:.4f} | "
                       f"{sum(r > 0 for r in fr)}/{len(fr)} |")
        out += ["", "R²_zero by fold:", "", "| model | " + " | ".join(f"fold {k}" for k in np.unique(folds)) + " |",
                "|---|" + "---|" * len(np.unique(folds))]
        out += [f"| {m} | " + " | ".join(_f(r, 5) for r in summary[h][m]["r2_by_fold"]) + " |" for m in have]
        out += ["", "Paired comparisons (squared-error gain, positive = the model is better; the test fixed in "
                "DECISIONS.md entry 1: gain > 0 in at least 4 of 5 folds and the 5-minute block-bootstrap 95% "
                "interval above zero):", "",
                "| model | vs | ΔR²_zero | mean gain (bp²) | 95% CI | folds > 0 | improves? |",
                "|---|---|---|---|---|---|---|"]
        for ref in ("ridge_basic", "ridge_ref", "ridge_full"):
            if ref not in P:
                continue
            for m in have:
                if m in ("zero", ref) or (ref != "ridge_basic" and m == "ridge_basic") or \
                        (ref == "ridge_full" and m == "ridge_ref") or (ref == "ridge_ref" and m.startswith("res_")):
                    continue
                c = E.improvement(y, P[ref]["yhat"], P[m]["yhat"], folds, t=base["t"].to_numpy())
                summary[h][m][f"vs_{ref}"] = c
                out.append(f"| {m} | {ref} | {_f(c['r2_gain'], 5)} | {c['mean_gain']:+.5f} | "
                           f"[{c['ci_lo']:+.5f}, {c['ci_hi']:+.5f}] | {c['folds_positive']}/5 | "
                           f"{'yes' if c['improves'] else 'no'} |")
        for m in have:  # each residual model against its own standalone tree
            sr = split_res(m)
            if sr and sr[1] in P:
                c = E.improvement(y, P[sr[1]]["yhat"], P[m]["yhat"], folds, t=base["t"].to_numpy())
                summary[h][m][f"vs_{sr[1]}"] = c
                out.append(f"| {m} | {sr[1]} | {_f(c['r2_gain'], 5)} | {c['mean_gain']:+.5f} | "
                           f"[{c['ci_lo']:+.5f}, {c['ci_hi']:+.5f}] | {c['folds_positive']}/5 | "
                           f"{'yes' if c['improves'] else 'no'} |")
        res = [m for m in have if split_res(m)]
        if res:
            for m in res:
                anchor = ANCHOR[split_res(m)[0]]
                if anchor in P:
                    if not np.allclose(P[m]["ridge"], P[anchor]["yhat"]):
                        raise ValueError(f"{m}: ridge part differs from {anchor}")
            out += ["", "Stage 4, ridge + gamma × residual tree. gamma chosen on the inner validation block "
                    "(least-squares gamma in brackets); test R²_zero of the tree on ridge's test errors; "
                    "test R²_zero with gamma forced to 1:", "",
                    "| model | " + " | ".join(f"fold {k}" for k in np.unique(folds)) + " |",
                    "|---|" + "---|" * len(np.unique(folds))]
            for m in res:
                out.append(f"| {m} gamma | " + " | ".join(f"{fo['gamma']:g} ({fo['gamma_ls']:+.2f})"
                                                       for fo in J[m]) + " |")
                out.append(f"| {m} rounds | " + " | ".join(str(fo["best"]["rounds"]) for fo in J[m]) + " |")
                out.append(f"| {m} tree on errors | " + " | ".join(_f(fo["test_r2_tree_alone_on_resid"], 5)
                                                               for fo in J[m]) + " |")
                out.append(f"| {m} gamma = 1 | " + " | ".join(_f(fo["test_r2_gamma1"], 5) for fo in J[m]) + " |")
            for pre, anchor in ANCHOR.items():
                first = next((m for m in res if m.startswith(pre) and split_res(m)[0] == pre), None)
                if first:
                    out += ["", f"{anchor} R²_zero on the training rows, out-of-fold (purged 5-fold) vs in-sample, "
                            "by fold: " + "; ".join(f"{a:+.4f} / {b:+.4f}" for a, b in
                                                   (f["oof_vs_insample_ridge_r2"] for f in J[first])) + "."]
        out += ["", "Model details by fold:", ""]
        for m in have:
            for fo in J[m]:
                d = f"* {m}, fold {fo['fold']}: train {fo['n_train']:,}, test {fo['n_test']:,}"
                if "alpha" in fo:
                    d += f", alpha {fo['alpha']:g}"
                if "best" in fo and "refit_s" in fo:
                    d += (f", chosen {fo['best']['params']}, {fo['best']['rounds']} rounds, refit "
                          f"{fo['refit_s']} s, {fo['latency_us_per_row']:.2f} µs/row")
                elif "best" in fo:
                    d += f", chosen {fo['best']['params']}, {fo['best']['rounds']} rounds, gamma {fo['gamma']:g}"
                if "features" in fo and m != "ridge_basic":
                    d += f", {len(fo['features'])} features after screening"
                out.append(d + f" ({fo['fold_s']} s)")
        out.append("")
        if "ridge_full" in J:
            j = J["ridge_full"]
            dropped = {}
            for fo in j:
                for k, v in fo["dropped"].items():
                    dropped.setdefault(k, []).append(v)
            out += ["Screening (fitted per fold on training rows; dropped features with the reason in the first fold "
                    "that dropped them):", ""]
            out += [f"* {k}: {v[0]} (dropped in {len(v)}/5 folds)" for k, v in sorted(dropped.items())]
            if j[0].get("pca_explained"):
                out += ["", "Multilevel-OFI PCA explained variance (PC1, PC2), by fold: "
                        + "; ".join(f"{fo['pca_explained'][0]:.2f}, {fo['pca_explained'][1]:.2f}" for fo in j), ""]
            feats = j[-1]["features"]
            co = np.array([fo["coef"] for fo in j if fo["features"] == feats])
            if len(co) >= 2:
                sign_stable = (np.sign(co) == np.sign(co[-1])).all(axis=0)
                out += [f"Enhanced-ridge coefficients with the same sign in every fold that kept the same features "
                        f"({len(co)} folds): {int(sign_stable.sum())} of {len(feats)}.", ""]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.with_suffix(".md").write_text("\n".join(out) + "\n")
    REPORT.with_suffix(".json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"wrote {REPORT.with_suffix('.md')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", default="all", choices=MODELS + ["all"])
    r.add_argument("--h", type=int, nargs="*", default=[5, 30])
    sub.add_parser("report")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        for model in (MODELS if a.model == "all" else [a.model]):
            for h in a.h:
                run(model, h)
    else:
        report()


if __name__ == "__main__":
    main()
