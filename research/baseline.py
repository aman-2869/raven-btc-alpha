"""Ridge benchmark on the pre-holdout data: build grid -> labels -> features -> walk-forward -> report.

    python -m research.baseline                      # all development data available now
    python -m research.baseline --end "2026-12-02 12:00"

Writes ``reports/baseline_ridge.md`` and ``reports/baseline_ridge.json``. The grid
is cached under ``data/derived/``. The frozen holdout is refused by the loaders
(research/data.py), so this script cannot read it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from research import data as D
from research import evaluate as E
from research import features as F
from research import grid as G
from research import labels as L
from research.models import Ridge
from research.validation import inner_split, walk_forward

ROOT = D.ROOT
ALPHAS = (0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
N_BLOCKS = 6


def choose_alpha(X: np.ndarray, y: np.ndarray, t: np.ndarray, h: int) -> tuple[float, dict]:
    fit, val = inner_split(t, h)
    scores = {a: E.r2_zero(y[val], Ridge(a).fit(X[fit], y[fit]).predict(X[val])) for a in ALPHAS}
    return max(scores, key=scores.get), scores


def run_horizon(grid: pd.DataFrame, feats: pd.DataFrame, h: int) -> dict:
    y_all = L.labels(grid, h)
    ok = L.usable(grid, h, F.LOOKBACK).to_numpy() & y_all.notna().to_numpy() & feats.notna().all(axis=1).to_numpy()
    t = grid.index.to_numpy()[ok]
    X = feats.to_numpy()[ok]
    y = y_all.to_numpy()[ok]
    folds = walk_forward(t, h, N_BLOCKS)
    rows, coefs, preds, uni = [], [], [], []
    for fo in folds:
        alpha, scores = choose_alpha(X[fo.train], y[fo.train], t[fo.train], h)
        m = Ridge(alpha).fit(X[fo.train], y[fo.train])
        yhat = m.predict(X[fo.test])
        r = {"fold": fo.k, "test_from": str(pd.Timestamp(fo.test_start, unit="s", tz="UTC")),
             "test_to": str(pd.Timestamp(fo.test_end, unit="s", tz="UTC")), "n_train": int(fo.train.sum()),
             "alpha": alpha, "inner_r2": scores, **E.summary(y[fo.test], yhat, h)}
        rows.append(r)
        coefs.append(dict(zip(F.FEATURES, m.coef_.round(5).tolist())))
        preds.append(pd.DataFrame({"t": t[fo.test], "y": y[fo.test], "yhat": yhat}))
        uni.append({f: E.ic(y[fo.test], X[fo.test][:, j]) for j, f in enumerate(F.FEATURES)})
    p = pd.concat(preds)
    final = Ridge(choose_alpha(X, y, t, h)[0]).fit(X, y)  # the retained baseline, fitted on all development rows
    return {
        "h": h,
        "rows_on_grid": int(len(grid)),
        "label_defined": int(y_all.notna().sum()),
        "usable": int(ok.sum()),
        "label_std_bp": float(np.std(y)),
        "label_zero_share": float(np.mean(y == 0)),
        "pooled_oos": E.summary(p["y"].to_numpy(), p["yhat"].to_numpy(), h),
        "folds": rows,
        "coef_by_fold": coefs,
        "univariate_ic_by_fold": uni,
        "final_model": {"alpha": final.alpha, "coef": dict(zip(F.FEATURES, final.coef_.tolist())),
                        "winsor_lo": final.lo_.tolist(), "winsor_hi": final.hi_.tolist(),
                        "mean": final.mean_.tolist(), "std": final.std_.tolist()},
    }


def _f(x, nd=4):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def report(meta: dict, results: list[dict]) -> str:
    out = ["# Ridge benchmark (pre-holdout development data)", "",
           f"Generated {meta['generated']} by `python -m research.baseline`. Exploratory benchmark; "
           "the frozen holdout was not read.", "",
           "## Data", "",
           f"* Window: {meta['start']} to {meta['end']} (grid seconds on receive time, `ts_local`).",
           f"* Grid seconds: {meta['grid_seconds']:,}. Seconds with at least one stale stream "
           f"(no message for more than {G.STALE_S:g} s): {meta['invalid_seconds']:,} "
           f"({meta['invalid_share']:.1%}).",
           "* Stale seconds by stream: " + ", ".join(f"{k} {v:,}" for k, v in meta["stale_by_stream"].items()) + ".",
           f"* A row is used only if all four streams are fresh from t - {F.LOOKBACK} s to t + h.", ""]
    for r in results:
        h = r["h"]
        po = r["pooled_oos"]
        th = E.HEADLINE_THETA[h]
        out += [f"## h = {h} s", "",
                f"Labels defined on {r['label_defined']:,} of {r['rows_on_grid']:,} grid seconds; "
                f"usable rows after the gap rule: {r['usable']:,} (dropped {r['rows_on_grid'] - r['usable']:,}). "
                f"Label std {r['label_std_bp']:.3f} bp; exactly zero {r['label_zero_share']:.1%}.", "",
                f"**Pooled out-of-sample (folds 1–{N_BLOCKS - 1}, {po['n']:,} rows):** "
                f"R²_zero {_f(po['r2_zero'], 5)}, IC {_f(po['ic'])}, rank IC {_f(po['rank_ic'])}, "
                f"directional accuracy |y| > {th:g} bp {_f(po[f'dir_acc_{th:g}bp'], 3)} "
                f"(n = {po[f'n_abs_y_gt_{th:g}bp']:,}), RMSE {po['rmse_bp']:.4f} bp vs {po['rmse_zero_bp']:.4f} bp "
                "for the zero forecast.", "",
                "| fold | test from (UTC) | n train | n test | alpha | R²_zero | IC | rank IC | "
                + " | ".join(f"dir acc >{x:g} bp" for x in E.THETAS[h]) + " | RMSE bp |",
                "|---|---|---|---|---|---|---|---|" + "---|" * len(E.THETAS[h]) + "---|"]
        for fo in r["folds"]:
            out.append(f"| {fo['fold']} | {fo['test_from'][:16]} | {fo['n_train']:,} | {fo['n']:,} | {fo['alpha']:g} | "
                       f"{_f(fo['r2_zero'], 5)} | {_f(fo['ic'])} | {_f(fo['rank_ic'])} | "
                       + " | ".join(f"{_f(fo[f'dir_acc_{x:g}bp'], 3)}" for x in E.THETAS[h])
                       + f" | {fo['rmse_bp']:.4f} |")
        out += ["", f"Direction-accuracy sample sizes (pooled): "
                + ", ".join(f"|y| > {x:g} bp: {po[f'n_abs_y_gt_{x:g}bp']:,}" for x in E.THETAS[h]), "",
                "Standardised coefficients by fold (bp per standard deviation of the feature), and each feature's "
                "own out-of-sample IC by fold:", "",
                "| feature | " + " | ".join(f"coef f{fo['fold']}" for fo in r["folds"]) + " | "
                + " | ".join(f"IC f{fo['fold']}" for fo in r["folds"]) + " |",
                "|---|" + "---|" * (2 * len(r["folds"]))]
        for f in F.FEATURES:
            out.append(f"| {f} | " + " | ".join(f"{c[f]:+.4f}" for c in r["coef_by_fold"]) + " | "
                       + " | ".join(_f(u[f], 3) for u in r["univariate_ic_by_fold"]) + " |")
        out.append("")
    out += ["## Method", "",
            "* Features: research/features.py (10 causal features from the best bid/ask and trades of spot and perp).",
            "* Model: ridge without intercept on winsorised, standardised features; everything fitted on training "
            "rows only (research/models.py).",
            f"* Validation: {N_BLOCKS} equal-time blocks, expanding-window walk-forward, training labels purged so "
            "that t + h is before the test block (research/validation.py). Alpha chosen per fold on the last 20% "
            f"of the training data from {list(ALPHAS)}.",
            "* Overlapping labels make neighbouring rows dependent: the effective sample size is roughly n / h, "
            "and fold-to-fold variation is a better guide to uncertainty than any single number.", ""]
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=None, help="UTC start (default: capture start)")
    ap.add_argument("--end", default=None, help="UTC end (default: now, clipped at the earliest holdout start)")
    ap.add_argument("--out", default=str(ROOT / "reports" / "baseline_ridge"))
    args = ap.parse_args(argv)
    t0 = time.time()
    grid = G.build_grid(args.start, args.end, cache_dir=ROOT / "data" / "derived")
    print(f"grid: {len(grid):,} seconds in {time.time() - t0:.0f} s", flush=True)
    feats = F.build(grid)
    stale = {n: int(grid[f"{n}_stale"].sum()) for n in ("spot", "spot_trade", "perp", "perp_trade")}
    tt = G.time_index(grid)
    meta = {"generated": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"),
            "start": str(tt[0]), "end": str(tt[-1]), "grid_seconds": int(len(grid)),
            "invalid_seconds": int((~grid["valid"]).sum()), "invalid_share": float((~grid["valid"]).mean()),
            "stale_by_stream": stale, "holdout_start_bound": str(D.holdout_start()),
            "features": F.FEATURES, "alphas": list(ALPHAS), "n_blocks": N_BLOCKS}
    results = []
    for h in L.HORIZONS:
        results.append(run_horizon(grid, feats, h))
        print(f"h={h}: pooled OOS {results[-1]['pooled_oos']}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(report(meta, results))
    out.with_suffix(".json").write_text(json.dumps({"meta": meta, "results": results}, indent=1, default=str))
    print(f"wrote {out.with_suffix('.md')} and .json in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
