"""H1 mechanism check: does the Stage 4 residual LightGBM (h = 5) owe its gain to the depth features?

    python -m research.attribution --h 5                 # residual LightGBM on basic ridge -> reports/h1_attribution_h5.md
    python -m research.attribution --h 30
    python -m research.attribution --model resref_lgbm   # on the reference ridge -> reports/h1_attribution_resref_h5.md

These are exploratory model diagnostics, not causal identification or a test
that proves a mechanism absent. The depth group was specified after earlier
Stage 4 outcomes; those outcomes were superseded by the correctness audit.
Permutation shuffling can break feature relationships and time dependence.

The depth group (H1: "the liquidity available to absorb" order flow). Entry 1 did not list it, so it
was written down here on 2 Dec after the Stage 4 results but before any importance was computed: every
feature that measures resting liquidity or divides flow by it.

* best-level depth and its changes: logd1_*, dlogd1_*_5s, logd1_std_spot_30s;
* depth-normalised flow (the protected H1 variables): ofi_depth_spot_5s, aggr_depth_spot_5s,
  pflow_sdepth_5s;
* the 10-level book: every F5_depth feature (absent from the final, best bid/ask experiment of 4 Dec,
  where the group is the eight best-level columns above).

Queue imbalance (qi_*) is *not* in the group: it is a ratio of the two sides, not an amount of
liquidity, and it is already in basic ridge. Liquidity *flows* (F4: depletion, replenishment,
cancellation) are reported as their own family, not counted as depth.

Per outer fold, reusing the Stage 4 choices (hyperparameters, rounds, gamma) from the versioned residual prediction artifact:

1. Rebuild the out-of-fold ridge errors and the screened features, refit the tree, and check its test
   predictions against the stored ones.
2. Grouped permutation importance on the test block: shuffle the rows of all columns in a group
   together (REPEATS times), recompute ridge + gamma × tree, and take the per-row increase in squared
   error. "Above zero" uses the entry-1 rule: positive in at least 4 of 5 folds and a 5-minute
   block-bootstrap 95% interval above zero. Done for the depth group and for each catalogue family.
3. TreeSHAP (LightGBM pred_contrib) on the test block: mean |SHAP| share by group, descriptive.
4. Ablations: refit the residual tree without the depth group, and with the depth group only. The
   hyperparameters stay those chosen in Stage 4; rounds (early stopping) and gamma are re-chosen on the
   inner validation block, as in Stage 4.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from research import evaluate as E
from research import features as F
from research.build_features import DERIVED
from research.models import Tree
from research.residual import prepare_fold, select_residual
from research.tabular import N_BLOCKS, OOF, load, ref_matrix
from research.validation import walk_forward
from research import artifacts as A
from research.tabular import latest_features

REPEATS = 5
DEPTH = (["logd1_spot", "logd1_perp", "dlogd1_spot_5s", "dlogd1_perp_5s", "logd1_std_spot_30s",
          "ofi_depth_spot_5s", "aggr_depth_spot_5s", "pflow_sdepth_5s"]
         + [c for c, f in F.FAMILY.items() if f == "F5_depth"])
REPORT = DERIVED.parents[1] / "reports" / "h1_attribution"


def family(col: str) -> str:
    return "F2_mlofi" if col.startswith("mlofi_pc") else F.FAMILY[col]


def fit_resid(prepared, y, params):
    """Retune stopping and gamma on the independent inner block, then refit."""
    best, _ = select_residual("lgbm", [params], prepared, y)
    model = Tree("lgbm", params)
    model.best_rounds_ = best['rounds']
    model.refit(prepared['Xtrain'], prepared['res'][prepared['valid']])
    return model, best['gamma'], best['rounds']


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="res_lgbm", choices=["res_lgbm", "resref_lgbm"])
    ap.add_argument("--h", type=int, default=5, choices=[5, 30])
    args = ap.parse_args(argv)
    model, H = args.model, args.h
    report = REPORT.with_name(REPORT.name + ("" if model == "res_lgbm" else "_resref") + f"_h{H}")
    path = latest_features()
    t, y, Xfull, Xbasic = load(H, path)
    if model == "resref_lgbm":
        Xbasic = ref_matrix(Xbasic, Xfull)  # the anchor ridge's inputs
    J = A.metadata(OOF / f"{model}_h{H}.parquet", "oof")["fold_info"]
    P = A.read_frame(OOF / f"{model}_h{H}.parquet", "oof",
                     input_id=A.metadata(path, "features")["id"], horizon=H)
    rows, meta = [], []
    for fo, jf in zip(walk_forward(t, H, N_BLOCKS), J):
        if fo.k != jf["fold"]:
            raise ValueError("stored attribution folds do not match the current experiment")
        tr, te = fo.train, fo.test
        ttr, ytr = t[tr], y[tr]
        ridge_te = P.loc[P.fold == fo.k, "ridge"].to_numpy()
        prepared = prepare_fold(Xbasic[tr], Xfull.loc[tr], ytr, ttr, H)
        scr = prepared['screen']
        if scr.kept != jf['features']:
            raise ValueError("attribution feature selection differs from residual fit; rerun Stage 4")
        cols = scr.kept
        Xtr = prepared['Xtrain']
        Xte = scr.transform(Xfull.loc[te]).to_numpy(np.float32)
        params, gamma = jf["best"]["params"], jf["gamma"]

        m = Tree("lgbm", params)
        m.best_rounds_ = jf["best"]["rounds"]
        m.refit(Xtr, prepared["res"][prepared["valid"]])
        tree_te = m.predict(Xte)
        stored = P.loc[P.fold == fo.k, "tree"].to_numpy()
        max_diff = float(np.max(np.abs(tree_te - stored)))
        if not np.allclose(tree_te, stored, rtol=1e-6, atol=1e-8):
            raise ValueError("attribution refit does not reproduce stored residual predictions")
        yte = y[te]
        base_pred = ridge_te + gamma * tree_te
        d = {"t": t[te], "fold": fo.k, "y": yte, "full": base_pred, "ridge": ridge_te}

        groups = {"depth (H1)": [c for c in cols if c in DEPTH]}
        for c in cols:
            groups.setdefault(family(c), []).append(c)
        rng = np.random.default_rng(fo.k)
        for g, gc in groups.items():
            idx = [cols.index(c) for c in gc]
            loss = np.zeros(len(yte))
            for _ in range(REPEATS):
                Xp = Xte.copy()
                Xp[:, idx] = Xte[rng.permutation(len(yte))][:, idx]
                loss += (yte - (ridge_te + gamma * m.predict(Xp))) ** 2
            d[f"perm::{g}"] = loss / REPEATS  # mean squared error with the group shuffled

        shap = m.model_.predict(Xte, pred_contrib=True)[:, :-1]
        a = np.abs(shap).mean(axis=0)
        shares = a / a.sum() if a.sum() > 0 else np.zeros_like(a)
        shap_share = {g: float(shares[[cols.index(c) for c in gc]].sum()) for g, gc in groups.items()}
        top = sorted(zip(cols, shares), key=lambda p: -p[1])[:15]

        abl = {}
        for name, keep in {"no depth": [c for c in Xfull.columns if c not in DEPTH],
                           "depth only": [c for c in Xfull.columns if c in DEPTH]}.items():
            ab = prepare_fold(Xbasic[tr], Xfull.loc[tr], ytr, ttr, H, features=keep)
            ma, ga, ra = fit_resid(ab, ytr, params)
            xa = ab['screen'].transform(Xfull.loc[te]).to_numpy(np.float32)
            d[f"abl::{name}"] = ridge_te + ga * ma.predict(xa)
            abl[name] = {"gamma": ga, "rounds": ra, "n_features": len(ab['screen'].kept)}
        rows.append(pd.DataFrame(d))
        meta.append({"fold": fo.k, "max_abs_diff_vs_stage4": max_diff, "groups": groups, "shap_share": shap_share,
                     "top_shap": [(c, float(s)) for c, s in top], "ablations": abl})
        print(f"fold {fo.k}: refit diff {max_diff:.2e}; depth SHAP share {shap_share['depth (H1)']:.2f}; "
              f"ablations {abl}", flush=True)

    D = pd.concat(rows)
    y, folds, full = D["y"].to_numpy(), D["fold"].to_numpy(), D["full"].to_numpy()
    anchor_name = "basic ridge" if model == "res_lgbm" else "the reference ridge (basic + Bybit perp QI)"
    out = [f"# H1 mechanism check: attribution of the residual LightGBM on {anchor_name} (h = {H} s, `{model}`)", "",
           f"Generated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by `python -m research.attribution`. "
           "Development data only; the frozen holdout was not read.", "",
           "Depth group (fixed before computing, see the module docstring), columns present in this build: "
           + ", ".join(f"`{c}`" for c in DEPTH if c in Xfull) + ".", "",
           "Refit check, largest |difference| from the stored Stage 4 tree predictions, by fold: "
           + ", ".join(f"{m_['max_abs_diff_vs_stage4']:.1e}" for m_ in meta) + ".", "",
           "## Grouped permutation importance (test blocks)", "",
           f"Increase in squared error when a group's columns are shuffled together ({REPEATS} shuffles). "
           "Above zero = positive in at least 4 of 5 folds and the 95% interval above zero (entry 1 rule). "
           f"As a share of the residual model's gain over {anchor_name}.", "",
           "| group | features (last fold) | ΔR²_zero lost | share of the residual gain | 95% CI (bp²) | "
           "folds > 0 | above zero? | mean \\|SHAP\\| share |",
           "|---|---|---|---|---|---|---|---|"]
    gain_total = float(np.sum((y - D["ridge"]) ** 2 - (y - full) ** 2))
    summary = {"perm": {}, "ablation": {}}
    perm_cols = [c for c in D.columns if c.startswith("perm::")]
    for c in sorted(perm_cols, key=lambda c: -(D[c] - (y - full) ** 2).mean()):
        g = c[6:]
        dl = D[c].to_numpy() - (y - full) ** 2
        mm, lo, hi = E.segment_block_bootstrap(dl, D["t"].to_numpy(), folds)
        byf = {int(k): float(dl[folds == k].mean()) for k in np.unique(folds)}
        pos = sum(v > 0 for v in byf.values())
        above = pos >= 4 and lo > 0
        sh = np.mean([m_["shap_share"].get(g, 0.0) for m_ in meta])
        summary["perm"][g] = {"mean": mm, "ci": [lo, hi], "by_fold": byf, "above_zero": above, "shap_share": sh,
                              "share_of_gain": float(dl.sum() / gain_total)}
        out.append(f"| {g} | {len(meta[-1]['groups'].get(g, []))} | {dl.sum() / np.sum(y ** 2):+.5f} | "
                   f"{dl.sum() / gain_total:+.0%} | [{lo:+.5f}, {hi:+.5f}] | {pos}/5 | {'yes' if above else 'no'} | "
                   f"{sh:.2f} |")
    out += ["", "## Ablations (residual LightGBM refitted on a subset; Stage 4 hyperparameters, rounds and gamma "
            "re-chosen on the inner block)", "",
            "| model | R²_zero | vs | ΔR²_zero | 95% CI (bp²) | folds > 0 | improves? |", "|---|---|---|---|---|---|---|"]
    out.append(f"| {anchor_name} | {E.r2_zero(y, D['ridge']):+.5f} | | | | | |")
    out.append(f"| residual LightGBM, all features (Stage 4) | {E.r2_zero(y, full):+.5f} | | | | | |")
    for name in ("no depth", "depth only"):
        p = D[f"abl::{name}"].to_numpy()
        summary["ablation"][name] = {"r2_zero": E.r2_zero(y, p)}
        for ref_name, ref in ((anchor_name, D["ridge"].to_numpy()), ("all features", full)):
            c = E.improvement(y, ref, p, folds, t=D["t"].to_numpy())
            summary["ablation"][name][f"vs {ref_name}"] = c
            out.append(f"| residual LightGBM, {name} | {E.r2_zero(y, p):+.5f} | {ref_name} | {c['r2_gain']:+.5f} | "
                       f"[{c['ci_lo']:+.5f}, {c['ci_hi']:+.5f}] | {c['folds_positive']}/5 | "
                       f"{'yes' if c['improves'] else 'no'} |")
    out += ["", "Ablation details by fold: " + "; ".join(
        f"fold {m_['fold']}: " + ", ".join(f"{k} gamma {v['gamma']:g}, {v['rounds']} rounds, {v['n_features']} "
                                          f"features" for k, v in m_["ablations"].items()) for m_ in meta), "",
            "## Top 15 features by mean |SHAP| share, last fold", "",
            "| feature | family | in depth group | share |", "|---|---|---|---|"]
    out += [f"| {c} | {family(c)} | {'yes' if c in DEPTH else ''} | {s:.3f} |" for c, s in meta[-1]["top_shap"]]
    report.parent.mkdir(exist_ok=True)
    report.with_suffix(".md").write_text("\n".join(out) + "\n")
    report.with_suffix(".json").write_text(json.dumps({"summary": summary, "folds": meta}, indent=1, default=str))
    print(f"wrote {report.with_suffix('.md')}")


if __name__ == "__main__":
    main()
