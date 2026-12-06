"""Build the 1 s and 100 ms grids and the full approved feature set; write descriptive diagnostics.

    python -m research.build_features                    # development data available now, best bid/ask inputs
    python -m research.build_features --depth            # also the reconstructed 10-level books (F2_mlofi, F5)
    python -m research.build_features --end "2026-12-02 23:00"

The final experiment (DECISIONS.md, 4 and 6 Dec) uses the default: no 10-level book features, and only
the four required Binance streams decide which rows are eligible: fresh over the lookback, and with no
late-delivered message in it or in the spot label window (research/lateness.py).

Outputs (all git-ignored): ``data/derived/features_<start>_<end>.parquet`` with the
labels, the usable masks, every feature on the 1 s grid and the 10 basic-ridge features
(prefix ``A__``), and
``reports/feature_diagnostics.md``. The diagnostics are descriptive only (coverage,
missingness, near-duplicates, the share of depletions inferred as cancellations).
They contain no correlation with the target and no model, so they do not use the labels.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from research import data as D
from research import features as F
from research import grid as G
from research import labels as L
from research import lateness as LT
from research import artifacts as A

DERIVED = D.ROOT / "data" / "derived"
BASIC_PREFIX = "A__"


def build(start=None, end=None, depth: bool = False, allow_holdout: bool = False):
    """Grids, features and labels. ``allow_holdout`` only for research.final (nothing is cached then)."""
    t0 = time.time()
    g = G.build_grid(start, end, cache_dir=DERIVED, step_us=G.US, full=True, depth=depth, allow_holdout=allow_holdout)
    t1 = time.time()
    g100 = G.build_grid(start, end, cache_dir=DERIVED, step_us=100_000, full=False, allow_holdout=allow_holdout)
    t2 = time.time()
    f = F.build_all(g, g100)
    out = f.join(F.build(g).add_prefix(BASIC_PREFIX)).copy()
    late = LT.late_seconds(out.index.to_numpy(), start, end, allow_holdout)
    for name, flags in late.items():
        out[f"late_{name}"] = flags

    for h in L.HORIZONS:
        out[f"y{h}"] = L.labels(g, h)
        # Baseline columns are never imputed; broad columns are imputed inside
        # training folds. All models compare on this same baseline-valid sample.
        basic_ok = np.isfinite(out[[BASIC_PREFIX + c for c in F.FEATURES]]).all(axis=1)
        out[f"usable{h}"] = (L.usable(g, h, F.LOOKBACK) & out[f"y{h}"].notna() & basic_ok
                             & LT.on_time(late, h, F.LOOKBACK))
    timings = {"grid_1s_s": round(t1 - t0), "grid_100ms_s": round(t2 - t1), "features_s": round(time.time() - t2)}
    return g, g100, out, timings


def diagnostics(g: pd.DataFrame, out: pd.DataFrame, timings: dict) -> str:
    tt = G.time_index(g)
    u = out["usable5"].to_numpy()
    X = out.loc[u, [c for c in F.FULL_FEATURES if c in out]]
    lines = ["# Feature diagnostics (descriptive, development data)", "",
             f"Generated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by `python -m research.build_features`. "
             "No labels are used here apart from counting usable rows.", "",
             "## Coverage", "",
             f"* Window: {tt[0]} to {tt[-1]}; {len(g):,} grid seconds.",
             f"* Build time: 1 s grid {timings['grid_1s_s']} s, 100 ms grid {timings['grid_100ms_s']} s, "
             f"features {timings['features_s']} s.",
             "* Stale seconds by stream: " + ", ".join(
                 f"{c[:-6]} {int(g[c].sum()):,}" for c in g.columns if c.endswith("_stale")) + ".",
             f"* Seconds with all best-bid/ask and trade streams fresh: {g['valid'].mean():.1%}; "
             f"optional best bid/ask feeds fresh: {pd.Series(g['optional_ok']).mean():.1%}; "
             f"10-level books fresh: {pd.Series(g['depth_ok']).mean():.1%} (always 100% when not loaded).",
             "* Late seconds (a message received more than 1 s after its exchange time): " + ", ".join(
                 f"{c[5:]} {int(out[c].sum()):,}" for c in out.columns if c.startswith("late_")) + ".",
             f"* Usable rows (common sample, all inputs fresh and on time): h = 5: {int(out['usable5'].sum()):,}; "
             f"h = 30: {int(out['usable30'].sum()):,}.", "",
             "## Unmatched-depletion proxies", "",
             "Best-level depletion not matched to already received taker trades; not identified cancellation volume:", ""]
    for v in ("spot", "perp"):
        dep = g[[f"{v}_depl_bid", f"{v}_depl_ask"]].to_numpy().sum()
        can = g[[f"{v}_cancel_bid", f"{v}_cancel_ask"]].to_numpy().sum()
        trd = g[[f"{v}_trade_buy_qty", f"{v}_trade_sell_qty"]].to_numpy().sum()
        lines.append(f"* {v}: depletion {dep:,.0f} BTC, unmatched depletion {can:,.0f} BTC ({can / dep:.1%}); "
                     f"taker volume {trd:,.0f} BTC.")
    miss = X.isna().mean().sort_values(ascending=False)
    lines += ["", "## Missingness on usable rows", "",
              f"{int((miss > 0).sum())} of {len(miss)} features have any missing values on usable rows."]
    if (miss > 0).any():
        lines += ["", "| feature | missing |", "|---|---|"] + [f"| {k} | {v:.2%} |" for k, v in miss[miss > 0].items()]
    sd = X.std()
    modes = {k: X[k].value_counts(normalize=True) for k in X}
    lines += ["", "## Near-constant features", "",
              ", ".join(f"{k} (share of the modal value {v.iloc[0]:.1%})"
                        for k, v in modes.items() if len(v) and v.iloc[0] > 0.95) or "none", ""]
    c = X.corr(method="spearman")
    pairs = [(a, b, c.loc[a, b]) for i, a in enumerate(c) for b in c.columns[i + 1:] if abs(c.loc[a, b]) > 0.9]
    lines += ["## Highly correlated pairs (|Spearman ρ| > 0.9, usable rows)", "",
              "Screening step 2 will apply |ρ| > 0.95 inside each training fold; this is the full-sample picture.",
              "", "| feature A | feature B | ρ |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {r:+.3f} |" for a, b, r in sorted(pairs, key=lambda p: -abs(p[2]))]
    lines += ["", "## Summary statistics (usable rows)", "",
              "| feature | family | mean | std | p1 | p50 | p99 |", "|---|---|---|---|---|---|---|"]
    q = X.quantile([0.01, 0.5, 0.99])
    for k in X.columns:
        lines.append(f"| {k} | {F.FAMILY[k]} | {X[k].mean():.4g} | {sd[k]:.4g} | {q.loc[0.01, k]:.4g} | "
                     f"{q.loc[0.5, k]:.4g} | {q.loc[0.99, k]:.4g} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--depth", action="store_true", help="include the reconstructed 10-level book features")
    args = ap.parse_args(argv)
    g, g100, out, timings = build(args.start, args.end, depth=args.depth)
    path = DERIVED / f"features_{out.index[0]}_{out.index[-1]}.parquet"
    A.write_frame(path, out, "features", holdout_start=str(D.holdout_start()), depth=args.depth,
                  capture_end=str(D.CAPTURE_END), start=str(args.start), end=str(args.end))
    rep = D.ROOT / "reports" / "feature_diagnostics.md"
    rep.parent.mkdir(exist_ok=True)
    rep.write_text(diagnostics(g, out, timings))
    print(f"wrote {path} and {rep}; timings {timings}")


if __name__ == "__main__":
    main()
