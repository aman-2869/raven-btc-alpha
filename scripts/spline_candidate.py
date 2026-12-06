"""Development-only test of a spline ridge (DECISIONS.md, 5 Dec). Never reads the frozen holdout.

    python scripts/spline_candidate.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research import artifacts as A, data as D, evaluate as E, features as F, labels as L, tabular as T  # noqa: E402
from research.validation import inner_split, walk_forward  # noqa: E402

US, MAX_DELAY_S = 1_000_000, 1.0
QUANTILES = (0.5, 0.8, 0.95)
MODELS = ["ridge_basic", "ridge_ref", "spline_ridge", "spline_state"]
OUT = ROOT / "docs" / "evidence" / "spline_candidate"


def late_seconds(index: np.ndarray) -> dict[str, np.ndarray]:
    """Per grid second: did a message arrive more than MAX_DELAY_S after its exchange time? Guarded loader window."""
    s, e = D._window(None, D.holdout_start(), False)
    out = {}
    for name, ch, v in (("spot", "aggTrade", "binance_spot"), ("perp_trade", "aggTrade", "binance_um"),
                        ("perp", "bookTicker", "binance_um")):
        bad = np.zeros(len(index), bool)
        for f in D.files(ch, v, s, e, D.RAW):
            t = pq.read_table(f, columns=["ts_local", "ts_exchange"]).to_pandas().dropna()
            t = t[(t.ts_local >= s) & (t.ts_local < e) & (t.ts_local - t.ts_exchange > MAX_DELAY_S * US)]
            k = -((-t.ts_local.to_numpy()) // US) - index[0]  # first grid second that sees the message
            bad[k[(k >= 0) & (k < len(bad))]] = True
        out[name] = bad
    return out


class OddSpline:
    """x and sign(x) * max(|x| - k, 0) at quantiles of |x|; knots fitted on the rows given to fit()."""

    def __init__(self, n_linear: int, state: bool):
        self.n_linear, self.state = n_linear, state

    def fit(self, X, s):
        self.knots = [sorted({float(k) for k in np.quantile(np.abs(X[:, j]), QUANTILES) if k > 0})
                      for j in range(X.shape[1])]
        self.mu, self.sd = s.mean(), s.std()
        return self

    def transform(self, X, s):
        cols = [X[:, : self.n_linear]]
        for j, ks in enumerate(self.knots):
            cols += [(np.sign(X[:, j]) * np.maximum(np.abs(X[:, j]) - k, 0))[:, None] for k in ks]
        if self.state:
            cols.append(X[:, : self.n_linear] * np.clip((s - self.mu) / self.sd, -3, 3)[:, None])
        return np.column_stack(cols)


def fit_predict(model, h, t, y, Xfull, Xbasic, tr, te):
    if not model.startswith("spline"):
        return T.fit_fold(model, h, t, y, Xfull, Xbasic, tr, te)
    X = np.column_stack([T.ref_matrix(Xbasic, Xfull), Xfull["dbasis_5s"].to_numpy(float)])
    s = Xfull["ntr_spot_30s"].to_numpy(float)
    state, n_lin = model == "spline_state", X.shape[1] - 1
    Xt, st = X[tr], s[tr]
    fit, val = inner_split(t[tr], h)
    b = OddSpline(n_lin, state).fit(Xt[fit], st[fit])  # tuning: knots from the inner-fit rows only
    inner = (b.transform(Xt[fit], st[fit]), b.transform(Xt[val], st[val]))
    b = OddSpline(n_lin, state).fit(Xt, st)
    return T.fit_ridge(b.transform(Xt, st), y[tr], t[tr], h, b.transform(X[te], s[te]), inner=inner)


def main():
    path = T.latest_features()
    df = A.read_frame(path, "features")
    L.check_clock(df.index)
    late = late_seconds(df.index.to_numpy())
    inputs_ok = L._all_ok_backward(~np.logical_or.reduce(list(late.values())), F.LOOKBACK)
    doc = {"features_id": A.metadata(path, "features")["id"], "max_delay_s": MAX_DELAY_S, "results": {}}
    for h in (5, 30):
        use = df[f"usable{h}"].to_numpy(bool)
        clean = use & inputs_ok & L._all_ok_forward(~late["spot"], h)
        t, y, Xfull, Xbasic = T.arrays(df[clean], h)
        if (t[-1] + h) * US >= D._to_us(D.holdout_start()):
            raise ValueError("labels reach the frozen holdout")
        P, info = {m: [] for m in MODELS}, {m: [] for m in MODELS}
        ys, ks, ts = [], [], []
        for fo in walk_forward(t, h, T.N_BLOCKS):
            for m in MODELS:
                p, meta = fit_predict(m, h, t, y, Xfull, Xbasic, fo.train, fo.test)
                P[m].append(p)
                info[m].append({"alpha": meta["alpha"], "n_coef": len(meta["coef"])})
            ys.append(y[fo.test]); ts.append(t[fo.test]); ks.append(np.full(fo.test.sum(), fo.k))  # noqa: E702
        yy, tt, kk = map(np.concatenate, (ys, ts, ks))
        P = {m: np.concatenate(p) for m, p in P.items()}
        res = {"rows_removed_as_late": int(use.sum() - clean.sum()), "n_oos": len(yy), "models": {}, "steps": []}
        for m in MODELS:
            res["models"][m] = {**E.summary(yy, P[m], h), "r2_by_fold": [E.r2_zero(yy[kk == k], P[m][kk == k])
                                                                         for k in np.unique(kk)], "fit": info[m]}
        chosen = MODELS[0]
        for m in MODELS[1:]:
            c = E.improvement(yy, P[chosen], P[m], kk, t=tt)
            res["steps"].append({"candidate": m, "vs": chosen, **c})
            chosen = m if c["improves"] else chosen
        res["selected"] = chosen
        doc["results"][h] = res
        print(f"\nh={h}: {len(yy):,} rows, {res['rows_removed_as_late']:,} removed as late; selected {chosen}")
        print(pd.DataFrame({m: [r["r2_zero"], r["ic"], *r["r2_by_fold"]] for m, r in res["models"].items()},
                           index=["R2", "IC", *[f"fold {k}" for k in np.unique(kk)]]).round(5).T.to_string())
        for s in res["steps"]:
            print(f"  {s['candidate']} vs {s['vs']}: dR2 {s['r2_gain']:+.5f}, CI [{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}], "
                  f"folds {s['folds_positive']}/5, improves {s['improves']}")
    OUT.with_suffix(".json").write_text(json.dumps(doc, indent=1, default=str))


if __name__ == "__main__":
    main()
