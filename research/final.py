"""Final stage: freeze the model choice on development data, then evaluate the frozen holdout once.

    python -m research.final select      # development predictions -> docs/evidence/final_spec.json
    python -m research.final rehearse    # the same evaluation path on development data only
    python -m research.final evaluate    # the single holdout evaluation; refuses to run twice

Protocol (DECISIONS.md, 4 Dec, amended 6 Dec):

* Candidates, simplest first: ``ridge_basic`` (the brief's baseline), ``ridge_ref`` (+ Bybit perp queue
  imbalance), ``spline_lean1`` (``ridge_ref`` + one odd bend on four inputs; added 6 Dec), ``ridge_full``
  (enhanced ridge on the best bid/ask build, no 10-level book) and ``res_lgbm`` (basic ridge + LightGBM on
  its errors, same features). Rows: the four required streams fresh and on time (research/lateness.py). Per horizon the selected model starts as
  ``ridge_basic`` and moves to a later candidate only if that candidate improves on the current choice
  under the entry-1 rule: gain > 0 in at least 4 of the 5 development folds and the gap-aware 5-minute
  block-bootstrap 95% interval above zero.
* ``select`` writes the spec: the research-code fingerprint, the development feature artifact, capture
  end, holdout start, candidates, the selected model per horizon and the development evidence. It needs
  CAPTURE_END and the best bid/ask feature build for the final development period, and it cannot change
  a spec once the holdout has been opened.
* ``evaluate`` starts only if the spec matches the current code, capture end and holdout start, and it
  claims the receipt file before it reads any holdout row. A completed receipt is final. A failed attempt
  can be retried only with a stated reason, which the receipt records next to the failure.
* Every candidate is refitted with the same ``fit_fold`` as each walk-forward fold, on all development
  rows whose label ends before the holdout (tuning on their last 20%, purged), and predicts every
  eligible holdout row. Every candidate is reported, the baseline always, the selected model marked.
* The development rows of the evaluation frame must equal the frozen development features, so the
  holdout features come from the same code and inputs.
* Holdout uncertainty: SEGMENTS equal-time segments of the holdout and a gap-aware 5-minute block
  bootstrap within them (research.evaluate.segment_block_bootstrap).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from research import artifacts as A
from research import build_features as B
from research import data as D
from research import evaluate as E
from research import residual as RS
from research import tabular as T
from research.validation import blocks

US = 1_000_000
CANDIDATES = ["ridge_basic", "ridge_ref", "spline_lean1", "ridge_full", "res_lgbm"]
BASELINE = "ridge_basic"
HORIZONS = (5, 30)
SEGMENTS = 4
FEATURE_TOL = 1e-9
EVIDENCE = A.ROOT / "docs" / "evidence"
SPEC = EVIDENCE / "final_spec.json"
RECEIPT = EVIDENCE / "holdout_receipt.json"
RESULT = EVIDENCE / "final_holdout"
PREDICTIONS = A.ROOT / "data" / "final" / "holdout_predictions.parquet"
REHEARSAL = A.ROOT / "reports" / "final_rehearsal"
ATTRIBUTION = A.ROOT / "reports" / "h1_attribution_h{h}.json"
RULE = ("Per horizon, start from ridge_basic. For each later candidate in the order " + " < ".join(CANDIDATES)
        + ", switch to it if it improves on the current choice: paired squared-error gain > 0 in at least 4 of "
        "the 5 development folds and the gap-aware 5-minute block-bootstrap 95% interval above zero.")
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # categorical slots 1-5, fixed order, validated


# ---------------------------------------------------------------------------------------------
# Fitting and scoring (shared by rehearse and evaluate)
# ---------------------------------------------------------------------------------------------

def fit_predict(model: str, h: int, t, y, Xfull, Xbasic, tr, te) -> tuple[np.ndarray, dict]:
    if model.startswith("res_"):
        pred, _, _, meta = RS.fit_fold(model[len("res_"):], h, t, y, Xfull, Xbasic, tr, te)
        return pred, meta
    return T.fit_fold(model, h, t, y, Xfull, Xbasic, tr, te)


def split_rows(t: np.ndarray, h: int, start_us: int) -> tuple[np.ndarray, np.ndarray]:
    """Training rows: label window ends before the holdout. Test rows: at or after the holdout start."""
    t = np.asarray(t, np.int64)
    return (t + h) * US < start_us, t * US >= start_us


def segments(t: np.ndarray) -> np.ndarray:
    """Segment 1..SEGMENTS of each test row, equal clock time."""
    edges = blocks(np.asarray(t, np.int64), SEGMENTS)
    return np.searchsorted(edges[1:-1], t, side="right") + 1


def _slim(meta: dict) -> dict:
    keep = ("n_train", "alpha", "coef", "features", "gamma", "gamma_ls", "best")
    out = {k: meta[k] for k in keep if k in meta}
    if isinstance(out.get("best"), dict):
        out["best"] = {k: v for k, v in out["best"].items() if k in ("params", "rounds", "inner_r2")}
    return out


def evaluate_frame(df: pd.DataFrame, start_us: int, models=CANDIDATES, horizons=HORIZONS,
                   columns: list[str] | None = None) -> tuple[dict, pd.DataFrame]:
    """Fit every model on the rows before ``start_us`` (purged), score every eligible row after it."""
    if BASELINE not in models:
        raise ValueError("the baseline is always evaluated")
    results, preds = {}, []
    for h in horizons:
        d = df[df[f"usable{h}"].to_numpy(dtype=bool)]
        t, y, Xfull, Xbasic = T.arrays(d, h)
        if columns is not None and list(Xfull.columns) != list(columns):
            raise ValueError("feature columns differ from the frozen specification")
        tr, te = split_rows(t, h, start_us)
        if tr.sum() < 1000 or te.sum() < 100:
            raise ValueError(f"h={h}: too few training ({tr.sum()}) or test ({te.sum()}) rows")
        seg = segments(t[te])
        yte, tte = y[te], t[te]
        out = {"n_train": int(tr.sum()), "n_test": int(te.sum()),
               "train_to": str(pd.Timestamp(int(t[tr].max()), unit="s", tz="UTC")),
               "test_from": str(pd.Timestamp(int(tte.min()), unit="s", tz="UTC")),
               "test_to": str(pd.Timestamp(int(tte.max()), unit="s", tz="UTC")),
               "segment_rows": {int(k): int((seg == k).sum()) for k in np.unique(seg)}, "models": {}}
        P = {}
        for m in models:
            t0 = time.time()
            p, meta = fit_predict(m, h, t, y, Xfull, Xbasic, tr, te)
            if p.shape != yte.shape or not np.isfinite(p).all():
                raise ValueError(f"{m} h={h}: invalid predictions")
            P[m] = p
            s = E.summary(yte, p, h)
            s["r2_by_segment"] = {int(k): E.r2_zero(yte[seg == k], p[seg == k]) for k in np.unique(seg)}
            s["fit_s"] = round(time.time() - t0, 1)
            s["fit"] = _slim(meta)
            out["models"][m] = s
            print(f"h={h} {m}: R2_zero {s['r2_zero']:+.5f} on {len(yte):,} rows ({s['fit_s']} s)", flush=True)
        for m in models:
            if m != BASELINE:
                c = E.improvement(yte, P[BASELINE], P[m], seg, t=tte)
                c["ci_excludes_zero_above"] = bool(c["ci_lo"] > 0)
                out["models"][m]["vs_baseline"] = c
        results[h] = out
        preds.append(pd.DataFrame({"h": h, "t": tte, "segment": seg, "y": yte, **P}))
    return results, pd.concat(preds, ignore_index=True)


# ---------------------------------------------------------------------------------------------
# Selection on development data
# ---------------------------------------------------------------------------------------------

def select_models(P: dict[str, pd.DataFrame]) -> tuple[str, list[dict]]:
    """Apply RULE to aligned development predictions {model: frame with t, fold, y, yhat}."""
    base = A.align_predictions(P)
    y, folds, t = base["y"].to_numpy(), base["fold"].to_numpy(), base["t"].to_numpy()
    chosen, steps = BASELINE, []
    for m in CANDIDATES[1:]:
        c = E.improvement(y, P[chosen]["yhat"].to_numpy(), P[m]["yhat"].to_numpy(), folds, t=t)
        steps.append({"candidate": m, "vs": chosen, **c})
        if c["improves"]:
            chosen = m
    return chosen, steps


def h1_verdict(P: dict[str, pd.DataFrame], attribution: dict | None) -> dict:
    """DECISIONS.md entry 1 on development folds: falsified unless enhanced or residual model improves on basic."""
    base = A.align_predictions(P)
    y, folds, t = base["y"].to_numpy(), base["fold"].to_numpy(), base["t"].to_numpy()
    out = {}
    for m in ("ridge_full", "res_lgbm"):
        out[f"{m}_vs_ridge_basic"] = E.improvement(y, P[BASELINE]["yhat"].to_numpy(), P[m]["yhat"].to_numpy(),
                                                   folds, t=t)
    out["falsified"] = not (out["ridge_full_vs_ridge_basic"]["improves"] or out["res_lgbm_vs_ridge_basic"]["improves"])
    r2 = {m: E.r2_zero(y, P[m]["yhat"].to_numpy()) for m in (BASELINE, "ridge_full", "res_lgbm")}
    boost_gain = r2["res_lgbm"] - r2[BASELINE]
    out["enhanced_share_of_boosting_gain"] = (r2["ridge_full"] - r2[BASELINE]) / boost_gain if boost_gain > 0 else None
    if attribution is not None:
        depth = attribution["summary"]["perm"].get("depth (H1)")
        out["depth_permutation_above_zero"] = None if depth is None else bool(depth["above_zero"])
        if out["res_lgbm_vs_ridge_basic"]["improves"] and depth is not None:
            share = out["enhanced_share_of_boosting_gain"]
            out["mechanism_falsified"] = bool(not depth["above_zero"] and share is not None and share < 0.5)
    return out


def _write_json(path: Path, obj) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, indent=1, default=str).encode()
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def select(replace: bool = False, spec_path: Path = SPEC, receipt_path: Path = RECEIPT) -> dict:
    if D.CAPTURE_END is None:
        raise SystemExit("set research.data.CAPTURE_END to the capture's end before selecting")
    if receipt_path.exists():
        raise SystemExit("the holdout has been opened; the specification is frozen")
    if spec_path.exists() and not replace:
        raise SystemExit(f"{spec_path} exists; pass --replace to rewrite it (only before the holdout)")
    path = T.latest_features()
    meta = A.metadata(path, "features")
    if meta.get("depth") is not False or meta.get("capture_end") != str(D.CAPTURE_END) \
            or meta.get("holdout_start") != str(D.holdout_start()):
        raise SystemExit("the latest features are not the best bid/ask build for the final development period; "
                         "run python -m research.build_features after setting CAPTURE_END")
    columns = T.feature_columns(pd.DataFrame(columns=pq.read_schema(path).names))
    spec = {"created_utc": pd.Timestamp.now(tz="UTC").isoformat(), "code": A.source_signature(),
            "features": {"path": str(path.relative_to(A.ROOT)), "id": meta["id"], "columns": columns},
            "capture_start": str(D.CAPTURE_START), "capture_end": str(D.CAPTURE_END),
            "holdout_start": str(D.holdout_start()), "candidates": CANDIDATES, "baseline": BASELINE, "rule": RULE,
            "selected": {}, "development": {}}
    for h in HORIZONS:
        P = {m: A.read_frame(T.OOF / f"{m}_h{h}.parquet", "oof", input_id=meta["id"], horizon=h)
             for m in CANDIDATES}
        chosen, steps = select_models(P)
        att = ATTRIBUTION.with_name(ATTRIBUTION.name.format(h=h))
        attribution = json.loads(att.read_text()) if att.exists() else None
        base = A.align_predictions(P)
        y = base["y"].to_numpy()
        spec["selected"][str(h)] = chosen
        spec["development"][str(h)] = {
            "n_oos": int(len(y)),
            "r2_zero": {m: E.r2_zero(y, P[m]["yhat"].to_numpy()) for m in CANDIDATES},
            "selection_steps": steps,
            "h1": h1_verdict(P, attribution),
            "attribution_report": str(att.relative_to(A.ROOT)) if attribution is not None else None}
        print(f"h={h}: selected {chosen}", flush=True)
    _write_json(spec_path, spec)
    print(f"wrote {spec_path}")
    return spec


# ---------------------------------------------------------------------------------------------
# Single-use holdout evaluation
# ---------------------------------------------------------------------------------------------

def load_spec(spec_path: Path = SPEC) -> tuple[dict, str]:
    if not spec_path.exists():
        raise SystemExit("no frozen specification; run python -m research.final select first")
    raw = spec_path.read_bytes()
    spec = json.loads(raw)
    problems = []
    if spec["code"] != A.source_signature():
        problems.append("the research code changed after the specification was frozen")
    if D.CAPTURE_END is None or spec["capture_end"] != str(D.CAPTURE_END):
        problems.append("CAPTURE_END differs from the specification")
    if spec["holdout_start"] != str(D.holdout_start()):
        problems.append("the holdout start differs from the specification")
    if spec["candidates"] != CANDIDATES or spec["baseline"] != BASELINE:
        problems.append("the candidate list differs from the specification")
    if problems:
        raise SystemExit("refusing to evaluate: " + "; ".join(problems))
    return spec, hashlib.sha256(raw).hexdigest()


def claim_receipt(receipt_path: Path, spec_sha: str, retry_reason: str | None = None) -> dict:
    """Record the attempt before any holdout row is read. Exclusive creation prevents a second first attempt."""
    attempt = {"started_utc": pd.Timestamp.now(tz="UTC").isoformat(), "spec_sha256": spec_sha,
               "code": A.source_signature(), "retry_reason": retry_reason, "status": "started"}
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    if receipt_path.exists():
        r = json.loads(receipt_path.read_text())
        if r["status"] == "completed":
            raise SystemExit(f"the holdout was already evaluated ({r['attempts'][-1]['finished_utc']}); "
                             "it is evaluated once only")
        if not retry_reason:
            raise SystemExit(f"an earlier attempt ended with status {r['status']!r}; retry only with "
                             "--retry-reason, which is recorded in the receipt")
        r["attempts"].append(attempt)
        r["status"] = "started"
        _write_json(receipt_path, r)
        return r
    r = {"status": "started", "attempts": [attempt]}
    fd = os.open(receipt_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    with os.fdopen(fd, "w") as fh:
        json.dump(r, fh, indent=1)
    return r


def finish_receipt(receipt_path: Path, r: dict, status: str, **details) -> None:
    r["status"] = status
    r["attempts"][-1].update(status=status, finished_utc=pd.Timestamp.now(tz="UTC").isoformat(), **details)
    _write_json(receipt_path, r)


def check_development_rows(full: pd.DataFrame, dev: pd.DataFrame) -> None:
    """Rows whose label and eligibility lie inside the development window must match exactly."""
    a = dev.loc[: dev.index[-1] - max(HORIZONS) - 1]
    missing = a.index.difference(full.index)
    if len(missing):
        raise ValueError(f"{len(missing)} development rows are missing from the evaluation frame")
    b = full.loc[a.index]
    bad = []
    for c in a.columns:
        if c not in b:
            bad.append(f"{c} (absent)")
            continue
        x, z = a[c].to_numpy(), b[c].to_numpy()
        if x.dtype == bool or z.dtype == bool:
            same = np.array_equal(x.astype(bool), z.astype(bool))
        else:
            x, z = x.astype(float), z.astype(float)
            same = np.allclose(x, z, rtol=FEATURE_TOL, atol=FEATURE_TOL, equal_nan=True)
        if not same:
            bad.append(c)
    if bad:
        raise ValueError(f"development rows differ from the frozen development features in {bad[:10]}")


def build_full_frame() -> pd.DataFrame:
    """Features and labels over the whole capture, holdout included (never cached or versioned)."""
    _, _, out, _ = B.build(None, D.CAPTURE_END, depth=False, allow_holdout=True)
    return out


def evaluate(spec_path: Path = SPEC, receipt_path: Path = RECEIPT, out: Path = RESULT,
             retry_reason: str | None = None, build=build_full_frame, predictions: Path = PREDICTIONS) -> dict:
    spec, spec_sha = load_spec(spec_path)
    dev = A.read_frame(A.ROOT / spec["features"]["path"], "features", id=spec["features"]["id"])
    r = claim_receipt(receipt_path, spec_sha, retry_reason)
    try:
        full = build()
        check_development_rows(full, dev)
        start_us = D._to_us(D.holdout_start())
        results, preds = evaluate_frame(full, start_us, spec["candidates"], columns=spec["features"]["columns"])
        selected = {int(h): m for h, m in spec["selected"].items()}
        doc = {"spec_sha256": spec_sha, "spec": {k: spec[k] for k in ("capture_start", "capture_end",
                                                                      "holdout_start", "selected", "rule")},
               "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(), "results": results}
        result_sha = _write_json(out.with_suffix(".json"), doc)
        out.with_suffix(".md").write_text(render(doc, selected, title="Final holdout evaluation (run once)"))
        charts(preds, out, selected)
        predictions.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(preds), predictions)
    except BaseException as e:
        finish_receipt(receipt_path, r, "failed", error=repr(e)[:2000])
        raise
    finish_receipt(receipt_path, r, "completed", result_sha256=result_sha)
    print(f"wrote {out.with_suffix('.md')}; receipt {receipt_path}")
    return doc


def rehearse(out: Path = REHEARSAL) -> dict:
    """The evaluation path on development data only: the last 20% of it stands in for the holdout."""
    path = T.latest_features()
    df = A.read_frame(path, "features")
    t = df.index.to_numpy()
    start_s = int(round(t[0] + (t[-1] + 1 - t[0]) * (1 - D.HOLDOUT_FRACTION)))
    results, preds = evaluate_frame(df, start_s * US)
    doc = {"features": path.name, "pseudo_holdout_start": str(pd.Timestamp(start_s, unit="s", tz="UTC")),
           "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(), "results": results}
    _write_json(out.with_suffix(".json"), doc)
    out.with_suffix(".md").write_text(render(doc, {}, title="Rehearsal of the final evaluation (development data "
                                                            "only; the last 20% stands in for the holdout)"))
    charts(preds, out, {})
    print(f"wrote {out.with_suffix('.md')}")
    return doc


# ---------------------------------------------------------------------------------------------
# Report and charts
# ---------------------------------------------------------------------------------------------

def _f(x, nd=5):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{nd}f}"


def render(doc: dict, selected: dict, title: str) -> str:
    out = [f"# {title}", "", f"Generated {doc['generated_utc'][:16]} UTC by `python -m research.final`.", ""]
    if "spec" in doc:
        s = doc["spec"]
        out += [f"Capture {s['capture_start']} to {s['capture_end']}; holdout from {s['holdout_start']}. "
                f"Specification sha256 `{doc['spec_sha256'][:16]}`. Selection rule, fixed on development data: "
                f"{s['rule']}", ""]
    for h, r in doc["results"].items():
        h = int(h)
        th = E.THETAS[h]
        sel = selected.get(h)
        out += [f"## h = {h} s", "",
                f"Trained on {r['n_train']:,} development rows (labels end before {r['test_from']}); "
                f"{r['n_test']:,} test rows from {r['test_from']} to {r['test_to']}, in {SEGMENTS} equal-time "
                "segments (rows: " + ", ".join(f"{k}: {v:,}" for k, v in r["segment_rows"].items()) + ").", "",
                "| model | R²_zero | IC | " + " | ".join(f"dir. acc. \\|y\\| > {x:g} bp" for x in th)
                + " | RMSE bp | R²_zero by segment |", "|---|---|---|" + "---|" * len(th) + "---|---|"]
        for m, s in r["models"].items():
            name = f"**{m}** (selected)" if m == sel else m
            out.append(f"| {name} | {_f(s['r2_zero'])} | {_f(s['ic'], 4)} | "
                       + " | ".join(f"{s[f'dir_acc_{x:g}bp']:.3f} (n {s[f'n_abs_y_gt_{x:g}bp']:,})" for x in th)
                       + f" | {s['rmse_bp']:.4f} | " + ", ".join(_f(v, 4) for v in s["r2_by_segment"].values()) + " |")
        z = next(iter(r["models"].values()))
        out += ["", f"Zero forecast RMSE {z['rmse_zero_bp']:.4f} bp.", "",
                "Paired squared-error gain against the baseline (positive = better than ridge_basic), with a "
                "gap-aware 5-minute block-bootstrap 95% interval resampled within segments:", "",
                "| model | ΔR²_zero | 95% CI of mean gain (bp²) | segments > 0 |", "|---|---|---|---|"]
        for m, s in r["models"].items():
            if "vs_baseline" in s:
                c = s["vs_baseline"]
                out.append(f"| {m} | {_f(c['r2_gain'])} | [{c['ci_lo']:+.5f}, {c['ci_hi']:+.5f}] | "
                           f"{c['folds_positive']}/{len(c['by_fold'])} |")
        out += ["", "Fitted choices: " + "; ".join(
            f"{m}: " + ", ".join(f"{k} {v}" for k, v in s["fit"].items() if k in ("alpha", "gamma"))
            + (f", {len(s['fit']['features'])} features" if "features" in s["fit"] else "")
            for m, s in r["models"].items()), ""]
    return "\n".join(out) + "\n"


def charts(preds: pd.DataFrame, out: Path, selected: dict) -> None:
    """Cumulative R²_zero contribution over the test period, one line per model (gaps left blank)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for h, d in preds.groupby("h"):
        models = [c for c in d.columns if c not in ("h", "t", "segment", "y")]
        y, t = d["y"].to_numpy(), d["t"].to_numpy()
        hours = (t - t[0]) / 3600
        gap = np.r_[False, np.diff(t) > 10]
        fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
        for i, m in enumerate(models):
            contrib = np.cumsum(y ** 2 - (y - d[m].to_numpy()) ** 2) / np.sum(y ** 2)
            c = np.where(gap, np.nan, contrib)
            label = f"{m} (selected)" if selected.get(int(h)) == m else m
            ax.plot(hours, c, lw=2 if m in (BASELINE, selected.get(int(h))) else 1.2, color=COLORS[i],
                    label=label)
        ax.axhline(0, color="#9c9c9c", lw=0.8)
        ax.set_xlabel("hours since the start of the test period")
        ax.set_ylabel("cumulative R²_zero")
        ax.set_title(f"h = {h} s: cumulative R² against the zero forecast", loc="left", fontsize=11)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out.with_name(f"{out.name}_h{h}.png"))
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--replace", action="store_true")
    sub.add_parser("rehearse")
    e = sub.add_parser("evaluate")
    e.add_argument("--retry-reason", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "select":
        select(a.replace)
    elif a.cmd == "rehearse":
        rehearse()
    else:
        evaluate(retry_reason=a.retry_reason)


if __name__ == "__main__":
    main()
