"""Copy the development evidence that the notebook and README cite into docs/evidence (git-tracked).

    python scripts/export_evidence.py

The working outputs (data/derived/oof, reports/) are git-ignored because they are large or machine-specific.
This writes a small, versioned summary of them: per-fold metrics of every final candidate on the identical
development rows, and copies of the tabular and H1 attribution reports. Development data only; it reads
nothing from the holdout.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research import artifacts as A, evaluate as E, final as FN, tabular as T  # noqa: E402

EVIDENCE = ROOT / "docs" / "evidence"


def main():
    spec = json.loads((EVIDENCE / "final_spec.json").read_text())
    doc = {"spec_code": spec["code"], "features_id": spec["features"]["id"], "results": {}}
    for h in FN.HORIZONS:
        P = {m: A.read_frame(T.OOF / f"{m}_h{h}.parquet", "oof", input_id=spec["features"]["id"], horizon=h)
             for m in spec["candidates"]}
        base = A.align_predictions(P)
        y, folds, t = base["y"].to_numpy(), base["fold"].to_numpy(), base["t"].to_numpy()
        res = {"n_oos": int(len(y)), "folds": {}, "pooled": {}, "vs_baseline": {}}
        for k in np.unique(folds):
            sel = folds == k
            res["folds"][int(k)] = {"from": int(t[sel].min()), "to": int(t[sel].max()), "n": int(sel.sum()),
                                    "label_std_bp": float(np.std(y[sel])),
                                    "r2_zero": {m: E.r2_zero(y[sel], P[m]["yhat"].to_numpy()[sel]) for m in P}}
        for m, f in P.items():
            res["pooled"][m] = E.summary(y, f["yhat"].to_numpy(), h)
            if m != spec["baseline"]:
                res["vs_baseline"][m] = E.improvement(y, P[spec["baseline"]]["yhat"].to_numpy(),
                                                      f["yhat"].to_numpy(), folds, t=t)
        doc["results"][h] = res
    (EVIDENCE / "development_models.json").write_text(json.dumps(doc, indent=1, default=str))
    copies = {"stage3_tabular.md": "development_models.md", "h1_attribution_h5.md": "h1_attribution_h5.md",
              "h1_attribution_h30.md": "h1_attribution_h30.md", "feature_diagnostics.md": "feature_diagnostics.md"}
    for src, dst in copies.items():
        if (ROOT / "reports" / src).exists():
            shutil.copyfile(ROOT / "reports" / src, EVIDENCE / dst)
    print("wrote", EVIDENCE / "development_models.json", "and copies:", list(copies.values()))


if __name__ == "__main__":
    main()
