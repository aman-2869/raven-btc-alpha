"""Bounded engineering smoke on one development hour; no headline research claims.

Run from the repository root: .venv/bin/python scripts/audit_smoke.py
Requires the local raw, depth and Bybit capture for 2 December 12:00-13:00 UTC.
All generated outputs are isolated under tmp/audit-smoke.
"""

# ruff: noqa: E402
# Bootstrap the repository root for direct execution from any working directory.
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import json
import time
import numpy as np
from research import build_features as B, artifacts as A, tabular as T
from research.residual import prepare_fold, select_residual
from research import models as M

outdir = ROOT / 'tmp/audit-smoke'
outdir.mkdir(parents=True, exist_ok=True)
B.DERIVED = outdir
T.OOF = outdir / 'oof'
t0 = time.monotonic()
g, fine, features, timings = B.build('2026-12-02 12:00:00Z', '2026-12-02 13:00:00Z')
path = outdir / 'features.parquet'
A.write_frame(path, features, 'features')
print('build', features.shape, 'usable', {h: int(features[f'usable{h}'].sum()) for h in (5,30)}, timings, flush=True)
for h in (5,30):
    for model in ('zero','ridge_basic','ridge_full'):
        T.run(model,h,path)
# Exercise native libraries and residual fitting on this development-only sample,
# with a deliberately small smoke-test grid. These are not scientific results.
t,y,full,basic=T.load(5,path)
d=prepare_fold(basic,full,y,t,5)
M.MAX_ROUNDS=40
M.EARLY_STOP=5
for lib in ('lgbm','xgb','cat'):
    best,_=select_residual(lib, [M.TREE_GRIDS[lib][0]], d,y)
    model=M.Tree(lib,best['params'])
    model.best_rounds_=best['rounds']
    model.refit(d['Xtrain'],d['res'][d['valid']])
    pred=model.predict(d['Xval'])
    assert np.isfinite(pred).all()
    print('native residual smoke',lib,best['rounds'],len(pred),flush=True)
print('SUCCESS',round(time.monotonic()-t0,1),'s',flush=True)
(outdir/'verification.json').write_text(json.dumps({'kind':'engineering smoke only','window':['2026-12-02T12:00:00Z','2026-12-02T13:00:00Z'],'timings':timings,'seconds':round(time.monotonic()-t0,1)},indent=2))
