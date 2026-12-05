"""Metrics for both horizons (brief §4.3).

* R²_zero = 1 - sum((y - yhat)^2) / sum(y^2). The benchmark is a zero forecast,
  not the sample mean, so a model that only predicts noise scores below 0.
* IC: Pearson correlation of forecast and outcome; Spearman (rank) as a check.
* Directional accuracy: share of correct signs among rows with |y| > theta.
  Rows where the forecast is exactly 0 count as wrong.
* RMSE in basis points.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

THETAS = {5: (0.5, 1.0, 2.0), 30: (1.0, 3.0, 5.0)}
HEADLINE_THETA = {5: 1.0, 30: 3.0}  # brief: about 1 bp at 5 s, larger at 30 s


def r2_zero(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    if y.shape != yhat.shape or y.ndim != 1 or not np.isfinite(y).all() or not np.isfinite(yhat).all():
        raise ValueError("metrics require matching finite one-dimensional outcomes and predictions")
    denom = np.sum(y ** 2)
    return float(1 - np.sum((y - yhat) ** 2) / denom) if denom > 0 else float("nan")


def ic(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    if np.std(yhat) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(y, yhat)[0, 1])


def rank_ic(y, yhat) -> float:
    return ic(pd.Series(y).rank().to_numpy(), pd.Series(yhat).rank().to_numpy())


def directional_accuracy(y, yhat, theta: float) -> tuple[float, int]:
    """(share of correct signs, number of rows) among rows with |y| > theta."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = np.abs(y) > theta
    if not m.any():
        return float("nan"), 0
    return float(np.mean(np.sign(yhat[m]) == np.sign(y[m]))), int(m.sum())


def rmse(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def summary(y, yhat, h: int) -> dict:
    out = {"n": int(len(y)), "r2_zero": r2_zero(y, yhat), "ic": ic(y, yhat), "rank_ic": rank_ic(y, yhat),
           "rmse_bp": rmse(y, yhat), "rmse_zero_bp": rmse(y, np.zeros(len(y)))}
    for th in THETAS[h]:
        acc, n = directional_accuracy(y, yhat, th)
        out[f"dir_acc_{th:g}bp"] = acc
        out[f"n_abs_y_gt_{th:g}bp"] = n
    return out


def block_bootstrap_mean(d, block: int = 300, reps: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Block interval for an explicitly contiguous, single-series sample.

    For filtered predictions use segment_block_bootstrap with actual times and folds.
    """
    d = np.asarray(d, float)
    return segment_block_bootstrap(d, np.arange(len(d)), np.zeros(len(d), int), block, reps, seed)


def improvement(y, yhat_ref, yhat, folds, block: int = 300, *, t=None) -> dict:
    """Paired squared-error gain of yhat over yhat_ref (positive = better), as defined in DECISIONS.md entry 1.

    "Improves" = the mean gain is positive in at least 4 of the 5 outer folds and the
    block-bootstrap 95% interval of the pooled mean gain excludes zero.
    """
    y, a, b, folds = (np.asarray(x) for x in (y, yhat_ref, yhat, folds))
    gain = (y - a) ** 2 - (y - b) ** 2
    by_fold = {int(k): float(gain[folds == k].mean()) for k in np.unique(folds)}
    if t is None:
        t = np.arange(len(y))  # backwards-compatible convenience for contiguous synthetic samples
    m, lo, hi = segment_block_bootstrap(gain, t, folds, block)
    pos = sum(v > 0 for v in by_fold.values())
    return {"mean_gain": m, "ci_lo": lo, "ci_hi": hi, "folds_positive": pos, "by_fold": by_fold,
            "r2_gain": float(gain.sum() / np.sum(y ** 2)), "improves": bool(pos >= 4 and lo > 0)}


# Gap-aware uncertainty: blocks never cross missing seconds or fold boundaries.

def block_ids(t, folds, block_s: int) -> np.ndarray:
    """Block number of every row: blocks of at most ``block_s`` seconds inside runs of consecutive seconds of one fold."""
    t, folds = np.asarray(t, np.int64), np.asarray(folds)
    if type(block_s) is not int or block_s <= 0 or not len(t):
        raise ValueError("need nonempty timestamps and a positive integer block length")
    if t.ndim != 1 or t.shape != folds.shape or not np.all(np.diff(t) > 0):
        raise ValueError("times and folds must match; times must be strictly increasing")
    new_run = np.r_[True, (np.diff(t) != 1) | (folds[1:] != folds[:-1])]
    run = np.cumsum(new_run) - 1
    run_start = t[new_run][run]
    blk = (t - run_start) // block_s
    new_blk = new_run | np.r_[False, np.diff(blk) != 0]
    return np.cumsum(new_blk) - 1


def segment_block_bootstrap(num, t, folds, block_s: int = 300, reps: int = 2000, seed: int = 0,
                            denom=None, level: float = 0.95) -> tuple[float, float, float]:
    """Ratio sum(num) / sum(denom) (the mean of num when denom is None) with a percentile interval at ``level``.

    Blocks come from block_ids; each replicate redraws, within every fold, as many blocks as the fold has,
    with replacement, and recomputes the ratio from the drawn blocks.
    """
    num = np.asarray(num, float)
    den = np.ones_like(num) if denom is None else np.asarray(denom, float)
    folds = np.asarray(folds)
    b = block_ids(t, folds, block_s)
    if num.ndim != 1 or num.shape != b.shape or den.shape != b.shape:
        raise ValueError("bootstrap inputs must have matching one-dimensional shapes")
    if not np.isfinite(num).all() or not np.isfinite(den).all() or (den < 0).any() or den.sum() <= 0:
        raise ValueError("bootstrap needs finite values and a positive non-negative denominator")
    if not 0 < level < 1 or type(reps) is not int or reps < 2:
        raise ValueError("need 0 < level < 1 and at least two bootstrap replicates")
    nb = b.max() + 1
    bnum, bden = np.bincount(b, num, nb), np.bincount(b, den, nb)
    bfold = np.zeros(nb, dtype=folds.dtype)
    bfold[b] = folds
    rng = np.random.default_rng(seed)
    tot_n, tot_d = np.zeros(reps), np.zeros(reps)
    for f in np.unique(folds):
        ids = np.flatnonzero(bfold == f)
        batch = max(1, 1_000_000 // len(ids))
        for start in range(0, reps, batch):
            stop = min(reps, start + batch)
            draw = ids[rng.integers(0, len(ids), size=(stop - start, len(ids)))]
            tot_n[start:stop] += bnum[draw].sum(axis=1)
            tot_d[start:stop] += bden[draw].sum(axis=1)
    a = (1 - level) / 2
    lo, hi = np.quantile(tot_n / tot_d, [a, 1 - a])
    return float(num.sum() / den.sum()), float(lo), float(hi)


def compare(y, yhat_ref, yhat, t, folds, level: float = 0.95, delta: float | None = None,
            blocks: tuple[int, int] = (300, 1800), reps: int = 2000) -> dict:
    """Paired comparison of yhat against yhat_ref for the redundancy study (DECISIONS.md, 3 Dec).

    * ``dr2``: Delta R²_zero = sum(gain) / sum(y²), gain = (y - yhat_ref)² - (y - yhat)² (positive = better).
    * Intervals for dr2 from segment_block_bootstrap at ``level``, for each block length in ``blocks``.
    * ``improves``: gain > 0 in >= 4 of 5 folds, and the interval excludes zero above for every block length.
    * ``worse``: the mirror image (gain < 0 in >= 4 folds, every interval below zero).
    * ``within_delta``: the first (deciding) interval lies inside (-delta, +delta).
    * ``noninferior``: the first interval's lower bound is above -delta.
    """
    y, a, b, folds = (np.asarray(x, float) for x in (y, yhat_ref, yhat, folds))
    gain = (y - a) ** 2 - (y - b) ** 2
    by_fold = {int(k): float(gain[folds == k].mean()) for k in np.unique(folds)}
    pos = sum(v > 0 for v in by_fold.values())
    neg = sum(v < 0 for v in by_fold.values())
    out = {"dr2": float(gain.sum() / np.sum(y ** 2)), "mean_gain": float(gain.mean()), "by_fold": by_fold,
           "folds_positive": pos, "level": level, "ci": {}}
    for bl in blocks:
        _, lo, hi = segment_block_bootstrap(gain, t, folds, bl, reps, denom=y ** 2, level=level)
        out["ci"][bl] = (lo, hi)
    cis = list(out["ci"].values())
    out["improves"] = bool(pos >= 4 and all(lo > 0 for lo, _ in cis))
    out["worse"] = bool(neg >= 4 and all(hi < 0 for _, hi in cis))
    if delta is not None:
        lo, hi = cis[0]
        out["delta"] = delta
        out["within_delta"] = bool(-delta < lo and hi < delta)
        out["noninferior"] = bool(lo > -delta)
    return out
