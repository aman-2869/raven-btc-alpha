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
    return float(1 - np.sum((y - yhat) ** 2) / np.sum(y ** 2))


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
    """Mean of d with a 95% moving-block bootstrap interval (Künsch 1989).

    Rows are 1 s apart, so block = 300 resamples 5-minute blocks. That keeps the dependence
    created by overlapping labels and volatility clustering inside each block.
    """
    d = np.asarray(d, float)
    n = len(d)
    nb = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    cs = np.concatenate([[0.0], np.cumsum(d)])
    starts = rng.integers(0, n - block + 1, size=(reps, nb))
    sums = (cs[starts + block] - cs[starts]).sum(axis=1)
    means = sums / (nb * block)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)


def improvement(y, yhat_ref, yhat, folds, block: int = 300) -> dict:
    """Paired squared-error gain of yhat over yhat_ref (positive = better), as defined in DECISIONS.md entry 1.

    "Improves" = the mean gain is positive in at least 4 of the 5 outer folds and the
    block-bootstrap 95% interval of the pooled mean gain excludes zero.
    """
    y, a, b, folds = (np.asarray(x) for x in (y, yhat_ref, yhat, folds))
    gain = (y - a) ** 2 - (y - b) ** 2
    by_fold = {int(k): float(gain[folds == k].mean()) for k in np.unique(folds)}
    m, lo, hi = block_bootstrap_mean(gain, block)
    pos = sum(v > 0 for v in by_fold.values())
    return {"mean_gain": m, "ci_lo": lo, "ci_hi": hi, "folds_positive": pos, "by_fold": by_fold,
            "r2_gain": float(gain.sum() / np.sum(y ** 2)), "improves": bool(pos >= 4 and lo > 0)}
