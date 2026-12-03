"""Walk-forward validation on the pre-holdout data, with purging for overlapping labels.

The frozen holdout (final 20% by time) never reaches this module: the loaders in
research/data.py refuse it. The development data is cut into ``n_blocks``
consecutive blocks of equal clock time. Fold k tests on block k and trains on
everything before it (expanding window), so the model never sees the future.

Overlapping labels: y_h(t) uses the mid up to t + h, so a training label at
t >= test_start - h would contain prices from the test period. Training rows are
therefore *purged*: only rows with t + h < test_start are kept. Rows after a test
block are never used for training, so no embargo after the test block is needed.
Features of test rows may read up to 300 s back into the training period; that
is past information and allowed.

Hyperparameters are chosen inside each fold's training data only: its last
``inner_fraction`` (by time) is a validation block, purged the same way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fold:
    k: int
    train: np.ndarray  # boolean masks over the rows passed to the splitter
    test: np.ndarray
    test_start: int  # grid seconds
    test_end: int


def blocks(t: np.ndarray, n_blocks: int) -> np.ndarray:
    """Edges of ``n_blocks`` equal-time blocks over [t.min(), t.max()]."""
    return np.linspace(t.min(), t.max() + 1, n_blocks + 1).round().astype(np.int64)


def purged_before(t: np.ndarray, start: int, h: int) -> np.ndarray:
    """Rows whose label window [t, t+h] ends before ``start``."""
    return t + h < start


def walk_forward(t: np.ndarray, h: int, n_blocks: int = 6) -> list[Fold]:
    t = np.asarray(t, dtype=np.int64)
    edges = blocks(t, n_blocks)
    folds = []
    for k in range(1, n_blocks):
        test = (t >= edges[k]) & (t < edges[k + 1])
        train = purged_before(t, edges[k], h)
        folds.append(Fold(k, train, test, int(edges[k]), int(edges[k + 1])))
    return folds


def inner_split(t: np.ndarray, h: int, inner_fraction: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """(fit, validate) masks inside one training set: the last ``inner_fraction`` by time validates."""
    t = np.asarray(t, dtype=np.int64)
    start = int(round(t.max() + 1 - (t.max() + 1 - t.min()) * inner_fraction))
    return purged_before(t, start, h), t >= start


def purged_kfold(t: np.ndarray, h: int, k: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """(fit, held) masks for k equal-time blocks inside one training set, purged on both sides.

    Used only to make out-of-fold predictions inside a training set (stacking, Stage 4), never to
    score a model. A row may fit the model for block j only if its label window [t, t+h] does not
    overlap any held-out label window: t + h < start_j before the block, t >= end_j + h after it.
    """
    t = np.asarray(t, dtype=np.int64)
    edges = blocks(t, k)
    out = []
    for j in range(k):
        held = (t >= edges[j]) & (t < edges[j + 1])
        fit = purged_before(t, edges[j], h) | (t >= edges[j + 1] + h)
        out.append((fit, held))
    return out
