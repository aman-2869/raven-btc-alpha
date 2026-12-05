"""Targets y_h(t) = 1e4 * ln(m(t+h)/m(t)) on the complete 1-second grid (brief §3.2, Appendix A).

m is the Binance spot mid, the last quote received at or before t. Labels are
computed by shifting on the *complete* grid, so the shift is always exactly h
seconds; rows are only dropped afterwards.

Gap rule: a label is defined only if the spot quote is fresh (not stale) at
every grid second from t to t+h. A row is usable for modelling only if every
grid second from t - lookback to t is valid on input streams. Only spot BBO
freshness is required after t, for the label. Future optional-feed failures do
not select the scoring sample.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (5, 30)


def check_clock(index: pd.Index) -> None:
    """Row shifts are seconds only on a complete, increasing integer-second grid."""
    t = index.to_numpy()
    if not np.issubdtype(t.dtype, np.integer) or (len(t) > 1 and not np.all(np.diff(t) == 1)):
        raise ValueError("labels and rolling features require a complete integer-second grid")


def _all_ok_forward(ok: np.ndarray, width: int) -> np.ndarray:
    """out[i] = ok[i..i+width] all true (False where the window runs past the end)."""
    bad = np.concatenate([[0], np.cumsum(~ok)])
    n = len(ok)
    out = np.zeros(n, dtype=bool)
    i = np.arange(n - width)
    out[i] = (bad[i + width + 1] - bad[i]) == 0
    return out


def _all_ok_backward(ok: np.ndarray, width: int) -> np.ndarray:
    """out[i] = ok[i-width..i] all true (False where the window runs before the start)."""
    return _all_ok_forward(ok[::-1], width)[::-1]


def labels(grid: pd.DataFrame, h: int, mid: str = "spot_mid", stale: str = "spot_stale") -> pd.Series:
    """y_h in basis points, NaN where the spot quote is stale anywhere in [t, t+h]."""
    check_clock(grid.index)
    if type(h) is not int or h <= 0:
        raise ValueError("h must be a positive integer number of seconds")
    lm = np.log(grid[mid].to_numpy())
    y = np.full(len(lm), np.nan)
    if h < len(lm):
        y[:-h] = 1e4 * (lm[h:] - lm[:-h])
    y[~_all_ok_forward(~grid[stale].to_numpy(), h)] = np.nan
    return pd.Series(y, index=grid.index, name=f"y{h}")


def usable(grid: pd.DataFrame, h: int, lookback: int) -> pd.Series:
    """Input history is fresh through t; spot labels are fresh through t+h.

    Depth must be valid for the five-second MLOFI window. Longer depth outages
    are excluded locally rather than imposing the baseline's 300-second window.
    """
    check_clock(grid.index)
    if type(h) is not int or h <= 0 or type(lookback) is not int or lookback < 0:
        raise ValueError("h must be positive and lookback non-negative integer seconds")
    ok = grid["valid"].to_numpy(dtype=bool)
    # Future input-feed outages cannot decide whether a prediction at t is scored.
    target_ok = ~grid["spot_stale"].to_numpy(dtype=bool)
    m = _all_ok_forward(target_ok, h) & _all_ok_backward(ok, lookback)
    if "depth_ok" in grid:
        # The depth-normalised MLOFI features use a five-second book window.
        m &= _all_ok_backward(grid["depth_ok"].to_numpy(dtype=bool), 4)
    return pd.Series(m, index=grid.index, name=f"usable{h}")
