"""Targets y_h(t) = 1e4 * ln(m(t+h)/m(t)) on the complete 1-second grid (brief §3.2, Appendix A).

m is the Binance spot mid, the last quote received at or before t. Labels are
computed by shifting on the *complete* grid, so the shift is always exactly h
seconds; rows are only dropped afterwards.

Gap rule: a label is defined only if the spot quote is fresh (not stale) at
every grid second from t to t+h. A row is usable for modelling only if every
grid second from t - lookback to t + h is valid on all four streams, so neither
the features nor the label read across a gap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (5, 30)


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
    lm = np.log(grid[mid].to_numpy())
    y = np.full(len(lm), np.nan)
    y[:-h] = 1e4 * (lm[h:] - lm[:-h])
    y[~_all_ok_forward(~grid[stale].to_numpy(), h)] = np.nan
    return pd.Series(y, index=grid.index, name=f"y{h}")


def usable(grid: pd.DataFrame, h: int, lookback: int) -> pd.Series:
    """True where every stream is valid at every grid second in [t - lookback, t + h], and the books are fresh at t.

    ``valid`` covers the best bid/ask and trade streams. ``depth_ok`` (10-level books, when the
    grid has them) is required at t only: book resyncs are short and frequent, and applying a
    300 s lookback to each would discard a large share of the sample.
    """
    ok = grid["valid"].to_numpy()
    m = _all_ok_forward(ok, h) & _all_ok_backward(ok, lookback)
    if "depth_ok" in grid:
        m &= grid["depth_ok"].to_numpy(dtype=bool)
    return pd.Series(m, index=grid.index, name=f"usable{h}")
