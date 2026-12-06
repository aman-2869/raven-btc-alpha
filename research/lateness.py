"""Late feed delivery: grid seconds built from messages that reached us seconds after the exchange sent them.

The grid's freshness rule (research/grid.py) checks that every required stream delivered *something*
recently. It cannot see a stream that keeps arriving but runs seconds behind the exchange. On such
seconds the "last quote received" is old, and when the backlog clears the mid appears to jump
(DECISIONS.md, 5 Dec: up to 34 s late, and a false 99 bp jump on 3 Dec at 20:10 UTC).

A grid second T is *late* for a stream when a message of that stream received in (T - 1 s, T] arrived
more than MAX_DELAY_S after its exchange time. Spot bookTicker carries no exchange time, so spot
aggTrade on the same connection stands in for it.

A row t is *on time* at horizon h when no stream is late anywhere in [t - lookback, t] (the inputs) and
spot is not late anywhere in [t, t + h] (the label). Like the spot-freshness rule for labels, the
forward part only decides whether a label is valid and the row scored; it is never a model input.
Local/exchange differences include clock skew; with a 1 s threshold that skew (milliseconds) is
immaterial.
"""

from __future__ import annotations

import numpy as np
import pyarrow.parquet as pq

from research import data as D
from research import labels as L

US = 1_000_000
MAX_DELAY_S = 1.0
STREAMS = {"spot": ("aggTrade", "binance_spot"),  # proxy for spot bookTicker (no exchange time)
           "perp_trade": ("aggTrade", "binance_um"),
           "perp": ("bookTicker", "binance_um")}


def late_mask(ts_local: np.ndarray, ts_exchange: np.ndarray, first_second: int, n: int,
              max_delay_s: float = MAX_DELAY_S) -> np.ndarray:
    """Boolean per grid second first_second .. first_second + n - 1: some message seen there was late."""
    ts_local = np.asarray(ts_local, np.int64)
    ts_exchange = np.asarray(ts_exchange, np.int64)
    late = ts_local - ts_exchange > int(round(max_delay_s * US))
    k = -((-ts_local[late]) // US) - first_second  # first grid second at or after the receipt
    out = np.zeros(n, dtype=bool)
    out[k[(k >= 0) & (k < n)]] = True
    return out


def late_seconds(index: np.ndarray, start=None, end=None, allow_holdout: bool = False,
                 root=D.RAW) -> dict[str, np.ndarray]:
    """Late flags per stream on the complete second grid ``index``, from the raw capture.

    Reads only messages received inside the same guarded window as the grid (research.data._window), so
    a development build cannot see the holdout.
    """
    index = np.asarray(index)
    if not np.issubdtype(index.dtype, np.integer) or (len(index) > 1 and not np.all(np.diff(index) == 1)):
        raise ValueError("late flags need a complete integer-second grid")
    s, e = D._window(start, end, allow_holdout)
    out = {}
    for name, (channel, venue) in STREAMS.items():
        bad = np.zeros(len(index), dtype=bool)
        for f in D.files(channel, venue, s, e, root):
            t = pq.read_table(f, columns=["ts_local", "ts_exchange"]).to_pandas().dropna()
            t = t[(t["ts_local"] >= s) & (t["ts_local"] < e)]
            bad |= late_mask(t["ts_local"].to_numpy(np.int64), t["ts_exchange"].to_numpy(np.int64),
                             int(index[0]), len(index))
        out[name] = bad
    return out


def on_time(late: dict[str, np.ndarray], h: int, lookback: int) -> np.ndarray:
    """Rows whose inputs (lookback) and spot label window (t .. t + h) contain no late second."""
    inputs_ok = ~np.logical_or.reduce([np.asarray(v, bool) for v in late.values()])
    return L._all_ok_backward(inputs_ok, lookback) & L._all_ok_forward(~np.asarray(late["spot"], bool), h)
