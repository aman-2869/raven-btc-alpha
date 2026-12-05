"""Regenerate data/sample/development_grid.parquet after a change under research/ (same window, same derivation).

Run from the repository root: .venv/bin/python scripts/make_sample.py
The sample carries the research-code fingerprint, so research.sample refuses a sample built by other code.
"""

# ruff: noqa: E402
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research import artifacts as A
from research import grid as G

WINDOW = ("2026-12-02T12:00:00Z", "2026-12-02T13:00:00Z")
OUT = ROOT / "data" / "sample" / "development_grid.parquet"

grid = G.build_grid(*WINDOW, full=False)  # not cached: built directly from the raw capture
A.write_frame(OUT, grid, "grid", step_us=G.US, source_window=list(WINDOW),
              derivation="One-second Binance four-stream receive-time grid aggregated from own live capture; "
                         "engineering sample only")
print(f"wrote {OUT}: {grid.shape[0]:,} rows, {grid.shape[1]} columns, {OUT.stat().st_size:,} bytes")
