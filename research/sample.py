"""Run the baseline on the small, derived development-data sample.

    python -m research.sample

This exercises feature construction, labels, purged validation, tuning and
metrics without a live feed. The sample grid was aggregated from captured
events; parser and event-to-grid behavior are exercised by the offline tests.
Sample results are engineering checks, not evidence about the hypothesis.
"""

from __future__ import annotations

import argparse

from research import artifacts as A
from research import features as F
from research.baseline import run_horizon


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(A.ROOT / "data/sample/development_grid.parquet"))
    args = parser.parse_args(argv)
    grid = A.read_frame(args.input, "grid")
    features = F.build(grid)
    print("Engineering smoke on a derived sample; not headline research results.")
    for h in (5, 30):
        result = run_horizon(grid, features, h)
        metrics = result["pooled_oos"]
        print(f"h={h:2d}s n={metrics['n']:5d} R2_zero={metrics['r2_zero']:+.5f} "
              f"IC={metrics['ic']:+.4f} RMSE={metrics['rmse_bp']:.4f} bp")


if __name__ == "__main__":
    main()
