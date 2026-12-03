"""CLI entry point: ``python -m collector --help``.

Runs the mandatory BBO + aggTrade collector. The supervisor (signal handling,
task supervision, ordered shutdown) lives in app.py and is shared with the
optional depth collector (``python -m collector.depth``).
"""

from __future__ import annotations

import sys

from .app import launch
from .config import config_from_args


def main(argv: list[str] | None = None) -> int:
    return launch(config_from_args(argv))


if __name__ == "__main__":
    sys.exit(main())
