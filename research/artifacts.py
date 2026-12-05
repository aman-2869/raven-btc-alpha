"""Versioned, atomic research artifacts; stale outputs fail closed.

The metadata travels inside Parquet, so copying a frame cannot lose its source
identity. This is a reproducibility check, not a security boundary against code
that deliberately bypasses the research loaders.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import tempfile
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
KEY = b"raven_artifact"
VERSION = 1


def source_signature() -> str:
    h = hashlib.sha256()
    for path in sorted((ROOT / "research").glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def environment() -> dict:
    packages = ("numpy", "pandas", "pyarrow", "scipy", "lightgbm", "xgboost", "catboost")
    return {"python": platform.python_version(), **{p: importlib.metadata.version(p) for p in packages}}


def metadata(path: Path, kind: str | None = None) -> dict:
    raw = (pq.read_metadata(path).metadata or {}).get(KEY)
    if raw is None:
        raise ValueError(f"{path}: unversioned artifact from before the audit; rebuild it")
    meta = json.loads(raw)
    if meta.get("version") != VERSION or meta.get("code") != source_signature():
        raise ValueError(f"{path}: stale artifact for different research code; rebuild it")
    if kind is not None and meta.get("kind") != kind:
        raise ValueError(f"{path}: expected {kind} artifact")
    return meta


def check_development(frame: pd.DataFrame, step_us: int = 1_000_000) -> None:
    from research import data as D

    t = frame["t"].to_numpy() if "t" in frame else frame.index.to_numpy()
    if not len(t) or not np.issubdtype(t.dtype, np.integer) or not np.all(np.diff(t) > 0):
        raise ValueError("artifact times must be nonempty, unique, increasing integers")
    if t[-1] * step_us >= D._to_us(D.holdout_start()):
        raise ValueError("derived artifact reaches the frozen holdout")


def write_frame(path: Path, frame: pd.DataFrame, kind: str, **details) -> dict:
    if source_signature() != LOADED_CODE:
        raise ValueError("research code changed while this process was running; restart the command")
    step_us = details.get("step_us", 1_000_000)
    check_development(frame, step_us)
    meta = {"version": VERSION, "kind": kind, "code": source_signature(), "id": uuid.uuid4().hex,
            "created_utc": pd.Timestamp.now(tz="UTC").isoformat(), "environment": environment(), **details}
    table = pa.Table.from_pandas(frame)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), KEY: json.dumps(meta).encode()})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".raven-", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        pq.write_table(table, temporary, compression="zstd")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return meta


def read_frame(path: Path, kind: str, **expected) -> pd.DataFrame:
    meta = metadata(path, kind)
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"{path}: mismatched {key}; rebuild outputs on the same input")
    frame = pd.read_parquet(path)
    check_development(frame, meta.get("step_us", 1_000_000))
    return frame


def align_predictions(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Comparisons require the same times, fold assignments and target values."""
    base = next(iter(frames.values()))[["t", "fold", "y"]]
    for name, frame in frames.items():
        if not frame[["t", "fold", "y"]].reset_index(drop=True).equals(base.reset_index(drop=True)):
            raise ValueError(f"{name}: predictions have different times, folds or targets")
        if not np.isfinite(frame["yhat"]).all():
            raise ValueError(f"{name}: nonfinite predictions")
    return base


LOADED_CODE = source_signature()
