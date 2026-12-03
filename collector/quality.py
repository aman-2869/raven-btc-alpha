"""Offline data-quality report over completed Parquet files.

    python -m collector.quality --input data/raw --logs logs --output reports/data_quality.md \
        [--start 2026-11-30T12:00:00Z] [--end 2026-12-03T12:00:00Z] [--gap-threshold 10]

What it measures, per stream (venue x channel):

* rows, files, bytes; rows per UTC date/hour
* capture span (first/last ``ts_local``) and **coverage**: span minus every
  inter-message interval longer than ``--gap-threshold`` seconds. Gaps are
  measured on local receive time from the data itself, so they include
  disconnects, crashes, process downtime between runs and laptop sleep.
  A long interval is evidence of missing data, not proof (a market can be
  quiet); the threshold is a stated heuristic.
* **all-four coverage**: time inside the window where *no* stream was in a gap
* message-rate statistics from per-second counts
* duplicates / id regressions (in receive order); for aggTrade the exact number
  of skipped aggregate-trade ids (= trades lost); for bookTicker, update ids
  are not consecutive, so loss can only be *estimated* (gap time x mean rate)
* crossed / zero spreads, null exchange times (expected for spot bookTicker),
  apparent latency ``ts_local - ts_exchange`` quantiles and negative-latency
  counts (clock skew), local-clock regressions
* unreadable / corrupt files, listed explicitly
* operational events from ``events.jsonl``: disconnects by reason, reconnect
  seams, wall-clock jumps, restarts

Memory is bounded: files are read one at a time (only the needed columns),
state is carried across file boundaries, and distributions are kept as
histograms/per-second counters rather than raw values.

Scope note: this is an operational/data-quality tool. Once the research holdout
is fixed, run it with ``--end`` at the holdout boundary for anything beyond
pure health checks.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

STREAMS = [
    ("binance_spot", "bookTicker"),
    ("binance_spot", "aggTrade"),
    ("binance_um", "bookTicker"),
    ("binance_um", "aggTrade"),
]
ID_COL = {"bookTicker": "update_id", "aggTrade": "agg_id"}
LAT_CLIP_MS = (-10_000, 60_000)


def parse_utc(s: str | None) -> int | None:
    if s is None:
        return None
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1_000_000)


def iso(us: int | None) -> str:
    if us is None:
        return "-"
    return datetime.fromtimestamp(us / 1e6, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def hms(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s"


def _file_sort_key(p: Path):
    # part-<run_id>-<seq>.parquet ; run_id starts with a UTC timestamp => chronological
    stem = p.stem
    run, _, seq = stem[len("part-") :].rpartition("-")
    return (run, int(seq) if seq.isdigit() else 0)


def list_files(root: Path, venue: str, channel: str) -> list[Path]:
    base = root / channel / f"venue={venue}"
    if not base.exists():
        return []
    return sorted(base.rglob("part-*.parquet"), key=_file_sort_key)


@dataclass
class StreamStats:
    venue: str
    channel: str
    files: int = 0
    bytes: int = 0
    rows: int = 0
    corrupt: list = field(default_factory=list)
    first_us: int | None = None
    last_us: int | None = None
    gaps: list = field(default_factory=list)  # (start_us, end_us) intervals longer than threshold
    gap_hist: Counter = field(default_factory=Counter)  # ">1s", ">5s", ...
    per_second: Counter = field(default_factory=Counter)
    per_hour: Counter = field(default_factory=Counter)  # "YYYY-MM-DD HH" -> rows
    bytes_per_hour: Counter = field(default_factory=Counter)
    duplicate_ids: int = 0
    id_regressions: int = 0
    agg_ids_missing: int = 0
    agg_id_jumps: list = field(default_factory=list)  # (ts_us, missing) largest
    ts_local_regressions: int = 0
    null_ts_exchange: int = 0
    negative_latency: int = 0
    latency_ms: Counter = field(default_factory=Counter)
    crossed: int = 0
    zero_spread: int = 0
    zero_qty: int = 0
    flags_nonzero: int = 0
    runs: set = field(default_factory=set)

    @property
    def key(self) -> str:
        return f"{self.venue}.{self.channel}"


GAP_BUCKETS = (1, 5, 10, 30, 60, 300)


def _count(mask) -> int:
    v = pc.sum(mask).as_py()
    return int(v or 0)


def scan_stream(
    root: Path, venue: str, channel: str, start_us: int | None, end_us: int | None, gap_threshold_s: float
) -> StreamStats:
    st = StreamStats(venue, channel)
    thr_us = int(gap_threshold_s * 1e6)
    id_col = ID_COL[channel]
    cols = ["ts_local", "ts_exchange", id_col, "flags", "run_id"]
    cols += ["bid_px", "ask_px", "bid_qty", "ask_qty"] if channel == "bookTicker" else ["qty"]
    prev_ts = prev_id = None
    for f in list_files(root, venue, channel):
        try:
            t = pq.read_table(f, columns=cols)
        except Exception as e:  # corrupt or unreadable: report, never skip silently
            st.corrupt.append((str(f), repr(e)[:200]))
            continue
        if start_us is not None or end_us is not None:
            mask = None
            if start_us is not None:
                mask = pc.greater_equal(t["ts_local"], start_us)
            if end_us is not None:
                m2 = pc.less(t["ts_local"], end_us)
                mask = m2 if mask is None else pc.and_(mask, m2)
            t = t.filter(mask)
        if t.num_rows == 0:
            continue
        st.files += 1
        size = f.stat().st_size
        st.bytes += size
        st.rows += t.num_rows
        st.runs.update(pc.unique(t["run_id"]).to_pylist())
        ts = t["ts_local"].combine_chunks()  # vector kernels (pairwise_diff) need a contiguous array
        ids = t[id_col].combine_chunks()
        mm = pc.min_max(ts).as_py()
        st.first_us = mm["min"] if st.first_us is None else min(st.first_us, mm["min"])
        st.last_us = mm["max"] if st.last_us is None else max(st.last_us, mm["max"])
        parts = dict(p.split("=", 1) for p in f.parts if "=" in p)
        hour_key = f"{parts.get('date')} {parts.get('hour')}"
        st.per_hour[hour_key] += t.num_rows
        st.bytes_per_hour[hour_key] += size

        # inter-arrival gaps (receive order), including the seam with the previous file
        first_ts, first_id = ts[0].as_py(), ids[0].as_py()
        boundary = []
        if prev_ts is not None:
            if first_ts < prev_ts:
                st.ts_local_regressions += 1
            else:
                boundary.append((prev_ts, first_ts))
        d = pc.pairwise_diff(ts)
        st.ts_local_regressions += _count(pc.less(d, 0))
        big = pc.greater(d, 1_000_000)  # > 1 s
        if _count(big):
            idx = pc.indices_nonzero(big).to_pylist()
            tsl = ts.to_pylist()
            for i in idx:
                boundary.append((tsl[i - 1], tsl[i]))
        for a, b in boundary:
            gap = b - a
            for bucket in GAP_BUCKETS:
                if gap > bucket * 1_000_000:
                    st.gap_hist[f">{bucket}s"] += 1
            if gap > thr_us:
                st.gaps.append((a, b))

        # ids, in receive order
        did = pc.pairwise_diff(ids)
        st.duplicate_ids += _count(pc.equal(did, 0))
        st.id_regressions += _count(pc.less(did, 0))
        if prev_id is not None:
            bd = first_id - prev_id
            st.duplicate_ids += bd == 0
            st.id_regressions += bd < 0
            if channel == "aggTrade" and bd > 1:
                st.agg_ids_missing += bd - 1
                st.agg_id_jumps.append((first_ts, bd - 1))
        if channel == "aggTrade":
            jumps = pc.greater(did, 1)
            if _count(jumps):
                idx = pc.indices_nonzero(jumps).to_pylist()
                dl, tsl = did.to_pylist(), ts.to_pylist()
                for i in idx:
                    st.agg_ids_missing += dl[i] - 1
                    st.agg_id_jumps.append((tsl[i], dl[i] - 1))

        # per-second counts
        secs = pc.divide(ts, 1_000_000)
        vc = pc.value_counts(secs)
        for v, c in zip(vc.field("values").to_pylist(), vc.field("counts").to_pylist()):
            st.per_second[v] += c

        # timestamps
        ex = t["ts_exchange"]
        st.null_ts_exchange += ex.null_count
        if ex.null_count < t.num_rows:
            lat = pc.subtract(ts, ex)
            st.negative_latency += _count(pc.less(lat, 0))
            lat_ms = pc.divide(lat, 1000)
            lat_ms = pc.max_element_wise(pc.min_element_wise(lat_ms, LAT_CLIP_MS[1]), LAT_CLIP_MS[0])
            vc = pc.value_counts(pc.drop_null(lat_ms))
            for v, c in zip(vc.field("values").to_pylist(), vc.field("counts").to_pylist()):
                if v is not None:
                    st.latency_ms[v] += c

        # anomalies
        st.flags_nonzero += _count(pc.not_equal(t["flags"], 0))
        if channel == "bookTicker":
            st.crossed += _count(pc.greater(t["bid_px"], t["ask_px"]))
            st.zero_spread += _count(pc.equal(t["bid_px"], t["ask_px"]))
            st.zero_qty += _count(pc.or_(pc.equal(t["bid_qty"], 0), pc.equal(t["ask_qty"], 0)))
        else:
            st.zero_qty += _count(pc.equal(t["qty"], 0))

        prev_ts, prev_id = ts[-1].as_py(), ids[-1].as_py()
    return st


def _hist_quantiles(hist: Counter, qs=(0.01, 0.5, 0.9, 0.99, 0.999)) -> dict[str, float] | None:
    total = sum(hist.values())
    if not total:
        return None
    out, acc, keys = {}, 0, sorted(hist)
    targets = [(q, q * total) for q in qs]
    ti = 0
    for k in keys:
        acc += hist[k]
        while ti < len(targets) and acc >= targets[ti][1]:
            out[f"p{targets[ti][0] * 100:g}"] = k
            ti += 1
    return out


def _union_length(intervals: list[tuple[int, int]]) -> int:
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def summarize_events(log_dir: Path, start_us: int | None, end_us: int | None) -> dict:
    path = log_dir / "events.jsonl"
    out = {"present": path.exists(), "counts": Counter(), "disconnect_reasons": Counter(), "seams": [], "runs": [],
           "clock_jumps": [], "previous_run": []}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            out["counts"]["unparseable_line"] += 1
            continue
        ts = parse_utc(e.get("ts_utc"))
        if ts is not None and ((start_us and ts < start_us) or (end_us and ts >= end_us)):
            continue
        ev = e.get("event")
        out["counts"][ev] += 1
        if ev == "disconnected" and e.get("reason") != "shutdown requested":
            reason = str(e.get("reason", ""))
            reason = reason.split(":")[0] if "SSL" in reason or "Error" in reason[:40] else reason[:70]
            out["disconnect_reasons"][(e.get("connection"), reason)] += 1
        elif ev == "first_message" and e.get("gap_since_previous_message_s") is not None:
            out["seams"].append((e.get("ts_utc"), e.get("stream"), e["gap_since_previous_message_s"], e.get("agg_ids_missing")))
        elif ev == "run_start":
            out["runs"].append((e.get("ts_utc"), e.get("run_id")))
        elif ev == "wall_clock_jump":
            out["clock_jumps"].append((e.get("ts_utc"), e.get("wall_delta_s"), e.get("mono_delta_s")))
        elif ev == "previous_run":
            out["previous_run"].append((e.get("ts_utc"), e.get("previous_status"), e.get("downtime_since_last_persisted_s")))
    return out


def build_report(stats: list[StreamStats], events: dict, *, start_us, end_us, gap_threshold_s: float, root: Path) -> str:
    L: list[str] = []
    gen = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    L.append("# Data-quality report\n")
    L.append(f"Generated {gen} from completed Parquet files under `{root}`.  ")
    L.append(f"Window: {iso(start_us) if start_us else 'all data'} → {iso(end_us) if end_us else 'end of data'} (UTC, on local receive time).  ")
    L.append(f"Gap definition: an interval longer than **{gap_threshold_s:g} s** between consecutive received messages of a stream (receive order). "
             "This includes disconnects, process downtime and machine sleep; a long interval is evidence of loss, not proof.\n")

    have = [s for s in stats if s.rows]
    if not have:
        L.append("**No data found.**\n")
        return "\n".join(L)
    w0 = start_us if start_us is not None else min(s.first_us for s in have)
    w1 = end_us if end_us is not None else max(s.last_us for s in have)
    window = max(w1 - w0, 1)

    # --- summary table
    L.append("## Summary per stream\n")
    L.append("| stream | rows | files | MB | first (UTC) | last (UTC) | span | gaps > thr | gap time | max gap | coverage | runs |")
    L.append("|---|---:|---:|---:|---|---|---|---:|---|---|---:|---:|")
    all_gap_intervals = []
    for s in stats:
        if not s.rows:
            L.append(f"| {s.key} | 0 | 0 | 0 | - | - | - | - | - | - | **0%** | 0 |")
            all_gap_intervals.append((w0, w1))
            continue
        # leading / trailing absence inside the window also counts as uncovered
        lead = [(w0, s.first_us)] if s.first_us - w0 > gap_threshold_s * 1e6 else []
        trail = [(s.last_us, w1)] if w1 - s.last_us > gap_threshold_s * 1e6 else []
        ivs = lead + s.gaps + trail
        all_gap_intervals += ivs
        gap_us = _union_length(ivs)
        maxgap = max((b - a for a, b in ivs), default=0)
        cov = 100 * (1 - gap_us / window)
        L.append(
            f"| {s.key} | {s.rows:,} | {s.files:,} | {s.bytes / 1e6:,.1f} | {iso(s.first_us)} | {iso(s.last_us)} | "
            f"{hms((s.last_us - s.first_us) / 1e6)} | {len(s.gaps)} | {hms(gap_us / 1e6)} | {hms(maxgap / 1e6)} | {cov:.3f}% | {len(s.runs)} |"
        )
    all_cov = 100 * (1 - _union_length(all_gap_intervals) / window)
    total_bytes = sum(s.bytes for s in stats)
    L.append("")
    L.append(f"* Window length: **{hms(window / 1e6)}**. All-four-stream coverage (no stream in a gap): **{all_cov:.3f}%**.")
    L.append(f"* Total size: **{total_bytes / 1e9:.3f} GB**, i.e. {total_bytes / 1e9 / (window / 86_400e6):.2f} GB per day of window.")
    corrupt = [c for s in stats for c in s.corrupt]
    L.append(f"* Corrupt/unreadable files: **{len(corrupt)}**" + ("" if not corrupt else " (listed below)") + ".\n")

    # --- loss
    L.append("## Data loss\n")
    L.append("| stream | exact loss (aggTrade ids skipped) | estimated loss (gap time × mean rate) |")
    L.append("|---|---:|---:|")
    for s in have:
        span_s = max((s.last_us - s.first_us) / 1e6, 1)
        rate = s.rows / span_s
        gap_s = sum(b - a for a, b in s.gaps) / 1e6
        exact = f"{s.agg_ids_missing:,}" if s.channel == "aggTrade" else "n/a (ids not consecutive)"
        L.append(f"| {s.key} | {exact} | ~{rate * gap_s:,.0f} (estimate) |")
    L.append("")

    # --- rates
    L.append("## Message rates (messages per second, from per-second counts; seconds with zero messages included)\n")
    L.append("| stream | mean | p50 | p90 | p99 | max | seconds with 0 msgs |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for s in have:
        first_s, last_s = s.first_us // 1_000_000, s.last_us // 1_000_000
        n_secs = last_s - first_s + 1
        zero = n_secs - len(s.per_second)
        hist = Counter(s.per_second.values())
        hist[0] += zero
        q = _hist_quantiles(hist, (0.5, 0.9, 0.99)) or {}
        L.append(f"| {s.key} | {s.rows / n_secs:.1f} | {q.get('p50', 0)} | {q.get('p90', 0)} | {q.get('p99', 0)} | "
                 f"{max(s.per_second.values()):,} | {zero:,} |")
    L.append("")

    # --- gaps histogram
    L.append("## Inter-message intervals longer than ...\n")
    L.append("| stream | " + " | ".join(f">{b}s" for b in GAP_BUCKETS) + " |")
    L.append("|---|" + "---:|" * len(GAP_BUCKETS))
    for s in have:
        L.append(f"| {s.key} | " + " | ".join(str(s.gap_hist.get(f'>{b}s', 0)) for b in GAP_BUCKETS) + " |")
    L.append("")
    longest = sorted(((b - a, a, b, s.key) for s in have for a, b in s.gaps), reverse=True)[:15]
    if longest:
        L.append("Longest gaps:\n")
        L.append("| stream | from (UTC) | to (UTC) | duration |")
        L.append("|---|---|---|---|")
        for d, a, b, k in longest:
            L.append(f"| {k} | {iso(a)} | {iso(b)} | {hms(d / 1e6)} |")
        L.append("")

    # --- anomalies
    L.append("## Anomalies and timestamps\n")
    L.append("| stream | duplicate ids | id regressions | ts_local regressions | crossed | zero spread | zero qty | rows with flags | null ts_exchange |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in have:
        cr = f"{s.crossed:,}" if s.channel == "bookTicker" else "-"
        zs = f"{s.zero_spread:,}" if s.channel == "bookTicker" else "-"
        L.append(f"| {s.key} | {s.duplicate_ids:,} | {s.id_regressions:,} | {s.ts_local_regressions:,} | {cr} | {zs} | "
                 f"{s.zero_qty:,} | {s.flags_nonzero:,} | {s.null_ts_exchange:,} ({100 * s.null_ts_exchange / s.rows:.1f}%) |")
    L.append("")
    L.append("Null `ts_exchange` on spot bookTicker is expected: Binance's spot bookTicker payload carries no event time.\n")
    L.append("Apparent latency `ts_local − ts_exchange` (ms). This is network delay **plus clock offset** between this machine and Binance; "
             "negative values mean the local clock is behind.\n")
    L.append("| stream | p1 | p50 | p90 | p99 | p99.9 | negative |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for s in have:
        q = _hist_quantiles(s.latency_ms)
        if not q:
            L.append(f"| {s.key} | - | - | - | - | - | - |")
            continue
        L.append(f"| {s.key} | {q['p1']} | {q['p50']} | {q['p90']} | {q['p99']} | {q['p99.9']} | {s.negative_latency:,} |")
    L.append("")
    big_jumps = sorted((m, ts, s.key) for s in have for ts, m in s.agg_id_jumps)[-10:][::-1]
    if big_jumps:
        L.append("Largest aggregate-trade id jumps:\n")
        L.append("| stream | at (UTC) | ids skipped |")
        L.append("|---|---|---:|")
        for m, ts, k in big_jumps:
            L.append(f"| {k} | {iso(ts)} | {m:,} |")
        L.append("")

    # --- operations
    L.append("## Operational events (from events.jsonl)\n")
    if not events["present"]:
        L.append("_No events.jsonl found._\n")
    else:
        c = events["counts"]
        L.append(f"Runs started: {c.get('run_start', 0)}, disconnects: {c.get('disconnected', 0)} (including clean shutdowns), "
                 f"silence warnings: {c.get('stream_silence_warning', 0)}, wall-clock jumps: {c.get('wall_clock_jump', 0)}, "
                 f"malformed messages logged: {c.get('malformed_message', 0)}, unrouted: {c.get('unrouted_message', 0)}, "
                 f"server shutdown notices: {c.get('server_shutdown_notice', 0)}, fatal task exits: {c.get('fatal_task_exit', 0)}.\n")
        if events["disconnect_reasons"]:
            L.append("| connection | disconnect reason | count |")
            L.append("|---|---|---:|")
            for (conn, reason), n in events["disconnect_reasons"].most_common(20):
                L.append(f"| {conn} | {reason} | {n} |")
            L.append("")
        if events["seams"]:
            gaps = [g for _, _, g, _ in events["seams"]]
            L.append(f"Reconnect seams: {len(gaps)}; median gap {sorted(gaps)[len(gaps) // 2]:.3f} s, max {max(gaps):.3f} s.\n")
        for ts, status, down in events["previous_run"]:
            L.append(f"* Restart at {ts}: previous run status `{status}`; time since its last durable row (s): {down}")
        for ts, wd, md in events["clock_jumps"]:
            L.append(f"* Wall-clock jump at {ts}: wall Δ {wd}s vs monotonic Δ {md}s")
        L.append("")

    # --- hourly
    L.append("## Rows per UTC hour\n")
    hours = sorted({h for s in have for h in s.per_hour})
    L.append("| date hour | " + " | ".join(s.key for s in stats) + " | MB |")
    L.append("|---|" + "---:|" * (len(stats) + 1))
    for h in hours:
        mb = sum(s.bytes_per_hour.get(h, 0) for s in stats) / 1e6
        L.append(f"| {h} | " + " | ".join(f"{s.per_hour.get(h, 0):,}" for s in stats) + f" | {mb:.1f} |")
    L.append("")
    if corrupt:
        L.append("## Corrupt / unreadable files\n")
        for path, err in corrupt:
            L.append(f"* `{path}`: {err}")
        L.append("")
    return "\n".join(L)


def run_report(root: Path, log_dir: Path | None, start_us, end_us, gap_threshold_s: float) -> tuple[str, list[StreamStats]]:
    stats = [scan_stream(root, v, c, start_us, end_us, gap_threshold_s) for v, c in STREAMS]
    events = summarize_events(log_dir, start_us, end_us) if log_dir else {"present": False}
    return build_report(stats, events, start_us=start_us, end_us=end_us, gap_threshold_s=gap_threshold_s, root=root), stats


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m collector.quality", description="Offline data-quality report over completed Parquet files.")
    p.add_argument("--input", type=Path, default=Path("data/raw"))
    p.add_argument("--logs", type=Path, default=Path("logs"), help="directory containing events.jsonl")
    p.add_argument("--output", type=Path, default=Path("reports/data_quality.md"))
    p.add_argument("--start", help="UTC ISO time, inclusive (e.g. 2026-11-30T12:00:00Z)")
    p.add_argument("--end", help="UTC ISO time, exclusive")
    p.add_argument("--gap-threshold", type=float, default=10.0, help="seconds between messages that count as a gap")
    a = p.parse_args(argv)
    report, stats = run_report(a.input, a.logs, parse_utc(a.start), parse_utc(a.end), a.gap_threshold)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nwritten to {a.output}")
    return 0 if all(s.rows for s in stats) and not any(s.corrupt for s in stats) else 1


if __name__ == "__main__":
    sys.exit(main())
