# Collector: runbook and design notes

A live recorder for Binance **BTCUSDT spot** and **BTCUSDT USDⓈ-M perpetual** `bookTicker` (best bid/offer) and
`aggTrade` (aggregate trades). It writes every received event to typed, zstd-compressed Parquet, partitioned by
stream / venue / symbol / UTC date / UTC hour. Public endpoints only: no account, API key or trading.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q                                   # unit tests, no network
python -m collector --help
python -m collector --output data/raw --duration 120  # 2-minute live smoke test
python -m collector.check --input data/raw            # all four streams present and fresh?
python -m collector.quality --input data/raw --logs logs --output reports/data_quality.md
```

Long capture on macOS (run it in its own terminal, keep the lid open and the charger connected):

```bash
caffeinate -i .venv/bin/python -m collector --output data/raw
```

`caffeinate -i` prevents idle sleep while the collector runs. It does **not** prevent sleep when the lid closes.
On Linux use `systemd-inhibit --what=idle:sleep .venv/bin/python -m collector --output data/raw`. On Windows set
Power & Sleep to "Never" while capturing.

Stop with **Ctrl-C** (or `kill -TERM <pid>`). The collector then stops reading, flushes every buffer to Parquet,
writes the final manifest and exits with status 0. Exit status 1 means a fatal error, such as a failed Parquet
write. A second collector pointed at the same `--output` refuses to start, because the root is locked through
`data/raw/.collector.lock`.

Where things go:

| Path | Contents |
|---|---|
| `data/raw/<channel>/venue=<v>/symbol=<s>/date=YYYY-MM-DD/hour=HH/part-<run_id>-<seq>.parquet` | market data |
| `data/raw/_runs/<run_id>.json` | run manifest: config, counts, last durable row per stream, status |
| `data/raw/_quarantine/` | temp files left by a crash; moved here at startup, never deleted |
| `logs/collector-<run_id>.log` | human-readable log, with a HEALTH line every 30 s |
| `logs/health.jsonl` | structured health summary every 30 s |
| `logs/events.jsonl` | operational events: connects, disconnects with reason, reconnect seams with gap length, silence warnings, clock jumps, start/stop |

## Routing (verified 2026-11-30)

| Connection | URL | Streams |
|---|---|---|
| `spot` | `wss://stream.binance.com:9443/stream?streams=btcusdt@bookTicker/btcusdt@aggTrade` | spot BBO + trades (combined, wrapped) |
| `um_public` | `wss://fstream.binance.com/public/ws/btcusdt@bookTicker` | perp BBO (raw) |
| `um_market` | `wss://fstream.binance.com/market/ws/btcusdt@aggTrade` | perp trades (raw) |

`--spot-host mirror` switches spot to `wss://data-stream.binance.vision`, Binance's market-data-only endpoint.

Why the futures connections are split: Binance's 2026 WebSocket change moved high-frequency public data
(`bookTicker`, `depth`) to `/public` and regular market data (`aggTrade`, `markPrice`) to `/market`. The legacy
`/ws` and `/stream` URLs were retired on 2026-04-23, and "connections that do not include a routed path … will
only receive data from the Public endpoint." An `aggTrade` subscription on `/public` would connect without error
and deliver nothing. That is why every stream has its own watchdog (below).

Live probe on 2026-11-30, before writing code: all four URLs delivered data. The payload shapes it showed:

* spot `bookTicker`: `{"u","s","b","B","a","A"}`. There is no `e`, `E` or `T`, so routing uses the combined-stream
  wrapper's `stream` field and `ts_exchange` is null.
* perp `bookTicker`: `{"e","u","s","ps","b","B","a","A","T","E","st"}`.
* spot `aggTrade`: `{"e","E","s","a","p","q","f","l","T","m","M"}`. The docs mark `M` as "ignore".
* perp `aggTrade`: `{"e","E","a","s","p","q","nq","f","l","T","m","st"}`. The pages read did not document
  `nq` or `st`. `nq` is stored as-is in a nullable column and is not interpreted; `st` is not stored.

Official sources:
* Spot streams: <https://developers.binance.com/en/docs/products/spot/web-socket-streams>. It covers endpoints,
  the 24 h connection limit, a server ping every 20 s with a 1-minute pong deadline, the 5 incoming msgs/s limit,
  and spot local-book management.
* USD-M connect: <https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/Connect>.
  It covers the 24 h limit, a server ping every 3 min with a 10-minute pong deadline, and 10 incoming msgs/s.
* USD-M routing change: <https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/Important-WebSocket-Change-Notice>
* USD-M local book: <https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/How-to-manage-a-local-order-book-correctly>

## Module map

| Module | Responsibility |
|---|---|
| `config.py` | Endpoints, stream specs, every tunable, the CLI parser. The only place URLs live. |
| `schema.py` | Explicit Arrow schemas; pure parsers (payload dict → typed row or `ParseError`); anomaly flags. No I/O. |
| `streams.py` | One reconnecting receive loop per connection: stamps `ts_local`, routes, parses, buffers; runs the per-stream silence watchdog. |
| `writer.py` | Buffers rows per (stream, UTC hour); a single writer thread does atomic Parquet writes; backpressure. |
| `health.py` | Counters, the 30 s heartbeat (`health.jsonl`), the event journal (`events.jsonl`), the run manifest. |
| `app.py` | Shared supervisor: run id, logging, output-root lock, signals, task supervision, ordered shutdown, fatal-error exit. |
| `__main__.py` | CLI entry point for the mandatory collector (`python -m collector`). |
| `book.py` | Pure order-book synchronisation: venue-specific snapshot/diff rules, exact-price book, top-N with validity and availability time. No I/O. |
| `depth.py` | Optional depth collector (`python -m collector.depth`), run as a separate process: diff stream, rate-limited REST snapshots, writes `depthDiff` / `depthSnapshot` / `bookTop`. |
| `bybit.py` | Optional Bybit collector (`python -m collector.bybit`), separate process: BTCUSDT spot and USDT perpetual best bid/ask and trades, with Bybit's own timestamps. Schemas and parsers live in the same module. |
| `check.py` | Quick check that captured data exists and is fresh, per stream (`--depth`, `--bybit` for the other roots). |
| `quality.py` | Offline data-quality report (markdown): coverage, gaps, rates, loss, anomalies, latency, corrupt files, operational events. Reads one file at a time, so memory stays bounded. |

## Design decisions and why

**Receive timestamp.** `ts_local = time.time_ns() // 1000` runs on the line right after `async for raw in ws`
yields a complete message, before `json.loads`, routing, logging or buffering. It is *application* receive time:
a message can wait briefly in kernel or library buffers, and more so if the event loop is busy. It is not NIC
arrival time. `recv_seq` is a process-wide counter assigned at the same moment, so messages that share a
microsecond keep their arrival order. Monotonic time (`time.monotonic`) drives timeouts, ages and rates only;
it is never stored as a timestamp.

**Exchange timestamps.** `ts_exchange` comes from event time `E` and `ts_trade` from transaction time `T`. Both
arrive as integer milliseconds and are multiplied by 1000 exactly once, in `schema._ts_ms_to_us`. A value outside
2017–2100 *as milliseconds* is rejected, so a unit change upstream fails loudly instead of being guessed at.
Spot `bookTicker` has no exchange time, so the column is a genuine null.
`ts_local - ts_exchange` is *apparent* latency: network delay plus the skew between our clock and Binance's.
The smoke test measured a p50 of about 115 ms. Rows where the exchange time is later than local time get
`FLAG_EXCHANGE_AFTER_LOCAL`. Keep macOS automatic time sync enabled (System Settings → General → Date & Time).
The collector never changes the clock. Each heartbeat compares wall-clock and monotonic deltas and logs a
`wall_clock_jump` event if they differ by more than 1 s.

**Schema.** The schema follows Appendix B and adds a few columns:

* `ts_trade`
* `first_trade_id` and `last_trade_id` (trades)
* `nq`
* `run_id`
* `session_id`: the connection attempt number for that connection within the run
* `recv_seq`
* `flags`

Every column type is explicit, so a batch with all-null `ts_exchange` keeps type int64, and no numbers are stored
as strings. `venue` and `symbol` are stored both in the file and as Hive partition directories. Both are strings,
and `pyarrow.dataset(..., partitioning="hive")` unifies them; this is tested. `is_buyer_maker` is stored exactly
as sent: `True` means the buyer was the maker, so the aggressor **sold**.

**Validation and anomalies.** Rows that cannot be used are counted per stream as `malformed`, with up to 5
examples written to `events.jsonl`, and are never written as data. That covers a missing field, a non-numeric
value, a non-finite or non-positive price, a negative size, the wrong symbol or an implausible timestamp.
Rows that parse but look odd are **kept and flagged** in the `flags` bitmask; nothing is corrected:

| Bit | Name | Meaning |
|---|---|---|
| 1 | `crossed` | bid > ask |
| 2 | `zero_spread` | bid == ask |
| 4 | `zero_qty` | a size of exactly 0 |
| 8 | `exchange_after_local` | exchange time later than local receive time (clock skew) |
| 16 | `duplicate_id` | same `update_id`/`agg_id` as the previous message of the stream |
| 32 | `id_regression` | id lower than the previous message |
| 64 | `id_gap` | aggTrade only: `agg_id` jumped by more than 1, i.e. trades were missed |
| 128 | `local_clock_regression` | `ts_local` went backwards (wall-clock step) |

Duplicate and out-of-order rows stay in the raw data; deduplication is a downstream decision. `bookTicker` update
IDs are not consecutive by design, so jumps there are *not* treated as gaps. Aggregate trade IDs are consecutive
per symbol, so the number of missed IDs across a reconnect is counted exactly: `agg_ids_missing` in the health
log and manifest.

**Partitioning and durability.**
* Rows are buffered per (stream, UTC hour of `ts_local`), so a file never straddles an hour.
* A buffer is flushed every 30 s, at 25,000 rows, or as soon as its hour ends; both thresholds are configurable.
* Each flush is written to `.part-….parquet.tmp` in the destination directory, fsynced, and checked by re-reading
  the footer's row count. Only then is it renamed atomically (`os.replace`) to its final name, followed by a
  directory fsync.
* Readers never see a partial file: pyarrow datasets skip dot-files.
* File names contain the run id and a sequence number, so restarts never collide, and an existing file is never
  overwritten.
* An hourly partition limits a crash to losing at most the unflushed ~30 s tail.

**Non-blocking writes.** Arrow conversion, zstd compression and fsync run in one dedicated writer thread, so
compression never stalls the receive loops. Writes are sequential, which keeps memory use and ordering simple.

**Backpressure, not silent loss.** `pending_rows` counts rows accepted but not yet persisted. Above
`--max-pending-rows` (2,000,000 by default), the receive loops stop reading their sockets until the writer catches
up. This is logged and counted as `backpressure_waits`. If Binance then drops the connection, that shows up as a
logged disconnect with a measured gap, never as an invisible hole.

**Failure is loud.** A Parquet write that fails twice, for example on a full disk, marks the writer as failed.
The flusher task raises, the supervisor logs `fatal_task_exit`, stops every task and exits with status 1, and the
number of unpersisted rows is reported. Below `--min-free-gb-warn` (20 GB) each heartbeat raises an alert; below
`--min-free-gb-stop` (2 GB) the collector stops cleanly.

**TLS trust store.** Connections verify certificates against `certifi`'s CA bundle (`streams.make_ssl_context`),
not Python's default store. On 2026-11-30 the first long run failed with `CERTIFICATE_VERIFY_FAILED` on every
attempt. The cause: the python.org Python 3.12 build ships an empty CA directory
(`/Library/Frameworks/Python.framework/Versions/3.12/etc/openssl/`), and my test shell happened to set
`SSL_CERT_FILE` while the user's terminal did not. The certificate chain served was the genuine DigiCert chain,
so there was no interception. Verification is never disabled. Certificate errors keep retrying with backoff, with
a hint in the reason, so capture resumes by itself if the cause is fixed outside the process.

**Reconnects and keepalive.**
* The websockets library answers Binance's ping frames automatically, and we also send our own pings every 20 s
  with a 20 s timeout, which detects dead TCP connections. Pings do not prove data is flowing, though.
* A watchdog per connection judges **each stream independently**. A stream with no first message within 30 s,
  or silent for 60 s, forces a reconnect; a silence over 20 s logs a warning. A busy `bookTicker` therefore cannot
  hide a dead `aggTrade` on the same spot socket. Silence alone does not prove messages were lost.
* Reconnects use capped exponential backoff with jitter (1 s doubling to 60 s, multiplied by a random factor of
  0.5–1). The backoff resets only after a session of at least 60 s that delivered data. Binance's `serverShutdown`
  notice triggers an immediate reconnect.
* Binance closes every connection after 24 h. That shows up as a disconnect and a reconnect within about a
  second, and the seam is recorded as a `first_message` event carrying `gap_since_previous_message_s` and
  `agg_ids_missing`. Overlapping two connections during the handover was considered and left out for now, because
  it would add duplicate handling; the seam cost is measured instead.

**Restarts.** At startup the previous run's manifest shows its last durably persisted `ts_local` per stream and
whether it stopped cleanly. The gap is logged as a `previous_run` event. If the previous run crashed, rows it
received after its last durable write are lost, and that count is labelled unknown.

## Order-book depth (Phase 3, optional, separate process)

```bash
python -m collector.depth --output data/depth --log-dir logs/depth       # runs until Ctrl-C / SIGTERM
python -m collector.check --input data/depth --depth                      # freshness + book_valid counts
```

**Why a separate process.** Depth is a "should", not a "must". It runs with its own output root, its own lock and
its own logs. Starting, restarting or crashing it can never interrupt the mandatory BBO/trade capture, and the
mandatory collector never had to be restarted to add it.

**Routing.**
* Spot: `wss://stream.binance.com:9443/ws/btcusdt@depth@100ms`, with snapshots from
  `https://api.binance.com/api/v3/depth?limit=1000` (request weight 50).
* USD-M: `wss://fstream.binance.com/public/ws/btcusdt@depth@100ms` (depth is high-frequency public data, so it
  belongs on `/public`), with snapshots from `https://fapi.binance.com/fapi/v1/depth?limit=1000` (weight 20).

**Synchronisation** (`book.py`) follows each venue's own documented procedure. There is no generic rule shared
by both:

| step | spot | USD-M |
|---|---|---|
| buffer diffs, then fetch snapshot `L` | yes | yes |
| drop buffered diffs | `u <= L` | `u < L` |
| first applied diff must satisfy | `U <= L+1` (and `u > L`) | `U <= L <= u` |
| continuity afterwards | `U <= book_id+1`; a diff with `u < book_id` is stale and ignored | `pu == previous u` |
| on violation | invalidate, resync | invalidate, resync |

* Levels are keyed by exact `Decimal` prices parsed from the wire strings.
* Quantities are absolute; a quantity of 0 deletes the level, and deleting an unknown level is harmless.
* The whole book is kept internally, starting from a 1000-level snapshot, and the top 10 per side are output.

**Validity and the information boundary.**
* A book state is emitted only after the diff that bridges the snapshot has been applied.
* Each state carries `ts_available = max(receipt of the last diff applied, receipt of the snapshot response)`.
  Diffs buffered before the snapshot arrived are never back-dated. **Downstream as-of joins must use
  `ts_available`, not `ts_local`.**
* These all **invalidate the book immediately and trigger a resync** with a new snapshot:
  * a sequence break;
  * a crossed book;
  * a top-10 level outside the price band the snapshot covered (diffs only report changed levels, so the book is
    unknown outside that band);
  * a bad level;
  * a disconnect.

  An invalid marker row is written (`book_valid = false`, `invalid_reason`, no prices), so an as-of join never
  carries a stale book forward.
* Fewer than 10 known levels on a side is flagged (`flags & 1`, `book_valid = false`) rather than filled in.
* Each reconnect starts a fresh book, and `sync_id` counts successful synchronisations.
* Snapshot requests are rate-limited:
  * a minimum of 5 s apart;
  * exponential backoff on errors, up to 300 s;
  * `Retry-After` honoured on HTTP 418/429.

**Datasets**, all partitioned like the BBO/trade data under `data/depth/`:

| dataset | rows |
|---|---|
| `depthDiff` | every diff as received: `U`, `u`, `pu` (null on spot), and typed lists `bid_px`, `bid_qty`, `ask_px`, `ask_qty`. Enough to replay the book offline. |
| `depthSnapshot` | every REST snapshot, with `ts_request` (sent) and `ts_local` (response received) |
| `bookTop` | `ts_available`, `book_valid`, `invalid_reason`, `sync_id`, `update_id`, and `bid_px_1..10`, `bid_qty_1..10`, `ask_px_1..10`, `ask_qty_1..10` |

**Live validation** (2026-11-30, 45 s): both books synced about 1.3 s after start. The reconstructed spot
top-of-book was compared, as-of on receive time, with the bookTicker received independently by the main
collector. It matched exactly 424 times out of 429 (98.8%). The misses are expected: depth arrives in 100 ms
batches while bookTicker is real-time.

## Bybit (optional, separate process, for cross-exchange comparison)

```bash
python -m collector.bybit --output data/bybit --log-dir logs/bybit      # runs until Ctrl-C / SIGTERM
python -m collector.check --input data/bybit --bybit --last-hours 1
```

Why Bybit: of the venues probed live on 2026-11-30 (Bybit, OKX, Coinbase, Kraken, Bitget, Hyperliquid, Deribit),
it is the closest like-for-like to Binance: the same `BTCUSDT` symbol, USDT-quoted, with both spot and a USDT
perpetual. Price differences between the two are therefore not polluted by a USD/USDT conversion.

**Endpoints** (public, no authentication): `wss://stream.bybit.com/v5/public/spot` and `/v5/public/linear`, one
connection each, subscribed to `orderbook.1.BTCUSDT` and `publicTrade.BTCUSDT`. Keepalive: the library's protocol
pings plus Bybit's application ping `{"op":"ping"}` every 20 s. A subscription answered with `success: false` is
logged and retried with backoff.

**Datasets** under `data/bybit/`, partitioned like the Binance data:

| Dataset | Columns beyond the shared ones |
|---|---|
| `bbo` | `update_id` (`u`), `seq` (Bybit cross sequence), `bid_px`, `bid_qty`, `ask_px`, `ask_qty` |
| `trade` | `trade_id` (string as sent), `trade_id_num` (spot only), `seq`, `price`, `qty`, `is_buyer_maker`, `tick_direction` (perp only), `block_trade`, `rpi`, `msg_pos` (position within the message) |

**Timestamps.** The three timestamp columns mean the same thing as for Binance, so the venues can be compared
directly:

| Column | Binance | Bybit |
|---|---|---|
| `ts_local` | our receive time | our receive time |
| `ts_exchange` | event time `E` (when the push was produced) | message time `ts` |
| `ts_trade` | transaction time `T` (matching engine) | `cts` (book) / `T` (trades), matching engine |

Use `ts_trade` to line the venues up on their *own* clocks, which removes the difference in network distance
from this machine. Use `ts_local` for anything a strategy could have acted on. Caveats: the two exchanges' clocks
are not synchronised with each other to a known precision, and **Binance spot bookTicker has no exchange
timestamp at all**. A quote-to-quote comparison on exchange time is therefore possible for the perps (Binance
`T` vs Bybit `cts`), and for spot only through trades.

Measured live (2026-11-30): Bybit's `ts` is about 2 ms after `cts`/`T`; our receipt is about 110 ms after `ts`
(Binance: about 130 ms). Both figures include the unknown offset between our clock and the exchange's.

**What was verified live** (45 s run into a scratch directory, 2026-11-30 14:45 UTC): 8,647 rows, all persisted,
0 malformed, 0 flags, 0 missing ids. Over the same window the Binance spot mid was a median $2.35 above the Bybit
spot mid (range −$11.21 to +$11.40), a plausible cross-venue difference.

**Ids and gaps.** `orderbook.1` sends a full top-of-book every time (all 3,516 messages in a 45 s sample were
snapshots with one level per side). Anything else is rejected as malformed rather than half-applied. `u` rose by
exactly 1 per message in that sample, so a jump is flagged `id_gap` and counted as missed pushes. Bybit resends
an unchanged book every 3 s with the same `u`: those rows carry `duplicate_id` and are expected. Spot trade ids
were consecutive in the sample, so lost spot trades are counted exactly. Perp trade ids are UUIDs, so lost perp
trades cannot be counted; only `seq` regressions are flagged.

**Not like-for-like with Binance:** Bybit's `orderbook.1` is pushed at most every 10 ms, while Binance's
bookTicker is pushed on every change. Bybit therefore had about 17 times fewer spot quote rows in the same
window. The Bybit book can lag a real change by up to 10 ms before it is even sent.

## Disk budget

Measured on the 120 s live smoke test, 2026-11-30 11:18–11:20 UTC: 67,999 rows in 1.24 MB of zstd Parquet.
BBO took about 17.5 B/row and trades about 40 B/row, a rate of about **0.9 GB/day** for the four streams. That is
about 2.7 GB for 72 h and about 6.3 GB for a week, against 635 GB free. Message rates swing with market activity
(perp BBO ran at 320–640 msg/s), so I re-measured once the capture had run for a while.

**Measured over the whole capture (101.7 h, 30 Nov to 4 Dec):** the four required streams took 8.6 GB, or
**2.03 GB/day**, more than twice the smoke-test estimate. The 3 Dec sell-off alone raised message rates 3–5×.
The optional 10-level books took about 4.9 GB and Bybit about 1.7 GB. The total, about 15 GB for the week, was
never close to the disk limit. Flushing every 30 s produced about 12–16k part files per stream. Reading them is
slower than reading compacted files would be, but it never became a problem.

## Known limitations

* The quality report (`collector.quality`) covers the Binance datasets only; Bybit is checked with
  `collector.check --bybit` and the health/event logs in `logs/bybit/`.
* `ts_local` is application receive time, not kernel or NIC time, so event-loop stalls inflate it.
* Gaps at reconnect seams are measured, not filled: there is no overlapping handover.
* There is no protection against the laptop sleeping beyond the `caffeinate` instructions above. A sleep shows up
  in the logs as a `wall_clock_jump` and as gaps on every stream. `caffeinate -i` does not stop lid-close sleep:
  42 minutes were lost that way on 30 Nov. On a laptop, use `sudo pmset -a disablesleep 1` on mains power, and undo
  it afterwards.
* Freshness means "a message arrived recently", not "the stream is current". A stream can keep delivering while
  running seconds behind the exchange (12 episodes in the development data, up to 34 s). The collector records both
  timestamps, so this is detectable, but it is flagged downstream (`research/lateness.py`), not live.
* Depth books are rebuilt from 100 ms diff batches, so they lag bookTicker by up to about 100 ms. Use `ts_available`.
* `depthDiff` stores prices and sizes as float64 lists. Binance's decimal strings have fewer than 16 significant
  digits, so `Decimal(repr(x))` recovers them exactly for replay.
* The quality report treats a long interval between messages as a gap. A genuinely quiet market can look the same
  (see `--gap-threshold`), and only aggTrade loss can be counted exactly.
