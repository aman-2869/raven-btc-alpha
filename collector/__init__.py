"""Live Binance BTCUSDT spot + USD-M perpetual market-data collector.

Modules: config (endpoints/params), schema (Arrow schemas + parsers),
streams (receive/reconnect loops), writer (atomic Parquet), health
(counters/heartbeat/events/manifest), quality (offline report).
"""
