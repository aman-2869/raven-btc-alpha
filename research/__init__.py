"""Receive-time BTC research pipeline.

Features and labels use complete clock grids. All learned transformations fit
inside training splits. The frozen final 20% is excluded by development loaders;
derived artifacts carry code and input provenance. See docs/AUDIT.md for the
3 December audit and the status of historical results.
"""
