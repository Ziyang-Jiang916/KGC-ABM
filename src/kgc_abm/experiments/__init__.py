"""Orchestration helpers for reports, audit bundles, and visibility checks.

Each module is a thin orchestrator that reuses the existing simulation
engine, communication manager, and interview audit. None of them mutate
core engine logic.
"""
