"""Project-level pytest conftest.

v5.2.1 follow-up: keep ``pytest -q`` deterministic, offline, and fast.

Concretely:

1. Force the ``Agg`` matplotlib backend BEFORE any test imports matplotlib,
   and route matplotlib's font/config cache to a per-process tmp directory
   so the OS-level cache cannot block test startup. We do **not** import
   matplotlib here - we just install the env vars - so tests that do not
   touch the figure pipeline never pay matplotlib's import cost.

2. Disable any real LLM calls by default. Tests that legitimately need
   live LLM access must explicitly opt in via ``KGC_ABM_RUN_LLM_INTEGRATION=1``.

3. Register the ``integration`` and ``slow`` markers so that running
   ``pytest -m "not integration"`` (or our default behaviour, which simply
   skips integration-gated tests via env vars) does not warn about
   unknown markers.
"""

from __future__ import annotations

import os
import sys
import tempfile


# ---- 1. matplotlib safety -------------------------------------------------
# Run BEFORE matplotlib is imported anywhere. If matplotlib is unavailable
# this is harmless; if it is available it will respect these env vars.
os.environ.setdefault("MPLBACKEND", "Agg")
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="kgc_abm_mplconfig_")


# ---- 2. offline / deterministic LLM defaults -----------------------------
# By default, tests must NEVER call a real LLM API. Tests that genuinely
# require a live LLM must opt in by setting KGC_ABM_RUN_LLM_INTEGRATION=1.
os.environ.setdefault("KGC_ABM_DISABLE_LIVE_LLM", "1")
# Strip any stray API keys so an accidental live call hard-fails rather
# than silently going to production.
if os.environ.get("KGC_ABM_DISABLE_LIVE_LLM") == "1" and os.environ.get(
    "KGC_ABM_RUN_LLM_INTEGRATION"
) != "1":
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        if os.environ.get(var):
            # Replace with a clearly-fake sentinel so any code path that
            # accidentally tries to use it fails loudly.
            os.environ[var] = "test-fake-key-do-not-use"


# ---- 3. pytest marker registration ---------------------------------------
def pytest_configure(config):  # type: ignore[no-untyped-def]
    config.addinivalue_line(
        "markers",
        "integration: long-running or environment-dependent test; "
        "skipped by default, run with KGC_ABM_RUN_INTEGRATION=1.",
    )
    config.addinivalue_line(
        "markers",
        "slow: test takes more than a few seconds; skipped by default.",
    )
    config.addinivalue_line(
        "markers",
        "figure_pipeline: triggers the matplotlib figure pipeline; "
        "skipped by default, run with KGC_ABM_RUN_FIGURE_PIPELINE=1.",
    )


def pytest_collection_modifyitems(config, items):  # type: ignore[no-untyped-def]
    """Skip ``integration``/``slow``/``figure_pipeline`` marked tests by default."""

    run_integration = os.getenv("KGC_ABM_RUN_INTEGRATION") == "1"
    run_slow = os.getenv("KGC_ABM_RUN_SLOW") == "1" or run_integration
    run_figure = (
        os.getenv("KGC_ABM_RUN_FIGURE_PIPELINE") == "1" or run_integration
    )

    import pytest  # local import: pytest is the runner, always present here

    skip_integration = pytest.mark.skip(
        reason="integration test - set KGC_ABM_RUN_INTEGRATION=1 to run"
    )
    skip_slow = pytest.mark.skip(reason="slow test - set KGC_ABM_RUN_SLOW=1 to run")
    skip_figure = pytest.mark.skip(
        reason="figure pipeline test - set KGC_ABM_RUN_FIGURE_PIPELINE=1 to run"
    )
    for item in items:
        if not run_integration and "integration" in item.keywords:
            item.add_marker(skip_integration)
        if not run_slow and "slow" in item.keywords:
            item.add_marker(skip_slow)
        if not run_figure and "figure_pipeline" in item.keywords:
            item.add_marker(skip_figure)
