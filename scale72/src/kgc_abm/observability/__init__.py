"""Observability tooling: prompt logging, interview audit helpers, etc.

This package is purely additive. The legacy engine continues to work without
any of these modules; they are wired in opportunistically by the CLI and by
new wrapper helpers in :mod:`kgc_abm.developer` and :mod:`kgc_abm.experiments`.
"""

from kgc_abm.observability.prompt_logging import (  # noqa: F401
    LLMPromptRecord,
    PromptLogger,
    PromptLoggingConfig,
    get_active_logger,
    set_active_logger,
)
