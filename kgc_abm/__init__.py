"""Source-layout convenience package for project-root ``python -m`` usage.

The project is packaged with the canonical implementation under ``src/``.
This lightweight shim extends the package search path so commands such as
``python -m kgc_abm.cli`` work from an unpacked source tree without requiring
an editable install or an explicit PYTHONPATH.
"""
from __future__ import annotations

from pathlib import Path

_SRC_PACKAGE = Path(__file__).resolve().parents[1] / "src" / "kgc_abm"
if _SRC_PACKAGE.is_dir():
    __path__.append(str(_SRC_PACKAGE))  # type: ignore[name-defined]
