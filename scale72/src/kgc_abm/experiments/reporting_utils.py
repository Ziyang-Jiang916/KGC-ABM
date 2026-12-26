"""Shared report-layer utilities for RC1.2.

The baseline report, graph report, and paper-facing summary tables all need to
resolve Day1/Day2/Day3 from heterogeneous trace fields.  Formal traces may use
``day``, ``day_index``, ``sim_time`` or ISO timestamp fields depending on the
producer.  This module centralises that compatibility logic so downstream
metrics do not silently disagree.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

DAY_KEYS: tuple[str, ...] = ("day", "day_index", "sim_day", "day_number")
DEFAULT_TIME_KEYS: tuple[str, ...] = (
    "sim_time",
    "timestamp",
    "completed_at",
    "started_at",
    "created_at_sim_time",
    "time",
    "decision_time",
    "failed_at",
    "earliest_start",
    "latest_finish",
    "deadline_time",
    "pickup_deadline",
    "dropoff_deadline",
)
BASE_DATE_KEYS: tuple[str, ...] = (
    "start_date",
    "start_time",
    "simulation_start",
    "simulation_start_time",
    "baseline_start_date",
    "baseline_start_time",
)
DEFAULT_BASELINE_START_DATE = date(2026, 5, 4)

_DAY_RE = re.compile(r"\bday\s*[_\- ]?\s*0*(\d{1,3})\b", re.IGNORECASE)
_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})(?:[T\s](\d{2}:\d{2}(?::\d{2})?))?")
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b")


def coerce_base_date(value: Any) -> date | None:
    """Convert a date/datetime/string value to ``datetime.date`` if possible."""

    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    parsed = parse_datetime_value(value)
    if parsed is not None:
        return parsed.date()
    text = str(value).strip()
    match = _DATE_RE.search(text)
    if match:
        try:
            return datetime.fromisoformat(match.group(1)).date()
        except ValueError:
            return None
    return None


def parse_day_token(value: Any) -> int | None:
    """Parse explicit Day1 / day_01 / integer-style tokens.

    This function deliberately does not treat the year in an ISO date as a day
    number; ISO timestamps are handled separately with a base date.
    """

    if value in (None, ""):
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float) and value.is_integer():
        return int(value) if value > 0 else None
    text = str(value).strip()
    if not text:
        return None
    if re.fullmatch(r"0*\d+", text):
        day = int(text)
        return day if day > 0 else None
    match = _DAY_RE.search(text)
    if match:
        day = int(match.group(1))
        return day if day > 0 else None
    return None


def parse_datetime_value(value: Any, base_date: date | datetime | str | None = None) -> datetime | None:
    """Parse an ISO timestamp or DAYn HH:MM value.

    ``DAY2 18:30`` is converted only when a base date is available.  Plain time
    strings are not treated as dates because they cannot identify a day.
    """

    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, time.min)
    text = str(value).strip()
    if not text:
        return None
    cleaned = text.replace("Z", "")
    try:
        # Handles YYYY-MM-DD and YYYY-MM-DDTHH:MM:SS.
        return datetime.fromisoformat(cleaned)
    except ValueError:
        pass
    date_match = _DATE_RE.search(text)
    if date_match:
        date_part = date_match.group(1)
        time_part = date_match.group(2) or "00:00:00"
        if len(time_part.split(":")) == 2:
            time_part += ":00"
        try:
            return datetime.fromisoformat(f"{date_part}T{time_part}")
        except ValueError:
            pass
    day = parse_day_token(text)
    base = coerce_base_date(base_date)
    if day is not None and base is not None:
        t_match = _TIME_RE.search(text)
        hour = int(t_match.group(1)) if t_match else 0
        minute = int(t_match.group(2)) if t_match else 0
        second = int(t_match.group(3) or 0) if t_match else 0
        return datetime.combine(base + timedelta(days=day - 1), time(hour, minute, second))
    return None


def _walk_values(payload: Any, keys: set[str]) -> list[Any]:
    found: list[Any] = []
    if isinstance(payload, Mapping):
        for k, v in payload.items():
            if str(k) in keys:
                found.append(v)
            found.extend(_walk_values(v, keys))
    elif isinstance(payload, list):
        for item in payload:
            found.extend(_walk_values(item, keys))
    return found


def _load_snapshot(path: Path) -> Any:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() == ".json":
        try:
            return json.loads(text)
        except Exception:
            return None
    try:
        import yaml  # type: ignore[import-not-found]

        return yaml.safe_load(text)
    except Exception:
        # Minimal fallback for start_date/start_time strings in YAML-like text.
        data: dict[str, str] = {}
        for key in BASE_DATE_KEYS:
            match = re.search(rf"(?m)^\s*{re.escape(key)}\s*:\s*['\"]?([^'\"#\n]+)", text)
            if match:
                data[key] = match.group(1).strip()
        return data or None


def infer_base_date(
    *,
    run_dir: str | Path | None = None,
    run_summary: Mapping[str, Any] | None = None,
    config_snapshot: Mapping[str, Any] | None = None,
    scenario_snapshot: Mapping[str, Any] | None = None,
    rows_by_source: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    fallback_default: date | datetime | str | None = DEFAULT_BASELINE_START_DATE,
    warnings: list[str] | None = None,
) -> tuple[date | None, str]:
    """Infer the baseline start date using the RC1.2 priority order.

    Returns ``(base_date, source_description)``.  If the expected scenario
    default is used, a warning is emitted because the date was not observed in
    run metadata or traces.
    """

    # 1. config_snapshot / scenario_snapshot start date or start time.
    snapshots: list[tuple[str, Any]] = []
    if config_snapshot:
        snapshots.append(("config_snapshot", config_snapshot))
    if scenario_snapshot:
        snapshots.append(("scenario_snapshot", scenario_snapshot))
    if run_dir is not None:
        rdir = Path(run_dir)
        for name in (
            "config_snapshot.json",
            "config_snapshot.yaml",
            "config_snapshot.yml",
            "scenario_snapshot.json",
            "scenario_snapshot.yaml",
            "scenario_snapshot.yml",
        ):
            payload = _load_snapshot(rdir / name)
            if payload is not None:
                snapshots.append((name, payload))
    for source, payload in snapshots:
        for value in _walk_values(payload, set(BASE_DATE_KEYS)):
            base = coerce_base_date(value)
            if base is not None:
                return base, source

    # 2. run_summary fields.
    if run_summary:
        for value in _walk_values(run_summary, set(BASE_DATE_KEYS)):
            base = coerce_base_date(value)
            if base is not None:
                return base, "run_summary"

    # 3. earliest timestamp in available traces.
    earliest: datetime | None = None
    earliest_source = ""
    for source, rows in (rows_by_source or {}).items():
        for row in rows:
            for key in DEFAULT_TIME_KEYS:
                dt = parse_datetime_value(row.get(key))
                if dt is not None and (earliest is None or dt < earliest):
                    earliest = dt
                    earliest_source = f"{source}.{key}"
    if earliest is not None:
        return earliest.date(), earliest_source

    # 4. expected scenario default, with warning.
    base = coerce_base_date(fallback_default)
    if base is not None:
        if warnings is not None:
            warnings.append(
                f"Base date could not be inferred from config, run_summary, or traces; used scenario default {base.isoformat()}."
            )
        return base, "scenario_default_fallback"
    if warnings is not None:
        warnings.append("Base date could not be inferred and no fallback default was available.")
    return None, "unresolved"


def resolve_day_index(
    row: Mapping[str, Any],
    base_date: date | datetime | str | None = None,
    time_keys: Sequence[str] | None = None,
    warnings: list[str] | None = None,
) -> int | None:
    """Resolve a 1-based simulation day from heterogeneous trace fields.

    Priority:
    1. day
    2. day_index
    3. sim_day
    4. day_number
    5. sim_time
    6. timestamp / completed_at / started_at / created_at_sim_time
    7. earliest_start / latest_finish / deadline_time / pickup_deadline / dropoff_deadline
    8. None + warning
    """

    if not isinstance(row, Mapping):
        return None
    base = coerce_base_date(base_date)
    for key in DAY_KEYS:
        day = parse_day_token(row.get(key))
        if day is not None:
            return day
        # Defensive: occasionally a nominal day field contains an ISO date.
        dt = parse_datetime_value(row.get(key), base)
        if dt is not None and base is not None:
            return (dt.date() - base).days + 1

    ordered_keys: list[str] = []
    if time_keys:
        ordered_keys.extend([str(k) for k in time_keys])
    for key in DEFAULT_TIME_KEYS:
        if key not in ordered_keys:
            ordered_keys.append(key)

    for key in ordered_keys:
        value = row.get(key)
        explicit = parse_day_token(value)
        if explicit is not None:
            return explicit
        dt = parse_datetime_value(value, base)
        if dt is not None and base is not None:
            day = (dt.date() - base).days + 1
            if day > 0:
                return day
    if warnings is not None:
        ident = row.get("task_id") or row.get("decision_id") or row.get("agent_id") or row.get("time") or row.get("sim_time") or "unknown-row"
        warnings.append(f"Unable to resolve day for {ident}.")
    return None


def expected_days_list(expected_days: int | Sequence[int] = 3) -> list[int]:
    if isinstance(expected_days, int):
        return list(range(1, max(0, expected_days) + 1))
    return [int(d) for d in expected_days]
