from __future__ import annotations

import json
import logging
import math
import re
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable


LOGGER = logging.getLogger(__name__)


def ensure_dir(path: str | Path) -> Path:
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def load_json(path: str | Path, default: Any | None = None) -> Any:
    file_path = Path(path)
    if not file_path.exists():
        return default
    return json.loads(file_path.read_text(encoding="utf-8"))


def dump_json(path: str | Path, payload: Any, indent: int = 2) -> None:
    file_path = Path(path)
    ensure_dir(file_path.parent)
    file_path.write_text(json.dumps(payload, ensure_ascii=False, indent=indent), encoding="utf-8")


def short_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def slugify(value: str) -> str:
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("_")


def canonical_agent_id(value: str) -> str:
    """Normalize human input such as ``Diego`` or ``agent Diego`` to ``agent_diego``.

    Scenario YAML already stores canonical IDs. This helper prevents developer-mode
    commands and interview calls from silently diverging when users type names, mixed
    case identifiers, or hyphenated variants.
    """
    raw = str(value or "").strip()
    if not raw:
        return raw
    normalized = slugify(raw.replace("agent:", "agent_"))
    if normalized.startswith("agent_"):
        return normalized
    if normalized.startswith("agent") and normalized != "agent":
        suffix = normalized[5:].lstrip("_")
        return f"agent_{suffix}" if suffix else normalized
    return f"agent_{normalized}"


def resolve_agent_id(value: str, agents: Any) -> str:
    """Resolve exact IDs, canonicalized IDs, and display names against ``agents``.

    ``agents`` may be a dict of AgentState objects or any iterable of canonical agent
    IDs. Raises KeyError with a useful message when resolution fails.
    """
    raw = str(value or "").strip()
    if isinstance(agents, dict):
        agent_ids = list(agents.keys())
        agent_map = agents
    else:
        agent_ids = list(agents)
        agent_map = {agent_id: None for agent_id in agent_ids}
    if raw in agent_map:
        return raw
    canonical = canonical_agent_id(raw)
    if canonical in agent_map:
        return canonical
    raw_slug = slugify(raw)
    for agent_id in agent_ids:
        agent = agent_map.get(agent_id)
        name = getattr(agent, "name", "") if agent is not None else ""
        candidates = {slugify(agent_id), slugify(agent_id.removeprefix("agent_")), slugify(name)}
        if raw_slug in candidates or canonical == agent_id:
            return agent_id
    raise KeyError(f"Unknown agent identifier {value!r}; available examples: {agent_ids[:5]}")




def parse_clock_minutes(value: str | int | float | None, *, default: int | None = None) -> int:
    """Parse a clock value into minutes from midnight.

    Supports ``HH:MM``/``H:MM`` strings, bare integer hours, and numeric
    minute values.  ``24:00`` is accepted as 1440 for day-end boundaries.
    """
    if value is None or value == "":
        if default is None:
            raise ValueError("clock value is required")
        return int(default)
    if isinstance(value, (int, float)):
        number = int(value)
        if 0 <= number <= 24:
            return number * 60
        if 0 <= number <= 1440:
            return number
        raise ValueError(f"clock value out of range: {value!r}")
    raw = str(value).strip().strip('"').strip("'")
    if not raw:
        if default is None:
            raise ValueError("clock value is required")
        return int(default)
    if raw.isdigit():
        number = int(raw)
        if 0 <= number <= 24:
            return number * 60
        if 0 <= number <= 1440:
            return number
        raise ValueError(f"clock value out of range: {value!r}")
    if ":" not in raw:
        raise ValueError(f"clock value must be HH:MM or hour: {value!r}")
    hour_text, minute_text = raw.split(":", 1)
    hour = int(hour_text)
    minute = int(minute_text)
    if hour == 24 and minute == 0:
        return 1440
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"clock value out of range: {value!r}")
    return hour * 60 + minute


def format_clock_minutes(minutes: int | float) -> str:
    minutes_int = max(0, min(1440, int(minutes)))
    if minutes_int == 1440:
        return "24:00"
    return f"{minutes_int // 60:02d}:{minutes_int % 60:02d}"


def normalize_clock_time(value: str | int | float | None, *, hour_fallback: int | float | None = None, default: str | None = None) -> str:
    if value is None or value == "":
        if hour_fallback is not None and hour_fallback != "":
            return format_clock_minutes(parse_clock_minutes(hour_fallback))
        if default is not None:
            return format_clock_minutes(parse_clock_minutes(default))
        return ""
    return format_clock_minutes(parse_clock_minutes(value))


def parse_dt(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value
    if value.endswith("Z"):
        value = value[:-1]
    return datetime.fromisoformat(value)


def is_agent_unavailable(agent: Any, now: str | datetime) -> bool:
    """Return True iff ``agent`` is currently inside an unavailability window.

    A real time window with both ``unavailable_from`` and
    ``unavailable_until`` prevents future absences from making an agent
    unavailable for the entire day.

    Backwards compatibility:
      * If ``unavailable_from`` is missing or empty, fall back to the
        legacy semantics (``unavailable_until > now``).
      * If both fields are present, require
        ``unavailable_from <= now < unavailable_until``.
      * If neither field is set, the agent is available.
    """

    until_raw = getattr(agent, "unavailable_until", None)
    if not until_raw:
        return False
    try:
        until_dt = parse_dt(until_raw)
    except Exception:
        return False
    try:
        now_dt = parse_dt(now) if not isinstance(now, datetime) else now
    except Exception:
        return False
    if now_dt >= until_dt:
        return False
    from_raw = getattr(agent, "unavailable_from", None)
    if not from_raw:
        # Legacy fallback: only ``unavailable_until`` known, treat the
        # whole leading window as unavailable. This preserves v5.1
        # behaviour for any caller that has not migrated yet.
        return True
    try:
        from_dt = parse_dt(from_raw)
    except Exception:
        return True
    return from_dt <= now_dt < until_dt


def dt_to_iso(value: datetime) -> str:
    return value.replace(microsecond=0).isoformat()


def add_minutes(value: str | datetime, minutes: int) -> str:
    return dt_to_iso(parse_dt(value) + timedelta(minutes=minutes))


def time_between(target: str | datetime, start: str | datetime, end: str | datetime) -> bool:
    t = parse_dt(target)
    return parse_dt(start) <= t <= parse_dt(end)


def overlap_score(a: Iterable[str], b: Iterable[str]) -> float:
    a_set = set(a)
    b_set = set(b)
    if not a_set or not b_set:
        return 0.0
    return len(a_set & b_set) / max(len(a_set), len(b_set))


TOKEN_RE = re.compile(r"[\w-]+", re.UNICODE)


def tokenize(*values: Any) -> list[str]:
    tokens: list[str] = []
    for value in values:
        if value is None:
            continue
        if isinstance(value, dict):
            tokens.extend(tokenize(*value.values()))
            continue
        if isinstance(value, (list, tuple, set)):
            tokens.extend(tokenize(*value))
            continue
        text = str(value).lower()
        tokens.extend(TOKEN_RE.findall(text))
    return tokens


def safe_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def logistic(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def read_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def write_text(path: str | Path, text: str) -> None:
    file_path = Path(path)
    ensure_dir(file_path.parent)
    file_path.write_text(text, encoding="utf-8")


def configure_basic_logging(level: str = "INFO", log_file: str | Path | None = None) -> None:
    root = logging.getLogger()
    resolved_level = getattr(logging, level.upper(), logging.INFO)
    root.setLevel(resolved_level)

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    if not any(isinstance(handler, logging.StreamHandler) for handler in root.handlers):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        root.addHandler(stream_handler)
    else:
        for handler in root.handlers:
            handler.setFormatter(formatter)

    if log_file:
        log_path = Path(log_file)
        ensure_dir(log_path.parent)
        normalized = str(log_path.resolve())
        if not any(isinstance(handler, logging.FileHandler) and getattr(handler, "baseFilename", None) == normalized for handler in root.handlers):
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)
