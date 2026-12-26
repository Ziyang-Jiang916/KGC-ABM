from __future__ import annotations

from datetime import datetime
from typing import Any

from kgc_abm.utils import parse_dt


_TIME_FIELD_ALIASES: tuple[tuple[str, ...], tuple[str, ...]] = (
    ("valid_from", "starts_at", "start_at", "start_at_resolved", "started_at", "begin_at"),
    ("valid_until", "ends_at", "end_at", "end_at_resolved", "ended_at", "expires_at"),
)


def _read_field(event: Any, names: tuple[str, ...]) -> Any:
    """Read a temporal field from dict-like, graph-node, or dataclass objects."""
    candidates: list[Any] = []
    if isinstance(event, dict):
        candidates.append(event)
    props = getattr(event, "properties", None)
    if isinstance(props, dict):
        candidates.append(props)
    state = getattr(event, "state", None)
    if state is not None:
        candidates.append(state)
    candidates.append(event)
    for source in candidates:
        for name in names:
            if isinstance(source, dict):
                value = source.get(name)
            else:
                value = getattr(source, name, None)
            if value not in (None, ""):
                return value
    return None


def _parse_time(value: Any) -> datetime | None:
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        return value
    try:
        return parse_dt(str(value))
    except Exception:
        return None


def event_validity_window(event: Any) -> tuple[Any, Any]:
    """Return the normalized validity window fields without parsing them.

    The preferred field names are ``valid_from`` and ``valid_until``.  The
    resolver also accepts legacy names used by older checkpoints and branch
    payloads, including ``starts_at``, ``ends_at``, ``start_at_resolved`` and
    ``end_at_resolved``.
    """
    valid_from = _read_field(event, _TIME_FIELD_ALIASES[0])
    valid_until = _read_field(event, _TIME_FIELD_ALIASES[1])
    active_window = _read_field(event, ("active_window",))
    if isinstance(active_window, dict):
        valid_from = valid_from or active_window.get("start") or active_window.get("from") or active_window.get("valid_from")
        valid_until = valid_until or active_window.get("end") or active_window.get("until") or active_window.get("valid_until")
    elif isinstance(active_window, (list, tuple)) and len(active_window) >= 2:
        valid_from = valid_from or active_window[0]
        valid_until = valid_until or active_window[1]
    return valid_from, valid_until


def normalize_event_temporal_fields(event: Any) -> dict[str, str]:
    """Return parsed/normalized temporal fields as serializable strings."""
    valid_from, valid_until = event_validity_window(event)
    start_dt = _parse_time(valid_from)
    end_dt = _parse_time(valid_until)
    return {
        "valid_from": start_dt.replace(microsecond=0).isoformat() if start_dt else (str(valid_from) if valid_from else ""),
        "valid_until": end_dt.replace(microsecond=0).isoformat() if end_dt else (str(valid_until) if valid_until else ""),
    }


def _allows_open_ended_effect(event: Any) -> bool:
    for name in ("open_ended", "persistent", "persistent_effect", "allow_open_ended_effect", "current_until_revoked"):
        value = _read_field(event, (name,))
        if isinstance(value, str):
            if value.strip().lower() in {"1", "true", "yes", "y"}:
                return True
        elif bool(value):
            return True
    return False


def is_event_active(event: Any, current_time: datetime | str) -> bool:
    """Return True only when ``current_time`` lies inside the event window.

    Interval semantics are half-open: ``valid_from <= current_time < valid_until``.
    Open-ended route effects are *not* treated as permanently active unless the
    event explicitly declares an open-ended/persistent effect.
    """
    now = current_time if isinstance(current_time, datetime) else _parse_time(current_time)
    if now is None:
        return False
    valid_from, valid_until = event_validity_window(event)
    start_dt = _parse_time(valid_from)
    end_dt = _parse_time(valid_until)
    if start_dt is None:
        return False
    if end_dt is None:
        return bool(_allows_open_ended_effect(event) and now >= start_dt)
    return start_dt <= now < end_dt


def event_temporal_status(event: Any, current_time: datetime | str) -> str:
    """Classify an event/effect as upcoming, active, expired, or unknown."""
    now = current_time if isinstance(current_time, datetime) else _parse_time(current_time)
    if now is None:
        return "unknown"
    valid_from, valid_until = event_validity_window(event)
    start_dt = _parse_time(valid_from)
    end_dt = _parse_time(valid_until)
    if start_dt is None:
        return "unknown"
    if end_dt is None:
        return "active" if _allows_open_ended_effect(event) and now >= start_dt else "unknown"
    if now < start_dt:
        return "upcoming"
    if start_dt <= now < end_dt:
        return "active"
    return "expired"
