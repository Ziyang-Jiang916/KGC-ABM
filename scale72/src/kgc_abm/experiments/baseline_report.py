"""Baseline report builder (task H + K).

Reads a finished 3-day clean run and produces the canonical paper figures:

* facility occupancy timeline heatmap (per day rows, time bins on x-axis);
* baseline summary table (RC1.1 metrics, including raw and transfer-aware pickup/dropoff rates);
* cumulative dynamic KGC growth single-panel chart;
* RC1.1 key-facility heatmap, performance summary, daily KGC delta, memory regulation, and optional graph report figures.

Each figure is paired with its underlying CSV so that downstream tools can
re-render or recompute without re-running the simulation. matplotlib is the
only plotting dep; if it is unavailable, CSVs are still written and the
figure paths are recorded as ``missing``.
"""

from __future__ import annotations

import csv
import json
import logging
import math
from collections import defaultdict
from datetime import datetime as _dt, timedelta
from pathlib import Path
from typing import Any

from kgc_abm.utils import ensure_dir, load_json
from kgc_abm.experiments.reporting_utils import (
    DEFAULT_BASELINE_START_DATE,
    expected_days_list,
    infer_base_date,
    parse_datetime_value,
    resolve_day_index,
)


LOGGER = logging.getLogger(__name__)


DEFAULT_FACILITIES = [
    "North Homes",
    "South Homes",
    "School",
    "Office Hub",
    "Community Clinic",
    "Market Square",
    "Civic Hub",
    "Library",
    "Neighborhood Park",
    "In Transit",
]

KEY_FACILITIES = [
    "North Homes",
    "South Homes",
    "School",
    "Office Hub",
    "Market",
    "Clinic",
]

PICKUP_DROPOFF_TYPES = {"childcare_pickup", "childcare_dropoff", "school_pickup", "school_dropoff"}

SUPERSEDED_SOURCE_STATUSES = {
    "delegated",
    "reassigned",
    "superseded",
    "superseded_by_delegated_task",
    "covered_by_delegate",
    "resolved_by_delegate",
}


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                rows.append(dict(row))
    except Exception as exc:
        LOGGER.warning("failed to read %s: %s", path, exc)
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = sorted({k for r in rows for k in r.keys()}) if rows else []
    with path.open("w", newline="", encoding="utf-8") as fh:
        if not fieldnames:
            return
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"} if value not in (None, "") else False


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, "", "None"):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_iso(value: str, base_date: Any = None) -> _dt | None:
    return parse_datetime_value(value, base_date=base_date)


def _is_replacement_task_row(row: dict[str, Any]) -> bool:
    if _truthy(row.get("is_replacement_task")) or _truthy(row.get("replacement_task")):
        return True
    if row.get("source_task_id"):
        return True
    task_id = str(row.get("task_id") or "")
    return "__delegated_to_" in task_id


def is_superseded_original_task_row(row: dict[str, Any]) -> bool:
    """Classify superseded source tasks without misclassifying replacements.

    Replacement/delegated tasks may carry ``resolved_by=handoff`` metadata, so
    this function never treats that field alone as sufficient evidence that the
    row is the superseded original task.
    """

    if _is_replacement_task_row(row):
        return False
    status = str(row.get("status") or "").strip().lower()
    if status in SUPERSEDED_SOURCE_STATUSES:
        return True
    if row.get("delegated_task_id"):
        return True
    if row.get("superseded_by_task_id"):
        return True
    if row.get("replacement_task_id"):
        return True
    return False


def _is_pickup_dropoff_task(row: dict[str, Any]) -> bool:
    ttype = str(row.get("task_type") or "").strip().lower()
    return ttype in PICKUP_DROPOFF_TYPES or "pickup" in ttype or "dropoff" in ttype


def _is_completed_on_time(row: dict[str, Any]) -> bool:
    status = str(row.get("status") or "").strip().lower()
    if status != "completed":
        return False
    if _truthy(row.get("is_late")):
        return False
    if _safe_float(row.get("lateness_minutes"), 0.0) > 0:
        return False
    late_status = str(row.get("late_status") or "").strip().lower()
    if late_status and late_status not in {"on_time", "not_late", "none"}:
        return False
    return True


def _bounded_rate(num: int | float, den: int | float) -> tuple[float | None, float | None, bool]:
    if not den or float(den) <= 0:
        return None, None, False
    raw = float(num) / float(den)
    return round(max(0.0, min(1.0, raw)), 4), round(raw, 6), raw > 1.0


def infer_expected_days_for_report(run_dir: Path, run_summary: dict[str, Any] | None = None, explicit_expected_days: int | None = None) -> int:
    """Resolve report horizon using the RC1.3 priority order.

    Priority:
    1. CLI / caller supplied ``explicit_expected_days``;
    2. ``run_summary['days']`` or related run-summary fields;
    3. highest ``checkpoint_day_XX_end.json`` index;
    4. fallback = 3.
    """
    if explicit_expected_days is not None:
        try:
            value = int(explicit_expected_days)
            if value > 0:
                return value
        except Exception:
            pass
    summary = run_summary or {}
    for key in ("days", "expected_days", "simulation_days"):
        try:
            value = int(float(summary.get(key)))
            if value > 0:
                return value
        except Exception:
            pass
    checkpoints = run_dir / "checkpoints"
    max_day = 0
    if checkpoints.is_dir():
        for path in checkpoints.glob("checkpoint_day_*_end.json"):
            parts = path.stem.split("_")
            for part in parts:
                if part.isdigit():
                    max_day = max(max_day, int(part))
    return max_day or 3


def _day_end_for(base_date: Any, day: int, end_time: str = "23:59") -> _dt | None:
    try:
        base = parse_datetime_value(str(base_date), base_date=None) if not hasattr(base_date, "year") else _dt.combine(base_date, _dt.min.time()) if not hasattr(base_date, "hour") else base_date
        if base is None:
            return None
        if hasattr(base, "date"):
            date = base.date() + timedelta(days=day - 1)
        else:
            return None
        hour, minute = [int(x) for x in str(end_time).split(":")[:2]]
        return _dt.combine(date, _dt.min.time()).replace(hour=min(hour, 23), minute=minute)
    except Exception:
        return None


def _load_child_home_places_from_checkpoints(checkpoints_dir: Path) -> dict[str, str]:
    homes: dict[str, str] = {}
    if not checkpoints_dir.is_dir():
        return homes
    for path in sorted(checkpoints_dir.glob("checkpoint_day_*_end.json")) + [checkpoints_dir / "checkpoint_final.json"]:
        if not path.is_file():
            continue
        payload = _load_checkpoint_payload(path)
        agents = payload.get("agents") or {}
        if not isinstance(agents, dict):
            continue
        for agent_id, agent_payload in agents.items():
            if isinstance(agent_payload, dict) and agent_payload.get("home_place"):
                homes[str(agent_id)] = str(agent_payload.get("home_place"))
    return homes


def _place_display(place: str) -> str:
    return (place or "").replace("place_", "").replace("_", " ").strip().title()


def _build_beneficiary_intervals(
    task_timing_rows: list[dict[str, Any]],
    *,
    base_date: Any,
    checkpoints_dir: Path | None = None,
    expected_days: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    """Derive child occupancy intervals from completed dropoff/pickup/escort tasks."""
    child_home = _load_child_home_places_from_checkpoints(checkpoints_dir or Path("__missing__"))
    by_child_day: dict[tuple[str, int], dict[str, list[tuple[_dt, dict[str, Any]]]]] = defaultdict(lambda: {"dropoff": [], "pickup": [], "escort": []})
    for row in task_timing_rows:
        ttype = str(row.get("task_type") or "").lower()
        if not any(k in ttype for k in ("dropoff", "pickup", "escort_home")):
            continue
        child_id = str(row.get("beneficiary_id") or row.get("child_id") or "")
        if not child_id:
            continue
        status = str(row.get("status") or "").lower()
        if status not in {"completed", "delegated"} and not row.get("completed_at"):
            continue
        event_time = None
        for key in ("completed_at", "arrival_committed_at", "handoff_committed_at", "deadline_time", "latest_finish"):
            event_time = parse_datetime_value(str(row.get(key) or ""), base_date=base_date)
            if event_time is not None:
                break
        if event_time is None:
            continue
        day = resolve_day_index(row, base_date=base_date, time_keys=("completed_at", "arrival_committed_at", "deadline_time", "latest_finish", "earliest_start")) or 1
        kind = "escort" if "escort_home" in ttype else ("pickup" if "pickup" in ttype else "dropoff")
        by_child_day[(child_id, day)][kind].append((event_time, row))

    intervals: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (child_id, day), groups in by_child_day.items():
        dropoffs = sorted(groups.get("dropoff", []), key=lambda x: x[0])
        pickups = sorted(groups.get("pickup", []), key=lambda x: x[0])
        escorts = sorted(groups.get("escort", []), key=lambda x: x[0])
        day_end = _day_end_for(base_date, day) or (dropoffs[0][0] + timedelta(hours=16) if dropoffs else None)
        for drop_time, drop_row in dropoffs:
            next_pick = next(((t, r) for t, r in pickups if t >= drop_time), None)
            end = next_pick[0] if next_pick else day_end
            if end and end > drop_time:
                intervals[child_id].append({
                    "start": drop_time,
                    "end": end,
                    "adjusted_place": str(drop_row.get("destination_place") or "place_school"),
                    "reason": "dropoff_completed_to_pickup_completed_child_at_school",
                    "supporting_task_id": drop_row.get("task_id", ""),
                    "supporting_task_type": drop_row.get("task_type", ""),
                })
        for pick_time, pick_row in pickups:
            next_escort = next(((t, r) for t, r in escorts if t >= pick_time and (not pick_row.get("task_id") or r.get("source_task_id") in {"", pick_row.get("task_id")} or r.get("beneficiary_id") == child_id)), None)
            end = next_escort[0] if next_escort else day_end
            if end and end > pick_time:
                intervals[child_id].append({
                    "start": pick_time,
                    "end": end,
                    "adjusted_place": "in_transit",
                    "reason": "pickup_completed_to_escort_home_completed_child_with_caregiver",
                    "supporting_task_id": pick_row.get("task_id", ""),
                    "supporting_task_type": pick_row.get("task_type", ""),
                })
        for escort_time, escort_row in escorts:
            end = day_end
            if end and end > escort_time:
                intervals[child_id].append({
                    "start": escort_time,
                    "end": end,
                    "adjusted_place": str(escort_row.get("destination_place") or child_home.get(child_id, "")),
                    "reason": "escort_home_completed_child_at_home",
                    "supporting_task_id": escort_row.get("task_id", ""),
                    "supporting_task_type": escort_row.get("task_type", ""),
                })
    for child_id in list(intervals.keys()):
        intervals[child_id].sort(key=lambda item: item["start"])
    return intervals


def build_beneficiary_adjusted_location_rows(
    location_rows: list[dict[str, Any]],
    task_timing_rows: list[dict[str, Any]],
    *,
    base_date: Any,
    checkpoints_dir: Path | None = None,
    expected_days: int = 3,
    enabled: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return a report-level location trace with optional child beneficiary corrections."""
    intervals = _build_beneficiary_intervals(task_timing_rows, base_date=base_date, checkpoints_dir=checkpoints_dir, expected_days=expected_days)
    adjusted_rows: list[dict[str, Any]] = []
    adjustment_count = 0
    checked_count = 0
    for row in location_rows:
        new_row = dict(row)
        raw_place = str(row.get("current_place") or "")
        new_row.setdefault("raw_place", raw_place)
        new_row.setdefault("adjusted_place", raw_place)
        new_row.setdefault("beneficiary_adjusted", False)
        new_row.setdefault("adjustment_reason", "")
        new_row.setdefault("supporting_task_id", "")
        new_row.setdefault("supporting_task_type", "")
        agent_id = str(row.get("agent_id") or "")
        if enabled and agent_id in intervals:
            ts = None
            for key in ("time", "sim_time", "timestamp", "created_at_sim_time"):
                ts = parse_datetime_value(str(row.get(key) or ""), base_date=base_date)
                if ts is not None:
                    break
            if ts is not None:
                checked_count += 1
                match = next((item for item in intervals[agent_id] if item["start"] <= ts < item["end"]), None)
                if match:
                    adjusted_place = str(match.get("adjusted_place") or raw_place)
                    if adjusted_place and adjusted_place != raw_place:
                        new_row["current_place"] = adjusted_place
                        new_row["adjusted_place"] = adjusted_place
                        new_row["beneficiary_adjusted"] = True
                        new_row["adjustment_reason"] = match.get("reason", "")
                        new_row["supporting_task_id"] = match.get("supporting_task_id", "")
                        new_row["supporting_task_type"] = match.get("supporting_task_type", "")
                        adjustment_count += 1
                    else:
                        new_row["adjustment_reason"] = "raw_location_already_matches_beneficiary_rule"
                        new_row["supporting_task_id"] = match.get("supporting_task_id", "")
                        new_row["supporting_task_type"] = match.get("supporting_task_type", "")
        adjusted_rows.append(new_row)
    audit = {
        "enabled": bool(enabled),
        "child_count_with_intervals": len(intervals),
        "checked_child_location_rows": checked_count,
        "adjusted_location_rows": adjustment_count,
        "child_location_state_update_detected": any(str(r.get("beneficiary_state_update_applied", "")).lower() in {"true", "1", "yes"} for r in task_timing_rows),
    }
    return adjusted_rows, audit


# ---------------------------------------------------------------------------
# Occupancy heatmap
# ---------------------------------------------------------------------------


def build_facility_occupancy(
    location_rows: list[dict[str, Any]],
    *,
    start_hour: int = 6,
    end_hour: int = 22,
    bin_minutes: int = 30,
    facilities: list[str] | None = None,
    expected_days: int = 3,
) -> list[dict[str, Any]]:
    """Build the facility occupancy heatmap rows.

    v5.1 repair: a heatmap cell now counts **unique** agents that touched the
    facility within the time bin, not the raw number of agent-tick records.
    Previously a 30-minute bin observed three 10-minute ticks of the same
    agent and reported ``agent_count = 3``, multiplying the apparent
    occupancy roughly 3x.

    Each row exposes:

    * ``agent_count``        - alias for ``unique_agent_count`` (used by the
      heatmap renderer; backwards-compatible field name).
    * ``unique_agent_count`` - len(set(agents seen in this bin)).
    * ``agent_tick_count``   - the legacy count of agent-tick records.
    * ``mean_occupancy``     - agent_tick_count / number_of_ticks_in_bin.
    * ``agent_ids``          - de-duplicated, comma-joined.

    For a 1-day smoke run, days that were never simulated are recorded with
    a ``status = "not_applicable"`` marker so downstream summaries never
    average them as zeros.
    """

    facilities = list(facilities or DEFAULT_FACILITIES)
    grid: dict[tuple[int, str, str], list[str]] = defaultdict(list)
    if not location_rows:
        return []
    resolver_warnings: list[str] = []
    base_date, _base_source = infer_base_date(
        rows_by_source={"agent_location_trace": location_rows},
        fallback_default=DEFAULT_BASELINE_START_DATE,
        warnings=resolver_warnings,
    )

    for row in location_rows:
        ts = None
        for time_key in ("time", "sim_time", "timestamp", "created_at_sim_time"):
            ts = _parse_iso(str(row.get(time_key, "")), base_date=base_date)
            if ts is not None:
                break
        if ts is None:
            continue
        day_index = resolve_day_index(row, base_date=base_date, time_keys=("time", "sim_time", "timestamp", "created_at_sim_time"))
        if day_index is None:
            continue
        # bucket time
        minutes = ts.hour * 60 + ts.minute
        bucket = (minutes // bin_minutes) * bin_minutes
        bucket_h, bucket_m = divmod(bucket, 60)
        bin_start = f"{bucket_h:02d}:{bucket_m:02d}"
        # Decide facility: default to current_place; if travel, In Transit.
        place = str(row.get("current_place", "") or "")
        if not place or _truthy(row.get("traveling")):
            facility = "In Transit"
        else:
            facility = _name_for_place(place, facilities)
        agent_id = str(row.get("agent_id", ""))
        grid[(day_index, bin_start, facility)].append(agent_id)

    out: list[dict[str, Any]] = []
    bin_starts = []
    bs = start_hour * 60
    while bs < end_hour * 60:
        h, m = divmod(bs, 60)
        bin_starts.append(f"{h:02d}:{m:02d}")
        bs += bin_minutes
    days_observed = sorted({k[0] for k in grid.keys()}) or [1]
    days_to_emit = sorted(set(days_observed) | set(range(1, expected_days + 1)))
    # Estimate ticks per bin from the raw data (assume tick_minutes is the
    # minimum gap between consecutive timestamps within a single (agent, day)).
    ticks_per_bin = max(1, bin_minutes // 10)
    for d in days_to_emit:
        for bin_start in bin_starts:
            for fac in facilities:
                agents = grid.get((d, bin_start, fac), [])
                next_minutes = (int(bin_start.split(":")[0]) * 60 + int(bin_start.split(":")[1])) + bin_minutes
                bin_end_h, bin_end_m = divmod(next_minutes, 60)
                bin_end = f"{bin_end_h:02d}:{bin_end_m:02d}"
                unique_agents = sorted(set(agents))
                tick_count = len(agents)
                unique_count = len(unique_agents)
                mean_occupancy = round(tick_count / ticks_per_bin, 4) if tick_count else 0.0
                if d in days_observed:
                    status = "observed"
                else:
                    status = "not_applicable"
                out.append({
                    "day_index": d,
                    "day_label": f"Day {d}",
                    "time_bin_start": bin_start,
                    "time_bin_end": bin_end,
                    "facility_id": fac.lower().replace(" ", "_"),
                    "facility_name": fac,
                    "place_id": fac.lower().replace(" ", "_"),
                    # v5.1: agent_count is unique-by-default. Heatmap uses this.
                    "agent_count": unique_count if status == "observed" else "",
                    "unique_agent_count": unique_count if status == "observed" else "",
                    "agent_tick_count": tick_count if status == "observed" else "",
                    "mean_occupancy": mean_occupancy if status == "observed" else "",
                    "in_transit_count": (unique_count if fac == "In Transit" and status == "observed" else (0 if status == "observed" else "")),
                    "agent_ids": ",".join(unique_agents),
                    "source": "traces/agent_location_trace.csv",
                    "notes": "" if status == "observed" else "day not present in source trace; emitted as not_applicable",
                    "status": status,
                })
    return out


def _name_for_place(place: str, facilities: list[str]) -> str:
    p = (place or "").strip()
    p_norm = p.lower().replace("place_", "").replace("facility_", "").replace("_", " ").strip()
    for fac in facilities:
        if fac.lower() == p_norm or fac.lower() in p_norm or p_norm in fac.lower():
            return fac
    # fallback: title-cased version
    return p_norm.title() if p_norm else "In Transit"




def _load_checkpoint_payload(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def build_facility_occupancy_from_checkpoints(
    checkpoints_dir: Path,
    *,
    start_hour: int = 6,
    end_hour: int = 22,
    bin_minutes: int = 30,
    facilities: list[str] | None = None,
    expected_days: int = 3,
) -> list[dict[str, Any]]:
    """Approximate occupancy from day-end checkpoints when no location trace exists.

    This fallback is intentionally conservative and explicitly marked as an
    approximation. It repeats the day-end location across all bins so that the
    report can still emit a schema-valid CSV, but the summary notes warn that it
    is not a tick-level occupancy trace.
    """

    facilities = list(facilities or DEFAULT_FACILITIES)
    if not checkpoints_dir.is_dir():
        return []
    final_places_by_day: dict[int, dict[str, str]] = {}
    for day in range(1, expected_days + 1):
        path = checkpoints_dir / f"checkpoint_day_{day:02d}_end.json"
        if not path.is_file():
            continue
        payload = _load_checkpoint_payload(path)
        agents = payload.get("agents") or {}
        day_places: dict[str, str] = {}
        if isinstance(agents, dict):
            iterable = agents.items()
        else:
            iterable = []
        for agent_id, agent_payload in iterable:
            if not isinstance(agent_payload, dict):
                continue
            place = str(agent_payload.get("current_place") or agent_payload.get("home_place") or "")
            day_places[str(agent_id)] = _name_for_place(place, facilities)
        if day_places:
            final_places_by_day[day] = day_places
    if not final_places_by_day:
        return []
    bin_starts: list[str] = []
    bs = start_hour * 60
    while bs < end_hour * 60:
        h, m = divmod(bs, 60)
        bin_starts.append(f"{h:02d}:{m:02d}")
        bs += bin_minutes
    rows: list[dict[str, Any]] = []
    for day in range(1, expected_days + 1):
        day_places = final_places_by_day.get(day, {})
        for bin_start in bin_starts:
            start_minutes = int(bin_start.split(":")[0]) * 60 + int(bin_start.split(":")[1])
            end_h, end_m = divmod(start_minutes + bin_minutes, 60)
            bin_end = f"{end_h:02d}:{end_m:02d}"
            for fac in facilities:
                agent_ids = sorted([aid for aid, f in day_places.items() if f == fac]) if day_places else []
                status = "checkpoint_approximation" if day_places else "not_applicable"
                rows.append({
                    "day_index": day,
                    "day_label": f"Day {day}",
                    "time_bin_start": bin_start,
                    "time_bin_end": bin_end,
                    "facility_id": fac.lower().replace(" ", "_"),
                    "facility_name": fac,
                    "place_id": fac.lower().replace(" ", "_"),
                    "agent_count": len(agent_ids) if day_places else "",
                    "unique_agent_count": len(agent_ids) if day_places else "",
                    "agent_tick_count": "",
                    "mean_occupancy": "",
                    "in_transit_count": len(agent_ids) if fac == "In Transit" and day_places else (0 if day_places else ""),
                    "agent_ids": ",".join(agent_ids),
                    "source": "checkpoints/checkpoint_day_XX_end.json",
                    "notes": "checkpoint day-end approximation; not tick-level occupancy" if day_places else "checkpoint missing for this day",
                    "status": status,
                })
    return rows


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------


def compute_effective_task_completion_metrics(task_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute task completion metrics with delegated-source denominator repair."""

    task_ids = [str(r.get("task_id") or "") for r in task_rows if r.get("task_id")]
    task_count = len(set(task_ids)) if task_ids else len(task_rows)
    completed_task_count = len([r for r in task_rows if str(r.get("status") or "").lower() == "completed"])
    superseded_count = len([r for r in task_rows if is_superseded_original_task_row(r)])
    effective_den = max(0, task_count - superseded_count)
    rate, pre, clamped = _bounded_rate(completed_task_count, effective_den)
    warning = ""
    if clamped:
        warning = (
            "pre-clamp effective completion rate exceeded 1.0; displayed rate was clamped to 1.0. "
            "Inspect delegated/superseded/replacement task linkage."
        )
    return {
        "task_count": task_count,
        "completed_task_count": completed_task_count,
        "superseded_original_task_count": superseded_count,
        "effective_task_denominator_excluding_superseded": effective_den,
        "effective_task_completion_rate_excluding_superseded": rate if rate is not None else "",
        "effective_task_completion_rate_excluding_superseded_pre_clamp": pre if pre is not None else "",
        "effective_task_completion_rate_clamped": clamped,
        "warning": warning,
    }


def compute_pickup_dropoff_metrics_by_day(
    task_timing_rows: list[dict[str, Any]],
    resolve_day,
    days: list[int],
) -> dict[str, dict[int, int]]:
    raw_total: dict[int, int] = defaultdict(int)
    raw_on_time: dict[int, int] = defaultdict(int)
    transfer_total: dict[int, int] = defaultdict(int)
    transfer_on_time: dict[int, int] = defaultdict(int)
    for row in task_timing_rows:
        if not _is_pickup_dropoff_task(row):
            continue
        d = resolve_day(row, ["completed_at", "deadline_time", "latest_finish", "earliest_start"])
        if d is None:
            continue
        raw_total[d] += 1
        if _is_completed_on_time(row):
            raw_on_time[d] += 1
        if not is_superseded_original_task_row(row):
            transfer_total[d] += 1
            if _is_completed_on_time(row):
                transfer_on_time[d] += 1
    return {
        "raw_total": raw_total,
        "raw_on_time": raw_on_time,
        "transfer_total": transfer_total,
        "transfer_on_time": transfer_on_time,
    }


def build_baseline_summary(
    decision_rows: list[dict[str, Any]],
    task_rows: list[dict[str, Any]],
    task_timing_rows: list[dict[str, Any]],
    decision_quality_rows: list[dict[str, Any]] | None = None,
    *,
    expected_days: int = 3,
) -> list[dict[str, Any]]:
    """Compute baseline operational metrics by day_index 1..expected_days plus mean.

    v5.1 repair: when a day has no data (e.g. a 1-day smoke run), the mean
    no longer treats the missing day as zero. Days without observed data
    write ``""`` (CSV) and ``not_applicable`` in ``mean_basis_notes``.
    """

    decision_quality_rows = list(decision_quality_rows or [])
    # Prefer decision_trace for fallback-rate linkage, but fall back to
    # decision_quality_trace when only quality rows are available.
    decision_metric_rows = list(decision_rows or []) or decision_quality_rows

    by_day: dict[int, dict[str, Any]] = {}

    # task type buckets
    work_task_types = {"work", "work_arrival", "work_shift", "shift_arrival"}

    def _day_of(row: dict[str, Any]) -> int | None:
        if "day_index" in row and row["day_index"] != "":
            try:
                return int(row["day_index"])
            except (ValueError, TypeError):
                pass
        ts = _parse_iso(str(row.get("time", "") or row.get("completed_at", "") or row.get("failed_at", "")))
        return None if ts is None else None

    resolver_warnings: list[str] = []
    base_date, _base_source = infer_base_date(
        rows_by_source={
            "task_trace": task_rows,
            "task_timing_trace": task_timing_rows,
            "decision_trace": decision_metric_rows,
        },
        fallback_default=DEFAULT_BASELINE_START_DATE,
        warnings=resolver_warnings,
    )

    def _resolve_day(row: dict[str, Any], time_keys: list[str]) -> int | None:
        return resolve_day_index(row, base_date=base_date, time_keys=time_keys)

    # Work shift completion: timing rows where task_type is in work_task_types.
    work_completed = defaultdict(int)
    work_total = defaultdict(int)
    lateness_sum = defaultdict(float)
    lateness_count = defaultdict(int)
    for row in task_timing_rows:
        ttype = str(row.get("task_type", "")).lower()
        d = _resolve_day(row, ["completed_at", "deadline_time", "earliest_start"])
        if d is None:
            continue
        status = str(row.get("status", "")).lower()
        if any(t in ttype for t in work_task_types):
            work_total[d] += 1
            if status == "completed":
                work_completed[d] += 1
        if _is_pickup_dropoff_task(row) or str(row.get("deadline_time", "")):
            lateness = _safe_float(row.get("lateness_minutes"), 0.0)
            if str(row.get("deadline_time", "")) and status in {"completed", "failed"}:
                lateness_sum[d] += max(0.0, lateness)
                lateness_count[d] += 1

    pickup_metrics = compute_pickup_dropoff_metrics_by_day(task_timing_rows, _resolve_day, days=list(range(1, max(3, expected_days) + 1)))

    fb_total = defaultdict(int)
    fb_used = defaultdict(int)
    for row in decision_metric_rows:
        d = _resolve_day(row, ["time", "decision_time"])
        if d is None:
            continue
        fb_total[d] += 1
        if _truthy(row.get("fallback_used")):
            fb_used[d] += 1

    def _rate(num_map: dict[int, int], den_map: dict[int, int], d: int) -> float | None:
        m = den_map.get(d, 0)
        if m == 0:
            # No denominator for this day means it was never simulated, not
            # that 0/0 = 0%. Return None so _row treats it as not_applicable.
            return None
        n = num_map.get(d, 0)
        rate, _pre, _clamped = _bounded_rate(n, m)
        return rate

    days = list(range(1, max(3, expected_days) + 1))
    # A day is considered "observed" if it appears in *any* of the input
    # decision/task/timing rows. Unobserved days are reported as "" with
    # status not_applicable so we never average a missing day as zero.
    observed_days: set[int] = set()
    for row in decision_metric_rows + task_rows + task_timing_rows:
        d = _resolve_day(row, ["time", "decision_time", "completed_at", "deadline_time", "earliest_start"])
        if d is not None:
            observed_days.add(d)
    days_for_mean = sorted(observed_days)

    metrics: list[dict[str, Any]] = []

    def _row(metric: str, per_day: dict[int, float | None], num_map: dict[int, int] | None = None, den_map: dict[int, int] | None = None, notes: str = "") -> dict[str, Any]:
        # Only include observed days (and non-None values) in the mean.
        numeric_vals = [
            per_day[d] for d in days_for_mean
            if d in per_day and isinstance(per_day.get(d), (int, float))
        ]
        mean = round(sum(numeric_vals) / len(numeric_vals), 4) if numeric_vals else ""
        # CSV cells: blank for not_applicable, blank for None, else the value.
        def _cell(d: int) -> Any:
            v = per_day.get(d)
            if v is None or d not in observed_days:
                return ""
            return v
        mean_basis_notes = (
            f"observed_days={sorted(observed_days)}; "
            f"days_skipped_for_mean={sorted(set(days) - observed_days)}"
        )
        payload: dict[str, Any] = {
            "metric": metric,
            "mean": mean,
            "numerator": sum((num_map or {}).values()) if num_map else "",
            "denominator": sum((den_map or {}).values()) if den_map else "",
            "notes": notes,
            "mean_basis_notes": mean_basis_notes,
            "source_trace": "task_timing_trace.csv,decision_trace.csv",
        }
        for d in days:
            payload[f"day_{d}"] = _cell(d)
        return payload

    metrics.append(_row(
        "work_shift_completion_rate",
        {d: _rate(work_completed, work_total, d) for d in days},
        num_map=work_completed,
        den_map=work_total,
    ))
    metrics.append(_row(
        "school_pickup_dropoff_on_time_rate_raw",
        {d: _rate(pickup_metrics["raw_on_time"], pickup_metrics["raw_total"], d) for d in days},
        num_map=pickup_metrics["raw_on_time"],
        den_map=pickup_metrics["raw_total"],
        notes="raw task-event denominator includes delegated/superseded source pickup/dropoff task rows",
    ))
    metrics.append(_row(
        "school_pickup_dropoff_on_time_rate_transfer_aware",
        {d: _rate(pickup_metrics["transfer_on_time"], pickup_metrics["transfer_total"], d) for d in days},
        num_map=pickup_metrics["transfer_on_time"],
        den_map=pickup_metrics["transfer_total"],
        notes="transfer-aware responsibility-level denominator excludes delegated/superseded source rows and counts completed replacement tasks",
    ))
    # Average lateness uses observed days only.
    lateness_per_day = {
        d: (round(lateness_sum.get(d, 0.0) / lateness_count[d], 4) if lateness_count.get(d) else None)
        for d in days
    }
    lateness_observed = [v for d, v in lateness_per_day.items() if d in observed_days and isinstance(v, (int, float))]
    lateness_payload: dict[str, Any] = {
        "metric": "average_lateness_deadline_tasks",
        "mean": (round(sum(lateness_observed) / len(lateness_observed), 4) if lateness_observed else ""),
        "numerator": sum(lateness_sum.values()),
        "denominator": sum(lateness_count.values()),
        "notes": "minutes; non-late counted as 0; missing days excluded from mean",
        "mean_basis_notes": f"observed_days={sorted(observed_days)}",
        "source_trace": "task_timing_trace.csv",
    }
    for d in days:
        v = lateness_per_day.get(d)
        lateness_payload[f"day_{d}"] = "" if d not in observed_days or v is None else v
    metrics.append(lateness_payload)
    metrics.append(_row(
        "fallback_rate",
        {d: _rate(fb_used, fb_total, d) for d in days},
        num_map=fb_used,
        den_map=fb_total,
    ))
    return metrics


# ---------------------------------------------------------------------------
# KGC growth
# ---------------------------------------------------------------------------


CATEGORY_RULES: list[tuple[str, list[str]]] = [
    (
        "Task / Responsibility-related",
        ["task", "responsibility", "obligation", "assignment", "schedule", "workshift", "delegat", "handoff", "pickup", "dropoff"],
    ),
    (
        "Decision / Planning-related",
        ["decision", "plan", "episode", "reflection", "habit", "pattern", "routeexperience", "learning"],
    ),
    (
        "Communication / Social-related",
        ["message", "post", "directmessage", "publicpost", "channel", "informationitem", "coordination", "sent_to", "visible_to"],
    ),
    (
        "Event / Claim / Memory-related",
        ["event", "claim", "memory", "belief", "experience", "observation", "route_disruption", "unavailability"],
    ),
]

STATIC_NODE_LABELS = {
    "Agent",
    "Facility",
    "Route",
    "Place",
    "Household",
    "Organization",
    "Resource",
    "CommunicationChannel",
}

STATIC_EDGE_TYPES = {
    "LOCATED_AT",
    "CONNECTS_FROM",
    "CONNECTS_TO",
    "MEMBER_OF",
    "LIVES_WITH",
    "PARENT_OF",
    "PARTNER_OF",
    "WORKS_AT",
    "HAS_WORK_SHIFT",
    "BACKUP_FOR",
    "RESPONSIBLE_FOR",
    "HAS_CHANNEL",
    "AT_FACILITY",
}


def categorize_node_type(raw_type: str) -> str:
    rt = (raw_type or "").lower()
    for cat, hints in CATEGORY_RULES:
        if any(h in rt for h in hints):
            return cat
    return "Event / Claim / Memory-related"


def _truthy_dynamic(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def _node_labels(node: dict[str, Any]) -> list[str]:
    labels = node.get("labels") or []
    return [str(x) for x in labels] if isinstance(labels, list) else [str(labels)]


def _is_dynamic_node(node: dict[str, Any]) -> bool:
    labels = set(_node_labels(node))
    if labels and labels.issubset(STATIC_NODE_LABELS):
        return False
    props = node.get("properties") or {}
    node_id = str(node.get("id") or props.get("id") or "")
    # Initial relationship/responsibility objects exist before the routine run;
    # do not count them as dynamic growth unless the id/properties indicate a
    # runtime handoff/delegation/task-state object.
    if labels.intersection({"Responsibility", "Obligation", "WorkShift"}):
        dynamic_hint = "delegat" in node_id.lower() or "task" in node_id.lower() or props.get("day_index") not in (None, "")
        return bool(dynamic_hint)
    return True


def _node_category(node: dict[str, Any]) -> str:
    labels = _node_labels(node)
    props = node.get("properties") or {}
    raw = " ".join(labels + [str(props.get("task_type", "")), str(props.get("event_type", "")), str(props.get("type", "")), str(node.get("id", ""))])
    if "DecisionEpisode" in labels:
        return "Decision / Planning-related"
    if any(lbl in labels for lbl in ["Task", "Responsibility", "Obligation", "WorkShift"]):
        return "Task / Responsibility-related"
    if any(lbl in labels for lbl in ["Message", "DirectMessage", "PublicPost", "InformationItem", "CoordinationEpisode"]):
        return "Communication / Social-related"
    return categorize_node_type(raw)


def _checkpoint_growth_rows(checkpoints_dir: Path, *, expected_days: int = 3) -> list[dict[str, Any]]:
    if not checkpoints_dir.is_dir():
        return []
    categories = [c for c, _ in CATEGORY_RULES]
    previous_nodes = {cat: 0 for cat in categories}
    previous_edges = {cat: 0 for cat in categories}
    rows: list[dict[str, Any]] = []
    for day in range(1, expected_days + 1):
        cp = checkpoints_dir / f"checkpoint_day_{day:02d}_end.json"
        if not cp.is_file():
            # Keep the output rectangular and explicit when a later day did not run.
            for cat in categories:
                rows.append({
                    "day_index": day,
                    "node_category": cat,
                    "node_count": "",
                    "cumulative_node_count": "",
                    "edge_count": "",
                    "cumulative_edge_count": "",
                    "source": "checkpoint graph fallback",
                    "notes": f"checkpoint_day_{day:02d}_end.json missing; not_applicable",
                })
            continue
        payload = _load_checkpoint_payload(cp)
        graph = payload.get("graph") or {}
        nodes = graph.get("nodes") or []
        edges = graph.get("edges") or []
        dynamic_node_ids: dict[str, str] = {}
        cumulative_nodes = {cat: 0 for cat in categories}
        for node in nodes if isinstance(nodes, list) else []:
            if not isinstance(node, dict) or not _is_dynamic_node(node):
                continue
            cat = _node_category(node)
            dynamic_node_ids[str(node.get("id") or "")] = cat
            cumulative_nodes[cat] += 1
        cumulative_edges = {cat: 0 for cat in categories}
        for edge in edges if isinstance(edges, list) else []:
            if not isinstance(edge, dict):
                continue
            etype = str(edge.get("type") or "")
            if etype in STATIC_EDGE_TYPES:
                continue
            source = str(edge.get("source") or "")
            target = str(edge.get("target") or "")
            cat = dynamic_node_ids.get(source) or dynamic_node_ids.get(target)
            if not cat:
                continue
            cumulative_edges[cat] += 1
        for cat in categories:
            rows.append({
                "day_index": day,
                "node_category": cat,
                "node_count": max(0, cumulative_nodes[cat] - previous_nodes[cat]),
                "cumulative_node_count": cumulative_nodes[cat],
                "edge_count": max(0, cumulative_edges[cat] - previous_edges[cat]),
                "cumulative_edge_count": cumulative_edges[cat],
                "source": "checkpoint graph fallback",
                "notes": "excludes static Agent/Facility/Route/Household/Place/Organization objects and initial static relationship edges",
            })
        previous_nodes = cumulative_nodes
        previous_edges = cumulative_edges
    return rows


def _graph_delta_growth_rows(graph_delta_rows: list[dict[str, Any]], *, expected_days: int = 3) -> list[dict[str, Any]]:
    by_day_cat = defaultdict(lambda: {"node_count": 0, "edge_count": 0, "sources": set()})
    base_date = None
    for row in graph_delta_rows:
        ts = _parse_iso(str(row.get("time", "") or row.get("sim_time", "")))
        if ts is not None and (base_date is None or ts.date() < base_date):
            base_date = ts.date()
    for row in graph_delta_rows:
        if str(row.get("is_initial_static", "")).strip().lower() in {"true", "1", "yes"}:
            continue
        if "is_dynamic" in row and not _truthy_dynamic(row.get("is_dynamic")):
            continue
        di_raw = row.get("day_index", row.get("day"))
        try:
            day = int(di_raw) if di_raw not in (None, "") else None
        except (ValueError, TypeError):
            day = None
        if day is None:
            ts = _parse_iso(str(row.get("time", "") or row.get("sim_time", "")))
            if ts is None or base_date is None:
                continue
            day = (ts.date() - base_date).days + 1
        if day < 1:
            continue
        node_delta = max(0, int(_safe_float(row.get("node_delta"), 0)))
        edge_delta = max(0, int(_safe_float(row.get("edge_delta"), 0)))
        if node_delta == 0 and edge_delta == 0:
            continue
        raw_type = str(
            row.get("dynamic_category", "")
            or row.get("node_type", "")
            or row.get("object_type", "")
            or row.get("action_type", "")
            or row.get("delta_type", "")
            or row.get("reason", "")
        )
        cat = raw_type if raw_type in {c for c, _ in CATEGORY_RULES} else categorize_node_type(raw_type)
        bucket = by_day_cat[(day, cat)]
        bucket["node_count"] += node_delta
        bucket["edge_count"] += edge_delta
        bucket["sources"].add(str(row.get("object_type") or row.get("action_type") or row.get("delta_type") or "unknown"))
    if not by_day_cat:
        return []
    categories = [c for c, _ in CATEGORY_RULES]
    days = range(1, max(expected_days, max(k[0] for k in by_day_cat.keys())) + 1)
    rows: list[dict[str, Any]] = []
    cumulative_nodes: dict[str, int] = defaultdict(int)
    cumulative_edges: dict[str, int] = defaultdict(int)
    for day in days:
        for cat in categories:
            data = by_day_cat.get((day, cat), {"node_count": 0, "edge_count": 0, "sources": set()})
            cumulative_nodes[cat] += int(data["node_count"])
            cumulative_edges[cat] += int(data["edge_count"])
            rows.append({
                "day_index": day,
                "node_category": cat,
                "node_count": int(data["node_count"]),
                "cumulative_node_count": cumulative_nodes[cat],
                "edge_count": int(data["edge_count"]),
                "cumulative_edge_count": cumulative_edges[cat],
                "source": "graph_delta_trace.csv",
                "notes": "types=" + ";".join(sorted(data["sources"])) if data.get("sources") else "",
            })
    return rows


def build_kgc_growth(
    graph_delta_rows: list[dict[str, Any]],
    checkpoints_dir: Path | None = None,
    *,
    expected_days: int = 3,
) -> list[dict[str, Any]]:
    """Aggregate dynamic node and edge growth per day x category.

    Prefer checkpoint graph counts when available because they preserve node
    labels and allow exclusion of static world elements. Fall back to
    graph_delta_trace rows for synthetic/unit-test inputs or older runs.
    """

    checkpoint_rows = _checkpoint_growth_rows(checkpoints_dir, expected_days=expected_days) if checkpoints_dir else []
    if checkpoint_rows:
        return checkpoint_rows
    return _graph_delta_growth_rows(graph_delta_rows, expected_days=expected_days)


# ---------------------------------------------------------------------------
# Plot helpers (matplotlib optional)
# ---------------------------------------------------------------------------


def _try_render_heatmap(rows: list[dict[str, Any]], png_path: Path, svg_path: Path) -> bool:
    if not rows:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        LOGGER.warning("matplotlib not available; skipping heatmap render: %s", exc)
        return False
    days = sorted({r["day_index"] for r in rows})
    facilities = list(dict.fromkeys(r["facility_name"] for r in rows))
    bin_starts = list(dict.fromkeys(r["time_bin_start"] for r in rows))
    fig, axes = plt.subplots(len(days), 1, figsize=(10, 2.0 * len(days) + 1.5), sharex=True)
    if len(days) == 1:
        axes = [axes]

    def _row_count(r: dict[str, Any]) -> int:
        v = r.get("agent_count")
        if isinstance(v, (int, float)):
            return int(v)
        try:
            return int(v) if v not in (None, "") else 0
        except (TypeError, ValueError):
            return 0

    vmax = max((_row_count(r) for r in rows), default=1) or 1
    for ax, day in zip(axes, days):
        z = np.zeros((len(facilities), len(bin_starts)), dtype=int)
        day_has_data = False
        idx_fac = {f: i for i, f in enumerate(facilities)}
        idx_bin = {b: i for i, b in enumerate(bin_starts)}
        for r in rows:
            if r["day_index"] != day:
                continue
            z[idx_fac[r["facility_name"]], idx_bin[r["time_bin_start"]]] = _row_count(r)
            if str(r.get("status", "")).lower() not in {"not_applicable", "no_data", "missing"}:
                day_has_data = True
        im = ax.imshow(z, aspect="auto", cmap="YlGnBu", vmin=0, vmax=vmax)
        ax.set_yticks(range(len(facilities)))
        ax.set_yticklabels(facilities, fontsize=8)
        ax.set_title(f"Day {day}", fontsize=10, loc="left")
        if not day_has_data:
            ax.text(0.5, 0.5, f"No data for Day {day}", transform=ax.transAxes, ha="center", va="center", fontsize=10, bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "linewidth": 0.5})
    axes[-1].set_xticks(range(len(bin_starts)))
    axes[-1].set_xticklabels(bin_starts, rotation=45, fontsize=7)
    fig.suptitle("Days 1-3 Facility Occupancy Timeline Heatmap", fontsize=12)
    fig.colorbar(im, ax=axes, shrink=0.7, pad=0.02, label="agent count")
    fig.tight_layout(rect=[0, 0, 0.96, 0.96])
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=200, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return True


def _try_render_kgc_growth(rows: list[dict[str, Any]], png_path: Path, svg_path: Path) -> bool:
    if not rows:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        LOGGER.warning("matplotlib not available; skipping KGC growth render: %s", exc)
        return False
    present_days = sorted({int(r["day_index"]) for r in rows if str(r.get("day_index", "")).isdigit() or isinstance(r.get("day_index"), int)})
    days = list(range(1, max(3, max(present_days or [1])) + 1))
    cats = [c for c, _ in CATEGORY_RULES]
    bottoms = np.zeros(len(days))
    fig, ax1 = plt.subplots(figsize=(7, 5))
    for cat in cats:
        per_day = []
        for d in days:
            row = next((r for r in rows if int(_safe_float(r.get("day_index"), 0)) == d and r.get("node_category") == cat), None)
            per_day.append(_safe_float(row.get("cumulative_node_count"), 0.0) if row else 0.0)
        ax1.bar(days, per_day, bottom=bottoms, label=cat)
        bottoms = bottoms + np.array(per_day)
    ax1.set_xlabel("Day")
    ax1.set_ylabel("Cumulative dynamic node count")
    ax1.set_xticks(days)
    ax1.legend(loc="upper left", fontsize=8)
    # line for cumulative edges total
    edges_total = []
    cum = 0
    for d in days:
        cum_d = sum(_safe_float(r.get("cumulative_edge_count"), 0.0) for r in rows if int(_safe_float(r.get("day_index"), 0)) == d)
        cum = cum_d
        edges_total.append(cum_d)
    ax2 = ax1.twinx()
    ax2.plot(days, edges_total, color="black", marker="o", label="cumulative edges")
    ax2.set_ylabel("Cumulative dynamic edge count")
    ax2.legend(loc="upper right", fontsize=8)
    for d in days:
        if d not in set(present_days):
            ax1.text(d, max(bottoms.max() if hasattr(bottoms, "max") else 1, 1) * 0.35, f"No data for Day {d}", ha="center", va="center", fontsize=8, rotation=90, bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "linewidth": 0.5})
    fig.suptitle("Cumulative dynamic KGC growth by day", fontsize=12)
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=200, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# RC1.1 paper-facing derived tables and figures
# ---------------------------------------------------------------------------


def build_key_facility_occupancy(
    location_rows: list[dict[str, Any]],
    checkpoints_dir: Path | None = None,
    *,
    start_hour: int = 6,
    end_hour: int = 23,
    bin_minutes: int = 30,
    expected_days: int = 3,
) -> list[dict[str, Any]]:
    rows = build_facility_occupancy(
        location_rows,
        start_hour=start_hour,
        end_hour=end_hour,
        bin_minutes=bin_minutes,
        facilities=KEY_FACILITIES,
        expected_days=expected_days,
    )
    if not rows and checkpoints_dir is not None:
        rows = build_facility_occupancy_from_checkpoints(
            checkpoints_dir,
            start_hour=start_hour,
            end_hour=end_hour,
            bin_minutes=bin_minutes,
            facilities=KEY_FACILITIES,
            expected_days=expected_days,
        )
    out: list[dict[str, Any]] = []
    for row in rows:
        out.append({
            "day": row.get("day_index", ""),
            "bin_start": row.get("time_bin_start", ""),
            "bin_end": row.get("time_bin_end", ""),
            "facility": row.get("facility_name", ""),
            "mean_occupancy": row.get("mean_occupancy", ""),
            "unique_agent_count": row.get("unique_agent_count", ""),
            "agent_tick_count": row.get("agent_tick_count", ""),
            "source": row.get("source", ""),
            "status": row.get("status", ""),
            "notes": row.get("notes", ""),
        })
    return out


def _try_render_key_facility_heatmap(rows: list[dict[str, Any]], png_path: Path, svg_path: Path) -> bool:
    if not rows:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        LOGGER.warning("matplotlib not available; skipping key facility heatmap render: %s", exc)
        return False

    parsed_days = sorted({d for r in rows for d in [resolve_day_index(r, time_keys=("day", "bin_start"))] if d is not None})
    days = list(range(1, max(3, max(parsed_days or [1])) + 1))
    facilities = [f for f in KEY_FACILITIES if any(r.get("facility") == f for r in rows)] or list(KEY_FACILITIES)
    bin_starts = list(dict.fromkeys(str(r.get("bin_start", "")) for r in rows if r.get("bin_start") != ""))
    if not bin_starts:
        return False

    def _numeric(row: dict[str, Any]) -> float | None:
        for key in ("mean_occupancy", "unique_agent_count"):
            value = row.get(key)
            if value in (None, "", "N/A"):
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        return None

    has_mean = any(r.get("mean_occupancy") not in (None, "", "N/A") for r in rows)
    value_label = "Mean observed agents per 30-min bin" if has_mean else "Unique agent count per 30-min bin"
    numeric_values = [v for r in rows for v in [_numeric(r)] if v is not None]
    vmax = max(numeric_values, default=1.0) or 1.0

    fig, axes = plt.subplots(1, len(days), figsize=(4.0 * len(days) + 0.8, 3.6), sharey=True)
    if len(days) == 1:
        axes = [axes]
    im = None
    for ax, day in zip(axes, days):
        z = np.zeros((len(facilities), len(bin_starts)), dtype=float)
        day_has_data = False
        idx_fac = {f: i for i, f in enumerate(facilities)}
        idx_bin = {b: i for i, b in enumerate(bin_starts)}
        for r in rows:
            d = resolve_day_index(r, time_keys=("day",))
            if d != day:
                continue
            fac = str(r.get("facility"))
            bs = str(r.get("bin_start"))
            if fac in idx_fac and bs in idx_bin:
                value = _numeric(r)
                if value is not None and str(r.get("status", "")).lower() not in {"not_applicable", "no_data", "missing"}:
                    z[idx_fac[fac], idx_bin[bs]] = value
                    day_has_data = True
        im = ax.imshow(z, aspect="auto", vmin=0, vmax=vmax)
        ax.set_title(f"Day {day}", fontsize=10)
        ax.set_yticks(range(len(facilities)))
        ax.set_yticklabels(facilities, fontsize=8)
        tick_positions = [i for i, b in enumerate(bin_starts) if b.endswith(":00") and int(b.split(":")[0]) % 2 == 0]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([bin_starts[i] for i in tick_positions], rotation=35, ha="right", fontsize=7)
        ax.set_xlabel("Time")
        if not day_has_data:
            ax.text(0.5, 0.5, f"No data for Day {day}", transform=ax.transAxes, ha="center", va="center", fontsize=10, bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "linewidth": 0.5})
    fig.suptitle("Key facility occupancy during baseline days", fontsize=12, y=0.98)
    fig.subplots_adjust(left=0.10, right=0.90, bottom=0.18, top=0.84, wspace=0.08)
    if im is not None:
        cax = fig.add_axes([0.92, 0.22, 0.014, 0.56])
        fig.colorbar(im, cax=cax, label=value_label)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return True



def build_key_facility_occupancy_revised(
    location_rows: list[dict[str, Any]],
    *,
    start_hour: int = 6,
    end_hour: int = 23,
    bin_minutes: int = 60,
    expected_days: int = 3,
) -> list[dict[str, Any]]:
    """Build the RC1.3 continuous-day key facility occupancy figure table."""
    facilities = ["North Homes", "South Homes", "School", "Office Hub", "Civic Hub", "Market", "Clinic"]
    grid_agents: dict[tuple[int, str, str], list[str]] = defaultdict(list)
    grid_adjustments: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    if not location_rows:
        return []
    resolver_warnings: list[str] = []
    base_date, _base_source = infer_base_date(rows_by_source={"agent_location_trace": location_rows}, fallback_default=DEFAULT_BASELINE_START_DATE, warnings=resolver_warnings)
    for row in location_rows:
        ts = None
        for time_key in ("time", "sim_time", "timestamp", "created_at_sim_time"):
            ts = parse_datetime_value(str(row.get(time_key, "")), base_date=base_date)
            if ts is not None:
                break
        if ts is None:
            continue
        day = resolve_day_index(row, base_date=base_date, time_keys=("time", "sim_time", "timestamp", "created_at_sim_time"))
        if day is None:
            continue
        minutes = ts.hour * 60 + ts.minute
        if minutes < start_hour * 60 or minutes >= end_hour * 60:
            continue
        bucket = (minutes // bin_minutes) * bin_minutes
        h, m = divmod(bucket, 60)
        bin_start = f"{h:02d}:{m:02d}"
        place = str(row.get("current_place", "") or "")
        if not place or _truthy(row.get("traveling")) or place == "in_transit":
            # Revised main figure intentionally excludes transit from the core facilities.
            continue
        fac = _name_for_place(place, facilities)
        if fac not in facilities:
            continue
        key = (day, bin_start, fac)
        agent_id = str(row.get("agent_id", ""))
        grid_agents[key].append(agent_id)
        if _truthy(row.get("beneficiary_adjusted")) or row.get("adjustment_reason"):
            grid_adjustments[key].append(row)
    out: list[dict[str, Any]] = []
    bin_starts: list[str] = []
    bs = start_hour * 60
    while bs < end_hour * 60:
        h, m = divmod(bs, 60)
        bin_starts.append(f"{h:02d}:{m:02d}")
        bs += bin_minutes
    ticks_per_bin = max(1, bin_minutes // 10)
    observed_days = sorted({k[0] for k in grid_agents})
    for day in range(1, expected_days + 1):
        for bin_index, bin_start in enumerate(bin_starts):
            end_minutes = int(bin_start.split(":")[0]) * 60 + int(bin_start.split(":")[1]) + bin_minutes
            eh, em = divmod(end_minutes, 60)
            bin_end = f"{eh:02d}:{em:02d}"
            continuous_bin_index = (day - 1) * len(bin_starts) + bin_index
            for fac in facilities:
                key = (day, bin_start, fac)
                agents = grid_agents.get(key, [])
                unique_agents = sorted(set(agents))
                adjustment_rows = grid_adjustments.get(key, [])
                status = "observed" if day in observed_days else "not_applicable"
                out.append({
                    "day": day,
                    "day_label": f"Day {day}",
                    "bin_start": bin_start,
                    "bin_end": bin_end,
                    "continuous_bin_index": continuous_bin_index,
                    "facility": fac,
                    "mean_occupancy": (round(len(agents) / ticks_per_bin, 4) if status == "observed" else ""),
                    "unique_agent_count": (len(unique_agents) if status == "observed" else ""),
                    "agent_tick_count": (len(agents) if status == "observed" else ""),
                    "agent_ids": ",".join(unique_agents),
                    "beneficiary_adjusted": bool(any(_truthy(r.get("beneficiary_adjusted")) for r in adjustment_rows)),
                    "adjustment_reason": ";".join(sorted({str(r.get("adjustment_reason") or "") for r in adjustment_rows if r.get("adjustment_reason")})),
                    "raw_place": ";".join(sorted({str(r.get("raw_place") or "") for r in adjustment_rows if r.get("raw_place")})),
                    "adjusted_place": ";".join(sorted({str(r.get("adjusted_place") or "") for r in adjustment_rows if r.get("adjusted_place")})),
                    "supporting_task_id": ";".join(sorted({str(r.get("supporting_task_id") or "") for r in adjustment_rows if r.get("supporting_task_id")})),
                    "supporting_task_type": ";".join(sorted({str(r.get("supporting_task_type") or "") for r in adjustment_rows if r.get("supporting_task_type")})),
                    "source": "traces/agent_location_trace.csv",
                    "status": status,
                    "notes": "beneficiary-adjusted report-level occupancy" if adjustment_rows else ("" if status == "observed" else "day not present in source trace"),
                })
    return out


def _try_render_key_facility_revised(rows: list[dict[str, Any]], png_path: Path, svg_path: Path) -> bool:
    if not rows:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        LOGGER.warning("matplotlib not available; skipping revised key facility heatmap: %s", exc)
        return False
    facilities = ["North Homes", "South Homes", "School", "Office Hub", "Civic Hub", "Market", "Clinic"]
    rows_obs = [r for r in rows if str(r.get("status", "")).lower() != "not_applicable"]
    if not rows_obs:
        return False
    days = sorted({int(float(r.get("day"))) for r in rows_obs if str(r.get("day", "")).replace(".", "", 1).isdigit()})
    bin_starts = list(dict.fromkeys(str(r.get("bin_start")) for r in rows if r.get("bin_start") != ""))
    if not days or not bin_starts:
        return False
    x_count = len(days) * len(bin_starts)
    z = np.zeros((len(facilities), x_count), dtype=float)
    for r in rows:
        try:
            day = int(float(r.get("day")))
        except Exception:
            continue
        fac = str(r.get("facility"))
        if fac not in facilities:
            continue
        bs = str(r.get("bin_start"))
        if bs not in bin_starts:
            continue
        value = r.get("mean_occupancy")
        if value in (None, "", "N/A"):
            value = r.get("unique_agent_count")
        try:
            v = float(value)
        except Exception:
            v = 0.0
        x = (day - 1) * len(bin_starts) + bin_starts.index(bs)
        if 0 <= x < x_count:
            z[facilities.index(fac), x] = v
    vmax = max(float(z.max()), 1.0)
    fig_width = max(11, min(22, 1.8 * len(days) + 6))
    fig, ax = plt.subplots(figsize=(fig_width, 4.3))
    im = ax.imshow(z, aspect="auto", vmin=0, vmax=vmax)
    ax.set_yticks(range(len(facilities)))
    ax.set_yticklabels(facilities, fontsize=8)
    tick_positions = []
    tick_labels = []
    for day in range(1, max(days) + 1):
        day_offset = (day - 1) * len(bin_starts)
        for i, bs in enumerate(bin_starts):
            if bs.endswith(":00") and int(bs.split(":")[0]) % 4 == 0:
                tick_positions.append(day_offset + i)
                tick_labels.append(bs)
        if day > 1:
            ax.axvline(day_offset - 0.5, color="white", linewidth=1.4)
        center = day_offset + (len(bin_starts) - 1) / 2
        ax.text(center, len(facilities) + 0.25, f"Day {day}", ha="center", va="top", fontsize=8)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=6.5)
    ax.set_xlabel("Simulation time (continuous baseline timeline)")
    ax.set_title("Revised key facility occupancy during baseline days", fontsize=12)
    fig.subplots_adjust(left=0.12, right=0.90, bottom=0.23, top=0.88)
    cax = fig.add_axes([0.92, 0.25, 0.014, 0.55])
    fig.colorbar(im, cax=cax, label="Mean occupants per bin")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=230, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return True


def _decision_rows_for_quality(decision_rows: list[dict[str, Any]], decision_quality_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return list(decision_rows or []) or list(decision_quality_rows or [])


def build_baseline_performance_summary(
    run_summary: dict[str, Any],
    decision_rows: list[dict[str, Any]],
    decision_quality_rows: list[dict[str, Any]],
    task_timing_rows: list[dict[str, Any]],
    *,
    expected_days: int = 3,
    base_date: Any = None,
    warnings: list[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    drows = _decision_rows_for_quality(decision_rows, decision_quality_rows)
    decision_count = len(drows)
    fallback_count = len([r for r in drows if _truthy(r.get("fallback_used"))])
    invalid_count = len([
        r for r in drows
        if _truthy(r.get("invalid_decision"))
        or str(r.get("validation_status") or "").lower() in {"attempted_invalid_action", "attempted_invalid_json", "rejected_by_validator", "action_rejected"}
        or str(r.get("fallback_reason") or "").lower() in {"invalid_action", "invalid_json", "validator_rejection"}
    ])
    llm_attempted = int(_safe_float(run_summary.get("llm_attempted_count"), 0))
    llm_success = int(_safe_float(run_summary.get("llm_success_count"), 0))
    effective = compute_effective_task_completion_metrics(task_timing_rows)
    resolver_warnings: list[str] = []
    if base_date is None:
        base_date, _base_source = infer_base_date(
            run_summary=run_summary,
            rows_by_source={
                "task_timing_trace": task_timing_rows,
                "decision_trace": decision_rows,
                "decision_quality_trace": decision_quality_rows,
            },
            fallback_default=DEFAULT_BASELINE_START_DATE,
            warnings=resolver_warnings,
        )
    def _resolve_day(row: dict[str, Any], keys: list[str]) -> int | None:
        return resolve_day_index(row, base_date=base_date, time_keys=keys, warnings=resolver_warnings)
    pickup = compute_pickup_dropoff_metrics_by_day(
        task_timing_rows,
        _resolve_day,
        expected_days_list(expected_days),
    )
    if warnings is not None:
        warnings.extend(resolver_warnings[:20])
    deadline_rows = [r for r in task_timing_rows if r.get("deadline_time") or r.get("latest_finish") or r.get("pickup_deadline")]
    deadline_den = len(deadline_rows)
    deadline_bad = len([r for r in deadline_rows if not _is_completed_on_time(r)])

    def add(metric: str, num: int | float | str, den: int | float | str, source: str, notes: str = "") -> None:
        if den in ("", None) or _safe_float(den, 0.0) <= 0:
            rows.append({"metric": metric, "numerator": num, "denominator": den, "rate": "", "percent": "", "source": source, "notes": notes or "N/A: denominator is zero"})
            return
        rate, pre, clamped = _bounded_rate(_safe_float(num, 0.0), _safe_float(den, 0.0))
        note = notes
        if clamped:
            note = (note + "; " if note else "") + f"pre_clamp_rate={pre}; displayed rate clamped to 1.0"
        rows.append({
            "metric": metric,
            "numerator": num,
            "denominator": den,
            "rate": rate if rate is not None else "",
            "percent": round((rate or 0.0) * 100.0, 2) if rate is not None else "",
            "source": source,
            "notes": note,
        })

    add("LLM success rate", llm_success, llm_attempted, "run_summary.json", "N/A for mock/heuristic runs with no LLM attempts")
    add("Fallback-free decision rate", max(0, decision_count - fallback_count), decision_count, "decision_trace.csv/decision_quality_trace.csv")
    add("Valid decision rate", max(0, decision_count - invalid_count), decision_count, "decision_trace.csv/decision_quality_trace.csv")
    add(
        "Task success rate",
        effective.get("completed_task_count", 0),
        effective.get("effective_task_denominator_excluding_superseded", 0),
        "task_timing_trace.csv",
        "effective denominator excludes delegated/superseded source tasks",
    )
    add("Deadline satisfaction rate", max(0, deadline_den - deadline_bad), deadline_den, "task_timing_trace.csv")
    add(
        "Pickup/dropoff on-time rate (transfer-aware)",
        sum(pickup["transfer_on_time"].values()),
        sum(pickup["transfer_total"].values()),
        "task_timing_trace.csv",
        "main-paper responsibility-level pickup/dropoff metric; same transfer-aware denominator as baseline_summary_table.csv",
    )
    return rows


def _try_render_performance_summary(rows: list[dict[str, Any]], png_path: Path, svg_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        LOGGER.warning("matplotlib not available; skipping performance chart: %s", exc)
        return False
    if not rows:
        return False
    order = [
        "LLM success rate",
        "Fallback-free decision rate",
        "Valid decision rate",
        "Task success rate",
        "Deadline satisfaction rate",
        "Pickup/dropoff on-time rate (transfer-aware)",
    ]
    lookup = {str(r.get("metric")): r for r in rows}
    plot_rows = [lookup[m] for m in order if m in lookup]
    plot_rows.extend([r for r in rows if str(r.get("metric")) not in order])
    if not plot_rows:
        return False
    labels = [str(r.get("metric", "")) for r in plot_rows]
    y_pos = list(range(len(plot_rows)))
    fig, ax = plt.subplots(figsize=(8.8, max(3.8, 0.52 * len(plot_rows) + 1.4)))
    for y, row in zip(y_pos, plot_rows):
        percent = row.get("percent")
        if percent in ("", None):
            ax.plot([1.0], [y], marker="o", color="0.55", markersize=4)
            ax.text(3.0, y, "N/A", va="center", ha="left", fontsize=8)
            continue
        val = max(0.0, min(100.0, _safe_float(percent, 0.0)))
        bars = ax.barh([y], [val])
        x_label = min(99.0, val + 1.5) if val < 96 else val - 2.0
        ha = "left" if val < 96 else "right"
        ax.text(x_label, y, f"{val:.1f}%", va="center", ha=ha, fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percent")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    ax.set_title("Baseline performance summary")
    ax.text(0.0, -0.18, "N/A denotes denominator = 0, not 0% performance.", transform=ax.transAxes, ha="left", va="top", fontsize=8)
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return True


def build_kgc_daily_dynamic_delta(
    maintenance_rows: list[dict[str, Any]],
    graph_delta_rows: list[dict[str, Any]],
    checkpoints_dir: Path | None,
    *,
    expected_days: int = 3,
    base_date: Any = None,
) -> list[dict[str, Any]]:
    days = expected_days_list(expected_days)
    if base_date is None:
        base_date, _base_source = infer_base_date(
            rows_by_source={"maintenance_summary_by_day": maintenance_rows, "graph_delta_trace": graph_delta_rows},
            fallback_default=DEFAULT_BASELINE_START_DATE,
        )
    if maintenance_rows:
        by_day: dict[int, dict[str, Any]] = {}
        for r in maintenance_rows:
            d = resolve_day_index(r, base_date=base_date, time_keys=("day", "day_index", "sim_time", "timestamp"))
            if d is None:
                continue
            by_day[d] = r
        out: list[dict[str, Any]] = []
        for d in sorted(set(days) | set(by_day.keys())):
            r = by_day.get(d)
            if r is None:
                out.append({"day": d, "node_delta": "", "edge_delta": "", "before_node_count": "", "after_node_count": "", "before_edge_count": "", "after_edge_count": "", "source": "traces/maintenance_summary_by_day.csv", "notes": f"No data for Day {d}", "status": "no_data"})
            else:
                out.append({
                    "day": d,
                    "node_delta": r.get("node_delta", ""),
                    "edge_delta": r.get("edge_delta", ""),
                    "before_node_count": r.get("before_node_count", ""),
                    "after_node_count": r.get("after_node_count", ""),
                    "before_edge_count": r.get("before_edge_count", ""),
                    "after_edge_count": r.get("after_edge_count", ""),
                    "source": "traces/maintenance_summary_by_day.csv",
                    "notes": "preferred source",
                    "status": "observed",
                })
        return out
    if graph_delta_rows:
        by_day: dict[int, dict[str, Any]] = defaultdict(lambda: {"node_delta": 0, "edge_delta": 0, "before_node_count": "", "after_node_count": "", "before_edge_count": "", "after_edge_count": ""})
        for r in graph_delta_rows:
            d = resolve_day_index(r, base_date=base_date, time_keys=("day", "day_index", "sim_time", "timestamp", "time"))
            if d is None:
                continue
            b = by_day[d]
            b["node_delta"] += int(_safe_float(r.get("node_delta"), 0))
            b["edge_delta"] += int(_safe_float(r.get("edge_delta"), 0))
            for k in ["before_node_count", "after_node_count", "before_edge_count", "after_edge_count"]:
                if r.get(k) not in (None, ""):
                    b[k] = r.get(k)
        out = []
        for d in sorted(set(days) | set(by_day.keys())):
            vals = by_day.get(d)
            if vals is None:
                out.append({"day": d, "node_delta": "", "edge_delta": "", "before_node_count": "", "after_node_count": "", "before_edge_count": "", "after_edge_count": "", "source": "traces/graph_delta_trace.csv", "notes": f"No data for Day {d}", "status": "no_data"})
            else:
                out.append({"day": d, **vals, "source": "traces/graph_delta_trace.csv", "notes": "fallback source", "status": "observed"})
        return out
    if checkpoints_dir and checkpoints_dir.is_dir():
        out: list[dict[str, Any]] = []
        prev_nodes = prev_edges = 0
        for day in days:
            cp = checkpoints_dir / f"checkpoint_day_{day:02d}_end.json"
            if not cp.is_file():
                out.append({"day": day, "node_delta": "", "edge_delta": "", "before_node_count": "", "after_node_count": "", "before_edge_count": "", "after_edge_count": "", "source": "checkpoints", "notes": f"No data for Day {day}; checkpoint missing", "status": "no_data"})
                continue
            payload = _load_checkpoint_payload(cp)
            graph = payload.get("graph") or {}
            nodes = len(graph.get("nodes") or [])
            edges = len(graph.get("edges") or [])
            out.append({"day": day, "node_delta": max(0, nodes - prev_nodes), "edge_delta": max(0, edges - prev_edges), "before_node_count": prev_nodes, "after_node_count": nodes, "before_edge_count": prev_edges, "after_edge_count": edges, "source": "checkpoints/checkpoint_day_XX_end.json", "notes": "fallback from checkpoint graph counts", "status": "observed"})
            prev_nodes, prev_edges = nodes, edges
        return out
    return [{"day": d, "node_delta": "", "edge_delta": "", "before_node_count": "", "after_node_count": "", "before_edge_count": "", "after_edge_count": "", "source": "", "notes": f"No data for Day {d}", "status": "no_data"} for d in days]


def build_kgc_endofday_growth_stabilization(
    checkpoints_dir: Path | None,
    run_summary: dict[str, Any] | None = None,
    *,
    expected_days: int = 3,
) -> list[dict[str, Any]]:
    """Use day-end checkpoint true graph counts for RC1.3 KGC growth."""
    run_summary = run_summary or {}
    days = expected_days_list(expected_days)
    try:
        prev_nodes = int(float(run_summary.get("graph_initial_node_count")))
    except Exception:
        prev_nodes = 0
    try:
        prev_edges = int(float(run_summary.get("graph_initial_edge_count")))
    except Exception:
        prev_edges = 0
    rows: list[dict[str, Any]] = []
    for day in days:
        cp = (checkpoints_dir / f"checkpoint_day_{day:02d}_end.json") if checkpoints_dir else Path("__missing__")
        if not cp.is_file():
            rows.append({
                "day": day,
                "end_node_count": "",
                "end_edge_count": "",
                "net_new_nodes": "",
                "net_new_edges": "",
                "previous_end_node_count": prev_nodes if prev_nodes else "",
                "previous_end_edge_count": prev_edges if prev_edges else "",
                "source_checkpoint": str(cp) if checkpoints_dir else "",
                "status": "missing_checkpoint",
                "notes": f"checkpoint_day_{day:02d}_end.json missing",
            })
            continue
        payload = _load_checkpoint_payload(cp)
        graph = payload.get("graph") or {}
        node_count = len(graph.get("nodes") or [])
        edge_count = len(graph.get("edges") or [])
        if prev_nodes == 0 and day == 1 and run_summary.get("graph_initial_node_count") in (None, ""):
            # If no explicit initial stats are present, use the first checkpoint
            # as previous=0 for a conservative observable net increment.
            previous_node_count = 0
            previous_edge_count = 0
        else:
            previous_node_count = prev_nodes
            previous_edge_count = prev_edges
        rows.append({
            "day": day,
            "end_node_count": node_count,
            "end_edge_count": edge_count,
            "net_new_nodes": node_count - previous_node_count,
            "net_new_edges": edge_count - previous_edge_count,
            "previous_end_node_count": previous_node_count,
            "previous_end_edge_count": previous_edge_count,
            "source_checkpoint": f"checkpoints/{cp.name}",
            "status": "observed",
            "notes": "day-end checkpoint true graph counts",
        })
        prev_nodes, prev_edges = node_count, edge_count
    return rows


def _try_render_kgc_endofday_growth(rows: list[dict[str, Any]], png_path: Path, svg_path: Path) -> bool:
    observed = [r for r in rows if str(r.get("status")) == "observed"]
    if not observed:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        LOGGER.warning("matplotlib not available; skipping KGC end-of-day growth render: %s", exc)
        return False
    days = [int(float(r["day"])) for r in observed]
    nodes = [float(r.get("end_node_count") or 0) for r in observed]
    edges = [float(r.get("end_edge_count") or 0) for r in observed]
    new_nodes = [float(r.get("net_new_nodes") or 0) for r in observed]
    new_edges = [float(r.get("net_new_edges") or 0) for r in observed]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0))
    panels = [
        (axes[0][0], nodes, "End-of-day total nodes", "Nodes", "line"),
        (axes[0][1], edges, "End-of-day total edges", "Edges", "line"),
        (axes[1][0], new_nodes, "Day-to-day net new nodes", "Net new nodes", "bar"),
        (axes[1][1], new_edges, "Day-to-day net new edges", "Net new edges", "bar"),
    ]
    for ax, values, title, ylabel, kind in panels:
        if kind == "bar":
            ax.bar(days, values)
            if len(days) >= 5:
                tail = values[-3:]
                mean = float(np.mean(tail))
                std = float(np.std(tail))
                ax.axhspan(mean - std, mean + std, alpha=0.12)
                ax.text(days[-1], mean, "Days 5-7 band" if days[-3] >= 5 else "last-3 band", fontsize=7, va="bottom", ha="right")
        else:
            ax.plot(days, values, marker="o")
        for x, y in zip(days, values):
            ax.text(x, y, f"{int(y):,}", ha="center", va="bottom", fontsize=7)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Baseline day")
        ax.set_ylabel(ylabel)
        ax.set_xticks(days)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("End-of-day KGC growth and stabilization during baseline", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=230, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return True


def _try_render_daily_delta(rows: list[dict[str, Any]], png_path: Path, svg_path: Path) -> bool:
    if not rows:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        LOGGER.warning("matplotlib not available; skipping KGC daily delta chart: %s", exc)
        return False
    rows_sorted = sorted(rows, key=lambda r: int(_safe_float(r.get("day"), 0)))
    labels = [f"Day {int(_safe_float(r.get('day'), 0))}" for r in rows_sorted]
    node_vals = [_safe_float(r.get("node_delta"), 0.0) for r in rows_sorted]
    edge_vals = [_safe_float(r.get("edge_delta"), 0.0) for r in rows_sorted]
    no_data = [str(r.get("status", "")).lower() in {"no_data", "not_applicable", "missing"} or r.get("node_delta") in ("", None, "N/A") and r.get("edge_delta") in ("", None, "N/A") for r in rows_sorted]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), constrained_layout=True)
    for ax, vals, title in [(axes[0], node_vals, "Daily new nodes"), (axes[1], edge_vals, "Daily new edges")]:
        bars = ax.bar(labels, vals)
        ax.set_title(title)
        ax.set_xlabel("Day")
        ax.set_ylabel("Count")
        ymax = max(vals or [0]) or 1.0
        ax.set_ylim(0, ymax * 1.25)
        for bar, val, missing in zip(bars, vals, no_data):
            x = bar.get_x() + bar.get_width() / 2
            if not missing:
                ax.text(x, val + ymax * 0.03, f"{val:.0f}", ha="center", va="bottom", fontsize=8)
        for idx, missing in enumerate(no_data):
            if missing:
                ax.text(idx, ymax * 0.58, f"No data\nfor {labels[idx]}", ha="center", va="center", fontsize=8, bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "linewidth": 0.5})
    fig.suptitle("KGC daily dynamic delta during baseline")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return True


def build_kgc_memory_regulation(maintenance_rows: list[dict[str, Any]], *, expected_days: int = 3, base_date: Any = None) -> list[dict[str, Any]]:
    fields = ["reflections_created", "habits_updated", "forgotten_items", "compressed_patterns", "departure_buffer_adjustments"]
    days = expected_days_list(expected_days)
    rows: list[dict[str, Any]] = []
    if base_date is None:
        base_date, _base_source = infer_base_date(rows_by_source={"maintenance_summary_by_day": maintenance_rows}, fallback_default=DEFAULT_BASELINE_START_DATE)
    by_day: dict[int, dict[str, Any]] = {}
    for r in maintenance_rows:
        d = resolve_day_index(r, base_date=base_date, time_keys=("day", "day_index", "sim_time", "timestamp"))
        if d is not None:
            by_day[d] = r
    for day in sorted(set(days) | set(by_day.keys())):
        r = by_day.get(day)
        for field in fields:
            if r is None:
                rows.append({"day": day, "operation": field, "count": "N/A", "source": "traces/maintenance_summary_by_day.csv", "notes": f"No data for Day {day}", "status": "no_data"})
            else:
                rows.append({"day": day, "operation": field, "count": r.get(field, "N/A"), "source": "traces/maintenance_summary_by_day.csv", "notes": "" if field in r else "field unavailable", "status": "observed"})
    return rows

def _try_render_memory_regulation(rows: list[dict[str, Any]], png_path: Path, svg_path: Path) -> bool:
    if not rows:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        LOGGER.warning("matplotlib not available; skipping KGC memory regulation chart: %s", exc)
        return False
    days = sorted({int(_safe_float(r.get("day"), 0)) for r in rows if r.get("day") not in (None, "")})
    days = [d for d in days if d > 0]
    if not days:
        return False
    labels = [f"Day {d}" for d in days]
    no_data_by_day = {
        d: all(str(r.get("status", "")).lower() in {"no_data", "not_applicable", "missing"} for r in rows if int(_safe_float(r.get("day"), 0)) == d)
        for d in days
    }
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    x = np.arange(len(days))
    width = 0.34
    panel_a_ops = ["reflections_created", "habits_updated"]
    for idx, op in enumerate(panel_a_ops):
        vals = []
        for day in days:
            row = next((r for r in rows if int(_safe_float(r.get("day"), 0)) == day and r.get("operation") == op), None)
            vals.append(_safe_float(row.get("count"), 0.0) if row and row.get("count") not in ("N/A", "", None) else 0.0)
        bars = axes[0].bar(x + (idx - 0.5) * width, vals, width, label=op)
        ymax = max(vals or [0]) or 1.0
        for bar, val in zip(bars, vals):
            if val > 0:
                axes[0].text(bar.get_x() + bar.get_width() / 2, val + ymax * 0.03, f"{val:.0f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_title("Reflections and habit updates")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Count")
    axes[0].legend(fontsize=8)
    # Panel B: forgetting operations.
    vals = []
    for day in days:
        row = next((r for r in rows if int(_safe_float(r.get("day"), 0)) == day and r.get("operation") == "forgotten_items"), None)
        vals.append(_safe_float(row.get("count"), 0.0) if row and row.get("count") not in ("N/A", "", None) else 0.0)
    bars = axes[1].bar(x, vals, width=0.48)
    ymax_b = max(vals or [0]) or 1.0
    for bar, val in zip(bars, vals):
        if val > 0:
            axes[1].text(bar.get_x() + bar.get_width() / 2, val + ymax_b * 0.03, f"{val:.0f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_title("Forgetting operations")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Count")
    for ax in axes:
        ymax = ax.get_ylim()[1] or 1.0
        for idx, day in enumerate(days):
            if no_data_by_day.get(day):
                ax.text(idx, ymax * 0.55, f"No data\nfor Day {day}", ha="center", va="center", fontsize=8, bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "linewidth": 0.5})
    fig.suptitle("KGC memory regulation during baseline")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return True



def _relpath(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except Exception:
        return str(path)


def _load_json_file(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _detect_run_mode(run_summary: dict[str, Any]) -> str:
    if not run_summary:
        return "unknown"
    llm_attempted = int(_safe_float(run_summary.get("llm_attempted_count"), 0))
    llm_success = int(_safe_float(run_summary.get("llm_success_count"), 0))
    llm_decisions = int(_safe_float(run_summary.get("llm_decision_count"), 0))
    heuristic_decisions = int(_safe_float(run_summary.get("heuristic_decision_count"), 0))
    exp = run_summary.get("experiment_mode") or {}
    if isinstance(exp, dict) and exp.get("enable_llm_decision") and llm_attempted == 0:
        return "heuristic/mock fallback; LLM configured but no usable API key/client was used"
    if llm_attempted > 0 and (llm_success > 0 or llm_decisions > 0):
        return "formal_or_live_llm_attempted"
    if heuristic_decisions > 0:
        return "heuristic/mock"
    return "smoke_or_dry_run_unknown"


def _checkpoint_status(run_dir: Path) -> dict[str, bool]:
    cp = run_dir / "checkpoints"
    return {
        "checkpoint_day_01_end": (cp / "checkpoint_day_01_end.json").is_file(),
        "checkpoint_day_02_end": (cp / "checkpoint_day_02_end.json").is_file(),
        "checkpoint_day_03_end": (cp / "checkpoint_day_03_end.json").is_file(),
        "checkpoint_final": (cp / "checkpoint_final.json").is_file(),
    }




def _days_present_from_rows(
    rows: list[dict[str, Any]],
    *,
    base_date: Any = None,
    time_keys: tuple[str, ...] = ("time", "sim_time", "timestamp", "completed_at", "deadline_time", "earliest_start"),
    day_key: str | None = None,
    data_status_field: str = "status",
) -> list[int]:
    days: set[int] = set()
    for row in rows:
        status = str(row.get(data_status_field, "")).strip().lower()
        if status in {"not_applicable", "no_data", "missing"}:
            continue
        if day_key and row.get(day_key) not in (None, ""):
            d = resolve_day_index({"day": row.get(day_key)}, base_date=base_date)
        else:
            d = resolve_day_index(row, base_date=base_date, time_keys=time_keys)
        if d is not None and d > 0:
            # Treat all-numeric zero rows as present when the source status is observed;
            # a valid day can naturally have zero count in a particular panel.
            days.add(d)
    return sorted(days)


def _checkpoint_days_present(run_dir: Path, expected_days: int = 3) -> list[int]:
    days: list[int] = []
    for d in expected_days_list(expected_days):
        if (run_dir / "checkpoints" / f"checkpoint_day_{d:02d}_end.json").is_file():
            days.append(d)
    return days


def _availability_summary(
    *,
    run_dir: Path,
    expected_days: int,
    base_date: Any,
    occupancy: list[dict[str, Any]],
    key_occupancy: list[dict[str, Any]],
    task_timing_rows: list[dict[str, Any]],
    maintenance_rows: list[dict[str, Any]],
    kgc_daily_delta: list[dict[str, Any]],
    kgc_memory_regulation: list[dict[str, Any]],
    graph_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    expected = expected_days_list(expected_days)
    component_days = {
        "facility_occupancy_days_present": _days_present_from_rows(occupancy, base_date=base_date, day_key="day_index"),
        "key_facility_occupancy_days_present": _days_present_from_rows(key_occupancy, base_date=base_date, day_key="day"),
        "task_timing_days_present": _days_present_from_rows(task_timing_rows, base_date=base_date, time_keys=("completed_at", "deadline_time", "latest_finish", "earliest_start", "timestamp", "sim_time", "time")),
        "maintenance_days_present": _days_present_from_rows(maintenance_rows, base_date=base_date, time_keys=("day", "day_index", "sim_time", "timestamp", "time")),
        "kgc_daily_delta_days_present": _days_present_from_rows(kgc_daily_delta, base_date=base_date, day_key="day"),
        "kgc_memory_regulation_days_present": _days_present_from_rows(kgc_memory_regulation, base_date=base_date, day_key="day"),
        "checkpoint_days_present": _checkpoint_days_present(run_dir, expected_days=expected_days),
    }
    if graph_result is not None:
        loaded = graph_result.get("days_present")
        if isinstance(loaded, list):
            component_days["graph_report_days_present"] = [int(x) for x in loaded if str(x).isdigit()]
        else:
            component_days["graph_report_days_present"] = component_days["checkpoint_days_present"]
    else:
        component_days["graph_report_days_present"] = component_days["checkpoint_days_present"]
    missing_by_component = {
        name.replace("_days_present", ""): [d for d in expected if d not in set(days)]
        for name, days in component_days.items()
    }
    warnings = []
    friendly = {
        "facility_occupancy": "facility occupancy heatmap",
        "key_facility_occupancy": "key facility occupancy heatmap",
        "task_timing": "task timing metrics",
        "maintenance": "maintenance summary",
        "kgc_daily_delta": "KGC daily dynamic delta",
        "kgc_memory_regulation": "KGC memory regulation",
        "checkpoint": "checkpoint graph report source",
        "graph_report": "graph report",
    }
    for component, missing in missing_by_component.items():
        for d in missing:
            warnings.append(f"Warning: {friendly.get(component, component)} has no data for Day {d}.")
    return {
        "expected_days": expected,
        "component_days_present": component_days,
        "missing_expected_days_by_component": missing_by_component,
        "warnings": warnings,
    }

def _update_raw_trace_manifest_for_report(
    run_dir: Path,
    out_dir: Path,
    *,
    missing: list[str],
    not_applicable: list[str],
    figure_warnings: list[str],
) -> None:
    manifest_path = run_dir / "raw_trace_manifest.json"
    manifest = _load_json_file(manifest_path)
    if not manifest:
        manifest = {
            "run_id": "",
            "branch_id": "",
            "experiment_mode": "",
            "scenario_file": "scenario_snapshot.yaml" if (run_dir / "scenario_snapshot.yaml").is_file() else "",
            "config_file": "config_snapshot.yaml" if (run_dir / "config_snapshot.yaml").is_file() else "",
            "base_checkpoint": None,
            "base_checkpoint_sha256": None,
            "created_at_wallclock": _dt.utcnow().isoformat() + "Z",
            "checkpoints": [],
            "traces": {},
            "analysis_tables": {},
            "figures": {},
            "missing": [],
            "not_applicable": [],
        }
    manifest.setdefault("analysis_tables", {})
    manifest.setdefault("figures", {})
    manifest.setdefault("missing", [])
    manifest.setdefault("not_applicable", [])
    produced_rels = {
        _relpath(p, run_dir) for p in out_dir.glob("*") if p.is_file()
    }
    # Remove stale baseline-report missing/not_applicable entries from prior
    # report attempts when the file has now been generated successfully.
    manifest["missing"] = [
        item for item in manifest.get("missing", [])
        if not (str(item).startswith("baseline_report/") and str(item) in produced_rels)
    ]
    manifest["not_applicable"] = [
        item for item in manifest.get("not_applicable", [])
        if not (str(item).startswith("baseline_report/") and str(item) in produced_rels)
    ]
    for csv_name in [
        "baseline_facility_occupancy.csv",
        "baseline_summary_table.csv",
        "kgc_dynamic_growth_by_day.csv",
        "key_facility_occupancy_heatmap.csv",
        "key_facility_occupancy_revised.csv",
        "baseline_performance_summary.csv",
        "kgc_daily_dynamic_delta.csv",
        "kgc_memory_regulation.csv",
        "kgc_endofday_growth_stabilization.csv",
        "kgc_label_aggregate_by_day.csv",
        "kgc_label_aggregate_radial_by_day.csv",
    ]:
        p = out_dir / csv_name
        if p.is_file():
            manifest["analysis_tables"][csv_name.replace(".csv", "")] = _relpath(p, run_dir)
    if (out_dir / "baseline_summary_table.md").is_file():
        manifest["analysis_tables"]["baseline_summary_table_md"] = _relpath(out_dir / "baseline_summary_table.md", run_dir)
    if (out_dir / "baseline_report_summary.md").is_file():
        manifest["analysis_tables"]["baseline_report_summary_md"] = _relpath(out_dir / "baseline_report_summary.md", run_dir)
    if (out_dir / "report_warnings.json").is_file():
        manifest["analysis_tables"]["report_warnings_json"] = _relpath(out_dir / "report_warnings.json", run_dir)
    for fig_name in [
        "facility_occupancy_heatmap.png",
        "facility_occupancy_heatmap.svg",
        "kgc_dynamic_growth.png",
        "kgc_dynamic_growth.svg",
        "key_facility_occupancy_heatmap.png",
        "key_facility_occupancy_heatmap.svg",
        "key_facility_occupancy_revised.png",
        "key_facility_occupancy_revised.svg",
        "baseline_performance_summary.png",
        "baseline_performance_summary.svg",
        "kgc_daily_dynamic_delta.png",
        "kgc_daily_dynamic_delta.svg",
        "kgc_memory_regulation.png",
        "kgc_memory_regulation.svg",
        "kgc_endofday_growth_stabilization.png",
        "kgc_endofday_growth_stabilization.svg",
        "kgc_full_graph_overview_by_day.png",
        "kgc_full_graph_overview_by_day.svg",
        "kgc_full_raw_graph_key_days_radial.png",
        "kgc_full_raw_graph_key_days_radial.svg",
        "kgc_full_raw_graph_all_days_radial.png",
        "kgc_full_raw_graph_all_days_radial.svg",
        "kgc_label_aggregate_by_day.png",
        "kgc_label_aggregate_by_day.svg",
        "kgc_label_aggregate_radial_by_day.png",
        "kgc_label_aggregate_radial_by_day.svg",
    ]:
        p = out_dir / fig_name
        if p.is_file():
            manifest["figures"][fig_name] = _relpath(p, run_dir)
    for item in missing:
        if item not in manifest["missing"]:
            manifest["missing"].append(item)
    for item in not_applicable:
        if item not in manifest["not_applicable"]:
            manifest["not_applicable"].append(item)
    if figure_warnings:
        manifest.setdefault("baseline_report_warnings", [])
        for warning in figure_warnings:
            if warning not in manifest["baseline_report_warnings"]:
                manifest["baseline_report_warnings"].append(warning)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def build_baseline_report(
    run_dir: str | Path,
    out_dir: str | Path,
    *,
    facilities: list[str] | None = None,
    bin_minutes: int = 30,
    skip_figures: bool = False,
    include_graph_viz: bool = False,
    expected_days: int | None = None,
    beneficiary_adjusted_occupancy: bool = False,
) -> dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    out_dir = ensure_dir(out_dir)
    traces = run_dir / "traces"
    location_rows = _read_csv(traces / "agent_location_trace.csv")
    decision_rows = _read_csv(traces / "decision_trace.csv")
    decision_quality_rows = _read_csv(traces / "decision_quality_trace.csv")
    task_rows = _read_csv(traces / "task_trace.csv")
    task_timing_rows = _read_csv(traces / "task_timing_trace.csv")
    graph_delta_rows = _read_csv(traces / "graph_delta_trace.csv")
    maintenance_rows = _read_csv(traces / "maintenance_summary_by_day.csv")
    run_summary = _load_json_file(run_dir / "run_summary.json")
    expected_days_resolved = infer_expected_days_for_report(run_dir, run_summary, expected_days)

    day_resolver_warnings: list[str] = []
    base_date, base_date_source = infer_base_date(
        run_dir=run_dir,
        run_summary=run_summary,
        rows_by_source={
            "agent_location_trace": location_rows,
            "task_trace": task_rows,
            "task_timing_trace": task_timing_rows,
            "decision_trace": decision_rows,
            "decision_quality_trace": decision_quality_rows,
            "graph_delta_trace": graph_delta_rows,
            "maintenance_summary_by_day": maintenance_rows,
        },
        fallback_default=DEFAULT_BASELINE_START_DATE,
        warnings=day_resolver_warnings,
    )

    missing: list[str] = []
    not_applicable: list[str] = []
    fallback_approximations: list[str] = []
    source_traces_used: list[str] = []

    def _require_trace(rel: str, rows: list[dict[str, Any]], *, optional: bool = False) -> None:
        if rows:
            source_traces_used.append(rel)
        elif not (run_dir / rel).is_file():
            if optional:
                not_applicable.append(rel)
            else:
                missing.append(rel)
        else:
            # Header-only files are valid but not data-bearing. The summary
            # should name them explicitly rather than silently treating them as
            # evidence sources.
            not_applicable.append(rel + " (header-only or empty)")

    _require_trace("traces/agent_location_trace.csv", location_rows)
    _require_trace("traces/task_trace.csv", task_rows)
    _require_trace("traces/task_timing_trace.csv", task_timing_rows)
    _require_trace("traces/decision_trace.csv", decision_rows)
    _require_trace("traces/decision_quality_trace.csv", decision_quality_rows)
    _require_trace("traces/graph_delta_trace.csv", graph_delta_rows)
    _require_trace("traces/maintenance_summary_by_day.csv", maintenance_rows, optional=True)

    adjusted_location_rows, beneficiary_adjustment_audit = build_beneficiary_adjusted_location_rows(
        location_rows,
        task_timing_rows,
        base_date=base_date,
        checkpoints_dir=run_dir / "checkpoints",
        expected_days=expected_days_resolved,
        enabled=beneficiary_adjusted_occupancy,
    )
    occupancy_source_rows = adjusted_location_rows if beneficiary_adjusted_occupancy else location_rows

    occupancy = build_facility_occupancy(occupancy_source_rows, facilities=facilities, bin_minutes=bin_minutes, expected_days=expected_days_resolved)
    if not occupancy:
        occupancy = build_facility_occupancy_from_checkpoints(
            run_dir / "checkpoints",
            facilities=facilities,
            bin_minutes=bin_minutes,
            expected_days=expected_days_resolved,
        )
        if occupancy:
            fallback_approximations.append(
                "Facility occupancy was approximated from day-end checkpoints because traces/agent_location_trace.csv was missing or empty."
            )
            source_traces_used.append("checkpoints/checkpoint_day_XX_end.json")

    summary = build_baseline_summary(
        decision_rows,
        task_rows,
        task_timing_rows,
        decision_quality_rows,
        expected_days=expected_days_resolved,
    )
    kgc_growth = build_kgc_growth(graph_delta_rows, run_dir / "checkpoints", expected_days=expected_days_resolved)
    if kgc_growth and any(str(r.get("source", "")).startswith("checkpoint") for r in kgc_growth):
        fallback_approximations.append(
            "KGC dynamic growth used checkpoint graph fallback to obtain semantic node/edge categories and exclude static world objects."
        )
        source_traces_used.append("checkpoints/checkpoint_day_XX_end.json")
    elif graph_delta_rows:
        source_traces_used.append("traces/graph_delta_trace.csv")

    key_occupancy = build_key_facility_occupancy(
        occupancy_source_rows,
        run_dir / "checkpoints",
        bin_minutes=bin_minutes,
        expected_days=expected_days_resolved,
    )
    key_occupancy_revised = build_key_facility_occupancy_revised(
        adjusted_location_rows if beneficiary_adjusted_occupancy else location_rows,
        bin_minutes=60,
        expected_days=expected_days_resolved,
    )
    performance_summary = build_baseline_performance_summary(
        run_summary,
        decision_rows,
        decision_quality_rows,
        task_timing_rows,
        expected_days=expected_days_resolved,
        base_date=base_date,
        warnings=day_resolver_warnings,
    )
    kgc_daily_delta = build_kgc_daily_dynamic_delta(
        maintenance_rows,
        graph_delta_rows,
        run_dir / "checkpoints",
        expected_days=expected_days_resolved,
        base_date=base_date,
    )
    kgc_memory_regulation = build_kgc_memory_regulation(maintenance_rows, expected_days=expected_days_resolved, base_date=base_date)
    kgc_endofday_growth = build_kgc_endofday_growth_stabilization(run_dir / "checkpoints", run_summary, expected_days=expected_days_resolved)
    effective_task_metrics = compute_effective_task_completion_metrics(task_timing_rows)

    occ_csv = out_dir / "baseline_facility_occupancy.csv"
    key_occ_csv = out_dir / "key_facility_occupancy_heatmap.csv"
    key_occ_revised_csv = out_dir / "key_facility_occupancy_revised.csv"
    performance_csv = out_dir / "baseline_performance_summary.csv"
    daily_delta_csv = out_dir / "kgc_daily_dynamic_delta.csv"
    memory_reg_csv = out_dir / "kgc_memory_regulation.csv"
    kgc_endofday_csv = out_dir / "kgc_endofday_growth_stabilization.csv"
    summary_csv = out_dir / "baseline_summary_table.csv"
    summary_md = out_dir / "baseline_summary_table.md"
    kgc_csv = out_dir / "kgc_dynamic_growth_by_day.csv"
    occ_png = out_dir / "facility_occupancy_heatmap.png"
    occ_svg = out_dir / "facility_occupancy_heatmap.svg"
    key_occ_png = out_dir / "key_facility_occupancy_heatmap.png"
    key_occ_svg = out_dir / "key_facility_occupancy_heatmap.svg"
    key_occ_revised_png = out_dir / "key_facility_occupancy_revised.png"
    key_occ_revised_svg = out_dir / "key_facility_occupancy_revised.svg"
    performance_png = out_dir / "baseline_performance_summary.png"
    performance_svg = out_dir / "baseline_performance_summary.svg"
    daily_delta_png = out_dir / "kgc_daily_dynamic_delta.png"
    daily_delta_svg = out_dir / "kgc_daily_dynamic_delta.svg"
    memory_reg_png = out_dir / "kgc_memory_regulation.png"
    memory_reg_svg = out_dir / "kgc_memory_regulation.svg"
    kgc_endofday_png = out_dir / "kgc_endofday_growth_stabilization.png"
    kgc_endofday_svg = out_dir / "kgc_endofday_growth_stabilization.svg"
    kgc_png = out_dir / "kgc_dynamic_growth.png"
    kgc_svg = out_dir / "kgc_dynamic_growth.svg"
    summary_md_overall = out_dir / "baseline_report_summary.md"

    _write_csv(occ_csv, occupancy, [
        "day_index", "day_label", "time_bin_start", "time_bin_end",
        "facility_id", "facility_name", "place_id",
        "agent_count", "agent_ids", "in_transit_count", "source", "notes",
        "unique_agent_count", "agent_tick_count", "mean_occupancy", "status",
    ])
    _write_csv(key_occ_csv, key_occupancy, [
        "day", "bin_start", "bin_end", "facility", "mean_occupancy",
        "unique_agent_count", "agent_tick_count", "source", "status", "notes",
    ])
    _write_csv(key_occ_revised_csv, key_occupancy_revised, [
        "day", "day_label", "bin_start", "bin_end", "continuous_bin_index",
        "facility", "mean_occupancy", "unique_agent_count", "agent_tick_count",
        "agent_ids", "beneficiary_adjusted", "adjustment_reason", "raw_place",
        "adjusted_place", "supporting_task_id", "supporting_task_type",
        "source", "status", "notes",
    ])
    _write_csv(performance_csv, performance_summary, [
        "metric", "numerator", "denominator", "rate", "percent", "source", "notes",
    ])
    _write_csv(daily_delta_csv, kgc_daily_delta, [
        "day", "node_delta", "edge_delta", "before_node_count", "after_node_count",
        "before_edge_count", "after_edge_count", "source", "notes", "status",
    ])
    _write_csv(memory_reg_csv, kgc_memory_regulation, [
        "day", "operation", "count", "source", "notes", "status",
    ])
    _write_csv(kgc_endofday_csv, kgc_endofday_growth, [
        "day", "end_node_count", "end_edge_count", "net_new_nodes", "net_new_edges",
        "previous_end_node_count", "previous_end_edge_count", "source_checkpoint",
        "status", "notes",
    ])
    summary_day_fields = [f"day_{d}" for d in range(1, expected_days_resolved + 1)]
    _write_csv(summary_csv, summary, [
        "metric", *summary_day_fields, "mean",
        "numerator", "denominator", "notes", "mean_basis_notes", "source_trace",
    ])
    _write_csv(kgc_csv, kgc_growth, [
        "day_index", "node_category", "node_count", "cumulative_node_count",
        "edge_count", "cumulative_edge_count", "source", "notes",
    ])
    # Markdown summary table uses paper-facing display labels while retaining
    # the audit-friendly snake_case metric ids in CSV.
    display_names = {
        "work_shift_completion_rate": "Work-shift completion rate",
        "school_pickup_dropoff_on_time_rate_raw": "School pickup/dropoff on-time rate (raw task-event)",
        "school_pickup_dropoff_on_time_rate_transfer_aware": "School pickup/dropoff on-time rate (task-transfer-aware responsibility)",
        "average_lateness_deadline_tasks": "Average lateness for deadline-constrained tasks",
        "fallback_rate": "Fallback rate",
    }
    md_headers = [f"Day{d}" for d in range(1, expected_days_resolved + 1)]
    md_lines = [
        "# Baseline summary table",
        "",
        "| Metric | " + " | ".join(md_headers) + " | Mean |",
        "|---|" + "|".join(["---:"] * (len(md_headers) + 1)) + "|",
    ]
    for row in summary:
        metric = display_names.get(str(row["metric"]), str(row["metric"]))
        day_cells = " | ".join(str(row.get(f"day_{d}", "")) for d in range(1, expected_days_resolved + 1))
        md_lines.append(f"| {metric} | {day_cells} | {row['mean']} |")
    summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    figures_rendered: dict[str, bool] = {}
    figures_warnings: list[str] = []
    if skip_figures:
        figures_rendered["facility_occupancy"] = False
        figures_rendered["kgc_dynamic_growth"] = False
        figures_rendered["key_facility_occupancy"] = False
        figures_rendered["key_facility_occupancy_revised"] = False
        figures_rendered["baseline_performance_summary"] = False
        figures_rendered["kgc_daily_dynamic_delta"] = False
        figures_rendered["kgc_memory_regulation"] = False
        figures_rendered["kgc_endofday_growth_stabilization"] = False
        figures_warnings.append(
            "skip_figures=True: matplotlib was not imported and no PNG/SVG figures were rendered."
        )
        not_applicable.extend([
            "baseline_report/facility_occupancy_heatmap.png",
            "baseline_report/facility_occupancy_heatmap.svg",
            "baseline_report/kgc_dynamic_growth.png",
            "baseline_report/kgc_dynamic_growth.svg",
            "baseline_report/key_facility_occupancy_heatmap.png",
            "baseline_report/key_facility_occupancy_heatmap.svg",
            "baseline_report/key_facility_occupancy_revised.png",
            "baseline_report/key_facility_occupancy_revised.svg",
            "baseline_report/baseline_performance_summary.png",
            "baseline_report/baseline_performance_summary.svg",
            "baseline_report/kgc_daily_dynamic_delta.png",
            "baseline_report/kgc_daily_dynamic_delta.svg",
            "baseline_report/kgc_memory_regulation.png",
            "baseline_report/kgc_memory_regulation.svg",
            "baseline_report/kgc_endofday_growth_stabilization.png",
            "baseline_report/kgc_endofday_growth_stabilization.svg",
        ])
    else:
        try:
            figures_rendered["facility_occupancy"] = _try_render_heatmap(occupancy, occ_png, occ_svg)
        except Exception as exc:
            LOGGER.warning("facility occupancy figure failed: %s", exc)
            figures_rendered["facility_occupancy"] = False
            figures_warnings.append(f"facility_occupancy figure failed: {exc}")
        try:
            figures_rendered["kgc_dynamic_growth"] = _try_render_kgc_growth(kgc_growth, kgc_png, kgc_svg)
        except Exception as exc:
            LOGGER.warning("KGC growth figure failed: %s", exc)
            figures_rendered["kgc_dynamic_growth"] = False
            figures_warnings.append(f"kgc_dynamic_growth figure failed: {exc}")
        try:
            figures_rendered["key_facility_occupancy"] = _try_render_key_facility_heatmap(key_occupancy, key_occ_png, key_occ_svg)
        except Exception as exc:
            LOGGER.warning("key facility heatmap failed: %s", exc)
            figures_rendered["key_facility_occupancy"] = False
            figures_warnings.append(f"key_facility_occupancy figure failed: {exc}")
        try:
            figures_rendered["key_facility_occupancy_revised"] = _try_render_key_facility_revised(key_occupancy_revised, key_occ_revised_png, key_occ_revised_svg)
        except Exception as exc:
            LOGGER.warning("revised key facility heatmap failed: %s", exc)
            figures_rendered["key_facility_occupancy_revised"] = False
            figures_warnings.append(f"key_facility_occupancy_revised figure failed: {exc}")
        try:
            figures_rendered["baseline_performance_summary"] = _try_render_performance_summary(performance_summary, performance_png, performance_svg)
        except Exception as exc:
            LOGGER.warning("baseline performance summary figure failed: %s", exc)
            figures_rendered["baseline_performance_summary"] = False
            figures_warnings.append(f"baseline_performance_summary figure failed: {exc}")
        try:
            figures_rendered["kgc_daily_dynamic_delta"] = _try_render_daily_delta(kgc_daily_delta, daily_delta_png, daily_delta_svg)
        except Exception as exc:
            LOGGER.warning("KGC daily dynamic delta figure failed: %s", exc)
            figures_rendered["kgc_daily_dynamic_delta"] = False
            figures_warnings.append(f"kgc_daily_dynamic_delta figure failed: {exc}")
        try:
            figures_rendered["kgc_memory_regulation"] = _try_render_memory_regulation(kgc_memory_regulation, memory_reg_png, memory_reg_svg)
        except Exception as exc:
            LOGGER.warning("KGC memory regulation figure failed: %s", exc)
            figures_rendered["kgc_memory_regulation"] = False
            figures_warnings.append(f"kgc_memory_regulation figure failed: {exc}")
        try:
            figures_rendered["kgc_endofday_growth_stabilization"] = _try_render_kgc_endofday_growth(kgc_endofday_growth, kgc_endofday_png, kgc_endofday_svg)
        except Exception as exc:
            LOGGER.warning("KGC end-of-day growth figure failed: %s", exc)
            figures_rendered["kgc_endofday_growth_stabilization"] = False
            figures_warnings.append(f"kgc_endofday_growth_stabilization figure failed: {exc}")
        if not figures_rendered["facility_occupancy"]:
            figures_warnings.append(
                "facility_occupancy figure not rendered (matplotlib unavailable, renderer failed, or empty data)."
            )
            missing.extend(["baseline_report/facility_occupancy_heatmap.png", "baseline_report/facility_occupancy_heatmap.svg"])
        if not figures_rendered["kgc_dynamic_growth"]:
            figures_warnings.append(
                "kgc_dynamic_growth figure not rendered (matplotlib unavailable, renderer failed, or empty data)."
            )
            missing.extend(["baseline_report/kgc_dynamic_growth.png", "baseline_report/kgc_dynamic_growth.svg"])
        for key, stem in [
            ("key_facility_occupancy", "key_facility_occupancy_heatmap"),
            ("key_facility_occupancy_revised", "key_facility_occupancy_revised"),
            ("baseline_performance_summary", "baseline_performance_summary"),
            ("kgc_daily_dynamic_delta", "kgc_daily_dynamic_delta"),
            ("kgc_memory_regulation", "kgc_memory_regulation"),
            ("kgc_endofday_growth_stabilization", "kgc_endofday_growth_stabilization"),
        ]:
            if not figures_rendered.get(key):
                figures_warnings.append(f"{stem} figure not rendered (matplotlib unavailable, renderer failed, or empty data).")
                missing.extend([f"baseline_report/{stem}.png", f"baseline_report/{stem}.svg"])

    graph_result: dict[str, Any] | None = None
    if include_graph_viz:
        try:
            from kgc_abm.experiments.graph_report import build_graph_report

            graph_result = build_graph_report(
                run_dir,
                out_dir,
                checkpoints=[f"day{d}" for d in range(1, expected_days_resolved + 1)],
                modes=["full", "aggregate"],
                skip_figures=skip_figures,
            )
            figures_rendered["graph_report_full"] = bool((out_dir / "kgc_full_graph_overview_by_day.png").is_file())
            figures_rendered["graph_report_aggregate"] = bool((out_dir / "kgc_label_aggregate_by_day.png").is_file())
        except Exception as exc:
            LOGGER.warning("graph-report integration failed: %s", exc)
            graph_result = {"error": str(exc)}
            figures_warnings.append(f"graph-report integration failed: {exc}")

    availability = _availability_summary(
        run_dir=run_dir,
        expected_days=expected_days_resolved,
        base_date=base_date,
        occupancy=occupancy,
        key_occupancy=key_occupancy,
        task_timing_rows=task_timing_rows,
        maintenance_rows=maintenance_rows,
        kgc_daily_delta=kgc_daily_delta,
        kgc_memory_regulation=kgc_memory_regulation,
        graph_result=graph_result,
    )
    figures_warnings.extend(availability.get("warnings", []))
    if day_resolver_warnings:
        figures_warnings.extend([f"Day resolver: {w}" for w in day_resolver_warnings[:20]])
    report_warnings_path = out_dir / "report_warnings.json"
    report_warnings_payload = {
        "base_date": base_date.isoformat() if hasattr(base_date, "isoformat") else str(base_date),
        "base_date_source": base_date_source,
        "expected_days": availability.get("expected_days", []),
        "component_days_present": availability.get("component_days_present", {}),
        "missing_expected_days_by_component": availability.get("missing_expected_days_by_component", {}),
        "beneficiary_adjusted_occupancy": bool(beneficiary_adjusted_occupancy),
        "beneficiary_adjustment_audit": beneficiary_adjustment_audit,
        "child_location_state_update_detected": bool(any(str(r.get("beneficiary_state_update_applied") or "").lower() in {"true", "1", "yes"} for r in task_timing_rows)),
        "kgc_growth_stabilization_figure_generated": bool(figures_rendered.get("kgc_endofday_growth_stabilization")),
        "warnings": _dedupe([*availability.get("warnings", []), *[f"Day resolver: {w}" for w in day_resolver_warnings[:20]]]) if '_dedupe' in locals() else [*availability.get("warnings", []), *[f"Day resolver: {w}" for w in day_resolver_warnings[:20]]],
    }
    report_warnings_path.write_text(json.dumps(report_warnings_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    cp_status = _checkpoint_status(run_dir)
    day3_exists = bool(cp_status.get("checkpoint_day_03_end"))
    suitable_as_baseline = bool(day3_exists and occupancy and summary and kgc_growth)
    run_mode = _detect_run_mode(run_summary)

    # De-duplicate while preserving order.
    def _dedupe(items: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for item in items:
            if item and item not in seen:
                seen.add(item)
                out.append(item)
        return out

    source_traces_used = _dedupe(source_traces_used)
    missing = _dedupe(missing)
    not_applicable = _dedupe(not_applicable)
    fallback_approximations = _dedupe(fallback_approximations)

    raw_row = next((r for r in summary if r.get("metric") == "school_pickup_dropoff_on_time_rate_raw"), {})
    transfer_row = next((r for r in summary if r.get("metric") == "school_pickup_dropoff_on_time_rate_transfer_aware"), {})
    raw_transfer_note = ""
    if raw_row.get("mean") != transfer_row.get("mean"):
        raw_transfer_note = (
            "Raw pickup/dropoff on-time rate differs from transfer-aware responsibility-level rate because "
            "delegated or superseded source tasks are counted in the raw task-event denominator."
        )

    overall = [
        "# Baseline Report",
        "",
        f"Run directory: `{run_dir}`",
        f"Output directory: `{out_dir}`",
        f"Run mode classification: **{run_mode}**",
        f"Resolved baseline base date: `{base_date}` (source: `{base_date_source}`)",
        f"Expected days: {expected_days_resolved}",
        f"Days present: {availability.get('component_days_present', {}).get('checkpoint_days_present', [])}",
        f"Bin minutes: {bin_minutes}",
        f"Beneficiary-adjusted occupancy: {bool(beneficiary_adjusted_occupancy)}",
        f"Child location state update detected: {bool(any(str(r.get('beneficiary_state_update_applied') or '').lower() in {'true', '1', 'yes'} for r in task_timing_rows))}",
        f"Heatmap rows: {len(occupancy)}",
        f"Key facility heatmap rows: {len(key_occupancy)}",
        f"Revised key facility occupancy rows: {len(key_occupancy_revised)}",
        f"Summary metric rows: {len(summary)}",
        f"Baseline performance summary rows: {len(performance_summary)}",
        f"KGC growth rows: {len(kgc_growth)}",
        f"KGC daily delta rows: {len(kgc_daily_delta)}",
        f"KGC memory regulation rows: {len(kgc_memory_regulation)}",
        f"KGC end-of-day growth stabilization rows: {len(kgc_endofday_growth)}",
        f"Skip figures: {skip_figures}",
        f"Occupancy figure rendered: {figures_rendered['facility_occupancy']}",
        f"Key facility heatmap rendered: {figures_rendered.get('key_facility_occupancy')}",
        f"Revised key facility occupancy rendered: {figures_rendered.get('key_facility_occupancy_revised')}",
        f"Baseline performance summary rendered: {figures_rendered.get('baseline_performance_summary')}",
        f"KGC growth figure rendered: {figures_rendered['kgc_dynamic_growth']}",
        f"KGC daily dynamic delta rendered: {figures_rendered.get('kgc_daily_dynamic_delta')}",
        f"KGC memory regulation rendered: {figures_rendered.get('kgc_memory_regulation')}",
        f"KGC growth stabilization figure generated: {figures_rendered.get('kgc_endofday_growth_stabilization')}",
        f"Full raw graph layout: fixed_radial",
        f"Full graph overview generated if requested: {figures_rendered.get('graph_report_full', False)}",
        f"Label-aggregated graph generated if requested: {figures_rendered.get('graph_report_aggregate', False)}",
        "",
        "## Source traces used",
    ]
    overall.extend([f"- {x}" for x in source_traces_used] or ["- (none)"])
    overall.extend(["", "## Missing traces / outputs"])
    overall.extend([f"- {x}" for x in missing] or ["- (none)"])
    overall.extend(["", "## Not applicable or header-only traces / outputs"])
    overall.extend([f"- {x}" for x in not_applicable] or ["- (none)"])
    overall.extend(["", "## Fallback approximations"])
    overall.extend([f"- {x}" for x in fallback_approximations] or ["- (none)"])
    overall.extend(["", "## Expected-day data availability"])
    overall.append(f"- Expected days: {availability.get('expected_days', [])}")
    for name, days in availability.get("component_days_present", {}).items():
        overall.append(f"- {name}: {days}")
    overall.extend(["", "## Missing expected days by component"])
    for name, days in availability.get("missing_expected_days_by_component", {}).items():
        overall.append(f"- {name}: {days if days else 'none'}")
    if report_warnings_payload.get("warnings"):
        overall.extend(["", "## Data completeness warnings"])
        for w in report_warnings_payload.get("warnings", []):
            overall.append(f"- {w}")
    overall.extend([
        "",
        "## Checkpoint readiness",
        f"- Day1 checkpoint exists: {cp_status['checkpoint_day_01_end']}",
        f"- Day2 checkpoint exists: {cp_status['checkpoint_day_02_end']}",
        f"- Day3 checkpoint exists: {cp_status['checkpoint_day_03_end']}",
        f"- Final checkpoint exists: {cp_status['checkpoint_final']}",
        f"- checkpoint_day_03_end.json exists: {day3_exists}",
        f"- Suitable as a baseline checkpoint source: {suitable_as_baseline}",
        "",
        "## LLM and decision-chain summary",
        f"- LLM attempted count: {run_summary.get('llm_attempted_count', 0)}",
        f"- LLM success count: {run_summary.get('llm_success_count', 0)}",
        f"- Fallback count: {run_summary.get('fallback_count', run_summary.get('total_fallback_count', 0))}",
        f"- Invalid decision count: {run_summary.get('invalid_decision_count', 0)}",
        "",
        "## Task success and denominator repair",
        f"- Task count: {effective_task_metrics.get('task_count')}",
        f"- Completed task count: {effective_task_metrics.get('completed_task_count')}",
        f"- Superseded original task count: {effective_task_metrics.get('superseded_original_task_count')}",
        f"- Effective denominator excluding superseded originals: {effective_task_metrics.get('effective_task_denominator_excluding_superseded')}",
        f"- Effective task completion rate excluding superseded originals: {effective_task_metrics.get('effective_task_completion_rate_excluding_superseded')}",
    ])
    if effective_task_metrics.get("warning"):
        overall.append(f"- Warning: {effective_task_metrics.get('warning')}")
    overall.extend([
        "",
        "## Raw vs transfer-aware pickup/dropoff metric",
        f"- Raw task-event mean: {raw_row.get('mean', '')}",
        f"- Transfer-aware responsibility-level mean: {transfer_row.get('mean', '')}",
        "- Main-paper recommendation: cite the transfer-aware responsibility-level pickup/dropoff rate; use the raw task-event rate as a supplementary diagnostic.",
    ])
    if raw_transfer_note:
        overall.append(f"- Note: {raw_transfer_note}")
    overall.extend([
        "",
        "## Generated report outputs",
        "- Key facility heatmap generated: " + str(key_occ_csv.is_file()),
        "- Baseline performance summary generated: " + str(performance_csv.is_file()),
        "- KGC daily dynamic delta generated: " + str(daily_delta_csv.is_file()),
        "- KGC memory regulation generated: " + str(memory_reg_csv.is_file()),
        "- Neo4j export remains available through `python -m kgc_abm.cli export-neo4j`.",
        "- Event-subgraph metadata readiness: trace schemas include event/task/claim/route/coordination/evidence id fields; `graph-report --mode event_subgraph --event-id ...` writes a safe post-processing skeleton.",
        "",
        "## Raw data table locations",
        f"- Facility occupancy CSV: `{_relpath(occ_csv, run_dir)}`",
        f"- Key facility occupancy CSV: `{_relpath(key_occ_csv, run_dir)}`",
        f"- Revised key facility occupancy CSV: `{_relpath(key_occ_revised_csv, run_dir)}`",
        f"- Baseline summary CSV: `{_relpath(summary_csv, run_dir)}`",
        f"- Baseline summary Markdown: `{_relpath(summary_md, run_dir)}`",
        f"- Baseline performance summary CSV: `{_relpath(performance_csv, run_dir)}`",
        f"- KGC dynamic growth CSV: `{_relpath(kgc_csv, run_dir)}`",
        f"- KGC daily dynamic delta CSV: `{_relpath(daily_delta_csv, run_dir)}`",
        f"- KGC memory regulation CSV: `{_relpath(memory_reg_csv, run_dir)}`",
        f"- KGC end-of-day growth stabilization CSV: `{_relpath(kgc_endofday_csv, run_dir)}`",
        f"- Report warnings JSON: `{_relpath(report_warnings_path, run_dir)}`",
        "",
        "## Optional figure locations",
        f"- Facility occupancy PNG: `{_relpath(occ_png, run_dir)}`" if occ_png.is_file() else "- Facility occupancy PNG: not generated",
        f"- Facility occupancy SVG: `{_relpath(occ_svg, run_dir)}`" if occ_svg.is_file() else "- Facility occupancy SVG: not generated",
        f"- Key facility occupancy PNG: `{_relpath(key_occ_png, run_dir)}`" if key_occ_png.is_file() else "- Key facility occupancy PNG: not generated",
        f"- Key facility occupancy SVG: `{_relpath(key_occ_svg, run_dir)}`" if key_occ_svg.is_file() else "- Key facility occupancy SVG: not generated",
        f"- Revised key facility occupancy PNG: `{_relpath(key_occ_revised_png, run_dir)}`" if key_occ_revised_png.is_file() else "- Revised key facility occupancy PNG: not generated",
        f"- Revised key facility occupancy SVG: `{_relpath(key_occ_revised_svg, run_dir)}`" if key_occ_revised_svg.is_file() else "- Revised key facility occupancy SVG: not generated",
        f"- Baseline performance summary PNG: `{_relpath(performance_png, run_dir)}`" if performance_png.is_file() else "- Baseline performance summary PNG: not generated",
        f"- Baseline performance summary SVG: `{_relpath(performance_svg, run_dir)}`" if performance_svg.is_file() else "- Baseline performance summary SVG: not generated",
        f"- KGC dynamic growth PNG: `{_relpath(kgc_png, run_dir)}`" if kgc_png.is_file() else "- KGC dynamic growth PNG: not generated",
        f"- KGC dynamic growth SVG: `{_relpath(kgc_svg, run_dir)}`" if kgc_svg.is_file() else "- KGC dynamic growth SVG: not generated",
        f"- KGC daily dynamic delta PNG: `{_relpath(daily_delta_png, run_dir)}`" if daily_delta_png.is_file() else "- KGC daily dynamic delta PNG: not generated",
        f"- KGC daily dynamic delta SVG: `{_relpath(daily_delta_svg, run_dir)}`" if daily_delta_svg.is_file() else "- KGC daily dynamic delta SVG: not generated",
        f"- KGC memory regulation PNG: `{_relpath(memory_reg_png, run_dir)}`" if memory_reg_png.is_file() else "- KGC memory regulation PNG: not generated",
        f"- KGC memory regulation SVG: `{_relpath(memory_reg_svg, run_dir)}`" if memory_reg_svg.is_file() else "- KGC memory regulation SVG: not generated",
        f"- KGC end-of-day growth stabilization PNG: `{_relpath(kgc_endofday_png, run_dir)}`" if kgc_endofday_png.is_file() else "- KGC end-of-day growth stabilization PNG: not generated",
        f"- KGC end-of-day growth stabilization SVG: `{_relpath(kgc_endofday_svg, run_dir)}`" if kgc_endofday_svg.is_file() else "- KGC end-of-day growth stabilization SVG: not generated",
    ])
    if graph_result is not None:
        overall.extend(["", "## Graph-report integration"])
        overall.append(f"- Result: `{json.dumps(graph_result, ensure_ascii=False)[:1000]}`")
    if figures_warnings:
        overall.extend(["", "## Figure warnings"])
        for w in _dedupe(figures_warnings):
            overall.append(f"- {w}")
    summary_md_overall.write_text("\n".join(overall) + "\n", encoding="utf-8")

    _update_raw_trace_manifest_for_report(
        run_dir,
        out_dir,
        missing=missing,
        not_applicable=not_applicable,
        figure_warnings=_dedupe(figures_warnings),
    )

    return {
        "occupancy_rows": len(occupancy),
        "key_facility_occupancy_rows": len(key_occupancy),
        "key_facility_occupancy_revised_rows": len(key_occupancy_revised),
        "summary_rows": len(summary),
        "baseline_performance_rows": len(performance_summary),
        "kgc_growth_rows": len(kgc_growth),
        "kgc_daily_delta_rows": len(kgc_daily_delta),
        "kgc_memory_regulation_rows": len(kgc_memory_regulation),
        "kgc_endofday_growth_stabilization_rows": len(kgc_endofday_growth),
        "beneficiary_adjusted_occupancy": bool(beneficiary_adjusted_occupancy),
        "beneficiary_adjustment_audit": beneficiary_adjustment_audit,
        "child_location_state_update_detected": bool(any(str(r.get("beneficiary_state_update_applied") or "").lower() in {"true", "1", "yes"} for r in task_timing_rows)),
        "effective_task_metrics": effective_task_metrics,
        "graph_report": graph_result or {},
        "figures_rendered": figures_rendered,
        "figures_warnings": _dedupe(figures_warnings),
        "day_availability": availability,
        "base_date": base_date.isoformat() if hasattr(base_date, "isoformat") else str(base_date),
        "base_date_source": base_date_source,
        "skip_figures": skip_figures,
        "missing": missing,
        "not_applicable": not_applicable,
        "fallback_approximations": fallback_approximations,
        "checkpoint_status": cp_status,
        "day3_checkpoint_exists": day3_exists,
        "suitable_as_baseline_checkpoint_source": suitable_as_baseline,
        "run_mode_classification": run_mode,
    }
