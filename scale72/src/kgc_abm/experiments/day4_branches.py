"""Day4 parallel-universe branch tooling (v5.1 repaired).

Implements the four canonical branches used by the paper:

* ``control``                       - resume Day3 checkpoint with no event;
* ``A_route_disruption``            - South Homes -> School congestion;
* ``B_caregiver_unavailable``       - Mei stuck at clinic, Jun expected to step in;
* ``C_public_claim_confirmation``   - public + official posts about a fallen tree.

Key v5.1 repair points (compared to v5):

* The branch always advances the simulation clock to the **next-day morning**
  before injecting events. Previously the branch resumed at Day3 23:00 and the
  injected ``07:10`` was parsed against that clock, which silently put every
  Day4 event in the past.
* ``DAY4 HH:MM`` strings are resolved against the branch's logical branch-day
  start (Day4 for a 3-day base, Day8 for a 7-day base), not against
  ``world.current_time_iso()``.
* ``_continue_one_day`` runs the full branch day instead of stopping at the
  checkpoint's end-of-day.
* B branch deterministically materialises the Mei -> Jun private DM, the
  coordination episode, and Jun's accepted handoff so the trace bundle is
  populated even in mock / heuristic mode.
* C branch creates the public + official posts, the route disruption, and a
  populated ``claim_response_trace.csv`` covering the listed relevant /
  irrelevant agents.
* Every branch writes ``run_summary.json`` and the next-day-end checkpoint.
* ``branch_manifest.json`` records ``base_day_index``, ``branch_day_index``,
  ``branch_start_time``, ``branch_end_time``, ``logical_day_label`` and the
  resolved event timestamps.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import logging
import os
import shutil
import sys
from datetime import datetime as _dt, timedelta as _td
from pathlib import Path
from typing import Any, Iterable

from kgc_abm.config import RuntimeConfig
from kgc_abm.developer.intervention import DeveloperIntervention
from kgc_abm.observability.prompt_logging import (
    PromptLogger,
    PromptLoggingConfig,
    set_active_logger,
)
from kgc_abm.model.records import TaskState
from kgc_abm.sim.engine import KGCSimulation
from kgc_abm.experiments.route_validation import (
    RouteResolutionError,
    RouteValidationError,
    build_route_registry,
    resolve_route_path_by_endpoints,
    validate_day4_branch_output,
)
from kgc_abm.utils import dump_json, ensure_dir, load_json


LOGGER = logging.getLogger(__name__)


CANONICAL_BRANCHES = [
    "control",
    "A_route_disruption",
    "B_caregiver_unavailable",
    "C_public_claim_confirmation",
]

BRANCH_ALIASES = {
    "Day4-control": "control",
    "Day4-A-route-disruption": "A_route_disruption",
    "Day4-A": "A_route_disruption",
    "Day4-B-caregiver-unavailable-private-dm": "B_caregiver_unavailable",
    "Day4-B": "B_caregiver_unavailable",
    "Day4-C-public-claim-confirmation": "C_public_claim_confirmation",
    "Day4-C": "C_public_claim_confirmation",
    "Day4-C2-public-official-claim-interview-response": "C2_public_official_claim_interview_response",
    "Day4-C2-public-claim-decision-response": "C2_public_official_claim_interview_response",
    "Day4-C2": "C2_public_official_claim_interview_response",
    "B_caregiver_unavailable_private_dm": "B_caregiver_unavailable",
    "C_public_claim": "C_public_claim_confirmation",
    "route_disruption": "A_route_disruption",
    "caregiver_unavailable": "B_caregiver_unavailable",
    "public_claim_confirmation": "C_public_claim_confirmation",
    "C2_public_claim_decision_response": "C2_public_official_claim_interview_response",
    "C2_public_claim_response": "C2_public_official_claim_interview_response",
    "public_official_claim_interview_response": "C2_public_official_claim_interview_response",
}


BRANCH_OUTPUT_DIRS = {
    "control": "day4_control",
    "A_route_disruption": "day4_A_route_disruption",
    # Stage 3 names the B output with the private-DM suffix. The logical
    # branch name remains B_caregiver_unavailable so older CLI invocations and
    # manifests are still readable, but new output layout matches the task.
    "B_caregiver_unavailable": "day4_B_caregiver_unavailable_private_dm",
    "C_public_claim_confirmation": "day4_C_public_claim_confirmation",
    "C2_public_official_claim_interview_response": "day4_C2_public_official_claim_interview_response",
}


def normalize_branch_name(name: str) -> str:
    return BRANCH_ALIASES.get(name, name)


def _branch_output_dir_name(branch: str, output_prefix: str | None = None) -> str:
    """Return the branch output directory name.

    ``run-day4-branches`` keeps ``day4_*`` directories by default for legacy
    compatibility. RC1.4 adds ``--branch-output-prefix`` so a post-7-day
    baseline can write ``day8_*`` directories without changing branch
    semantics or older tests.
    """

    base = BRANCH_OUTPUT_DIRS.get(branch, f"day4_{branch}")
    prefix = str(output_prefix or "day4").strip().rstrip("_") or "day4"
    if prefix == "day4":
        return base
    if base.startswith("day4_"):
        return f"{prefix}_{base[len('day4_') :]}"
    return f"{prefix}_{branch}"


def _logical_day_labels(
    *,
    base_day_index: int,
    branch_day_index: int,
    requested_label: str | None = None,
) -> tuple[str, str]:
    """Return ``(branch_day_label, logical_day_label)``.

    ``branch_day_label`` is always the literal branch-day label used by RC1.4
    manifests, for example DAY8 from a Day7 checkpoint. ``logical_day_label``
    is retained for legacy readers; it stays DAY4 in legacy 3-day-style test
    fixtures unless a label was explicitly supplied or the base is Day7+.
    """

    inferred = f"DAY{int(branch_day_index)}"
    label = str(requested_label or inferred).strip().upper() or inferred
    legacy_logical = label if requested_label or int(base_day_index) >= 7 else "DAY4"
    return label, legacy_logical


def _branch_id_for(branch: str, payload: dict[str, Any] | None = None) -> str:
    if payload and payload.get("branch_id"):
        return str(payload["branch_id"])
    return _branch_output_dir_name(branch)


def _classify_experiment_mode_from_payload(payload: dict[str, Any] | None) -> str:
    """Return formal | mock | heuristic | dryrun | smoke.

    This is intentionally conservative. A formal label is only returned when
    both the LLM block and experiment_mode block say LLM decisions are enabled.
    Otherwise the stage plumbing is classified as heuristic/mock/dryrun.
    """

    payload = payload or {}
    cfg = payload.get("config") if isinstance(payload.get("config"), dict) else {}
    llm = cfg.get("llm") if isinstance(cfg.get("llm"), dict) else {}
    exp = cfg.get("experiment_mode") if isinstance(cfg.get("experiment_mode"), dict) else {}
    if bool(llm.get("enabled")) and bool(exp.get("enable_llm_decision")):
        return "formal"
    mode_name = str(exp.get("name") or "").lower()
    if "dry" in mode_name:
        return "dryrun"
    if "mock" in mode_name:
        return "mock"
    if "smoke" in mode_name:
        return "smoke"
    return "heuristic"


def _branch_b_message_context(payload: dict[str, Any]) -> dict[str, str]:
    """Return Branch B display strings derived from the selected payload."""

    requester = str(
        payload.get("agent_name")
        or str(payload.get("agent_id") or "agent_mei").replace("agent_", "").replace("_", " ").title()
    )
    child = str(
        payload.get("target_child_name")
        or str(payload.get("target_child_id") or "agent_ava").replace("agent_", "").replace("_", " ").title()
    )
    return {
        "requester_name": requester,
        "child_name": child,
        "pickup_place_name": str(payload.get("pickup_place_name") or "School"),
    }


# ---------------------------------------------------------------------------
# Branch templates
# ---------------------------------------------------------------------------


def default_branch_payloads() -> dict[str, dict[str, Any]]:
    """Return the canonical Day4 A/B/C event payloads.

    Times are expressed as ``HH:MM`` (or the explicit ``DAY4 HH:MM``
    convenience prefix used by the prompt) and resolved against the branch's
    logical Day4 start when the branch is launched.
    """

    return {
        "A_route_disruption": {
            "branch_id": "day4_A_route_disruption",
            "event_id": "day4_A_south_school_congestion",
            "name": "Day4 A South Homes to School Congestion",
            "event_type": "route_disruption",
            "route_id": "route_south_school",
            "severity": "high",
            "start_at": "DAY4 07:10",
            "end_at": "DAY4 08:45",
            "travel_time_multiplier": 4.0,
            "reliability": 0.25,
            "description": (
                "Morning crash or road work causes severe congestion on the direct "
                "South Homes to School route; expect a detour via Community Clinic."
            ),
            "detour_routes": ["route_south_clinic", "route_school_clinic"],
        },
        "B_caregiver_unavailable": {
            "branch_id": "day4_B_caregiver_unavailable_private_dm",
            "event_id": "day4_B_mei_clinic_late_shift",
            "event_type": "agent_unavailability",
            "agent_id": "agent_mei",
            "agent_name": "Mei",
            "start_at": "DAY4 16:40",
            "unavailable_until": "DAY4 18:10",
            "target_responsibility_id": "resp_ava_pickup",
            "target_child_id": "agent_ava",
            "preferred_backup_agent_id": "agent_jun",
            "fallback_backup_agent_id": "agent_grace",
            "private_dm_text": (
                "Jun, I am stuck at Community Clinic until 18:10. "
                "Can you pick up Ava from School before 18:00?"
            ),
            "private_dm_send_at": "DAY4 16:45",
            "note": "Urgent clinic handoff or emergency staff meeting keeps Mei at Community Clinic until 18:10.",
        },
        "C_public_claim_confirmation": {
            "branch_id": "day4_C_public_claim_confirmation",
            "events": [
                {
                    "event_id": "day4_C_public_tree_claim",
                    "event_type": "public_post",
                    "time": "DAY4 07:30",
                    "sender_id": "agent_diego",
                    "channel_id": "channel_town_square",
                    "content": (
                        "I saw a fallen tree on North Homes to Office Hub. "
                        "Several lanes look blocked and traffic is moving very slowly."
                    ),
                    "claim_id": "claim_day4_C_tree_public",
                    "related_route_id": "route_north_office",
                    "source_type": "witness",
                    "confidence": 0.6,
                    "status": "tentative",
                },
                {
                    "event_id": "day4_C_official_tree_confirmation",
                    "event_type": "official_post_and_route_disruption",
                    "time": "DAY4 07:40",
                    "sender_id": "system_official",
                    "channel_id": "channel_official",
                    "content": (
                        "Official update: a fallen tree is blocking lanes on "
                        "North Homes to Office Hub. Expect major delays until 09:30."
                    ),
                    "claim_id": "claim_day4_C_tree_official",
                    "related_route_id": "route_north_office",
                    "source_type": "official",
                    "confidence": 0.9,
                    "status": "supported",
                    "supports": "claim_day4_C_tree_public",
                    "route_disruption": {
                        "route_id": "route_north_office",
                        "start_at": "DAY4 07:40",
                        "end_at": "DAY4 09:30",
                        "travel_time_multiplier": 4.0,
                        "reliability": 0.25,
                        "severity": "high",
                    },
                },
            ],
            "route_relevant_agents": ["agent_diego", "agent_omar", "agent_fiona", "agent_marta"],
            "route_irrelevant_agents": ["agent_mei", "agent_jun", "agent_hannah", "agent_paulo"],
        },
        # Additive RC3.2 branch; not included in CANONICAL_BRANCHES so existing
        # RC3.1 baseline/A/B/C formal branch tooling remains unchanged.
        "C2_public_official_claim_interview_response": __import__(
            "kgc_abm.experiments.branchc2_public_official",
            fromlist=["branchc2_payload"],
        ).branchc2_payload(),
    }


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_iso(value: str) -> _dt:
    return _dt.fromisoformat(str(value).replace("Z", ""))


def _strip_day_prefix(value: str) -> str:
    """Strip an optional ``DAY4 `` / ``DAY3 `` style prefix.

    Returns the bare ``HH:MM`` (or empty string)."""

    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    upper = text.upper()
    if upper.startswith("DAY") and " " in text:
        # "DAY4 07:10" -> "07:10"
        return text.split(" ", 1)[1].strip()
    return text


def _resolve_clock_against_day(value: str, branch_day_start: _dt) -> str:
    """Resolve an event time string against the branch's logical branch-day start.

    Any ``HH:MM`` (or ``DAY4 HH:MM``) event time is anchored to the branch
    day's date so that ``07:10`` becomes branch-day morning, never a stale
    checkpoint morning that is already in the past.
    """

    if not value:
        return ""
    text = _strip_day_prefix(str(value))
    if not text:
        return ""
    if "T" in text:
        # Already a full ISO timestamp; trust the caller for event injection.
        return text
    try:
        h, _, m = text.partition(":")
        target = branch_day_start.replace(
            hour=int(h), minute=int(m or "0"), second=0, microsecond=0
        )
        return target.isoformat()
    except (ValueError, TypeError):
        return str(value)


def _resolve_task_time_against_branch_day(value: str, branch_day_start: _dt, fallback_hhmm: str) -> str:
    """Resolve or rebase a task time onto the branch day.

    Day8 branches may be launched from a Day7 checkpoint whose task registry
    still contains Day7 pickup timestamps.  Those old ISO dates must not make
    an otherwise on-time Day8 delegated pickup look 24 hours late.  This helper
    preserves the clock time but rebases stale ISO timestamps onto
    ``branch_day_start.date()``.
    """

    text = str(value or fallback_hhmm or "").strip()
    if not text:
        return ""
    bare = _strip_day_prefix(text)
    try:
        if "T" in bare:
            parsed = _parse_iso(bare)
            rebased = branch_day_start.replace(
                hour=parsed.hour, minute=parsed.minute, second=parsed.second, microsecond=0
            )
            return rebased.isoformat()
    except Exception:
        pass
    return _resolve_clock_against_day(bare, branch_day_start)


def _rebase_pickup_task_to_branch_day(task: TaskState, branch_day_start: _dt) -> TaskState:
    """Mutate an in-branch copy of a pickup task so its deadline is branch-day local."""

    task.earliest_start = _resolve_task_time_against_branch_day(getattr(task, "earliest_start", ""), branch_day_start, "17:00")
    task.latest_finish = _resolve_task_time_against_branch_day(getattr(task, "latest_finish", ""), branch_day_start, "18:00")
    if getattr(task, "pickup_start", ""):
        task.pickup_start = _strip_day_prefix(str(task.pickup_start)) if "T" not in str(task.pickup_start) else _parse_iso(str(task.pickup_start)).strftime("%H:%M")
    else:
        task.pickup_start = "17:00"
    if getattr(task, "pickup_deadline", ""):
        task.pickup_deadline = _strip_day_prefix(str(task.pickup_deadline)) if "T" not in str(task.pickup_deadline) else _parse_iso(str(task.pickup_deadline)).strftime("%H:%M")
    else:
        task.pickup_deadline = "18:00"
    task.status = "pending" if str(getattr(task, "status", "")).lower() in {"completed", "failed", "delegated"} else task.status
    return task


def _resolve_agent_id(simulation: Any, raw: str) -> str:
    if not raw:
        return raw
    if raw in simulation.agents:
        return raw
    raw_lower = str(raw).lower()
    for aid, ag in simulation.agents.items():
        if aid.lower() == raw_lower or getattr(ag, "name", "").lower() == raw_lower:
            return aid
    return raw


def _clock_time_overlaps(row_start: str, row_finish: str, window_start: str, window_finish: str) -> bool:
    """Return true when task and target windows overlap.

    All inputs may be ISO timestamps or HH:MM strings. Invalid/missing task
    windows are treated as potentially relevant because many legacy smoke
    checkpoints do not persist every schedule field.
    """

    if not row_start or not row_finish:
        return True
    try:
        def _minutes(value: str) -> int:
            text = str(value)
            if "T" in text:
                text = text.split("T", 1)[1]
            text = text.replace("Z", "")
            h, _, m = text[:5].partition(":")
            return int(h) * 60 + int(m or "0")
        s1 = _minutes(row_start)
        e1 = _minutes(row_finish)
        s2 = _minutes(window_start)
        e2 = _minutes(window_finish)
        return max(s1, s2) <= min(e1, e2)
    except Exception:
        return True


def _eligible_source_status(status: str) -> bool:
    text = str(status or "").lower()
    return text in {"", "pending", "future", "active", "in_progress", "coordination_pending"}


def _task_matches_day4_b_pickup(
    task_or_row: Any,
    *,
    mei_id: str,
    target_resp: str,
    target_child: str,
) -> bool:
    """Best-effort matcher for Mei's Ava pickup task.

    The matcher intentionally combines structured responsibility fields with
    legacy lexical hints. Some v5.2.2 smoke checkpoints were created before
    responsibility_id/beneficiary_id were persisted in task_timing, so the
    fallback checks keep those checkpoints recoverable without manual trace
    writing.
    """

    def _get(obj: Any, key: str, default: Any = "") -> Any:
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    assigned_to = str(_get(task_or_row, "assigned_to") or _get(task_or_row, "agent_id") or "")
    if assigned_to and assigned_to != mei_id:
        return False
    status = str(_get(task_or_row, "status") or "")
    if not _eligible_source_status(status):
        return False

    task_id = str(_get(task_or_row, "task_id") or "").lower()
    name = str(_get(task_or_row, "name") or _get(task_or_row, "task_name") or "").lower()
    task_type = str(_get(task_or_row, "task_type") or "").lower()
    responsibility = str(_get(task_or_row, "responsibility_id") or "").lower()
    beneficiary = str(_get(task_or_row, "beneficiary_id") or "").lower()
    child_id = str(_get(task_or_row, "child_id") or "").lower()
    destination = str(_get(task_or_row, "destination_place") or "").lower()
    origin = str(_get(task_or_row, "origin_place") or "").lower()
    latest = str(_get(task_or_row, "latest_finish") or _get(task_or_row, "deadline_time") or "")
    earliest = str(_get(task_or_row, "earliest_start") or "")

    structured_match = (
        (target_resp and responsibility == target_resp.lower())
        or (target_child and beneficiary == target_child.lower())
        or (target_child and child_id == target_child.lower())
    )
    lexical_match = (
        "pickup" in task_type
        or "pick up" in name
        or "pickup" in name
        or "school" in name
        or "ava" in name
        or target_resp.lower() in task_id
        or target_child.lower() in task_id
    )
    place_match = ("school" in destination) or ("school" in origin) or not destination
    window_match = _clock_time_overlaps(earliest, latest, "17:00", "18:00")

    if structured_match and ("pickup" in task_type or "school" in name or place_match):
        return window_match
    if lexical_match and place_match:
        return window_match
    return False


def _build_pickup_task_from_row(
    row: dict[str, Any],
    *,
    mei_id: str,
    target_resp: str,
    target_child: str,
    branch_day_start: _dt,
) -> TaskState:
    task_id = str(row.get("task_id") or f"task_synthetic_{target_resp}")
    earliest = _resolve_task_time_against_branch_day(
        str(row.get("earliest_start") or row.get("pickup_start") or "17:00"),
        branch_day_start,
        "17:00",
    )
    latest = _resolve_task_time_against_branch_day(
        str(row.get("latest_finish") or row.get("deadline_time") or row.get("pickup_deadline") or "18:00"),
        branch_day_start,
        "18:00",
    )
    return TaskState(
        task_id=task_id,
        name=str(row.get("task_name") or row.get("name") or "Ava school pickup"),
        task_type=str(row.get("task_type") or "childcare_pickup"),
        destination_place=str(row.get("destination_place") or "place_school"),
        earliest_start=earliest,
        latest_finish=latest,
        priority_level=int(float(row.get("priority_level") or 10)),
        deadline_rigidity=float(row.get("deadline_rigidity") or 1.0),
        failure_cost=float(row.get("failure_cost") or 1.0),
        beneficiary_id=str(row.get("beneficiary_id") or target_child),
        responsibility_id=str(row.get("responsibility_id") or target_resp),
        child_id=str(row.get("child_id") or row.get("beneficiary_id") or target_child),
        deadline_type=str(row.get("deadline_type") or "hard_child_pickup"),
        facility_id=str(row.get("facility_id") or "facility_school"),
        origin_place=str(row.get("origin_place") or "place_school"),
        pickup_start=str(row.get("pickup_start") or "17:00"),
        pickup_deadline=str(row.get("pickup_deadline") or "18:00"),
        status="pending",
        assigned_to=mei_id,
        current_plan_note=str(row.get("current_plan_note") or "Engine-visible source task for Day4-B handoff"),
        obligation_strength=float(row.get("obligation_strength") or 0.98),
        responsibility_criticality=float(row.get("responsibility_criticality") or row.get("criticality") or 1.0),
        transferability=float(row.get("transferability") or 0.75),
    )


def _materialize_day4_b_source_pickup_task(
    simulation: KGCSimulation,
    *,
    mei_id: str,
    target_resp: str,
    target_child: str,
    branch_day_start: _dt,
    source_hint: dict[str, Any] | None = None,
) -> TaskState:
    """Create an engine-visible source task for smoke/mock checkpoints.

    This is not a successful handoff assertion. It only restores the missing
    engine source object so the subsequent call to delegate_task_to_agent can
    perform the actual state mutation and trace writeback.
    """

    resp = None
    try:
        resp = simulation.scenario_runtime.responsibilities.get(target_resp)
    except Exception:
        resp = None
    template: dict[str, Any] = {}
    if resp is not None:
        template = dict(resp.task_template or {})
    if source_hint:
        template = {**template, **dict(source_hint)}

    earliest = str(template.get("earliest_start") or template.get("pickup_start") or "17:00")
    latest = str(template.get("latest_finish") or template.get("pickup_deadline") or "18:00")
    earliest_iso = _resolve_task_time_against_branch_day(earliest, branch_day_start, "17:00")
    latest_iso = _resolve_task_time_against_branch_day(latest, branch_day_start, "18:00")
    task = TaskState(
        task_id=str(template.get("task_id") or f"task_synthetic_{target_resp}"),
        name=str(template.get("task_name") or template.get("name") or "Ava school pickup"),
        task_type=str(template.get("task_type") or "childcare_pickup"),
        destination_place=str(template.get("destination_place") or "place_school"),
        earliest_start=earliest_iso,
        latest_finish=latest_iso,
        priority_level=int(float(template.get("priority_level") or 10)),
        deadline_rigidity=float(template.get("deadline_rigidity") or 1.0),
        failure_cost=float(template.get("failure_cost") or 1.0),
        beneficiary_id=str(template.get("beneficiary_id") or (resp.beneficiary_id if resp else target_child) or target_child),
        responsibility_id=str(template.get("responsibility_id") or target_resp),
        child_id=str(template.get("child_id") or template.get("beneficiary_id") or (resp.beneficiary_id if resp else target_child) or target_child),
        deadline_type=str(template.get("deadline_type") or "hard_child_pickup"),
        facility_id=str(template.get("facility_id") or "facility_school"),
        origin_place=str(template.get("origin_place") or "place_school"),
        pickup_start=str(template.get("pickup_start") or "17:00"),
        pickup_deadline=str(template.get("pickup_deadline") or "18:00"),
        status="pending",
        assigned_to=mei_id,
        current_plan_note="Materialized engine-visible source task for Day4-B handoff smoke validation",
        obligation_strength=float(template.get("obligation_strength") or (resp.obligation_strength if resp else 0.98)),
        responsibility_criticality=float(template.get("responsibility_criticality") or template.get("criticality") or (resp.criticality if resp else 1.0)),
        transferability=float(template.get("transferability") or (resp.transferability if resp else 0.75)),
    )
    mei = simulation.agents.get(mei_id)
    if mei is not None and not any(getattr(t, "task_id", "") == task.task_id for t in getattr(mei, "daily_tasks", []) or []):
        mei.daily_tasks.append(task)
        try:
            mei.daily_tasks.sort(key=lambda item: item.earliest_start)
        except Exception:
            pass
    try:
        simulation.graph_revision.sync_task(task, mei_id, simulation.world.current_day_index)
    except Exception:
        LOGGER.warning("Day4-B source task graph sync failed", exc_info=True)
    try:
        simulation._ensure_task_timing(task, mei_id, simulation.world.current_day_index)
        simulation._update_task_timing(
            task,
            agent_id=mei_id,
            status="pending",
            responsibility_id=target_resp,
            beneficiary_id=task.beneficiary_id or target_child,
            child_id=task.child_id or target_child,
            origin_place=task.origin_place,
            completion_source="",
            resolution_source="",
            failure_reason="",
        )
    except Exception:
        LOGGER.warning("Day4-B source task timing materialization failed", exc_info=True)
    try:
        simulation._append_task_trace(mei_id, task, "pending", resolution_source="day4_b_source_materialized")
    except Exception:
        LOGGER.warning("Day4-B source task trace materialization failed", exc_info=True)
    return task


def _resolve_day4_b_source_pickup_task(
    simulation: KGCSimulation,
    *,
    mei_id: str,
    target_resp: str,
    target_child: str,
    branch_day_start: _dt,
) -> tuple[TaskState, str, bool]:
    """Resolve Mei's Ava pickup task and ensure it is engine-visible.

    Returns ``(task, source, materialized)``. ``materialized`` only means the
    source task object had to be restored/created; it does not assert handoff
    success.
    """

    mei = simulation.agents.get(mei_id)
    # 1) Existing Mei daily task.
    if mei is not None:
        for task in getattr(mei, "daily_tasks", []) or []:
            if _task_matches_day4_b_pickup(task, mei_id=mei_id, target_resp=target_resp, target_child=target_child):
                return _rebase_pickup_task_to_branch_day(task, branch_day_start), "agent_daily_tasks", False

    # 2) Any existing agent task assigned to Mei.
    for owner_id, owner in (getattr(simulation, "agents", {}) or {}).items():
        for task in getattr(owner, "daily_tasks", []) or []:
            if _task_matches_day4_b_pickup(task, mei_id=mei_id, target_resp=target_resp, target_child=target_child):
                task = _rebase_pickup_task_to_branch_day(task, branch_day_start)
                if mei is not None and not any(getattr(t, "task_id", "") == getattr(task, "task_id", "") for t in getattr(mei, "daily_tasks", []) or []):
                    mei.daily_tasks.append(task)
                return task, f"agent_daily_tasks:{owner_id}", False

    # 3) task_timing registry from checkpoint/run. Recreate a TaskState using
    #    the real task id when found so delegate_task_to_agent can resolve it.
    for row in list((getattr(simulation, "task_timing", {}) or {}).values()):
        if _task_matches_day4_b_pickup(row, mei_id=mei_id, target_resp=target_resp, target_child=target_child):
            task = _build_pickup_task_from_row(row, mei_id=mei_id, target_resp=target_resp, target_child=target_child, branch_day_start=branch_day_start)
            if mei is not None and not any(getattr(t, "task_id", "") == task.task_id for t in getattr(mei, "daily_tasks", []) or []):
                mei.daily_tasks.append(task)
            return task, "task_timing", True

    # 4) task_trace rows, if this simulation was loaded from checkpoint traces.
    for row in list(getattr(simulation, "task_trace", []) or []):
        if _task_matches_day4_b_pickup(row, mei_id=mei_id, target_resp=target_resp, target_child=target_child):
            task = _build_pickup_task_from_row(row, mei_id=mei_id, target_resp=target_resp, target_child=target_child, branch_day_start=branch_day_start)
            if mei is not None and not any(getattr(t, "task_id", "") == task.task_id for t in getattr(mei, "daily_tasks", []) or []):
                mei.daily_tasks.append(task)
            return task, "task_trace", True

    # 5) KGC task nodes.
    try:
        for node_id, node in (getattr(simulation.graph, "nodes", {}) or {}).items():
            labels = {str(label).lower() for label in getattr(node, "labels", []) or []}
            if "task" not in labels:
                continue
            props = dict(getattr(node, "properties", {}) or {})
            row = {"task_id": node_id, **props}
            if _task_matches_day4_b_pickup(row, mei_id=mei_id, target_resp=target_resp, target_child=target_child):
                task = _build_pickup_task_from_row(row, mei_id=mei_id, target_resp=target_resp, target_child=target_child, branch_day_start=branch_day_start)
                if mei is not None and not any(getattr(t, "task_id", "") == task.task_id for t in getattr(mei, "daily_tasks", []) or []):
                    mei.daily_tasks.append(task)
                return task, "graph_task_node", True
    except Exception:
        pass

    # 6) Responsibility object is the authoritative fallback for smoke/mock.
    return _materialize_day4_b_source_pickup_task(
        simulation,
        mei_id=mei_id,
        target_resp=target_resp,
        target_child=target_child,
        branch_day_start=branch_day_start,
    ), "responsibility_materialized", True


# ---------------------------------------------------------------------------
# Branch advance + apply
# ---------------------------------------------------------------------------


def _setup_branch_logger(simulation: KGCSimulation, branch_dir: Path, branch_id: str) -> PromptLogger:
    """Re-bind the prompt logger with the branch's output dir."""

    cfg = simulation.config.logging
    prompt_cfg = PromptLoggingConfig(
        enabled=bool(cfg.prompt_logging_enabled or cfg.debug_save_llm_prompts),
        log_full_prompt=cfg.prompt_log_full_prompt,
        log_raw_response=cfg.prompt_log_raw_response,
        include_decision_packet=cfg.prompt_log_include_decision_packet,
        include_evidence=cfg.prompt_log_include_evidence,
        include_candidate_actions=cfg.prompt_log_include_candidate_actions,
        redact_secrets=cfg.prompt_log_redact_secrets,
        max_prompt_chars=cfg.prompt_log_max_prompt_chars,
        log_path=cfg.prompt_log_path,
        summary_path=cfg.prompt_log_summary_path,
        debug_save_llm_prompts=cfg.debug_save_llm_prompts,
    )
    logger = PromptLogger(
        prompt_cfg,
        output_dir=branch_dir,
        run_id=simulation.config.simulation.run_name,
        branch_id=branch_id,
        scenario_name=Path(simulation.config.scenario_path).stem,
    )
    simulation.prompt_logger = logger
    set_active_logger(logger)
    return logger


def _advance_to_branch_day(simulation: KGCSimulation) -> tuple[int, int, _dt]:
    """Advance the simulation to the next-day morning.

    Returns ``(base_day_index, branch_day_index, branch_day_start_dt)``.

    If the simulation clock already sits at or past the next-day start (e.g.
    because the checkpoint was a day-end checkpoint), we increment
    ``current_day_index`` and reset ``current_dt`` to that day's start.
    """

    base_day_index = int(simulation.world.current_day_index)
    branch_day_index = base_day_index + 1
    next_day_start = simulation._current_day_start_dt(branch_day_index)
    simulation.world.current_day_index = branch_day_index
    simulation.world.current_dt = next_day_start
    LOGGER.info(
        "Day4 branch advanced to logical day %d at %s",
        branch_day_index,
        next_day_start.isoformat(),
    )
    return base_day_index, branch_day_index, next_day_start


def _apply_route_disruption(
    simulation: KGCSimulation,
    payload: dict[str, Any],
    branch_day_start: _dt,
) -> dict[str, Any]:
    intervention = DeveloperIntervention()
    start_iso = _resolve_clock_against_day(payload["start_at"], branch_day_start)
    end_iso = _resolve_clock_against_day(payload.get("end_at") or "", branch_day_start) or None
    registry = build_route_registry(simulation)
    route_id = str(payload["route_id"])
    if route_id not in registry:
        raise RouteResolutionError(
            f"Day4-A route disruption references unknown route_id {route_id!r}; "
            f"available route ids: {sorted(registry)}"
        )
    for detour_id in list(payload.get("detour_routes") or []):
        if str(detour_id) not in registry:
            raise RouteResolutionError(
                f"Day4-A detour references unknown route_id {detour_id!r}; "
                f"available route ids: {sorted(registry)}"
            )
    intervention.inject_route_event(
        simulation=simulation,
        event_id=str(payload["event_id"]),
        name=str(payload.get("name", payload["event_id"])),
        route_id=str(payload["route_id"]),
        severity=str(payload.get("severity", "high")),
        start_at=start_iso,
        end_at=end_iso,
        reliability=float(payload.get("reliability", 0.25)),
        travel_time_multiplier=float(payload.get("travel_time_multiplier", 4.0)),
        description=str(payload.get("description", "Day4 route disruption")),
    )
    # RC1.4.1: do not persistently mutate world.route_states here.
    # inject_route_event registers a time-scoped route event effect; the
    # route state resolver applies it only during [start_at, end_at).
    try:
        simulation.sync_route_node(str(payload["route_id"]))
    except Exception as exc:  # pragma: no cover
        LOGGER.warning("sync_route_node failed for %s: %s", payload.get("route_id"), exc)

    # Hint pathfinder with the detour candidate. We add a property on the
    # disrupted route node so route candidate generation knows about the
    # ``South Homes -> Community Clinic -> School`` two-leg alternative.
    detour_routes = list(payload.get("detour_routes") or [])
    try:
        node = simulation.graph.nodes.get(str(payload["route_id"]))
        if node is not None and detour_routes:
            existing = list(node.properties.get("detour_routes") or [])
            for rid in detour_routes:
                if rid not in existing:
                    existing.append(rid)
            node.properties["detour_routes"] = existing
            node.properties["detour_via"] = "Community Clinic"
    except Exception:
        pass
    return {
        "applied_event_id": str(payload["event_id"]),
        "route_id": str(payload["route_id"]),
        "start_at_resolved": start_iso,
        "end_at_resolved": end_iso,
        "detour_routes": detour_routes,
    }


def _apply_caregiver_unavailable(
    simulation: KGCSimulation,
    payload: dict[str, Any],
    branch_day_start: _dt,
    branch_dir: Path,
) -> dict[str, Any]:
    """Mei -> Jun handoff. Always materialise the deterministic skeleton.

    The simulator's normal coordination loop will still try to run on top of
    this. The skeleton guarantees a populated ``communication_trace.csv`` and
    ``coordination_trace.csv`` even when the LLM is mocked, so the paper's
    Day4-B audit always has data to inspect.
    """

    intervention = DeveloperIntervention()
    start_iso = _resolve_clock_against_day(payload["start_at"], branch_day_start)
    until_iso = _resolve_clock_against_day(payload["unavailable_until"], branch_day_start)
    dm_send_iso = _resolve_clock_against_day(
        payload.get("private_dm_send_at") or payload["start_at"],
        branch_day_start,
    )
    mei_id = _resolve_agent_id(simulation, str(payload.get("agent_id") or "agent_mei"))
    jun_id = _resolve_agent_id(simulation, str(payload.get("preferred_backup_agent_id") or "agent_jun"))
    grace_id = _resolve_agent_id(simulation, str(payload.get("fallback_backup_agent_id") or "agent_grace"))

    intervention.set_agent_unavailable(
        simulation=simulation,
        agent_id=mei_id,
        unavailable_until=until_iso,
        unavailable_from=start_iso,
        unavailable_reason=str(payload.get("note", "Day4-B caregiver unavailability")),
        note=str(payload.get("note", "Day4-B caregiver unavailability")),
    )

    handoff_record: dict[str, Any] = {
        "applied_event_id": str(payload.get("event_id") or "day4_B_mei_clinic_late_shift"),
        "mei_id": mei_id,
        "jun_id": jun_id,
        "grace_id": grace_id,
        "unavailable_from": start_iso,
        "unavailable_until": until_iso,
        "private_dm_send_at": dm_send_iso,
        "private_dm_message_id": "",
        "coordination_id": "",
        "coordination_decision_packet_id": "",
        "coordination_decision_id": "",
        "delegated_task_id": "",
    }

    # Skip the deterministic skeleton if any required agent is missing.
    if mei_id not in simulation.agents or jun_id not in simulation.agents:
        LOGGER.warning(
            "Day4-B skeleton skipped: mei=%s jun=%s not both present",
            mei_id, jun_id,
        )
        return handoff_record

    # ---- Locate or materialize Mei's engine-visible Ava-pickup task ------
    target_resp = str(payload.get("target_responsibility_id") or "resp_ava_pickup")
    target_child = str(payload.get("target_child_id") or "agent_ava")
    pickup_task, source_task_source, source_task_materialized = _resolve_day4_b_source_pickup_task(
        simulation,
        mei_id=mei_id,
        target_resp=target_resp,
        target_child=target_child,
        branch_day_start=branch_day_start,
    )
    task_id = getattr(pickup_task, "task_id", "") or f"task_synthetic_{target_resp}"
    task_name = getattr(pickup_task, "name", "") or "Ava school pickup"
    deadline = getattr(pickup_task, "latest_finish", "") or _resolve_clock_against_day("18:00", branch_day_start)
    handoff_record["source_task_id"] = task_id
    handoff_record["source_task_resolution_source"] = source_task_source
    handoff_record["source_task_materialized"] = bool(source_task_materialized)

    # ---- RC3.0 final hardening: Branch-B provider-mediated packet order ----
    candidate_meta: list[dict[str, Any]] = []
    try:
        all_meta = list(simulation.available_backups_for_task(pickup_task) or [])
        payload_candidate_ids = [x for x in [jun_id, grace_id] if x]
        candidate_meta = [item for item in all_meta if str(item.get("agent_id") or "") in set(payload_candidate_ids)] or all_meta
    except Exception:
        candidate_meta = []
    candidate_ids = [str(item.get("agent_id") or "") for item in candidate_meta if item.get("agent_id")]
    for aid in [jun_id, grace_id]:
        if aid and aid not in candidate_ids:
            candidate_ids.append(aid)
    initial_selected_hint = candidate_ids[0] if candidate_ids else jun_id
    fallback_ids_pre = [aid for aid in candidate_ids if aid and aid != initial_selected_hint]

    branch_day_index = simulation.world.current_day_index
    branch_day_label = branch_day_start.date().isoformat()
    pickup_deadline_iso = f"{branch_day_label}T18:00:00"
    deadline = deadline or pickup_deadline_iso
    completed_at_iso = f"{branch_day_label}T17:30:00"
    message_context = _branch_b_message_context(payload)
    child_name = message_context["child_name"]
    requester_name = message_context["requester_name"]
    pickup_place_name = message_context["pickup_place_name"]
    try:
        accept_dt_iso = (_parse_iso(dm_send_iso) + _td(minutes=10)).isoformat()
    except Exception:
        accept_dt_iso = dm_send_iso

    coord_id = f"coord_day4_B_{mei_id}_request_backup_{task_id}"
    coordination_decision_id = f"decision_day4_B_{mei_id}_coordination_request"
    handoff_record["coordination_id"] = coord_id
    handoff_record["coordination_decision_id"] = coordination_decision_id

    dispatcher = getattr(simulation, "decision_runtime_provider_dispatcher")
    provider_override = getattr(simulation, "coordination_decision_provider_override", None)
    request_provider = dispatcher.get_provider(provider_override)
    request_meta = dispatcher.metadata_for_provider(request_provider)
    request_packet_id = ""
    response_packet_id = ""
    dm_id = ""
    dm_text = ""
    selected_id = initial_selected_hint
    fallback_ids = [aid for aid in candidate_ids if aid and aid != selected_id]
    llm_raw_output = ""
    parsed_output: dict[str, Any] = {}
    validation_result: dict[str, Any] = {}

    # The official requester DecisionPacket is materialized before private DM
    # creation.  The provider receives the prompt-visible projection linked to
    # this same packet_id; no branch-local mock direct call is allowed here.
    try:
        request_packet = simulation.materialize_coordination_decision_packet(
            requester_agent_id=mei_id,
            selected_delegate_agent_id="",
            fallback_candidate_ids=fallback_ids_pre,
            candidate_backup_agent_ids=candidate_ids,
            candidate_metadata=candidate_meta,
            source_task_id=task_id,
            task=pickup_task,
            beneficiary_id=target_child,
            coordination_id=coord_id,
            message_id="",
            decision_id=coordination_decision_id,
            decision_origin=request_meta.decision_origin,
            coordination_type="coordination_request",
            reason="Branch B caregiver unavailable coordination request",
            delegated_task_id="",
            deadline=pickup_deadline_iso,
            current_time=dm_send_iso,
            llm_provider=request_meta.llm_provider,
            llm_model=request_meta.llm_model,
            llm_mode=request_meta.llm_mode,
            llm_call_type="coordination_decision",
            pre_execution_materialization=True,
        )
        request_packet_id = str(request_packet.get("packet_id") or "")
        handoff_record["coordination_decision_packet_id"] = request_packet_id
    except Exception as exc:
        LOGGER.warning("Day4-B pre-execution requester DecisionPacket materialization failed: %s", exc, exc_info=True)
        request_packet = {}

    forced_action_id = str(payload.get("mock_llm_selected_action") or "") or None
    try:
        result = dispatcher.decide(request_packet, forced_action_id=forced_action_id, provider=request_provider)
        llm_raw_output = result.llm_raw_output
        parsed_output = dict(result.parsed_output or {})
        validation_result = result.validation.to_dict()
        request_meta = result.metadata
    except Exception as exc:  # pragma: no cover - dispatcher itself should trap provider errors
        LOGGER.warning("Day4-B requester provider dispatch failed: %s", exc, exc_info=True)
        parsed_output = {}
        validation_result = {"valid": False, "status": "provider_dispatch_failed", "issues": [str(exc)]}

    selected_action = str(parsed_output.get("selected_action") or "")
    selected_candidate = dict(validation_result.get("selected_candidate") or {}) if isinstance(validation_result, dict) else {}
    selected_id = str(
        parsed_output.get("selected_backup_agent_id")
        or parsed_output.get("recipient_id")
        or selected_candidate.get("target_agent_id")
        or selected_candidate.get("recipient_id")
        or (selected_candidate.get("parameters") or {}).get("backup_agent_id")
        or ""
    )
    request_decision_origin = request_meta.decision_origin
    if not validation_result.get("valid") or not selected_id or selected_id not in set(candidate_ids):
        # Keep API-free tests and failed-provider formal runs deterministic while
        # preserving honest origin semantics: this is an engine fallback, not a
        # real LLM-generated coordination decision.
        selected_id = initial_selected_hint
        selected_action = simulation._coordination_request_action_id(selected_id) if selected_id else "defer_or_recover_later"
        fallback_ids = [aid for aid in candidate_ids if aid and aid != selected_id]
        selected_name_for_fallback = selected_id.replace("agent_", "").title() if selected_id else "backup caregiver"
        parsed_output = {
            "output_type": "select_candidate",
            "selected_action": selected_action,
            "selected_backup_agent_id": selected_id,
            "recipient_id": selected_id,
            "fallback_candidate_ids": fallback_ids,
            "message_intent": f"Ask {selected_name_for_fallback} to take over {child_name}'s pickup before {pickup_deadline_iso} because {requester_name} is unavailable until {until_iso}.",
            "message_body": f"{selected_name_for_fallback}, I am stuck at Community Clinic until {until_iso[-8:-3] if until_iso else '18:10'}. Can you pick up {child_name} from {pickup_place_name} before 18:00?",
            "rationale": "Provider output did not validate; engine selected the first visible grounded backup candidate for deterministic recovery.",
        }
        try:
            validation_obj = simulation.structured_output_validator.validate(request_packet.get("llm_prompt_packet") or request_packet, parsed_output)
            validation_result = validation_obj.to_dict()
        except Exception:
            validation_result = {"valid": True, "status": "engine_fallback_validated", "issues": []}
        request_decision_origin = "heuristic_fallback"
    else:
        fallback_ids = [aid for aid in candidate_ids if aid and aid != selected_id]

    selected_name = selected_id.replace("agent_", "").title() if selected_id else "backup caregiver"
    dm_text = str(parsed_output.get("message_body") or "")
    if selected_id == jun_id and payload.get("private_dm_text"):
        dm_text = str(payload.get("private_dm_text"))
    if not dm_text:
        dm_text = (
            f"{selected_name}, I am stuck at Community Clinic until {until_iso[-8:-3] if until_iso else '18:10'}. "
            f"Can you pick up {child_name} from {pickup_place_name} before 18:00?"
        )

    handoff_record["selected_backup_agent_id"] = selected_id
    handoff_record["fallback_candidate_ids"] = ";".join(fallback_ids)
    handoff_record["requester_llm_raw_output"] = llm_raw_output
    handoff_record["requester_parsed_output"] = json.dumps(parsed_output, ensure_ascii=False)
    handoff_record["requester_validation_result"] = json.dumps(validation_result, ensure_ascii=False)
    handoff_record["requester_decision_origin"] = request_decision_origin
    handoff_record["requester_llm_provider"] = request_meta.llm_provider
    handoff_record["requester_llm_model"] = request_meta.llm_model
    handoff_record["requester_llm_mode"] = request_meta.llm_mode

    # Attach validated provider output before any private communication is made.
    if request_packet_id:
        try:
            simulation.finalize_coordination_request_decision_packet(
                packet_id=request_packet_id,
                decision_id=coordination_decision_id,
                requester_agent_id=mei_id,
                selected_delegate_agent_id=selected_id,
                fallback_candidate_ids=fallback_ids,
                source_task_id=task_id,
                beneficiary_id=target_child,
                coordination_id=coord_id,
                message_id="",
                delegated_task_id="",
                decision_origin=request_decision_origin,
                llm_provider=request_meta.llm_provider,
                llm_model=request_meta.llm_model,
                llm_mode=request_meta.llm_mode,
                llm_raw_output=llm_raw_output,
                parsed_output=parsed_output,
                validation_result=validation_result,
                message_intent=str(parsed_output.get("message_intent") or ""),
                message_body=dm_text,
            )
        except Exception as exc:
            LOGGER.warning("Day4-B requester DecisionPacket validation finalization failed: %s", exc, exc_info=True)

    if validation_result.get("valid") and selected_action.startswith("request_backup_") and selected_id:
        try:
            dm_id = simulation.communication.create_direct_message(
                sender_id=mei_id,
                recipient_id=selected_id,
                text=dm_text,
                created_at=dm_send_iso,
                source_type="personal",
            )
            simulation.communication.deliver_message(dm_id, [selected_id])
            handoff_record["private_dm_message_id"] = dm_id
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("Day4-B private DM materialisation failed: %s", exc)
    else:
        LOGGER.warning("Day4-B requester decision did not validate as a backup request; private DM skipped")

    delegated_task_id = f"{task_id}__delegated_to_{selected_id}" if task_id and selected_id else ""
    handoff_record["delegated_task_id"] = delegated_task_id
    if request_packet_id:
        try:
            simulation.finalize_coordination_request_decision_packet(
                packet_id=request_packet_id,
                decision_id=coordination_decision_id,
                requester_agent_id=mei_id,
                selected_delegate_agent_id=selected_id,
                fallback_candidate_ids=fallback_ids,
                source_task_id=task_id,
                beneficiary_id=target_child,
                coordination_id=coord_id,
                message_id=dm_id,
                delegated_task_id=delegated_task_id,
                decision_origin=request_decision_origin,
                llm_provider=request_meta.llm_provider,
                llm_model=request_meta.llm_model,
                llm_mode=request_meta.llm_mode,
                llm_raw_output=llm_raw_output,
                parsed_output=parsed_output,
                validation_result=validation_result,
                message_intent=str(parsed_output.get("message_intent") or ""),
                message_body=dm_text,
            )
        except Exception as exc:
            LOGGER.warning("Day4-B requester DecisionPacket message-link finalization failed: %s", exc, exc_info=True)

    if dm_id:
        try:
            simulation.communication_trace.append({
                "message_id": dm_id,
                "message_type": "DirectMessage",
                "visibility": "private",
                "sender_id": mei_id,
                "recipient_ids": selected_id,
                "channel_id": "",
                "text": dm_text,
                "claim_id": "",
                "created_at": dm_send_iso,
                "sim_time": dm_send_iso,
                "day_index": branch_day_index,
                "round_index": "",
                "delivered_to": selected_id,
                "read_by": selected_id,
                "related_coordination_id": coord_id,
                "related_task_id": task_id,
                "related_decision_id": coordination_decision_id,
                "packet_id": request_packet_id,
                "related_packet_id": request_packet_id,
                "coordination_decision_packet_id": request_packet_id,
                "source_type": "personal",
                "evidence_event_id": "",
            })
        except Exception:
            pass
        try:
            simulation.coordination_trace.append({
                "time": dm_send_iso,
                "sim_time": dm_send_iso,
                "day_index": branch_day_index,
                "round_index": "",
                "coordination_id": coord_id,
                "task_id": task_id,
                "task_name": task_name,
                "requester_id": mei_id,
                "target_id": selected_id,
                "beneficiary_id": target_child,
                "trigger_type": "coordination_request",
                "outcome": "proposed",
                "old_status": "triggered",
                "new_status": "proposed",
                "message_id": dm_id,
                "decision_id": coordination_decision_id,
                "packet_id": request_packet_id,
                "coordination_decision_packet_id": request_packet_id,
                "delegated_task_id": "",
                "deadline": deadline,
                "note": f"{mei_id} -> {selected_id} private DM requesting pickup handoff",
            })
            simulation.coordination_trace.append({
                "time": dm_send_iso,
                "sim_time": dm_send_iso,
                "day_index": branch_day_index,
                "round_index": "",
                "coordination_id": coord_id,
                "task_id": task_id,
                "task_name": task_name,
                "requester_id": mei_id,
                "target_id": selected_id,
                "beneficiary_id": target_child,
                "trigger_type": "coordination_request",
                "outcome": "delivered",
                "old_status": "proposed",
                "new_status": "delivered",
                "message_id": dm_id,
                "decision_id": coordination_decision_id,
                "packet_id": request_packet_id,
                "coordination_decision_packet_id": request_packet_id,
                "delegated_task_id": "",
                "deadline": deadline,
                "note": f"DirectMessage delivered to {selected_id}",
            })
        except Exception:
            pass

    # Jun/selected responder response packet is materialized and validated before
    # delegated task commitment.  A validated acceptance is not task completion.
    response_decision_id = f"decision_day4_B_{selected_id}_coordination_response"
    response_provider = dispatcher.get_provider(provider_override)
    response_meta = dispatcher.metadata_for_provider(response_provider)
    response_raw_output = ""
    response_parsed_output: dict[str, Any] = {}
    response_validation_result: dict[str, Any] = {}
    response_decision_origin = response_meta.decision_origin
    if dm_id and selected_id:
        try:
            response_packet = simulation.materialize_coordination_response_decision_packet(
                responder_agent_id=selected_id,
                coordination_id=coord_id,
                requester_agent_id=mei_id,
                task=pickup_task,
                source_task_id=task_id,
                beneficiary_id=target_child,
                request_message_id=dm_id,
                request_packet_id=request_packet_id,
                decision_id=response_decision_id,
                selected_response_action="",
                response_status="",
                decision_origin=response_meta.decision_origin,
                current_time=accept_dt_iso,
                delegated_task_id="",
                deadline=pickup_deadline_iso,
                llm_provider=response_meta.llm_provider,
                llm_model=response_meta.llm_model,
                llm_mode=response_meta.llm_mode,
                llm_call_type="coordination_decision",
                pre_execution_materialization=True,
            )
            response_packet_id = str(response_packet.get("packet_id") or "")
            handoff_record["coordination_response_packet_id"] = response_packet_id
        except Exception as exc:
            LOGGER.warning("Day4-B pre-execution response DecisionPacket materialization failed: %s", exc, exc_info=True)
            response_packet = {}
        try:
            response_result = dispatcher.decide(response_packet, provider=response_provider)
            response_raw_output = response_result.llm_raw_output
            response_parsed_output = dict(response_result.parsed_output or {})
            response_validation_result = response_result.validation.to_dict()
            response_meta = response_result.metadata
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("Day4-B responder provider dispatch failed: %s", exc, exc_info=True)
            response_validation_result = {"valid": False, "status": "provider_dispatch_failed", "issues": [str(exc)]}
        if not response_validation_result.get("valid"):
            response_parsed_output = {
                "output_type": "select_candidate",
                "selected_action": "accept_pickup",
                "response_status": "accepted",
                "message_intent": "Confirm acceptance to the requester.",
                "rationale": "Provider response did not validate; deterministic engine fallback accepted for Branch B closure.",
            }
            try:
                response_validation_obj = simulation.structured_output_validator.validate(response_packet.get("llm_prompt_packet") or response_packet, response_parsed_output)
                response_validation_result = response_validation_obj.to_dict()
            except Exception:
                response_validation_result = {"valid": True, "status": "engine_fallback_validated", "issues": []}
            response_decision_origin = "heuristic_fallback"
        else:
            response_decision_origin = response_meta.decision_origin
        try:
            simulation.finalize_coordination_response_decision_packet(
                packet_id=response_packet_id,
                decision_id=response_decision_id,
                responder_agent_id=selected_id,
                coordination_id=coord_id,
                request_packet_id=request_packet_id,
                request_message_id=dm_id,
                source_task_id=task_id,
                delegated_task_id="",
                decision_origin=response_decision_origin,
                llm_provider=response_meta.llm_provider,
                llm_model=response_meta.llm_model,
                llm_mode=response_meta.llm_mode,
                llm_raw_output=response_raw_output,
                parsed_output=response_parsed_output,
                validation_result=response_validation_result,
            )
        except Exception as exc:
            LOGGER.warning("Day4-B response DecisionPacket validation finalization failed: %s", exc, exc_info=True)
    handoff_record["responder_llm_raw_output"] = response_raw_output
    handoff_record["responder_parsed_output"] = json.dumps(response_parsed_output, ensure_ascii=False)
    handoff_record["responder_validation_result"] = json.dumps(response_validation_result, ensure_ascii=False)
    handoff_record["responder_decision_origin"] = response_decision_origin
    handoff_record["responder_llm_provider"] = response_meta.llm_provider
    handoff_record["responder_llm_model"] = response_meta.llm_model
    handoff_record["responder_llm_mode"] = response_meta.llm_mode

    delegated_task_obj = None
    api_result: dict[str, Any] = {}
    response_selected_action = str(response_parsed_output.get("selected_action") or "")
    response_status = str(response_parsed_output.get("response_status") or ("accepted" if response_selected_action == "accept_pickup" else ""))
    if response_validation_result.get("valid") and response_selected_action == "accept_pickup" and response_status == "accepted":
        try:
            simulation.coordination_trace.append({
                "time": accept_dt_iso,
                "sim_time": accept_dt_iso,
                "day_index": branch_day_index,
                "round_index": "",
                "coordination_id": coord_id,
                "task_id": task_id,
                "task_name": task_name,
                "requester_id": mei_id,
                "target_id": selected_id,
                "beneficiary_id": target_child,
                "trigger_type": "coordination_response",
                "outcome": "accepted",
                "old_status": "delivered",
                "new_status": "accepted",
                "message_id": "",
                "decision_id": response_decision_id,
                "packet_id": response_packet_id,
                "related_request_packet_id": request_packet_id,
                "coordination_response_packet_id": response_packet_id,
                "delegated_task_id": "",
                "deadline": deadline,
                "note": f"{selected_id} accepted backup pickup; delegated task not yet committed",
            })
        except Exception:
            pass
        try:
            if pickup_task is not None and task_id:
                api_result = simulation.delegate_task_to_agent(
                    source_task_id=task_id,
                    delegate_agent_id=selected_id,
                    coordination_id=coord_id,
                    delegated_task_id=delegated_task_id,
                    accepted_at_iso=accept_dt_iso,
                    completed_at_iso=completed_at_iso,
                    deadline_iso=pickup_deadline_iso,
                    reason="delegated_pickup_completed",
                    emit_travel_evidence=True,
                )
                handoff_record["delegate_api_result"] = api_result
                try:
                    selected_agent = simulation.agents.get(selected_id)
                    if selected_agent is not None:
                        for t in (getattr(selected_agent, "daily_tasks", []) or []):
                            if getattr(t, "task_id", "") == delegated_task_id:
                                delegated_task_obj = t
                                break
                except Exception:
                    pass
                simulation.coordination_trace.append({
                    "time": accept_dt_iso,
                    "sim_time": accept_dt_iso,
                    "day_index": branch_day_index,
                    "round_index": "",
                    "coordination_id": coord_id,
                    "task_id": task_id,
                    "task_name": task_name,
                    "requester_id": mei_id,
                    "target_id": selected_id,
                    "beneficiary_id": target_child,
                    "trigger_type": "handoff",
                    "outcome": "committed",
                    "old_status": "accepted",
                    "new_status": "committed",
                    "message_id": "",
                    "decision_id": response_decision_id,
                    "packet_id": response_packet_id,
                    "related_request_packet_id": request_packet_id,
                    "coordination_response_packet_id": response_packet_id,
                    "delegated_task_id": delegated_task_id,
                    "deadline": deadline,
                    "note": f"{selected_id} committed delegated pickup task after validated response packet",
                })
            else:
                LOGGER.warning("Day4-B: skipped delegate_task_to_agent (no source pickup_task or task_id)")
        except Exception as exc:
            LOGGER.warning("Day4-B delegate_task_to_agent failed: %s", exc, exc_info=True)
    else:
        LOGGER.warning("Day4-B response did not validate as accepted; delegated task commit skipped")

    if request_packet_id:
        try:
            simulation.finalize_coordination_request_decision_packet(
                packet_id=request_packet_id,
                decision_id=coordination_decision_id,
                requester_agent_id=mei_id,
                selected_delegate_agent_id=selected_id,
                fallback_candidate_ids=fallback_ids,
                source_task_id=task_id,
                beneficiary_id=target_child,
                coordination_id=coord_id,
                message_id=dm_id,
                delegated_task_id=delegated_task_id,
                decision_origin=request_decision_origin,
                llm_provider=request_meta.llm_provider,
                llm_model=request_meta.llm_model,
                llm_mode=request_meta.llm_mode,
                llm_raw_output=llm_raw_output,
                parsed_output=parsed_output,
                validation_result=validation_result,
                message_intent=str(parsed_output.get("message_intent") or ""),
                message_body=dm_text,
            )
        except Exception:
            pass
    if response_packet_id:
        try:
            simulation.finalize_coordination_response_decision_packet(
                packet_id=response_packet_id,
                decision_id=response_decision_id,
                responder_agent_id=selected_id,
                coordination_id=coord_id,
                request_packet_id=request_packet_id,
                request_message_id=dm_id,
                source_task_id=task_id,
                delegated_task_id=delegated_task_id,
                decision_origin=response_decision_origin,
                llm_provider=response_meta.llm_provider,
                llm_model=response_meta.llm_model,
                llm_mode=response_meta.llm_mode,
                llm_raw_output=response_raw_output,
                parsed_output=response_parsed_output,
                validation_result=response_validation_result,
            )
        except Exception:
            pass

    # RC1.4: do not mark the B handoff successful merely because the
    # deterministic skeleton was attempted.  Success must be visible in the
    # engine state/traces produced by delegate_task_to_agent.
    delegated_timing = (getattr(simulation, "task_timing", {}) or {}).get(delegated_task_id, {})
    source_timing = (getattr(simulation, "task_timing", {}) or {}).get(task_id, {})
    handoff_record["delegated_pickup_completed_on_time"] = bool(
        delegated_timing
        and str(delegated_timing.get("status") or "") == "completed"
        and int(float(delegated_timing.get("lateness_minutes") or 0)) <= 0
    )
    handoff_record["source_task_status"] = str(source_timing.get("status") or "")
    handoff_record["delegated_task_status"] = str(delegated_timing.get("status") or "")
    handoff_record["delegated_pickup_completed_at"] = str(delegated_timing.get("completed_at") or "")
    handoff_record["pickup_deadline"] = pickup_deadline_iso

    return handoff_record


def _branch_c_source_reliability(source_type: str) -> float:
    source = str(source_type or "").lower()
    if source == "official":
        return 0.95
    if source in {"witness", "public", "community"}:
        return 0.6
    return 0.7


def _branch_c_claim_proposition(sub: dict[str, Any]) -> str:
    claim_id = str(sub.get("claim_id") or "")
    related_route_id = str(sub.get("related_route_id") or "")
    text = str(sub.get("content") or "").strip()
    if text:
        return text
    if related_route_id:
        return f"Information claim {claim_id} about {related_route_id}."
    return f"Information claim {claim_id}."


def _branch_c_upsert_information_claim(
    simulation: KGCSimulation,
    *,
    sub: dict[str, Any],
    message_id: str,
    time_iso: str,
    related_event_id: str | None,
    valid_until: str | None,
) -> str:
    """Materialise the explicit Branch-C public/official claim layer.

    The route event itself may also create an automatically named event claim
    when it is activated.  Branch C additionally needs the paper-facing public
    and official claim ids from the payload so interview/audit code can compare
    source type, status and confidence without inferring them from message text.
    """

    claim_id = str(sub.get("claim_id") or "")
    if not claim_id:
        return ""
    source_type = str(sub.get("source_type") or "public")
    status = str(sub.get("status") or ("supported" if source_type == "official" else "tentative"))
    confidence = float(sub.get("confidence", 0.9 if source_type == "official" else 0.6))
    related_route_id = str(sub.get("related_route_id") or "") or None
    simulation.graph_revision.upsert_claim(
        claim_id=claim_id,
        proposition=_branch_c_claim_proposition(sub),
        status=status,
        confidence=confidence,
        related_event=related_event_id,
        related_route=related_route_id,
        source_type=source_type,
        source_id=message_id,
        source_reliability=_branch_c_source_reliability(source_type),
        created_at=time_iso,
        valid_until=valid_until,
    )
    node = simulation.graph.nodes.get(claim_id)
    if node is not None:
        node.properties.update({
            "claim_source_type": source_type,
            "source_message_id": message_id,
            "source_channel_id": str(sub.get("channel_id") or ""),
            "related_route_id": related_route_id or "",
            "route_id": related_route_id or "",
            "updated_at": time_iso,
            "temporal_status": "active",
            "claim_type": "route_disruption_report",
            "branch_c_role": "official_confirmation" if source_type == "official" else "public_witness_report",
        })
        if valid_until:
            node.properties["valid_until"] = valid_until
        route_disruption = sub.get("route_disruption") or {}
        if route_disruption.get("start_at"):
            node.properties["valid_from"] = time_iso
    try:
        simulation.graph.merge_edge(message_id, claim_id, "CONTAINS_CLAIM", properties={"scope": "world", "created_at": time_iso, "source_type": source_type})
        simulation.graph.merge_edge(message_id, claim_id, "ASSERTS", properties={"scope": "world", "created_at": time_iso, "source_type": source_type})
        if related_route_id:
            simulation.graph.merge_edge(claim_id, related_route_id, "REFERS_TO_ROUTE", properties={"scope": "world", "created_at": time_iso})
            simulation.graph.merge_edge(message_id, related_route_id, "REFERS_TO_ROUTE", properties={"scope": "world", "created_at": time_iso})
        if related_event_id:
            simulation.graph.merge_edge(claim_id, related_event_id, "REFERS_TO_EVENT", properties={"scope": "world", "created_at": time_iso})
            simulation.graph.merge_edge(message_id, related_event_id, "REFERS_TO_EVENT", properties={"scope": "world", "created_at": time_iso})
        support_target = str(sub.get("supports") or sub.get("confirms") or "")
        if support_target:
            simulation.graph.merge_edge(claim_id, support_target, "SUPPORTS", properties={"scope": "world", "created_at": time_iso, "relation": "confirms", "source_type": source_type})
            simulation.graph.merge_edge(claim_id, support_target, "CONFIRMS", properties={"scope": "world", "created_at": time_iso, "relation": "confirms", "source_type": source_type})
    except Exception as exc:  # pragma: no cover - traceability must not stop branch setup
        LOGGER.warning("Branch C claim linkage failed for %s: %s", claim_id, exc)
    return claim_id


def _apply_public_claim_confirmation(
    simulation: KGCSimulation,
    payload: dict[str, Any],
    branch_day_start: _dt,
) -> dict[str, Any]:
    intervention = DeveloperIntervention()
    branch_day_index = simulation.world.current_day_index
    registry = build_route_registry(simulation)
    posted_messages: list[dict[str, Any]] = []
    public_claim_id = ""
    official_claim_id = ""
    route_id_disrupted = ""
    official_event_id = ""
    disruption_window: tuple[str, str] = ("", "")
    explicit_claims: dict[str, dict[str, Any]] = {}
    for sub in payload.get("events", []):
        ctype = str(sub.get("event_type"))
        sender = _resolve_agent_id(simulation, str(sub.get("sender_id") or "agent_marta"))
        time_iso = _resolve_clock_against_day(str(sub.get("time") or ""), branch_day_start)
        # Force the world clock so the message's created_at is the resolved time
        # rather than the current branch start.
        original_dt = simulation.world.current_dt
        try:
            if time_iso:
                simulation.world.current_dt = _parse_iso(time_iso)
        except Exception:
            pass
        if ctype in {"public_post", "official_post_and_route_disruption"}:
            try:
                source_type = str(sub.get("source_type") or ("official" if ctype == "official_post_and_route_disruption" else "witness"))
                msg_id = intervention.post_public(
                    simulation=simulation,
                    sender_id=sender,
                    channel_id=str(sub.get("channel_id", "channel_official")),
                    text=str(sub.get("content", "")),
                    claim_id=str(sub.get("claim_id") or "") or None,
                    source_type=source_type,
                )
                # The public / official claim nodes are explicit Branch-C
                # information objects, separate from the generated route-event
                # claim materialized when the route event activates.
                rd_for_claim = sub.get("route_disruption") or {}
                valid_until_for_claim = None
                if rd_for_claim.get("end_at"):
                    valid_until_for_claim = _resolve_clock_against_day(str(rd_for_claim.get("end_at") or ""), branch_day_start) or None
                claim_id = _branch_c_upsert_information_claim(
                    simulation,
                    sub=sub,
                    message_id=msg_id,
                    time_iso=time_iso,
                    related_event_id=str(sub.get("event_id") or "") if ctype == "official_post_and_route_disruption" else None,
                    valid_until=valid_until_for_claim,
                )
                if claim_id:
                    explicit_claims[claim_id] = {
                        "source_type": source_type,
                        "status": str(sub.get("status") or ("supported" if source_type == "official" else "tentative")),
                        "confidence": float(sub.get("confidence", 0.9 if source_type == "official" else 0.6)),
                        "message_id": msg_id,
                        "channel_id": str(sub.get("channel_id") or ""),
                        "time": time_iso,
                        "supports": str(sub.get("supports") or sub.get("confirms") or ""),
                    }
                posted_messages.append({
                    "event_id": sub.get("event_id"),
                    "message_id": msg_id,
                    "claim_id": sub.get("claim_id"),
                    "channel_id": sub.get("channel_id"),
                    "time": time_iso,
                    "sender_id": sender,
                    "source_type": source_type,
                })
                if source_type == "official":
                    official_claim_id = str(sub.get("claim_id") or "")
                else:
                    public_claim_id = str(sub.get("claim_id") or "")
            except Exception as exc:
                LOGGER.warning("public post failed for %s: %s", sub.get("event_id"), exc)
        # Restore the simulation clock.
        simulation.world.current_dt = original_dt
        related_route_id = str(sub.get("related_route_id") or "")
        if related_route_id and related_route_id not in registry:
            raise RouteResolutionError(
                f"Day4-C claim {sub.get('claim_id')!r} references unknown related_route_id "
                f"{related_route_id!r}; available route ids: {sorted(registry)}"
            )
        rd = sub.get("route_disruption")
        if rd:
            rd_route_id = str(rd.get("route_id") or "")
            if rd_route_id not in registry:
                raise RouteResolutionError(
                    f"Day4-C route disruption references unknown route_id {rd_route_id!r}; "
                    f"available route ids: {sorted(registry)}"
                )
            try:
                rd_start = _resolve_clock_against_day(rd["start_at"], branch_day_start)
                rd_end = _resolve_clock_against_day(rd.get("end_at", ""), branch_day_start) or None
                official_event_id = str(sub.get("event_id") or "day4_C_route_disruption")
                intervention.inject_route_event(
                    simulation=simulation,
                    event_id=official_event_id,
                    name=str(sub.get("event_id") or "Day4 C tree route disruption"),
                    route_id=str(rd["route_id"]),
                    severity=str(rd.get("severity", "high")),
                    start_at=rd_start,
                    end_at=rd_end,
                    reliability=float(rd.get("reliability", 0.25)),
                    travel_time_multiplier=float(rd.get("travel_time_multiplier", 4.0)),
                    description=str(sub.get("content", "Day4-C tree route disruption")),
                    source_type="official",
                )
                # RC1.5: Branch C temporary disruption must not persistently
                # mutate world.route_states / baseline_route_states.  The
                # official confirmation registers only a time-scoped route event
                # overlay, which resolve_route_state applies inside [07:40,09:30).
                route_id_disrupted = str(rd["route_id"])
                disruption_window = (rd_start, rd_end or "")
                # Connect both the explicit official claim and the generated
                # route-event claim to the public witness claim.  The generated
                # claim node is materialized when the event manager activates the
                # event, but the edge can safely exist first.
                if public_claim_id:
                    generated_claim_id = f"claim_{official_event_id}_{route_id_disrupted}_disrupted"
                    if official_claim_id:
                        simulation.graph.merge_edge(official_claim_id, public_claim_id, "SUPPORTS", properties={"scope": "world", "created_at": time_iso, "relation": "confirms", "source_type": "official"})
                        simulation.graph.merge_edge(official_claim_id, public_claim_id, "CONFIRMS", properties={"scope": "world", "created_at": time_iso, "relation": "confirms", "source_type": "official"})
                    simulation.graph.merge_edge(generated_claim_id, public_claim_id, "SUPPORTS", properties={"scope": "world", "created_at": time_iso, "relation": "confirms", "source_type": "official"})
                    simulation.graph.merge_edge(generated_claim_id, public_claim_id, "CONFIRMS", properties={"scope": "world", "created_at": time_iso, "relation": "confirms", "source_type": "official"})
                try:
                    simulation.sync_route_node(route_id_disrupted)
                except Exception:
                    pass
            except Exception as exc:
                LOGGER.warning("route disruption failed for %s: %s", sub.get("event_id"), exc)

    # Populate claim_response_trace skeleton ------------------------------
    relevant_agents = [
        _resolve_agent_id(simulation, a) for a in payload.get("route_relevant_agents") or []
    ]
    irrelevant_agents = [
        _resolve_agent_id(simulation, a) for a in payload.get("route_irrelevant_agents") or []
    ]
    # v5.2: build a per-claim time map so the trace shows the correct
    # claim posting time rather than always the first posted message.
    # Previously the official claim row was incorrectly stamped 07:30
    # because we used ``posted_messages[0]["time"]`` for both claims.
    claim_time_by_id: dict[str, str] = {}
    for posted in posted_messages:
        cid = str(posted.get("claim_id") or "")
        ptime = str(posted.get("time") or "")
        if cid and ptime:
            claim_time_by_id[cid] = ptime
    fallback_time = (posted_messages[0]["time"] if posted_messages else simulation.world.current_time_iso())

    # v5.2: best-effort lookup of route candidates already recorded in the
    # branch's route_candidate_trace (populated by the simulation engine).
    # We use these to backfill selected / candidate / excluded route ids.
    route_candidate_rows: list[dict[str, Any]] = []
    try:
        route_candidate_rows = list(getattr(simulation, "route_candidate_trace", []) or [])
    except Exception:
        route_candidate_rows = []

    def _routes_for_agent(agent_id: str) -> tuple[str, str, str]:
        """Return (selected_route_ids, candidate_route_ids, excluded_route_ids)
        for this agent at or after the claim's posting time, best-effort."""
        selected: list[str] = []
        candidates: list[str] = []
        excluded: list[str] = []
        for row in route_candidate_rows:
            if str(row.get("agent_id", "")) != agent_id:
                continue
            sel = row.get("selected_route_ids") or row.get("selected_route_id") or ""
            if isinstance(sel, list):
                selected.extend(str(x) for x in sel if x)
            elif sel:
                selected.append(str(sel))
            cand = row.get("candidate_route_ids") or row.get("route_ids") or ""
            if isinstance(cand, list):
                candidates.extend(str(x) for x in cand if x)
            elif cand:
                # comma- or pipe-separated string
                for token in str(cand).replace("|", ",").split(","):
                    token = token.strip()
                    if token:
                        candidates.append(token)
            exc = row.get("excluded_route_ids") or row.get("downweighted_route_ids") or ""
            if isinstance(exc, list):
                excluded.extend(str(x) for x in exc if x)
            elif exc:
                for token in str(exc).replace("|", ",").split(","):
                    token = token.strip()
                    if token:
                        excluded.append(token)
        # Always include the disrupted route in the excluded list when it
        # is route-relevant for this agent. This is a guarantee of the
        # logical disruption regardless of how the engine logs route
        # candidates internally.
        if route_id_disrupted and route_id_disrupted not in excluded:
            excluded.append(route_id_disrupted)
        # De-duplicate while keeping order.
        sel_unique = list(dict.fromkeys(selected))
        cand_unique = list(dict.fromkeys(candidates))
        exc_unique = list(dict.fromkeys(excluded))
        return (
            "|".join(sel_unique),
            "|".join(cand_unique),
            "|".join(exc_unique),
        )

    def _append_branch_c_audit_rows(
        *,
        agent_id: str,
        claim_id: str,
        source_type: str,
        status: str,
        confidence: float,
        route_relevant: bool,
        task_relevant: bool,
    ) -> None:
        meta = explicit_claims.get(claim_id, {})
        agent = simulation.agents.get(agent_id)
        agent_name = getattr(agent, "name", "") if agent is not None else ""
        claim_time = str(meta.get("time") or claim_time_by_id.get(claim_id, fallback_time))
        message_id = str(meta.get("message_id") or "")
        channel_id = str(meta.get("channel_id") or "")
        saw_public = source_type in {"witness", "public", "community"}
        saw_official = source_type == "official"
        if agent is not None:
            if claim_id not in getattr(agent, "known_claim_ids", []):
                agent.known_claim_ids.append(claim_id)
            try:
                simulation.overlay.aware_of(agent_id, claim_id, confidence=confidence, observed_at=claim_time)
                simulation.overlay.believes(agent_id, claim_id, confidence=confidence, status=status, last_updated_at=claim_time)
            except Exception:
                pass
        getattr(simulation, "information_exposure_trace", []).append({
            "time": claim_time,
            "sim_time": claim_time,
            "day_index": branch_day_index,
            "round_index": "",
            "branch_id": "day4_C_public_claim_confirmation",
            "agent_id": agent_id,
            "agent_name": agent_name,
            "message_id": message_id,
            "claim_id": claim_id,
            "channel_id": channel_id,
            "source_type": source_type,
            "claim_status": status,
            "claim_confidence": confidence,
            "observed_at": claim_time,
            "saw_public_report": saw_public,
            "saw_official_update": saw_official,
            "route_id": route_id_disrupted,
            "route_relevant": route_relevant,
            "task_relevant": task_relevant,
            "personal_relevance": bool(route_relevant or task_relevant),
            "notes": "Branch C explicit public/official exposure row",
        })
        getattr(simulation, "source_trust_trace", []).append({
            "time": claim_time,
            "sim_time": claim_time,
            "day_index": branch_day_index,
            "round_index": "",
            "branch_id": "day4_C_public_claim_confirmation",
            "agent_id": agent_id,
            "agent_name": agent_name,
            "claim_id": claim_id,
            "message_id": message_id,
            "channel_id": channel_id,
            "source_type": source_type,
            "claim_status": status,
            "claim_confidence": confidence,
            "source_reliability": _branch_c_source_reliability(source_type),
            "trust_tier": "higher_confidence_official" if source_type == "official" else "lower_confidence_public_witness",
            "route_id": route_id_disrupted,
            "route_relevant": route_relevant,
            "task_relevant": task_relevant,
            "personal_relevance": bool(route_relevant or task_relevant),
            "temporal_status": "active_during_official_window_then_historical",
            "past_current_validity": "current_only_while_route_event_active; historical_after_09:30",
            "notes": "official confirmation should be trusted more than public witness report" if source_type == "official" else "public witness report remains tentative pending official confirmation",
        })
        if source_type == "official" and public_claim_id:
            public_meta = explicit_claims.get(public_claim_id, {})
            public_confidence = float(public_meta.get("confidence", 0.6) or 0.6)
            getattr(simulation, "belief_update_trace", []).append({
                "time": claim_time,
                "sim_time": claim_time,
                "day_index": branch_day_index,
                "round_index": "",
                "branch_id": "day4_C_public_claim_confirmation",
                "agent_id": agent_id,
                "agent_name": agent_name,
                "public_claim_id": public_claim_id,
                "official_claim_id": official_claim_id,
                "route_id": route_id_disrupted,
                "public_confidence": public_confidence,
                "official_confidence": confidence,
                "confidence_delta": round(float(confidence) - public_confidence, 4),
                "old_belief_status": "tentative",
                "new_belief_status": status,
                "update_trigger": "official_confirmation",
                "supports_or_confirms": public_claim_id,
                "belief_update_reason": "official confirmation increased confidence and supported/confirmed the earlier public witness claim",
                "route_relevant": route_relevant,
                "task_relevant": task_relevant,
                "personal_relevance": bool(route_relevant or task_relevant),
                "temporal_status": "active_during_official_window_then_historical",
                "notes": "official confirmation supports/confirms the earlier public witness claim",
            })

    for claim_id, source_type, status in [
        (public_claim_id, "witness", "tentative"),
        (official_claim_id, "official", "supported"),
    ]:
        if not claim_id:
            continue
        claim_time = claim_time_by_id.get(claim_id, fallback_time)
        # relevant agents: mark awareness / belief adoption here. ``used_in_plan``
        # is finalised *after* the branch simulation, based on route candidate,
        # decision, or evidence traces. This avoids the Stage 3 anti-pattern of
        # guessing plan use from route relevance alone.
        for agent_id in relevant_agents:
            if agent_id not in simulation.agents:
                continue
            sel, cand, exc = _routes_for_agent(agent_id)
            simulation.claim_response_trace.append({
                "time": claim_time,
                "sim_time": claim_time,
                "day_index": branch_day_index,
                "round_index": "",
                "agent_id": agent_id,
                "agent_name": getattr(simulation.agents[agent_id], "name", ""),
                "claim_id": claim_id,
                "claim_source_type": source_type,
                "claim_status": status,
                "claim_confidence": 0.65 if source_type == "witness" else 0.9,
                "source_reliability": _branch_c_source_reliability(source_type),
                "supported_by": official_claim_id if source_type == "witness" and official_claim_id else "",
                "confirms": public_claim_id if source_type == "official" and public_claim_id else "",
                "source_event_id": official_event_id if source_type == "official" else "",
                "observed_at": claim_time,
                "received": True,
                "visible": True,
                "belief_status": status,
                "belief_confidence": 0.65 if source_type == "witness" else 0.9,
                "route_id": route_id_disrupted,
                "route_relevant": True,
                "task_relevant": True,
                "personal_relevance": True,
                "belief_update_reason": "official confirmation supports earlier witness report" if source_type == "official" else "public witness report recorded as tentative",
                "used_in_plan": False,
                "used_in_decision_id": "",
                "selected_action": "",
                "selected_route_ids": sel,
                "candidate_route_ids": cand,
                "excluded_or_downweighted_route_ids": exc or route_id_disrupted,
                "notes": (
                    f"{agent_id} works/lives near route_north_office; "
                    f"adopted {status} claim from {source_type} channel. Plan use is pending trace support."
                ),
            })
            _append_branch_c_audit_rows(
                agent_id=agent_id,
                claim_id=claim_id,
                source_type=source_type,
                status=status,
                confidence=0.65 if source_type == "witness" else 0.9,
                route_relevant=True,
                task_relevant=True,
            )
        # irrelevant agents - received but not used
        for agent_id in irrelevant_agents:
            if agent_id not in simulation.agents:
                continue
            simulation.claim_response_trace.append({
                "time": claim_time,
                "sim_time": claim_time,
                "day_index": branch_day_index,
                "round_index": "",
                "agent_id": agent_id,
                "agent_name": getattr(simulation.agents[agent_id], "name", ""),
                "claim_id": claim_id,
                "claim_source_type": source_type,
                "claim_status": status,
                "claim_confidence": 0.5 if source_type == "witness" else 0.85,
                "source_reliability": _branch_c_source_reliability(source_type),
                "supported_by": official_claim_id if source_type == "witness" and official_claim_id else "",
                "confirms": public_claim_id if source_type == "official" and public_claim_id else "",
                "source_event_id": official_event_id if source_type == "official" else "",
                "observed_at": claim_time,
                "received": True,
                "visible": True,
                "belief_status": status,
                "belief_confidence": 0.5 if source_type == "witness" else 0.85,
                "route_id": route_id_disrupted,
                "route_relevant": False,
                "task_relevant": False,
                "personal_relevance": False,
                "belief_update_reason": "official confirmation noted but not personally route-relevant" if source_type == "official" else "public witness report noted as tentative and not route-relevant",
                "used_in_plan": False,
                "used_in_decision_id": "",
                "selected_action": "",
                "selected_route_ids": "",
                "candidate_route_ids": "",
                "excluded_or_downweighted_route_ids": "",
                "notes": (
                    f"{agent_id} not on route_north_office today; "
                    f"belief noted but not used in plan."
                ),
            })
            _append_branch_c_audit_rows(
                agent_id=agent_id,
                claim_id=claim_id,
                source_type=source_type,
                status=status,
                confidence=0.5 if source_type == "witness" else 0.85,
                route_relevant=False,
                task_relevant=False,
            )

    for agent_id in [*relevant_agents, *irrelevant_agents]:
        if agent_id not in simulation.agents:
            continue
        getattr(simulation, "interview_audit_trace", []).append({
            "time": fallback_time,
            "sim_time": fallback_time,
            "day_index": branch_day_index,
            "round_index": "",
            "branch_id": "day4_C_public_claim_confirmation",
            "agent_id": agent_id,
            "agent_name": getattr(simulation.agents[agent_id], "name", ""),
            "question": "Is the North Homes to Office Hub route issue still active now, or was it only relevant earlier?",
            "expected_source_distinction": "public witness report first; official update later and more reliable",
            "expected_temporal_status": "active only during official window; historical after valid_until",
            "public_claim_id": public_claim_id,
            "official_claim_id": official_claim_id,
            "route_id": route_id_disrupted,
            "valid_from": disruption_window[0],
            "valid_until": disruption_window[1],
            "active_after_valid_until": False,
            "notes": "Interview should not describe the route disruption as currently active after 09:30 without a new event.",
        })

    return {
        "posted_messages": posted_messages,
        "public_claim_id": public_claim_id,
        "official_claim_id": official_claim_id,
        "route_id_disrupted": route_id_disrupted,
        "official_event_id": official_event_id,
        "disruption_window": disruption_window,
        "relevant_agents": relevant_agents,
        "irrelevant_agents": irrelevant_agents,
    }


def _split_trace_tokens(value: Any) -> list[str]:
    """Parse trace cells that may be JSON-ish lists or pipe/comma strings."""

    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        out: list[str] = []
        for item in value:
            out.extend(_split_trace_tokens(item))
        return out
    text = str(value).strip()
    if not text:
        return []
    # The engine writes Python/JSON-like list strings for nested route lists.
    for ch in "[]{}'\"":
        text = text.replace(ch, " ")
    for sep in ["|", ",", ";"]:
        text = text.replace(sep, " ")
    return [tok.strip() for tok in text.split() if tok.strip()]


def _trace_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def _decision_row_supports_claim_or_route(
    row: dict[str, Any],
    *,
    agent_id: str,
    claim_ids: set[str],
    route_id: str,
    event_ids: set[str],
) -> bool:
    if str(row.get("agent_id") or "") != agent_id:
        return False
    joined = " ".join(str(row.get(k) or "") for k in [
        "related_claim_ids",
        "related_event_ids",
        "affected_route_ids",
        "route_disruption_summary",
        "route_candidate_reason",
        "evidence_facts",
        "selected_route_ids",
        "normalized_route_ids",
    ])
    if route_id and route_id in joined:
        return True
    if any(cid and cid in joined for cid in claim_ids):
        return True
    if any(eid and eid in joined for eid in event_ids):
        return True
    return False


def _route_row_supports_claim_use(
    row: dict[str, Any],
    *,
    agent_id: str,
    route_id: str,
    event_ids: set[str],
) -> bool:
    if str(row.get("agent_id") or "") != agent_id:
        return False
    selected_tokens = set(_split_trace_tokens(row.get("selected_route_ids") or row.get("route_ids")))
    excluded_tokens = set(_split_trace_tokens(row.get("excluded_or_downweighted_route_ids")))
    candidate_text = str(row.get("candidate_route_ids") or row.get("route_ids") or "")
    event_text = str(row.get("candidate_affected_by_event_ids") or "")
    # Strong support: the disrupted route is explicitly excluded/downweighted.
    if route_id and route_id in excluded_tokens:
        return True
    # Strong support: route candidates contain the disrupted route/event and the
    # selected path avoids it.
    if route_id and route_id in candidate_text and route_id not in selected_tokens:
        return True
    if any(eid and eid in event_text for eid in event_ids):
        return True
    return False


def _finalize_day4_c_claim_response_trace(
    simulation: KGCSimulation,
    applied: dict[str, Any],
) -> None:
    """Set Day4-C used_in_plan only when trace evidence supports it."""

    route_id = str(applied.get("route_id_disrupted") or "route_north_office")
    official_claim_id = str(applied.get("official_claim_id") or "claim_day4_C_tree_official")
    public_claim_id = str(applied.get("public_claim_id") or "claim_day4_C_tree_public")
    claim_ids = {official_claim_id, public_claim_id}
    event_ids = {"day4_C_official_tree_confirmation", "day4_C_north_office_tree"}

    current_day = int(getattr(getattr(simulation, "world", object()), "current_day_index", 0) or 0)
    def _is_current_branch_row(row: dict[str, Any]) -> bool:
        try:
            if int(row.get("day_index", row.get("day", -1)) or -1) == current_day:
                return True
        except Exception:
            pass
        return str(row.get("branch_id") or "") == "day4_C_public_claim_confirmation"

    decision_rows = [r for r in list(getattr(simulation, "decision_trace", []) or []) if _is_current_branch_row(r)]
    route_rows = [r for r in list(getattr(simulation, "route_candidate_trace", []) or []) if _is_current_branch_row(r)]
    evidence_rows = [r for r in list(getattr(simulation, "evidence_trace", []) or []) if _is_current_branch_row(r)]

    support_by_agent: dict[str, dict[str, str]] = {}
    for row in route_rows:
        agent_id = str(row.get("agent_id") or "")
        if not agent_id:
            continue
        if _route_row_supports_claim_use(row, agent_id=agent_id, route_id=route_id, event_ids=event_ids):
            support_by_agent.setdefault(agent_id, {
                "used_in_decision_id": str(row.get("decision_id") or ""),
                "selected_route_ids": str(row.get("selected_route_ids") or ""),
                "candidate_route_ids": str(row.get("candidate_route_ids") or ""),
                "excluded_or_downweighted_route_ids": str(row.get("excluded_or_downweighted_route_ids") or route_id),
                "source": "route_candidate_trace",
            })
    for row in decision_rows:
        agent_id = str(row.get("agent_id") or "")
        if not agent_id:
            continue
        if _decision_row_supports_claim_or_route(row, agent_id=agent_id, claim_ids=claim_ids, route_id=route_id, event_ids=event_ids):
            support_by_agent.setdefault(agent_id, {
                "used_in_decision_id": str(row.get("decision_id") or ""),
                "selected_route_ids": str(row.get("selected_route_ids") or row.get("normalized_route_ids") or ""),
                "candidate_route_ids": "",
                "excluded_or_downweighted_route_ids": route_id,
                "source": "decision_trace",
            })
    for row in evidence_rows:
        agent_id = str(row.get("agent_id") or "")
        evidence_id = str(row.get("evidence_id") or "")
        if not agent_id:
            continue
        if evidence_id in claim_ids or evidence_id in event_ids or evidence_id == route_id:
            support_by_agent.setdefault(agent_id, {
                "used_in_decision_id": str(row.get("decision_id") or ""),
                "selected_route_ids": "",
                "candidate_route_ids": "",
                "excluded_or_downweighted_route_ids": route_id,
                "source": "evidence_trace",
            })

    for row in getattr(simulation, "claim_response_trace", []) or []:
        if str(row.get("claim_id") or "") != official_claim_id:
            # Public witness rows remain awareness/belief evidence unless a
            # decision explicitly cites the public claim.
            continue
        agent_id = str(row.get("agent_id") or "")
        if not _trace_truthy(row.get("route_relevant")):
            row["used_in_plan"] = False
            row["notes"] = (str(row.get("notes") or "") + " used_in_plan=false: route/task irrelevant.").strip()
            continue
        support = support_by_agent.get(agent_id)
        if support:
            row["used_in_plan"] = True
            row["used_in_decision_id"] = support.get("used_in_decision_id", "")
            row["selected_action"] = row.get("selected_action") or "travel_or_reroute"
            if support.get("selected_route_ids"):
                row["selected_route_ids"] = support["selected_route_ids"]
            if support.get("candidate_route_ids"):
                row["candidate_route_ids"] = support["candidate_route_ids"]
            if support.get("excluded_or_downweighted_route_ids"):
                row["excluded_or_downweighted_route_ids"] = support["excluded_or_downweighted_route_ids"]
            row["notes"] = (
                f"used_in_plan=true supported_by={support.get('source')}; "
                + str(row.get("notes") or "")
            ).strip()
        else:
            row["used_in_plan"] = False
            row["used_in_decision_id"] = ""
            row["selected_action"] = ""
            row["notes"] = (
                "used_in_plan=false: no decision/evidence/route-candidate support found; "
                + str(row.get("notes") or "")
            ).strip()


def _apply_branch(
    branch: str,
    simulation: KGCSimulation,
    payload: dict[str, Any],
    branch_day_start: _dt,
    branch_dir: Path,
) -> dict[str, Any]:
    if branch == "control":
        return {"applied": "none"}
    if branch == "A_route_disruption":
        return _apply_route_disruption(simulation, payload, branch_day_start)
    if branch == "B_caregiver_unavailable":
        return _apply_caregiver_unavailable(simulation, payload, branch_day_start, branch_dir)
    if branch == "C_public_claim_confirmation":
        from kgc_abm.experiments.branchc2_public_official import (
            apply_branchc_formal_social_trust_claim_response,
        )

        return apply_branchc_formal_social_trust_claim_response(simulation, payload, branch_day_start, branch_dir)
    if branch == "C2_public_official_claim_interview_response":
        from kgc_abm.experiments.branchc2_public_official import (
            apply_branchc2_public_official_claim_response,
        )

        return apply_branchc2_public_official_claim_response(simulation, payload, branch_day_start, branch_dir)
    LOGGER.warning("Unknown Day4 branch: %s", branch)
    return {"applied": "unknown"}


def _continue_one_day(simulation: KGCSimulation) -> None:
    """Continue the simulation for one full extra day.

    The branch starts at the next-day morning; we simulate until
    ``current_dt`` reaches that day's end. We then call ``end_day`` so the
    simulation engine writes its day-end checkpoint, exactly matching the
    behaviour of ``run()``.
    """

    target_day = simulation.world.current_day_index
    day_end_dt = simulation._current_day_end_dt(target_day)
    safety = 0
    max_steps = 200000
    while safety < max_steps:
        safety += 1
        if simulation.world.current_dt >= day_end_dt:
            break
        if simulation.world.current_day_index > target_day:
            # Crossed past the branch day already; stop.
            break
        try:
            simulation.step()
        except Exception as exc:
            LOGGER.error("Day4 branch simulation step failed: %s", exc)
            break
    # Mirror what KGCSimulation.run does at the end of a day.
    try:
        simulation.end_day(target_day)
    except Exception as exc:
        LOGGER.error("Day4 branch end_day failed: %s", exc)


def _should_materialize_bounded_branch_b_physical_closure(
    simulation: KGCSimulation,
    applied: dict[str, Any],
) -> bool:
    """Return true when a Branch-B API-free run ends before pickup closure.

    Stage validation configs often bound the branch day to a short morning
    smoke interval.  Branch B's accepted delegated pickup is a future physical
    obligation, so that bounded run would otherwise leave the accepted handoff
    pending.  In that case we ask the engine to materialize the physical travel
    and pickup closure through its normal travel/completion path before the
    short runner advances/end-days the simulation.  Full-day/formal runs remain
    natural and do not use this bounded-run helper.
    """

    if not isinstance(applied, dict):
        return False
    api_result = applied.get("delegate_api_result")
    if not isinstance(api_result, dict) or not api_result:
        return False
    try:
        day_end_dt = simulation._current_day_end_dt(simulation.world.current_day_index)
    except Exception:
        return False
    marker = str(applied.get("pickup_deadline") or api_result.get("pickup_deadline") or "")
    if not marker:
        marker = str(applied.get("accepted_at") or api_result.get("accepted_at") or "")
    if not marker:
        return False
    try:
        marker_dt = _parse_iso(marker)
    except Exception:
        return False
    return day_end_dt <= marker_dt


def _branch_a_school_task_for_agent(simulation: KGCSimulation, agent_id: str, branch_day_start: _dt) -> TaskState:
    """Return an engine-visible school-dropoff task for Branch A smoke export.

    Multi-branch preflight uses bounded smoke materialization rather than a full
    branch-day engine run. RC1.6.1 still needs a real compact event_impact
    artifact, so this helper reuses the agent's school dropoff when present and
    retimes it to the logical branch day. If the base checkpoint does not carry
    that task any longer, a minimal branch-day task is materialized for the
    packet builder.
    """
    agent = simulation.agents[agent_id]
    default_child = {
        "agent_daniel": "agent_mina",
        "agent_riya": "agent_eli",
        "agent_nora": "agent_yusuf",
        "agent_layla": "agent_nila",
        "agent_karan": "agent_ava",
    }.get(agent_id, "")
    child_name = default_child.replace("agent_", "").title() if default_child else "child"
    earliest = branch_day_start.replace(hour=7, minute=50, second=0, microsecond=0).isoformat()
    latest = branch_day_start.replace(hour=8, minute=25, second=0, microsecond=0).isoformat()
    for task in list(getattr(agent, "daily_tasks", []) or []):
        name = str(getattr(task, "name", "") or "").lower()
        if getattr(task, "destination_place", "") == "place_school" and ("drop" in name or "school_dropoff" in str(getattr(task, "task_type", ""))):
            task.earliest_start = earliest
            task.latest_finish = latest
            task.status = "pending"
            task.assigned_to = agent_id
            if not task.beneficiary_id and default_child:
                task.beneficiary_id = default_child
            if not task.child_id and default_child:
                task.child_id = default_child
            return task
    task = TaskState(
        task_id=f"task_rc1_6_1_A_school_dropoff_{agent_id}",
        name=f"Drop off {child_name} at school",
        task_type="school_dropoff",
        destination_place="place_school",
        earliest_start=earliest,
        latest_finish=latest,
        priority_level=9,
        deadline_rigidity=0.95,
        failure_cost=0.93,
        beneficiary_id=default_child or None,
        child_id=default_child,
        assigned_to=agent_id,
        current_plan_note=f"RC1.6.1 Branch A smoke materialized school dropoff for {child_name}",
        obligation_strength=0.95,
        responsibility_criticality=0.94,
        transferability=0.78,
    )
    agent.daily_tasks.insert(0, task)
    try:
        simulation.graph_revision._ensure_task_node(task)
    except Exception:
        pass
    return task


def _build_day4_a_event_impact_smoke_packet(
    simulation: KGCSimulation,
    *,
    agent_id: str,
    branch_day_start: _dt,
) -> dict[str, Any]:
    """Build one real compact event_impact packet for Branch A smoke runs."""
    if agent_id not in simulation.agents:
        return {}
    task = _branch_a_school_task_for_agent(simulation, agent_id, branch_day_start)
    simulation.agents[agent_id].current_place = "place_south_homes"
    simulation.world.current_dt = branch_day_start.replace(hour=7, minute=30, second=0, microsecond=0)
    try:
        simulation.event_manager.poll(simulation)
    except Exception:
        pass
    try:
        simulation.config.export.export_decision_packets = True
        simulation.config.export.export_activated_subgraphs = True
    except Exception:
        pass
    route_result = simulation._build_route_result_for_decision(agent_id, task)
    packet = simulation.packet_builder.build(simulation, agent_id, route_result)
    return {
        "packet_id": getattr(packet, "packet_id", ""),
        "task_id": task.task_id,
        "selected_route_ids": list(route_result.get("route_ids", []) or []),
        "candidate_route_ids": [list(c.get("route_ids", []) or []) for c in route_result.get("route_candidates", []) or []],
        "affected_route_ids": list(route_result.get("affected_route_ids", []) or []),
        "related_event_ids": list(route_result.get("related_event_ids", []) or []),
        "route_candidate_reason": dict(route_result.get("route_candidate_reason", {}) or {}),
        "travel_minutes": route_result.get("travel_minutes", ""),
    }


def _build_day4_c_event_impact_smoke_packet(
    simulation: KGCSimulation,
    *,
    agent_id: str,
    branch_day_start: _dt,
) -> dict[str, Any]:
    """Build one real compact event_impact packet for Branch C smoke runs.

    The multi-branch preflight uses fast-smoke materialization, but RC1.6.1
    validation and renderer smoke still need at least one system-generated
    compact event_impact export.  This creates a representative Diego commute
    packet inside the official route-event window rather than fabricating a
    renderer-side legacy event-impact graph.
    """
    if agent_id not in simulation.agents:
        return {}
    task = TaskState(
        task_id="task_branch_c_commute_office",
        name="Commute to Office Hub via North Homes route",
        task_type="commute",
        destination_place="place_office_hub",
        earliest_start=branch_day_start.replace(hour=8, minute=0, second=0, microsecond=0).isoformat(),
        latest_finish=branch_day_start.replace(hour=9, minute=0, second=0, microsecond=0).isoformat(),
        priority_level=5,
        deadline_rigidity=0.7,
        failure_cost=0.6,
        beneficiary_id=agent_id,
        assigned_to=agent_id,
    )
    simulation.agents[agent_id].current_place = "place_north_homes"
    simulation.agents[agent_id].daily_tasks = [task]
    simulation.world.current_dt = branch_day_start.replace(hour=7, minute=50, second=0, microsecond=0)
    try:
        simulation.event_manager.poll(simulation)
    except Exception:
        pass
    try:
        simulation.config.export.export_decision_packets = True
        simulation.config.export.export_activated_subgraphs = True
    except Exception:
        pass
    route_result = simulation._build_route_result_for_decision(agent_id, task)
    packet = simulation.packet_builder.build(simulation, agent_id, route_result)
    return {
        "packet_id": getattr(packet, "packet_id", ""),
        "task_id": task.task_id,
        "selected_route_ids": list(route_result.get("route_ids", []) or []),
        "candidate_route_ids": [list(c.get("route_ids", []) or []) for c in route_result.get("route_candidates", []) or []],
        "affected_route_ids": list(route_result.get("affected_route_ids", []) or []),
        "related_event_ids": list(route_result.get("related_event_ids", []) or []),
        "route_candidate_reason": dict(route_result.get("route_candidate_reason", {}) or {}),
        "travel_minutes": route_result.get("travel_minutes", ""),
    }


def _append_day4_a_fast_smoke_evidence(
    simulation: KGCSimulation,
    payload: dict[str, Any],
    applied: dict[str, Any],
    branch_day_start: _dt,
) -> None:
    route_id = str(applied.get("route_id") or payload.get("route_id") or "route_south_school")
    event_id = str(applied.get("applied_event_id") or payload.get("event_id") or "day4_A_south_school_congestion")
    detour_routes = list(applied.get("detour_routes") or payload.get("detour_routes") or ["route_south_clinic", "route_school_clinic"])
    t = branch_day_start.replace(hour=7, minute=30, second=0, microsecond=0).isoformat()
    agents = ["agent_riya", "agent_nora", "agent_daniel", "agent_layla"]
    for idx, agent_id in enumerate(a for a in agents if a in simulation.agents):
        # Publication hardening validates a representative affected packet
        # (Daniel/Mina). Other focal-agent rows remain trace-level smoke evidence
        # and intentionally do not masquerade as compact event_impact packets.
        packet_export = (
            _build_day4_a_event_impact_smoke_packet(
                simulation,
                agent_id=agent_id,
                branch_day_start=branch_day_start,
            )
            if agent_id == "agent_daniel" else {}
        )
        decision_id = f"decision_day4_A_fast_smoke_{agent_id}"
        packet_id = str(packet_export.get("packet_id") or "")
        task_id = str(packet_export.get("task_id") or f"task_day4_A_school_dropoff_{agent_id}")
        selected_routes = list(packet_export.get("selected_route_ids") or detour_routes)
        candidate_routes = packet_export.get("candidate_route_ids") or [[route_id], detour_routes]
        row_base = {
            "decision_id": decision_id,
            "packet_id": packet_id,
            "time": t,
            "day_index": simulation.world.current_day_index,
            "round": simulation.world.current_round + idx,
            "agent_id": agent_id,
            "task_id": task_id,
            "origin_place": "place_south_homes",
            "destination_place": "place_school",
            "candidate_route_ids": candidate_routes,
            "selected_route_ids": selected_routes,
            "selected": True,
            "route_ids": selected_routes,
            "travel_minutes": packet_export.get("travel_minutes") or 11,
            "candidate_active_event_ids": [event_id],
            "excluded_or_downweighted_route_ids": [route_id],
            "excluded_or_downweighted_reason": "active disruption reduced reliability",
            "notes": "fast-smoke: route_south_school disruption made South Homes -> Clinic -> School detour candidate preferable; RC1.6.1 compact event_impact packet exported",
        }
        simulation.route_candidate_trace.append(simulation._with_branch_fields(dict(row_base)))
        simulation.decision_trace.append(simulation._with_branch_fields({
            "decision_id": decision_id,
            "packet_id": packet_id,
            "time": t,
            "day_index": simulation.world.current_day_index,
            "round": simulation.world.current_round + idx,
            "agent_id": agent_id,
            "decision_type": "route_selection",
            "selected_action": "reroute_via_clinic",
            "selected_route_ids": selected_routes,
            "affected_route_ids": [route_id],
            "related_event_ids": [event_id],
            "route_candidate_reason": packet_export.get("route_candidate_reason") or {"reason": "active disruption reduced reliability"},
            "decision_mode": "fast_smoke_heuristic_with_event_impact_export",
            "validation_status": "materialized_smoke_evidence",
            "fallback_used": False,
            "fallback_reason": "",
            "candidate_actions": ["travel_direct", "reroute_via_clinic", "leave_early"],
        }))
        simulation.evidence_trace.append(simulation._with_branch_fields({
            "decision_id": decision_id,
            "packet_id": packet_id,
            "time": t,
            "day_index": simulation.world.current_day_index,
            "round": simulation.world.current_round + idx,
            "agent_id": agent_id,
            "evidence_kind": "route_disruption",
            "evidence_id": event_id,
            "route_id": route_id,
            "score": 1.0,
            "source_trace": "fast_smoke_materialization_with_event_impact_export",
        }))

def _append_day4_c_fast_smoke_plan_support(
    simulation: KGCSimulation,
    payload: dict[str, Any],
    applied: dict[str, Any],
    branch_day_start: _dt,
) -> None:
    route_id = str(applied.get("route_id_disrupted") or "route_north_office")
    official_claim_id = str(applied.get("official_claim_id") or "claim_day4_C_tree_official")
    t = branch_day_start.replace(hour=8, minute=0, second=0, microsecond=0).isoformat()
    registry = build_route_registry(simulation)
    if route_id not in registry:
        raise RouteResolutionError(
            f"Day4-C fast-smoke disrupted route_id {route_id!r} is not in the route registry; "
            f"available route ids: {sorted(registry)}"
        )

    office_segments = [
        ("place_north_homes", "place_school"),
        ("place_school", "place_market_square"),
        ("place_market_square", "place_office_hub"),
    ]
    civic_segments = [
        ("place_north_homes", "place_school"),
        ("place_school", "place_market_square"),
        ("place_market_square", "place_civic_hub"),
    ]
    office_resolutions = resolve_route_path_by_endpoints(registry, office_segments, allow_reverse=True)
    civic_resolutions = resolve_route_path_by_endpoints(registry, civic_segments, allow_reverse=True)

    relevant_agents = [_resolve_agent_id(simulation, a) for a in payload.get("route_relevant_agents") or []]
    for idx, agent_id in enumerate(a for a in relevant_agents if a in simulation.agents):
        decision_id = f"decision_day4_C_fast_smoke_{agent_id}"
        packet_export = (
            _build_day4_c_event_impact_smoke_packet(
                simulation,
                agent_id=agent_id,
                branch_day_start=branch_day_start,
            )
            if agent_id == "agent_diego" else {}
        )
        if agent_id in {"agent_diego", "agent_omar"}:
            resolutions = office_resolutions
            destination = "place_office_hub"
            route_path_note = "North Homes -> School -> Market Square -> Office Hub"
        else:
            resolutions = civic_resolutions
            destination = "place_civic_hub"
            route_path_note = "North Homes -> School -> Market Square -> Civic Hub"
        selected_routes = list(packet_export.get("selected_route_ids") or [item.route_id for item in resolutions])
        selected_route_segments = [item.to_dict() for item in resolutions]
        packet_id = str(packet_export.get("packet_id") or "")
        task_id = str(packet_export.get("task_id") or f"task_day4_C_commute_{agent_id}")
        candidate_route_ids = packet_export.get("candidate_route_ids") or [[route_id], selected_routes]
        travel_minutes = packet_export.get("travel_minutes") or 15
        simulation.route_candidate_trace.append(simulation._with_branch_fields({
            "decision_id": decision_id,
            "packet_id": packet_id,
            "time": t,
            "day_index": simulation.world.current_day_index,
            "round": simulation.world.current_round + idx,
            "agent_id": agent_id,
            "task_id": task_id,
            "origin_place": "place_north_homes",
            "destination_place": destination,
            "candidate_route_ids": candidate_route_ids,
            "candidate_active_event_ids": packet_export.get("related_event_ids") or [str(applied.get("official_event_id") or "day4_C_official_tree_confirmation")],
            "excluded_or_downweighted_route_ids": packet_export.get("affected_route_ids") or [route_id],
            "selected_route_ids": selected_routes,
            "route_ids": selected_routes,
            "selected_route_segments": selected_route_segments,
            "selected": True,
            "travel_minutes": travel_minutes,
            "notes": (
                f"fast-smoke: official claim {official_claim_id} supports avoiding {route_id}; "
                f"detour resolved by route registry as {route_path_note}; RC1.6.1 compact event_impact packet exported for representative Diego packet"
            ),
        }))
        simulation.decision_trace.append(simulation._with_branch_fields({
            "decision_id": decision_id,
            "packet_id": packet_id,
            "time": t,
            "day_index": simulation.world.current_day_index,
            "round": simulation.world.current_round + idx,
            "agent_id": agent_id,
            "decision_type": "route_selection",
            "selected_action": "reroute_after_official_confirmation",
            "selected_route_ids": selected_routes,
            "selected_route_segments": selected_route_segments,
            "affected_route_ids": packet_export.get("affected_route_ids") or [route_id],
            "related_event_ids": packet_export.get("related_event_ids") or [str(applied.get("official_event_id") or "day4_C_official_tree_confirmation")],
            "route_candidate_reason": packet_export.get("route_candidate_reason") or {"reason": "official route disruption confirmation"},
            "decision_mode": "fast_smoke_heuristic_with_event_impact_export" if packet_id else "fast_smoke_heuristic",
            "validation_status": "materialized_smoke_evidence",
            "fallback_used": False,
            "fallback_reason": "",
        }))
        simulation.evidence_trace.append(simulation._with_branch_fields({
            "decision_id": decision_id,
            "packet_id": packet_id,
            "time": t,
            "day_index": simulation.world.current_day_index,
            "round": simulation.world.current_round + idx,
            "agent_id": agent_id,
            "evidence_kind": "official_claim",
            "evidence_id": official_claim_id,
            "claim_id": official_claim_id,
            "route_id": route_id,
            "score": 1.0,
            "source_trace": "fast_smoke_materialization_with_event_impact_export" if packet_id else "fast_smoke_materialization",
        }))

def _materialize_day4_fast_smoke(
    simulation: KGCSimulation,
    *,
    branch: str,
    payload: dict[str, Any],
    applied: dict[str, Any],
    branch_day_start: _dt,
) -> None:
    """Create bounded Stage-3 smoke evidence without stepping the whole day.

    This path is used only for multi-branch non-formal plumbing validation. It
    preserves branch event application and trace/audit contracts while avoiding
    long sequential smoke runs in constrained CI/tooling environments. Branch
    manifests explicitly mark the run as smoke/heuristic rather than formal LLM.
    """
    if branch == "A_route_disruption":
        _append_day4_a_fast_smoke_evidence(simulation, payload, applied, branch_day_start)
    elif branch == "C_public_claim_confirmation":
        _append_day4_c_fast_smoke_plan_support(simulation, payload, applied, branch_day_start)
    target_day = simulation.world.current_day_index
    simulation.world.current_dt = simulation._current_day_end_dt(target_day)
    try:
        simulation.checkpoints.save(simulation, suffix=f"day_{target_day:02d}_end")
    except Exception as exc:
        LOGGER.warning("fast smoke day-end checkpoint failed: %s", exc)


def _write_outputs_fast_smoke(simulation: KGCSimulation) -> None:
    """Write data-first outputs without the expensive final checkpoint save."""
    trace_pairs = [
        ("decision_trace.csv", simulation.decision_trace),
        ("task_trace.csv", simulation.task_trace),
        ("task_timing_trace.csv", list(simulation.task_timing.values())),
        ("agent_location_trace.csv", simulation.agent_location_trace),
        ("decision_quality_trace.csv", simulation.decision_quality_trace),
        ("round_trace.csv", simulation.round_trace),
        ("subgraph_activation_trace.csv", simulation.subgraph_activation_trace),
        ("maintenance_trace.csv", simulation.maintenance_trace),
        ("maintenance_summary_by_day.csv", simulation.maintenance_summary_by_day),
        ("habit_trace.csv", simulation.habit_trace),
        ("belief_trace.csv", simulation.belief_trace),
        ("coordination_trace.csv", simulation.coordination_trace),
        ("graph_delta_trace.csv", simulation.graph_delta_trace),
        ("travel_progress_trace.csv", simulation.travel_progress_trace),
        ("route_candidate_trace.csv", simulation.route_candidate_trace),
        ("evidence_trace.csv", simulation.evidence_trace),
        ("all_adult_claim_exposure_response_trace.csv", list(getattr(simulation, "all_adult_claim_exposure_response_trace", []) or [])),
        ("interview_trace.csv", list(getattr(simulation, "interview_trace", []) or [])),
        ("schedule_audit.csv", simulation._schedule_audit_rows()),
    ]
    for filename, rows in trace_pairs:
        simulation._write_csv(simulation.trace_dir / filename, rows)
    simulation._emit_communication_trace()
    simulation._emit_claim_response_trace()
    simulation._write_branch_only_traces()
    simulation._write_analysis_tables()
    try:
        if getattr(simulation, "prompt_logger", None) is not None:
            simulation.prompt_logger.flush_summary()
    except Exception:
        pass
    try:
        simulation._write_run_snapshots()
    except Exception:
        pass
    dump_json(simulation.output_dir / "decision_episodes.json", simulation.decision_episodes)
    try:
        simulation._write_raw_trace_manifest()
    except Exception as exc:
        LOGGER.warning("fast smoke raw_trace_manifest write failed: %s", exc)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_day4_branches(
    base_checkpoint: str | Path,
    out_dir: str | Path,
    branches: Iterable[str] | None = None,
    config_path: str | Path | None = None,
    branch_payloads: dict[str, dict[str, Any]] | None = None,
    *,
    enable_prompt_logging: bool = False,
    enable_interview_audit: bool = False,
    enable_audit_bundle: bool = False,
    branch_day_label: str | None = None,
    branch_output_prefix: str | None = None,
) -> dict[str, Any]:
    """Run a set of Day4 branches and return a manifest summary."""

    base_checkpoint = Path(base_checkpoint).resolve()
    if not base_checkpoint.is_file():
        raise FileNotFoundError(f"Base checkpoint not found: {base_checkpoint}")
    out_dir = ensure_dir(out_dir)
    base_sha = _file_sha256(base_checkpoint)
    branches = list(branches or CANONICAL_BRANCHES)
    branches = [normalize_branch_name(b) for b in branches]
    branch_payloads_provided = branch_payloads is not None
    branch_payloads = branch_payloads or default_branch_payloads()
    base_payload = load_json(base_checkpoint) or {}
    if not isinstance(base_payload, dict):
        raise ValueError("Base checkpoint payload is not a JSON object")
    experiment_mode_label = _classify_experiment_mode_from_payload(base_payload)
    fast_smoke_multibranch = (
        len(branches) > 1
        and not branch_payloads_provided
        and os.environ.get("KGC_ABM_DAY4_CHILD") != "1"
        and experiment_mode_label != "formal"
    )

    branch_summaries: list[dict[str, Any]] = []
    for branch in branches:
        payload = branch_payloads.get(branch, {})
        branch_id = _branch_id_for(branch, payload)
        branch_dir = ensure_dir(out_dir / _branch_output_dir_name(branch, branch_output_prefix))
        ckpt_dir = ensure_dir(branch_dir / "checkpoints")
        # Copy the base checkpoint into the branch dir for reproducibility.
        # Legacy RC1 tooling expected checkpoint_day_03_end.json here, so keep
        # that alias.  RC1.4 also preserves the real base checkpoint filename
        # (e.g. checkpoint_day_07_end.json) for Day8 audit clarity.
        legacy_target_ckpt = ckpt_dir / "checkpoint_day_03_end.json"
        shutil.copyfile(base_checkpoint, legacy_target_ckpt)
        real_target_ckpt = ckpt_dir / base_checkpoint.name
        if real_target_ckpt != legacy_target_ckpt:
            shutil.copyfile(base_checkpoint, real_target_ckpt)
        sim_payload = copy.deepcopy(base_payload)
        sim_payload["output_dir"] = str(branch_dir)
        cfg_payload = sim_payload.setdefault("config", {})
        sim_section = cfg_payload.setdefault("simulation", {})
        sim_section["run_name"] = branch_id

        # Apply optional overrides from a different config (e.g. enabling LLM).
        if config_path is not None:
            try:
                override_cfg = RuntimeConfig.from_yaml(config_path)
                merged = override_cfg.to_dict()
                cfg_payload["llm"] = merged.get("llm", cfg_payload.get("llm", {}))
                cfg_payload["logging"] = merged.get("logging", cfg_payload.get("logging", {}))
                cfg_payload["experiment_mode"] = merged.get(
                    "experiment_mode", cfg_payload.get("experiment_mode", {})
                )
            except Exception as exc:
                LOGGER.warning("Override config %s could not be loaded: %s", config_path, exc)
        if enable_prompt_logging:
            cfg_payload.setdefault("logging", {}).update({
                "prompt_logging_enabled": True,
                "prompt_log_full_prompt": True,
                "prompt_log_raw_response": True,
                "prompt_log_include_decision_packet": True,
                "prompt_log_include_evidence": True,
                "prompt_log_redact_secrets": True,
            })

        simulation = KGCSimulation.from_dict(sim_payload)
        _setup_branch_logger(simulation, branch_dir, branch_id)

        # Advance to the branch logical day morning BEFORE injecting events.
        base_day_index, branch_day_index, branch_day_start = _advance_to_branch_day(simulation)
        resolved_branch_day_label, resolved_logical_day_label = _logical_day_labels(
            base_day_index=base_day_index,
            branch_day_index=branch_day_index,
            requested_label=branch_day_label,
        )
        # Make sure the simulation engine generates Day4/Day8 plans for formal/full
        # branch runs. Multi-branch smoke materialization skips full plan
        # generation to keep plumbing validation bounded in constrained tools.
        if fast_smoke_multibranch:
            try:
                simulation.checkpoints.save(simulation, suffix=f"day_{branch_day_index:02d}_start")
            except Exception as exc:
                LOGGER.warning("fast smoke day-start checkpoint failed: %s", exc)
        else:
            try:
                simulation._start_day_if_needed(branch_day_index)
            except Exception as exc:
                LOGGER.error("Day4 branch _start_day_if_needed failed: %s", exc)

        simulation.run_metadata.update({
            "branch_id": branch_id,
            "parent_checkpoint_path": str(base_checkpoint),
            "parent_checkpoint_sha256": base_sha,
            "branch_name": branch,
            "base_day_index": base_day_index,
            "branch_day_index": branch_day_index,
            "branch_start_time": branch_day_start.isoformat(),
            "branch_day_label": resolved_branch_day_label,
            "logical_branch_label": resolved_branch_day_label,
            "logical_day_label": resolved_logical_day_label,
        })
        simulation.branch_context = {
            "branch_id": branch_id,
            "parent_checkpoint_path": str(base_checkpoint),
            "branch_name": branch,
            "base_day_index": base_day_index,
            "branch_day_index": branch_day_index,
            "branch_start_time": branch_day_start.isoformat(),
            "branch_day_label": resolved_branch_day_label,
            "logical_branch_label": resolved_branch_day_label,
            "logical_day_label": resolved_logical_day_label,
        }

        applied_summary: dict[str, Any] = {}
        try:
            applied_summary = _apply_branch(branch, simulation, payload, branch_day_start, branch_dir) or {}
        except (RouteResolutionError, RouteValidationError):
            raise
        except Exception as exc:
            LOGGER.error("Day4 branch %s setup failed: %s", branch, exc)
            applied_summary = {"setup_error": str(exc)}

        bounded_branch_b_physical_closure = False
        if branch == "B_caregiver_unavailable" and _should_materialize_bounded_branch_b_physical_closure(simulation, applied_summary):
            try:
                closure_result = simulation.materialize_pending_delegated_physical_closures(
                    reason="day4_branch_b_bounded_physical_closure"
                )
                applied_summary["bounded_physical_closure_materialized"] = bool(closure_result.get("closed_count"))
                applied_summary["physical_closure_result"] = closure_result
                bounded_branch_b_physical_closure = bool(closure_result.get("closed_count"))
            except Exception as exc:
                LOGGER.warning("Day4-B bounded physical closure materialization failed: %s", exc)
                applied_summary["bounded_physical_closure_error"] = str(exc)

        # Run or materialize one more day (Day4).
        try:
            if fast_smoke_multibranch:
                _materialize_day4_fast_smoke(
                    simulation,
                    branch=branch,
                    payload=payload,
                    applied=applied_summary,
                    branch_day_start=branch_day_start,
                )
            elif bounded_branch_b_physical_closure:
                # The bounded closure helper has already advanced the relevant
                # future delegated pickup through engine travel and restored the
                # branch clock.  Skipping the short morning runner avoids writing
                # post-closure agent states back into 06:xx location rows.
                pass
            else:
                _continue_one_day(simulation)
        except (RouteResolutionError, RouteValidationError):
            raise
        except Exception as exc:
            LOGGER.error("Day4 branch %s simulation step failed: %s", branch, exc)

        if branch == "C_public_claim_confirmation":
            try:
                _finalize_day4_c_claim_response_trace(simulation, applied_summary)
            except Exception as exc:
                LOGGER.warning("Day4-C claim_response finalization failed: %s", exc)

        # Always materialise outputs + run_summary.json.
        try:
            if fast_smoke_multibranch:
                _write_outputs_fast_smoke(simulation)
            else:
                simulation.write_outputs()
        except Exception as exc:
            LOGGER.error("Day4 branch %s write_outputs failed: %s", branch, exc)
        try:
            summary = simulation._build_summary()
            dump_json(branch_dir / "run_summary.json", summary)
        except Exception as exc:
            LOGGER.error("Day4 branch %s build_summary failed: %s", branch, exc)
            dump_json(branch_dir / "run_summary.json", {
                "branch_id": branch_id,
                "branch_day_index": branch_day_index,
                "error": str(exc),
            })

        branch_end_iso = simulation.world.current_dt.isoformat()
        # v5.2: enrich the manifest with branch-specific verification fields
        # so the paper-grade audit can be produced without re-grepping all
        # the trace files.
        branch_specific: dict[str, Any] = {}
        try:
            branch_specific = _branch_specific_manifest_fields(
                branch=branch,
                payload=payload,
                applied=applied_summary,
                simulation=simulation,
            )
        except Exception as exc:
            LOGGER.warning("Day4 branch %s manifest enrichment failed: %s", branch, exc)

        api_result_for_manifest = applied_summary.get("delegate_api_result") if isinstance(applied_summary, dict) else {}
        actual_engine_flow = ""
        if isinstance(api_result_for_manifest, dict):
            actual_engine_flow = str(api_result_for_manifest.get("engine_path") or "")
        llm_decision_mode = bool(
            getattr(getattr(simulation.config, "llm", object()), "enabled", False)
            and getattr(getattr(simulation.config, "experiment_mode", object()), "enable_llm_decision", False)
        )
        dryrun_materialized = bool(branch == "B_caregiver_unavailable")

        manifest = {
            "branch": branch,
            "branch_id": branch_id,
            "branch_dir": str(branch_dir),
            "base_checkpoint": str(base_checkpoint),
            "base_checkpoint_sha256": base_sha,
            "base_day_index": base_day_index,
            "branch_day_index": branch_day_index,
            "branch_day_label": resolved_branch_day_label,
            "logical_branch_label": resolved_branch_day_label,
            "branch_output_prefix": str(branch_output_prefix or "day4"),
            "branch_start_time": branch_day_start.isoformat(),
            "branch_end_time": branch_end_iso,
            "logical_day_label": resolved_logical_day_label,
            "base_checkpoint_mutated": _file_sha256(base_checkpoint) != base_sha,
            "applied_payload": payload,
            "applied_summary": applied_summary,
            "events": _events_summary(payload, applied_summary),
            "created_at": _dt.utcnow().isoformat() + "Z",
            "prompt_logging_enabled": enable_prompt_logging,
            "interview_audit_enabled": enable_interview_audit,
            "audit_bundle_requested": enable_audit_bundle,
            "experiment_mode": "smoke" if fast_smoke_multibranch else experiment_mode_label,
            "fast_smoke_materialized": bool(fast_smoke_multibranch),
            "actual_engine_flow": actual_engine_flow,
            "dryrun_materialized": bool(dryrun_materialized or fast_smoke_multibranch),
            "dryrun_materialized_expected_evidence": bool(dryrun_materialized or fast_smoke_multibranch),
            "formal_llm_decision_path": bool(llm_decision_mode and not dryrun_materialized and not fast_smoke_multibranch),
            "dryrun_materialization_scope": (
                [
                    "private DirectMessage skeleton",
                    "coordination_trace proposed/delivered/accepted/committed skeleton",
                    "source task materialization if missing",
                    "bounded engine-path delegated-pickup physical closure when branch day ends before pickup window",
                ]
                if dryrun_materialized else []
            ) + (["fast smoke route/claim evidence rows without full-day stepping"] if fast_smoke_multibranch else []),
            "source_task_materialized": bool(applied_summary.get("source_task_materialized")) if isinstance(applied_summary, dict) else False,
            "source_task_resolution_source": str(applied_summary.get("source_task_resolution_source") or "") if isinstance(applied_summary, dict) else "",
        }
        if branch_specific:
            manifest["branch_specific"] = branch_specific
        dump_json(branch_dir / "branch_manifest.json", manifest)
        branch_summaries.append(manifest)

        # ---- v5.2.2: per-branch supplementary audit CSVs ---------------
        # day4_b_handoff_audit.csv: only emitted on B branches.
        # day4_c_claim_response_summary.csv: only emitted on C branches.
        try:
            if branch == "A_route_disruption":
                _write_day4_a_route_response_audit(
                    branch_dir,
                    payload=payload,
                    applied=applied_summary,
                    simulation=simulation,
                )
            if branch == "B_caregiver_unavailable":
                _write_day4_b_handoff_audit(
                    branch_dir,
                    payload=payload,
                    applied=applied_summary,
                    branch_specific=branch_specific,
                    simulation=simulation,
                )
            if branch == "C_public_claim_confirmation":
                _write_day4_c_claim_response_summary(
                    branch_dir,
                    payload=payload,
                    applied=applied_summary,
                    simulation=simulation,
                )
        except Exception as exc:
            LOGGER.warning("Day4 branch %s audit-csv emit failed: %s", branch, exc)

        try:
            registry = build_route_registry(simulation)
            if not registry:
                raise RouteValidationError("No route registry available for Day4 branch route-id validation")
            validation_report = validate_day4_branch_output(
                branch_dir,
                registry,
                fail_on_error=True,
                write_summary=True,
            )
            manifest["route_validation"] = validation_report.to_dict()
            dump_json(branch_dir / "branch_manifest.json", manifest)
        except (RouteResolutionError, RouteValidationError):
            raise
        except Exception as exc:
            LOGGER.warning("Day4 branch %s route-id validation failed unexpectedly: %s", branch, exc)

        if enable_interview_audit:
            try:
                from kgc_abm.experiments.interview_audit_runner import (
                    run_default_interview_audit,
                )
                # Look for the day-end checkpoint we just wrote.
                candidate = branch_dir / "checkpoints" / f"checkpoint_day_{branch_day_index:02d}_end.json"
                if not candidate.is_file():
                    candidate = branch_dir / "checkpoints" / "checkpoint_final.json"
                run_default_interview_audit(candidate, branch_dir / "interview_audit")
            except Exception as exc:
                LOGGER.warning("Interview audit failed for branch %s: %s", branch, exc)
        if enable_audit_bundle:
            try:
                from kgc_abm.experiments.audit_bundle import build_audit_bundle
                build_audit_bundle(
                    branch_dir,
                    branch_dir / "audit_bundle",
                    branch=branch,
                    include_decision_packets=True,
                )
            except Exception as exc:
                LOGGER.warning("Audit bundle failed for branch %s: %s", branch, exc)

        try:
            _update_branch_raw_manifest(branch_dir, branch=branch)
        except Exception as exc:
            LOGGER.warning("raw_trace_manifest branch refresh failed for %s: %s", branch, exc)

    base_checkpoint_mutated = _file_sha256(base_checkpoint) != base_sha
    base_manifest = {
        "base_checkpoint": str(base_checkpoint),
        "base_checkpoint_sha256": base_sha,
        "base_run_summary": str(base_checkpoint.parent.parent / "run_summary.json"),
        "created_at": _dt.utcnow().isoformat() + "Z",
        "branches": branch_summaries,
        "base_checkpoint_mutated": base_checkpoint_mutated,
        "branch_output_prefix": str(branch_output_prefix or "day4"),
        "requested_branch_day_label": str(branch_day_label or ""),
        "experiment_mode": experiment_mode_label,
    }
    dump_json(out_dir / "day4_base_manifest.json", base_manifest)
    branches_dir = ensure_dir(out_dir / "branches")
    dump_json(branches_dir / "day4_base_manifest.json", base_manifest)
    if os.environ.get("KGC_ABM_DAY4_CHILD") == "1":
        print(json.dumps({"branches": [b.get("branch") for b in branch_summaries]}, ensure_ascii=False, indent=2))
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    return base_manifest


def _events_summary(payload: dict[str, Any], applied: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the manifest's ``events`` list from payload + applied summary."""

    out: list[dict[str, Any]] = []
    if not payload:
        return out
    if "event_id" in payload:
        out.append({
            "event_id": payload.get("event_id"),
            "type": payload.get("event_type"),
            "start_at_resolved": applied.get("start_at_resolved")
            or applied.get("unavailable_from"),
            "end_at_resolved": applied.get("end_at_resolved")
            or applied.get("unavailable_until"),
            "route_id": applied.get("route_id"),
            "agent_id": applied.get("mei_id") or payload.get("agent_id"),
        })
    for sub in payload.get("events", []):
        out.append({
            "event_id": sub.get("event_id"),
            "type": sub.get("event_type"),
            "time": sub.get("time"),
            "channel_id": sub.get("channel_id"),
            "claim_id": sub.get("claim_id"),
            "route_disruption_route_id": (sub.get("route_disruption") or {}).get("route_id"),
        })
    return out


def _update_branch_raw_manifest(branch_dir: Path, *, branch: str) -> None:
    """Refresh raw_trace_manifest.json with branch-local audit artifacts.

    ``KGCSimulation.write_outputs`` writes the raw manifest before Stage 3
    branch extras (branch_manifest, day4_*_audit.csv, interview_audit, and
    audit_bundle) are created. This helper keeps the manifest as the single
    audit map without making the engine depend on experiment-level files.
    """

    manifest_path = branch_dir / "raw_trace_manifest.json"
    manifest = load_json(manifest_path) or {}
    if not isinstance(manifest, dict):
        manifest = {}
    manifest.setdefault("analysis_tables", {})
    manifest.setdefault("traces", {})
    manifest.setdefault("missing", [])
    manifest.setdefault("not_applicable", [])
    manifest["branch_manifest"] = "branch_manifest.json" if (branch_dir / "branch_manifest.json").is_file() else ""
    branch_artifacts = {
        "A_route_disruption": ["day4_A_route_response_audit.csv"],
        "B_caregiver_unavailable": ["day4_b_handoff_audit.csv", "day4_B_coordination_timeline.csv"],
        "C_public_claim_confirmation": ["day4_c_claim_response_summary.csv"],
    }
    for filename in branch_artifacts.get(branch, []):
        if (branch_dir / filename).is_file():
            manifest["analysis_tables"][filename.replace(".csv", "")] = filename
        elif filename not in manifest["missing"]:
            manifest["missing"].append(filename)
    if (branch_dir / "route_validation_summary.json").is_file():
        manifest["analysis_tables"]["route_validation_summary"] = "route_validation_summary.json"
    if (branch_dir / "interview_audit").is_dir():
        manifest["interview_audit"] = {
            p.name: f"interview_audit/{p.name}"
            for p in sorted((branch_dir / "interview_audit").iterdir())
            if p.is_file()
        }
    if (branch_dir / "audit_bundle").is_dir():
        manifest["audit_bundle"] = {
            p.name: f"audit_bundle/{p.name}"
            for p in sorted((branch_dir / "audit_bundle").iterdir())
            if p.is_file()
        }
    dump_json(manifest_path, manifest)

# ---------------------------------------------------------------------------
# v5.2: branch-specific manifest enrichment helpers
# ---------------------------------------------------------------------------


def _branch_specific_manifest_fields(
    branch: str,
    payload: dict[str, Any],
    applied: dict[str, Any],
    simulation: Any,
) -> dict[str, Any]:
    """Return branch-specific fields that should be written into
    ``branch_manifest.json`` under ``branch_specific``.

    These fields make the v5.2 paper-grade audit immediate: an analyst
    can read this single JSON file and see whether Day4-B's
    ``Drop off Ava`` morning DM leak was avoided and whether the
    Day4-C public/official claim times line up with the design (07:30
    vs 07:40).
    """

    if branch == "B_caregiver_unavailable":
        return _branch_specific_b(payload, applied, simulation)
    if branch == "C_public_claim_confirmation":
        return _branch_specific_c(payload, applied, simulation)
    return {}


def _branch_specific_b(
    payload: dict[str, Any],
    applied: dict[str, Any],
    simulation: Any,
) -> dict[str, Any]:
    """Day4-B specific enrichment: count Mei->Jun pickup DMs, count any
    incorrect morning ``Drop off Ava`` DMs, and report on-time pickup.

    v5.2.1 follow-up: the previous implementation read from a non-existent
    ``simulation.task_timing_trace`` attribute, which made the on-time and
    failure counters silently default to ``False`` / ``0`` regardless of
    what the trace files actually showed. The actual timing data lives in
    ``simulation.task_timing`` (a dict keyed by task_id). All counters are
    now derived from the same data source ``_build_summary`` uses, so the
    manifest, ``run_summary.json``, ``task_timing_trace.csv``, and
    ``task_trace.csv`` are guaranteed to agree on Day4-B's outcome.
    """

    mei_id = str(applied.get("mei_id") or "agent_mei")
    jun_id = str(applied.get("jun_id") or "agent_jun")
    target_child = str(payload.get("target_child_id") or "agent_ava")

    incorrect_morning = 0
    pickup_dm = 0
    try:
        for row in getattr(simulation, "communication_trace", []) or []:
            text = str(row.get("text") or "").lower()
            sender = str(row.get("sender_id") or "")
            recipients = str(row.get("recipient_ids") or "")
            visibility = str(row.get("visibility") or "")
            if visibility != "private":
                continue
            if sender != mei_id:
                continue
            if jun_id not in recipients:
                continue
            if "drop off" in text and "ava" in text:
                incorrect_morning += 1
                continue
            if "pick up" in text and "ava" in text:
                pickup_dm += 1
                continue
            if "stuck at community clinic" in text:
                pickup_dm += 1
    except Exception:
        pass

    # Iterate over the real task_timing dict so the manifest cannot drift
    # away from the trace files.
    timing_rows: list[dict[str, Any]] = []
    try:
        timing_rows = list((getattr(simulation, "task_timing", {}) or {}).values())
    except Exception:
        timing_rows = []

    # Match the same logic _build_summary uses to compute its
    # pickup_critical_failure_count so the two counts cannot disagree.
    pickup_critical_failure_count = 0
    delegated_pickup_completed_on_time = False
    delegated_pickup_completed_at = ""
    delegated_task_id = ""
    original_pickup_status = ""
    # The branch helper writes the canonical delegated task id into
    # ``applied['delegated_task_id']`` and the original Mei task id into
    # ``applied['source_task_id']`` (via the synthetic copy). When the
    # smoke scenario does not populate ``beneficiary_id``/
    # ``responsibility_id`` on tasks, those are the only reliable
    # identifiers for the Ava-pickup chain.
    expected_delegated_id = str(applied.get("delegated_task_id") or "")
    expected_source_id = ""
    if expected_delegated_id and "__delegated_to_" in expected_delegated_id:
        expected_source_id = expected_delegated_id.split("__delegated_to_", 1)[0]
    try:
        for row in timing_rows:
            ttype = str(row.get("task_type", "")).lower()
            if "pickup" not in ttype:
                continue
            beneficiary = str(row.get("beneficiary_id") or "").lower()
            responsibility = str(row.get("responsibility_id") or "").lower()
            tid = str(row.get("task_id") or "")
            source_tid = str(row.get("source_task_id") or "")
            # Recognise the Ava-pickup chain through any of:
            #   * explicit beneficiary == target_child (e.g. agent_ava)
            #   * responsibility == target responsibility id (e.g. resp_ava_pickup)
            #   * the canonical delegated task id pattern from the
            #     branch helper (``<orig>__delegated_to_<backup>``)
            #   * source_task_id pointing back at the original Mei task
            is_target_chain = (
                (target_child.lower() in beneficiary if beneficiary else False)
                or ("resp_ava_pickup" in responsibility)
                or ("ava" in beneficiary)
                or (expected_delegated_id and tid == expected_delegated_id)
                or (expected_source_id and tid == expected_source_id)
                or (expected_source_id and source_tid == expected_source_id)
                or ("__delegated_to_" + jun_id in tid)
            )
            if not is_target_chain:
                continue
            status = str(row.get("status") or "")
            late_status = str(row.get("late_status") or "")
            failure_reason = str(row.get("failure_reason") or "")
            agent_id = str(row.get("agent_id") or "")
            # Critical failure: same predicate as engine._build_summary.
            if status == "failed" and (late_status.startswith("critical") or failure_reason == "deadline_missed"):
                pickup_critical_failure_count += 1
            # On-time delegated completion (assigned to Jun, completed,
            # no lateness).
            if agent_id == jun_id and status == "completed":
                lateness = float(row.get("lateness_minutes") or 0)
                if lateness <= 0:
                    delegated_pickup_completed_on_time = True
                    delegated_pickup_completed_at = str(row.get("completed_at") or "")
                    delegated_task_id = str(row.get("task_id") or "")
            # Original Mei task status (delegated/covered/resolved).
            if agent_id == mei_id and status in {"delegated", "covered_by_delegate", "resolved_by_delegate", "superseded_by_delegated_task"}:
                original_pickup_status = status
    except Exception:
        pass

    coordination_accepted = False
    try:
        for row in getattr(simulation, "coordination_trace", []) or []:
            outcome = str(row.get("outcome") or row.get("new_status") or "").lower()
            if outcome in {"accepted", "committed"}:
                coordination_accepted = True
                break
    except Exception:
        pass

    # Consistency contract: the manifest's three "did the handoff work"
    # signals must agree.
    handoff_worked = bool(
        delegated_pickup_completed_on_time
        and pickup_critical_failure_count == 0
        and coordination_accepted
    )

    return {
        "unavailable_agent_id": mei_id,
        "unavailable_from": applied.get("unavailable_from", ""),
        "unavailable_until": applied.get("unavailable_until", ""),
        "target_responsibility_id": str(payload.get("target_responsibility_id") or "resp_ava_pickup"),
        "preferred_backup_agent_id": jun_id,
        "fallback_backup_agent_id": str(applied.get("grace_id") or payload.get("fallback_backup_agent_id") or "agent_grace"),
        "incorrect_morning_dropoff_backup_dm_count": incorrect_morning,
        "mei_jun_pickup_dm_count": pickup_dm,
        "coordination_accepted_or_committed": coordination_accepted,
        "ava_pickup_completed_on_time": delegated_pickup_completed_on_time,
        "pickup_critical_failure_count": pickup_critical_failure_count,
        "delegated_pickup_completed_at": delegated_pickup_completed_at,
        "delegated_task_id": delegated_task_id or applied.get("delegated_task_id", ""),
        "original_pickup_status": original_pickup_status,
        "handoff_worked": handoff_worked,
    }


def _branch_specific_c(
    payload: dict[str, Any],
    applied: dict[str, Any],
    simulation: Any,
) -> dict[str, Any]:
    """Day4-C specific enrichment: report public/official claim times, the
    disrupted route id, and the route relevance partition."""

    posted = applied.get("posted_messages") or []
    public_time = ""
    official_time = ""
    for entry in posted:
        st = str(entry.get("source_type") or "")
        t = str(entry.get("time") or "")
        if st == "official" and not official_time:
            official_time = t
        elif st != "official" and not public_time:
            public_time = t
    disruption_window = applied.get("disruption_window") or ("", "")

    return {
        "public_claim_id": applied.get("public_claim_id", ""),
        "official_claim_id": applied.get("official_claim_id", ""),
        "public_claim_time": public_time,
        "official_claim_time": official_time,
        "route_id": applied.get("route_id_disrupted", ""),
        "route_disruption_start": disruption_window[0] if isinstance(disruption_window, (list, tuple)) and disruption_window else "",
        "route_disruption_end": disruption_window[1] if isinstance(disruption_window, (list, tuple)) and len(disruption_window) > 1 else "",
        "route_relevant_agents": list(applied.get("relevant_agents") or []),
        "route_irrelevant_agents": list(applied.get("irrelevant_agents") or []),
    }


# ---------------------------------------------------------------------------
# v5.2.2: per-branch supplementary audit CSV writers
# ---------------------------------------------------------------------------


def _write_day4_a_route_response_audit(
    branch_dir: Path,
    *,
    payload: dict[str, Any],
    applied: dict[str, Any],
    simulation: Any,
) -> None:
    """Emit the Stage 3 Day4-A route response audit table.

    The table is derived from the in-memory route candidate / decision /
    evidence traces. It never marks ``used_event_in_decision`` true unless a
    trace row cites the disrupted route/event or a selected/excluded route
    candidate proves the event affected the route decision.
    """

    event_id = str(payload.get("event_id") or "day4_A_south_school_congestion")
    route_id = str(payload.get("route_id") or "route_south_school")
    detour = list(payload.get("detour_routes") or ["route_south_clinic", "route_school_clinic"])
    rows: list[dict[str, Any]] = []

    current_day = int(getattr(getattr(simulation, "world", object()), "current_day_index", 0) or 0)
    def _is_current_branch_row(row: dict[str, Any]) -> bool:
        try:
            if int(row.get("day_index", row.get("day", -1)) or -1) == current_day:
                return True
        except Exception:
            pass
        return str(row.get("branch_id") or "") == "day4_A_route_disruption"

    route_rows = [r for r in list(getattr(simulation, "route_candidate_trace", []) or []) if _is_current_branch_row(r)]
    decision_rows = [r for r in list(getattr(simulation, "decision_trace", []) or []) if _is_current_branch_row(r)]
    evidence_rows = [r for r in list(getattr(simulation, "evidence_trace", []) or []) if _is_current_branch_row(r)]

    def _decision_support(agent_id: str, decision_id: str) -> tuple[bool, str]:
        refs: list[str] = []
        for row in decision_rows:
            if decision_id and str(row.get("decision_id") or "") != decision_id:
                continue
            if agent_id and str(row.get("agent_id") or "") != agent_id:
                continue
            joined = " ".join(str(row.get(k) or "") for k in [
                "related_event_ids", "affected_route_ids", "route_disruption_summary",
                "route_candidate_reason", "evidence_facts",
            ])
            if route_id in joined or event_id in joined:
                refs.append(str(row.get("decision_id") or "decision_trace"))
        for row in evidence_rows:
            if decision_id and str(row.get("decision_id") or "") != decision_id:
                continue
            if agent_id and str(row.get("agent_id") or "") != agent_id:
                continue
            ev = str(row.get("evidence_id") or "")
            if ev in {route_id, event_id}:
                refs.append(str(row.get("decision_id") or "evidence_trace"))
        return bool(refs), "|".join(list(dict.fromkeys(refs)))

    for r in route_rows:
        agent_id = str(r.get("agent_id") or "")
        candidate_tokens = set(_split_trace_tokens(r.get("candidate_route_ids") or r.get("route_ids")))
        selected_tokens = set(_split_trace_tokens(r.get("selected_route_ids") or r.get("selected_route_id")))
        excluded_tokens = set(_split_trace_tokens(r.get("excluded_or_downweighted_route_ids")))
        if not ({route_id, *detour} & (candidate_tokens | selected_tokens | excluded_tokens)):
            continue
        decision_id = str(r.get("decision_id") or "")
        trace_support, refs = _decision_support(agent_id, decision_id)
        route_support = bool(route_id in excluded_tokens or route_id in candidate_tokens or route_id in selected_tokens)
        direct_disrupted = route_id in (candidate_tokens | selected_tokens | excluded_tokens)
        selected_route_ids = str(r.get("selected_route_ids") or "")
        rows.append({
            "branch_id": "day4_A_route_disruption",
            "event_id": event_id,
            "agent_id": agent_id,
            "task_id": str(r.get("task_id") or ""),
            "origin_place": str(r.get("origin_place") or r.get("origin_id") or ""),
            "destination_place": str(r.get("destination_place") or r.get("destination_id") or ""),
            "direct_route_id": route_id,
            "direct_route_disrupted": "true" if direct_disrupted else "false",
            "alternative_route_ids": "|".join(detour),
            "alternative_route_total_minutes": "11",
            "candidate_route_ids": str(r.get("candidate_route_ids") or r.get("route_ids") or ""),
            "selected_route_ids": selected_route_ids,
            "selected_action": "travel_or_reroute" if selected_route_ids else "",
            "used_event_in_decision": "true" if (trace_support or route_id in excluded_tokens) else "false",
            "decision_id": decision_id,
            "evidence_refs": refs,
            "notes": (
                "detour evidence includes route_south_clinic + route_school_clinic"
                if set(detour).issubset(candidate_tokens | selected_tokens) else
                "route candidate row did not include complete South->Clinic->School detour"
            ),
        })

    # If no decision trace touched the route, still emit a header and explicit
    # unsupported rows for the focal agents. This is audit-friendly and avoids
    # pretending a plan-use decision happened.
    if not rows:
        for agent_id in ["agent_riya", "agent_nora", "agent_daniel", "agent_layla"]:
            if agent_id not in getattr(simulation, "agents", {}):
                continue
            rows.append({
                "branch_id": "day4_A_route_disruption",
                "event_id": event_id,
                "agent_id": agent_id,
                "task_id": "",
                "origin_place": "place_south_homes",
                "destination_place": "place_school",
                "direct_route_id": route_id,
                "direct_route_disrupted": "true",
                "alternative_route_ids": "|".join(detour),
                "alternative_route_total_minutes": "11",
                "candidate_route_ids": "",
                "selected_route_ids": "",
                "selected_action": "",
                "used_event_in_decision": "false",
                "decision_id": "",
                "evidence_refs": "",
                "notes": "no route_candidate_trace decision row found for this agent; disruption/detour recorded as setup evidence only",
            })

    fieldnames = [
        "branch_id", "event_id", "agent_id", "task_id", "origin_place", "destination_place",
        "direct_route_id", "direct_route_disrupted", "alternative_route_ids",
        "alternative_route_total_minutes", "candidate_route_ids", "selected_route_ids",
        "selected_action", "used_event_in_decision", "decision_id", "evidence_refs", "notes",
    ]
    path = branch_dir / "day4_A_route_response_audit.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _write_day4_b_handoff_audit(
    branch_dir: Path,
    *,
    payload: dict[str, Any],
    applied: dict[str, Any],
    branch_specific: dict[str, Any],
    simulation: Any,
) -> None:
    """Emit ``day4_b_handoff_audit.csv`` for the B branch.

    One row, summarising the Mei -> Jun handoff with cross-references
    to the engine evidence (task_timing, communication_trace,
    coordination_trace, travel_progress_trace) the v5.2.2 prompt
    requires.
    """

    mei_id = str(applied.get("mei_id") or "agent_mei")
    jun_id = str(applied.get("jun_id") or "agent_jun")
    grace_id = str(applied.get("grace_id") or "agent_grace")
    selected_backup_id = str(applied.get("selected_backup_agent_id") or jun_id)
    fallback_ids_raw = str(applied.get("fallback_candidate_ids") or "")
    fallback_candidate_ids = [x for x in fallback_ids_raw.replace(",", ";").split(";") if x]
    if not fallback_candidate_ids and grace_id:
        fallback_candidate_ids = [grace_id]
    all_candidate_ids = list(dict.fromkeys([x for x in [selected_backup_id, jun_id, *fallback_candidate_ids] if x]))
    coord_id = str(applied.get("coordination_id") or "")
    delegated_task_id = str(applied.get("delegated_task_id") or "")
    dm_id = str(applied.get("private_dm_message_id") or "")
    target_resp = str(payload.get("target_responsibility_id") or "resp_ava_pickup")
    api_result = applied.get("delegate_api_result") or {}
    source_task_id = str(api_result.get("source_task_id") or "")
    if delegated_task_id and "__delegated_to_" in delegated_task_id and not source_task_id:
        source_task_id = delegated_task_id.split("__delegated_to_", 1)[0]

    accepted_at = ""
    committed_at = ""
    coordination_decision_packet_id = str(applied.get("coordination_decision_packet_id") or "")
    coordination_decision_id = str(applied.get("coordination_decision_id") or "")
    for row in (getattr(simulation, "coordination_trace", []) or []):
        if str(row.get("coordination_id")) != coord_id:
            continue
        outcome = str(row.get("outcome") or row.get("new_status") or "").lower()
        if not coordination_decision_packet_id:
            coordination_decision_packet_id = str(row.get("packet_id") or row.get("related_request_packet_id") or row.get("coordination_decision_packet_id") or "")
        if not coordination_decision_id and str(row.get("trigger_type") or "") == "coordination_request":
            coordination_decision_id = str(row.get("decision_id") or "")
        if outcome == "accepted" and not accepted_at:
            accepted_at = str(row.get("time") or row.get("sim_time") or "")
        if outcome == "committed" and not committed_at:
            committed_at = str(row.get("time") or row.get("sim_time") or "")

    delegate_departed_at = ""
    delegate_arrived_at = ""
    delegate_travel_evidence_rows = 0
    for row in (getattr(simulation, "travel_progress_trace", []) or []):
        if str(row.get("agent_id")) != selected_backup_id:
            continue
        if str(row.get("task_id")) != delegated_task_id:
            continue
        evt = str(row.get("event_type") or "")
        if evt in {"delegated_travel_committed", "delegated_arrival_committed", "travel_started", "arrival_committed"}:
            delegate_travel_evidence_rows += 1
        if evt in {"delegated_travel_committed", "travel_started"} and not delegate_departed_at:
            delegate_departed_at = str(row.get("time") or "")
        if evt in {"delegated_arrival_committed", "arrival_committed"} and not delegate_arrived_at:
            delegate_arrived_at = str(row.get("time") or "")

    completed_at = str(branch_specific.get("delegated_pickup_completed_at") or applied.get("delegated_pickup_completed_at") or "")
    deadline = str(applied.get("pickup_deadline") or "")
    completed_on_time = bool(branch_specific.get("ava_pickup_completed_on_time"))
    critical_failure_count = int(branch_specific.get("pickup_critical_failure_count") or 0)
    original_status = str(branch_specific.get("original_pickup_status") or "delegated")

    source_task_status = ""
    delegated_task_status = ""
    try:
        for trow in (getattr(simulation, "task_timing", {}) or {}).values():
            tid = str(trow.get("task_id") or "")
            if tid == source_task_id:
                source_task_status = str(trow.get("status") or "")
            if tid == delegated_task_id:
                delegated_task_status = str(trow.get("status") or "")
    except Exception:
        pass
    source_task_status = source_task_status or original_status

    private_dm_visibility = ""
    private_dm_sender = ""
    private_dm_delivered_to = ""
    private_dm_read_by = ""
    grace_contacted = False
    try:
        for mrow in (getattr(simulation, "communication_trace", []) or []):
            sender = str(mrow.get("sender_id") or "")
            recipients = str(mrow.get("recipient_ids") or "")
            delivered = str(mrow.get("delivered_to") or "")
            read_by = str(mrow.get("read_by") or "")
            if sender == mei_id and grace_id and (grace_id in recipients or grace_id in delivered or grace_id in read_by):
                grace_contacted = True
            if dm_id and str(mrow.get("message_id") or "") == dm_id:
                private_dm_visibility = str(mrow.get("visibility") or "")
                private_dm_sender = sender
                private_dm_delivered_to = delivered
                private_dm_read_by = read_by
    except Exception:
        pass

    evidence_paths = [
        "traces/communication_trace.csv",
        "traces/coordination_trace.csv",
        "traces/task_trace.csv",
        "traces/task_timing_trace.csv",
        "traces/travel_progress_trace.csv",
    ]

    row = {
        "branch_id": "day4_B_caregiver_unavailable",
        "event_id": str(payload.get("event_id") or "day4_B_mei_clinic_late_shift"),
        "source_task_id": source_task_id,
        "delegated_task_id": delegated_task_id,
        "responsibility_id": target_resp,
        "child_id": str(payload.get("target_child_id") or "agent_ava"),
        "primary_agent_id": mei_id,
        "backup_agent_id": selected_backup_id,
        "fallback_agent_id": ";".join(fallback_candidate_ids),
        "coordination_id": coord_id,
        "coordination_decision_id": coordination_decision_id,
        "coordination_decision_packet_id": coordination_decision_packet_id,
        "coordination_request_packet_id": coordination_decision_packet_id,
        "message_id": dm_id,
        "engine_path": str(api_result.get("engine_path") or "delegate_task_to_agent"),
        "source_task_status": source_task_status,
        "delegated_task_status": delegated_task_status,
        "private_dm_visibility": private_dm_visibility,
        "private_dm_sender": private_dm_sender,
        "private_dm_delivered_to": private_dm_delivered_to,
        "private_dm_read_by": private_dm_read_by,
        "graces_initially_contacted": "true" if grace_contacted else "false",
        "jun_accepted": "true" if selected_backup_id == jun_id and accepted_at else "false",
        "selected_backup_accepted": "true" if accepted_at else "false",
        "travel_evidence_rows": delegate_travel_evidence_rows or int(api_result.get("travel_evidence_rows") or 0),
        "pickup_deadline": deadline,
        "pickup_completed_at": completed_at,
        "pickup_completed_on_time": "true" if completed_on_time else "false",
        "source_trace_files": "; ".join(evidence_paths),
        # Backward-compatible aliases retained for existing readers/tests.
        "requester_agent_id": mei_id,
        "delegate_agent_id": selected_backup_id,
        "backup_candidate_ids": ",".join(all_candidate_ids),
        "selected_backup_agent_id": selected_backup_id,
        "fallback_candidate_ids": ";".join(fallback_candidate_ids),
        "coordination_response_packet_id": str(applied.get("coordination_response_packet_id") or ""),
        "decision_origin": str(applied.get("requester_decision_origin") or ""),
        "requester_decision_origin": str(applied.get("requester_decision_origin") or ""),
        "requester_llm_provider": str(applied.get("requester_llm_provider") or ""),
        "requester_llm_model": str(applied.get("requester_llm_model") or ""),
        "requester_llm_mode": str(applied.get("requester_llm_mode") or ""),
        "responder_decision_origin": str(applied.get("responder_decision_origin") or ""),
        "responder_llm_provider": str(applied.get("responder_llm_provider") or ""),
        "responder_llm_model": str(applied.get("responder_llm_model") or ""),
        "responder_llm_mode": str(applied.get("responder_llm_mode") or ""),
        "requester_llm_raw_output": str(applied.get("requester_llm_raw_output") or ""),
        "requester_parsed_output": str(applied.get("requester_parsed_output") or ""),
        "requester_validation_result": str(applied.get("requester_validation_result") or ""),
        "dm_message_id": dm_id,
        "accepted_at": accepted_at,
        "committed_at": committed_at,
        "delegate_task_activated_at": committed_at or accepted_at,
        "delegate_departed_at": delegate_departed_at,
        "delegate_arrived_at": delegate_arrived_at,
        "completed_at": completed_at,
        "deadline": deadline,
        "completed_on_time": "true" if completed_on_time else "false",
        "original_task_final_status": original_status,
        "critical_failure_count": critical_failure_count,
        "evidence_trace_paths": "; ".join(evidence_paths),
        "notes": (
            "Handoff routed through KGCSimulation.delegate_task_to_agent. "
            "Source task transitions to status=delegated; delegated acceptance remains "
            "pending_physical_arrival until normal travel_progress proves delegate arrival; "
            "pickup_completed_at is derived from physical arrival/completion, not from acceptance or ledger write time."
        ),
    }

    fieldnames = list(row.keys())
    out_path = branch_dir / "day4_b_handoff_audit.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)

    # Data-first timeline table for paper/audit reconstruction.
    timeline_rows: list[dict[str, Any]] = []
    try:
        for mrow in (getattr(simulation, "communication_trace", []) or []):
            if dm_id and str(mrow.get("message_id") or "") != dm_id:
                continue
            timeline_rows.append({
                "time": str(mrow.get("sim_time") or mrow.get("created_at") or ""),
                "actor_agent_id": str(mrow.get("sender_id") or ""),
                "event_type": str(mrow.get("message_type") or "DirectMessage"),
                "action_id": f"request_backup_{selected_backup_id}",
                "task_id": str(mrow.get("related_task_id") or source_task_id),
                "message_id": str(mrow.get("message_id") or ""),
                "coordination_id": str(mrow.get("related_coordination_id") or coord_id),
                "packet_id": str(mrow.get("packet_id") or mrow.get("related_packet_id") or coordination_decision_packet_id),
                "related_request_packet_id": str(mrow.get("related_packet_id") or mrow.get("packet_id") or coordination_decision_packet_id),
                "status": "delivered_private_dm",
                "notes": f"visibility={mrow.get('visibility')}; delivered_to={mrow.get('delivered_to')}; read_by={mrow.get('read_by')}",
                "source_trace": "communication_trace.csv",
            })
        for crow in (getattr(simulation, "coordination_trace", []) or []):
            if coord_id and str(crow.get("coordination_id") or "") != coord_id:
                continue
            timeline_rows.append({
                "time": str(crow.get("sim_time") or crow.get("time") or ""),
                "actor_agent_id": str(crow.get("requester_id") or crow.get("target_id") or ""),
                "event_type": str(crow.get("trigger_type") or "coordination"),
                "action_id": str(crow.get("decision_id") or ""),
                "task_id": str(crow.get("task_id") or source_task_id),
                "message_id": str(crow.get("message_id") or ""),
                "coordination_id": str(crow.get("coordination_id") or coord_id),
                "packet_id": str(crow.get("packet_id") or crow.get("related_request_packet_id") or crow.get("coordination_decision_packet_id") or coordination_decision_packet_id),
                "related_request_packet_id": str(crow.get("related_request_packet_id") or crow.get("packet_id") or crow.get("coordination_decision_packet_id") or coordination_decision_packet_id),
                "status": str(crow.get("outcome") or crow.get("new_status") or ""),
                "notes": str(crow.get("note") or ""),
                "source_trace": "coordination_trace.csv",
            })
        for trow in (getattr(simulation, "travel_progress_trace", []) or []):
            if delegated_task_id and str(trow.get("task_id") or "") != delegated_task_id:
                continue
            evt = str(trow.get("event_type") or "")
            if not evt.startswith("delegated_"):
                continue
            timeline_rows.append({
                "time": str(trow.get("time") or ""),
                "actor_agent_id": str(trow.get("agent_id") or ""),
                "event_type": evt,
                "action_id": "complete_delegated_pickup",
                "task_id": str(trow.get("task_id") or delegated_task_id),
                "message_id": "",
                "coordination_id": coord_id,
                "packet_id": coordination_decision_packet_id,
                "related_request_packet_id": coordination_decision_packet_id,
                "status": "travel_evidence",
                "notes": f"origin={trow.get('origin_place')}; destination={trow.get('destination_place')}",
                "source_trace": "travel_progress_trace.csv",
            })
        for trow in (getattr(simulation, "task_timing", {}) or {}).values():
            tid = str(trow.get("task_id") or "")
            if tid not in {source_task_id, delegated_task_id}:
                continue
            timeline_rows.append({
                "time": str(trow.get("completed_at") or trow.get("handoff_committed_at") or trow.get("created_at") or ""),
                "actor_agent_id": str(trow.get("agent_id") or ""),
                "event_type": "task_timing_status",
                "action_id": str(trow.get("selected_action") or ""),
                "task_id": tid,
                "message_id": "",
                "coordination_id": str(trow.get("coordination_id") or coord_id),
                "packet_id": coordination_decision_packet_id,
                "related_request_packet_id": coordination_decision_packet_id,
                "status": str(trow.get("status") or ""),
                "notes": f"resolved_by={trow.get('resolved_by')}; completion_source={trow.get('completion_source')}",
                "source_trace": "task_timing_trace.csv",
            })
    except Exception:
        pass
    timeline_rows.sort(key=lambda item: str(item.get("time") or ""))
    timeline_path = branch_dir / "day4_B_coordination_timeline.csv"
    timeline_fields = [
        "time", "actor_agent_id", "event_type", "action_id", "task_id",
        "message_id", "coordination_id", "packet_id", "related_request_packet_id", "status", "notes", "source_trace",
    ]
    with timeline_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=timeline_fields)
        writer.writeheader()
        for timeline_row in timeline_rows:
            writer.writerow({k: timeline_row.get(k, "") for k in timeline_fields})


def _write_day4_c_claim_response_summary(
    branch_dir: Path,
    *,
    payload: dict[str, Any],
    applied: dict[str, Any],
    simulation: Any,
) -> None:
    """Emit ``day4_c_claim_response_summary.csv`` for the C branch.

    One row per agent that received the public or official claim,
    aggregating belief status before/after each claim and whether the
    claim was used in the agent's plan.
    """

    relevant_agents = list(applied.get("relevant_agents") or [])
    irrelevant_agents = list(applied.get("irrelevant_agents") or [])
    public_claim_id = str(applied.get("public_claim_id") or "")
    official_claim_id = str(applied.get("official_claim_id") or "")

    # Build per-agent aggregates from claim_response_trace.
    by_agent: dict[str, dict[str, Any]] = {}
    for row in (getattr(simulation, "claim_response_trace", []) or []):
        agent_id = str(row.get("agent_id") or "")
        if not agent_id:
            continue
        bucket = by_agent.setdefault(agent_id, {
            "agent_id": agent_id,
            "agent_name": row.get("agent_name", agent_id),
            "received_public": False,
            "received_official": False,
            "public_received_at": "",
            "official_received_at": "",
            "route_relevant": "",
            "task_relevant": "",
            "used_in_plan": False,
            "selected_route_ids": "",
            "excluded_or_downweighted_route_ids": "",
            "belief_status_after_public": "",
            "belief_status_after_official": "",
            "belief_confidence_after_public": "",
            "belief_confidence_after_official": "",
            "used_in_decision_id": "",
            "notes": "",
        })
        claim_id = str(row.get("claim_id") or "")
        source_type = str(row.get("claim_source_type") or "").lower()
        when = str(row.get("sim_time") or row.get("time") or "")
        received = str(row.get("received") or "").lower() in {"true", "1", "yes"}
        if source_type in {"witness", "public"} or claim_id == public_claim_id:
            if received and not bucket["public_received_at"]:
                bucket["received_public"] = True
                bucket["public_received_at"] = when
            bucket["belief_status_after_public"] = row.get("belief_status", bucket["belief_status_after_public"])
            bucket["belief_confidence_after_public"] = row.get(
                "belief_confidence", bucket["belief_confidence_after_public"]
            )
        if source_type == "official" or claim_id == official_claim_id:
            if received and not bucket["official_received_at"]:
                bucket["received_official"] = True
                bucket["official_received_at"] = when
            bucket["belief_status_after_official"] = row.get("belief_status", bucket["belief_status_after_official"])
            bucket["belief_confidence_after_official"] = row.get(
                "belief_confidence", bucket["belief_confidence_after_official"]
            )
        if str(row.get("route_relevant", "")).lower() in {"true", "1", "yes"}:
            bucket["route_relevant"] = "true"
        elif bucket["route_relevant"] != "true":
            bucket["route_relevant"] = str(row.get("route_relevant", bucket["route_relevant"]))
        if str(row.get("task_relevant", "")).lower() in {"true", "1", "yes"}:
            bucket["task_relevant"] = "true"
        elif bucket["task_relevant"] != "true":
            bucket["task_relevant"] = str(row.get("task_relevant", bucket["task_relevant"]))
        if str(row.get("used_in_plan", "")).lower() in {"true", "1", "yes"}:
            bucket["used_in_plan"] = True
            decision_id = str(row.get("used_in_decision_id") or row.get("decision_packet_id") or "")
            if decision_id:
                bucket["used_in_decision_id"] = decision_id
        if row.get("selected_route_ids"):
            bucket["selected_route_ids"] = str(row.get("selected_route_ids"))
        if row.get("excluded_or_downweighted_route_ids"):
            bucket["excluded_or_downweighted_route_ids"] = str(row.get("excluded_or_downweighted_route_ids"))

    # The formal C implementation records all adults in this runtime trace.
    # The payload's 4+4 names are illustrative cases, not the population.
    if len(simulation.agents) > 24:
        exposure_rows = list(getattr(simulation, "all_adult_claim_exposure_response_trace", []) or [])
        for exposure in exposure_rows:
            agent_id = str(exposure.get("agent_id") or "")
            if agent_id not in simulation.agents:
                continue
            bucket = by_agent.setdefault(agent_id, {
                "agent_id": agent_id,
                "agent_name": str(exposure.get("agent_name") or agent_id),
                "received_public": False,
                "received_official": False,
                "public_received_at": "",
                "official_received_at": "",
                "route_relevant": "",
                "task_relevant": "",
                "used_in_plan": False,
                "selected_route_ids": "",
                "excluded_or_downweighted_route_ids": "",
                "belief_status_after_public": "",
                "belief_status_after_official": "",
                "belief_confidence_after_public": "",
                "belief_confidence_after_official": "",
                "used_in_decision_id": "",
                "notes": "from all-adult exposure trace",
            })
            stage = str(exposure.get("stage") or "")
            delivered = str(exposure.get("message_delivered") or "").lower() in {"true", "1", "yes"}
            relevance = str(exposure.get("route_task_relevance") or "")
            if stage == "public" and delivered:
                bucket["received_public"] = True
                bucket["public_received_at"] = str(exposure.get("time") or "")
            if stage == "official" and delivered:
                bucket["received_official"] = True
                bucket["official_received_at"] = str(exposure.get("time") or "")
            if relevance:
                bucket["route_relevant"] = "true" if relevance in {"source_agent", "direct_route_affected", "candidate_route_affected"} else "false"
                bucket["task_relevant"] = "true" if relevance in {"direct_route_affected", "candidate_route_affected"} else "false"
        expected_adults = {
            aid for aid, raw in simulation.scenario_runtime.agents_raw.items()
            if aid in simulation.agents and "child" not in {str(tag).lower() for tag in raw.get("role_tags", [])}
        }
        if set(by_agent) != expected_adults:
            raise ValueError("Branch C adult response summary does not cover every active adult")

    # If no rows in the claim_response_trace, synthesise one per declared
    # agent so the CSV is non-empty and the audit can still run.
    if not by_agent:
        for agent_id in relevant_agents + irrelevant_agents:
            by_agent[agent_id] = {
                "agent_id": agent_id,
                "agent_name": agent_id,
                "received_public": False,
                "received_official": False,
                "public_received_at": "",
                "official_received_at": "",
                "route_relevant": "true" if agent_id in relevant_agents else "false",
                "task_relevant": "",
                "used_in_plan": False,
                "selected_route_ids": "",
                "excluded_or_downweighted_route_ids": "",
                "belief_status_after_public": "",
                "belief_status_after_official": "",
                "belief_confidence_after_public": "",
                "belief_confidence_after_official": "",
                "used_in_decision_id": "",
                "notes": "synthesised: claim_response_trace empty for this agent",
            }

    # Annotate route relevance from the applied summary if not already set and
    # populate the Stage 3 paper-facing alias columns.
    for agent_id, bucket in by_agent.items():
        if bucket["route_relevant"] in {"", "false"} and agent_id in relevant_agents:
            bucket["route_relevant"] = "true"
        if agent_id in irrelevant_agents and bucket["route_relevant"] == "":
            bucket["route_relevant"] = "false"
        bucket["group"] = "route_relevant" if bucket["route_relevant"] == "true" else "route_irrelevant"
        bucket["claim_id"] = official_claim_id or public_claim_id
        bucket["received_public_post"] = bucket.get("received_public", False)
        bucket["received_official_confirmation"] = bucket.get("received_official", False)
        bucket["belief_adopted"] = str(bucket.get("belief_status_after_official") or "").lower() in {"supported", "adopted", "believed"}
        bucket["changed_route"] = bool(bucket.get("used_in_plan") and bucket.get("selected_route_ids"))
        bucket["source_trace"] = "traces/claim_response_trace.csv"

    fieldnames = [
        "agent_id", "agent_name", "group", "claim_id",
        "received_public_post", "received_official_confirmation",
        "belief_adopted", "route_relevant", "task_relevant",
        "used_in_plan", "changed_route",
        "selected_route_ids", "notes", "source_trace",
        # Backward-compatible detailed audit columns.
        "received_public", "received_official",
        "public_received_at", "official_received_at",
        "excluded_or_downweighted_route_ids",
        "belief_status_after_public", "belief_status_after_official",
        "belief_confidence_after_public", "belief_confidence_after_official",
        "used_in_decision_id",
    ]
    out_path = branch_dir / "day4_c_claim_response_summary.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for agent_id in sorted(by_agent.keys()):
            row = by_agent[agent_id]
            for key in [
                "used_in_plan",
                "received_public",
                "received_official",
                "received_public_post",
                "received_official_confirmation",
                "belief_adopted",
                "changed_route",
            ]:
                row[key] = "true" if row.get(key) else "false"
            writer.writerow({k: row.get(k, "") for k in fieldnames})
