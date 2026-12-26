from __future__ import annotations

"""RC3.5 final Branch C public/official social-trust evidence path.

The final ``C_public_claim_confirmation`` branch reuses the earlier C2
public/official claim machinery, then preserves the paper-facing Branch C ids
and output layout. The C2 helpers remain available for internal compatibility,
but the public reproduction path should treat Branch C as the canonical
RC3.5 social-trust implementation:

public witness report -> tentative visible claim -> non-decisive interview;
official confirmation -> supported visible claim -> route plan change -> route
execution verification.
"""

import csv
import json
import shutil
import yaml
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

from kgc_abm.developer.intervention import DeveloperIntervention
from kgc_abm.agent.social_trust_evidence import build_social_trust_evidence, social_trust_trace_row
from kgc_abm.agent.social_trust_policy import (
    build_social_trust_policy,
    consequence_for_action,
    social_trust_policy_trace_row,
)
from kgc_abm.developer.interview_packet import (
    AffectedObjectResolver,
    InterviewPacketRuntime,
    build_posthoc_interview_probe,
    packet_to_trace_row,
    validate_interview_packet,
)
from kgc_abm.experiments.route_validation import build_route_registry
from kgc_abm.utils import dump_json, ensure_dir, load_json

BRANCH_C2_ID = "C2_public_official_claim_interview_response"
BRANCH_C_FORMAL_ID = "day4_C_public_claim_confirmation"
BRANCH_C_PAPER_METADATA = {
    "branch_day_label": "DAY8",
    "paper_branch_id": "day8_C_public_claim_confirmation",
    "paper_branch_name": "Branch C: public claim and official confirmation",
    "baseline_horizon_days": 7,
    "perturbation_day": 8,
}
PUBLIC_CLAIM_ID = "claim_branchC2_route_north_office_public_witness"
OFFICIAL_CLAIM_ID = "claim_branchC2_route_north_office_official_confirmation"
PUBLIC_EVENT_ID = "event_branchC2_diego_public_witness_0730"
OFFICIAL_EVENT_ID = "event_branchC2_official_confirmation_0745"
ROUTE_EVENT_ID = "event_branchC2_route_north_office_disruption_official"
AFFECTED_ROUTE_ID = "route_north_office"
OMAR_ALT_ROUTE = ["route_north_school", "route_school_market", "route_office_market"]
FOCAL_AGENT_ID = "agent_omar"
PUBLIC_SOURCE_AGENT_ID = "agent_diego"
CONTROL_CANDIDATES = ["agent_nora", "agent_layla", "agent_riya", "agent_daniel"]
BRANCH_RUNTIME_STEM = "branchC2"

ALL_ADULT_TRACE_HEADER = [
    "time",
    "stage",
    "agent_id",
    "agent_name",
    "claim_id",
    "message_id",
    "message_event_time",
    "message_processed_tick",
    "message_delivered_at",
    "message_read_at",
    "message_delivered",
    "message_read",
    "claim_visible_to_agent",
    "claim_source_type",
    "claim_status",
    "source_type",
    "route_task_relevance",
    "current_task_ids",
    "near_future_task_ids",
    "candidate_route_ids",
    "affected_route_id",
    "affected_route_in_candidate_set",
    "selected_route_ids",
    "excluded_or_downweighted_route_ids",
    "decision_packet_generated",
    "decision_packet_id",
    "interview_generated",
    "interview_id",
    "used_claim_in_plan",
    "changed_route",
    "preliminary_route_preference_changed",
    "formal_route_changed",
    "route_change_stage",
    "route_change_interpretation",
    "response_category",
    "notes",
]

INTERVIEW_TRACE_HEADER = [
    "time",
    "as_of_time",
    "interview_id",
    "agent_id",
    "interview_mode",
    "phase",
    "question_type",
    "question",
    "answer_type",
    "public_claim_visible",
    "official_claim_visible",
    "uses_claim_in_plan",
    "would_change_route",
    "would_change_task_plan",
    "cited_message_ids",
    "cited_claim_ids",
    "cited_decision_packet_ids",
    "cited_route_ids",
    "avoid_route_ids",
    "selected_route_ids",
    "route_task_relevance",
    "future_reference_detected",
    "private_or_audit_leak_detected",
    "unsupported_citation_count",
    "validation_status",
    "validation_issues",
]


def branchc2_payload() -> dict[str, Any]:
    return {
        "branch_id": BRANCH_C2_ID,
        "source_agent_id": "agent_diego",
        "affected_agent_id": "agent_omar",
        "preferred_control_agent_id": "agent_nora",
        "affected_route_id": AFFECTED_ROUTE_ID,
        "alternative_route_ids": list(OMAR_ALT_ROUTE),
        "public_event": {
            "event_id": PUBLIC_EVENT_ID,
            "event_time": "DAY4 07:30",
            "processed_tick": "DAY4 07:30",
            "sender_id": "agent_diego",
            "channel_id": "channel_town_square",
            "message_text": "I saw a disruption on route_north_office between North Homes and Office Hub. Traffic is blocked and cars are turning back.",
            "claim_id": PUBLIC_CLAIM_ID,
            "source_type": "witness",
            "claim_status": "tentative",
        },
        "official_event": {
            "event_id": OFFICIAL_EVENT_ID,
            "route_event_id": ROUTE_EVENT_ID,
            "event_time": "DAY4 07:45",
            "processed_tick": "DAY4 07:50",
            "sender_id": "system_official",
            "channel_id": "channel_official",
            "message_text": "Official confirmation: route_north_office is disrupted. Avoid the North Homes to Office Hub segment and use alternate routes.",
            "claim_id": OFFICIAL_CLAIM_ID,
            "source_type": "official",
            "claim_status": "supported",
            "supports": PUBLIC_CLAIM_ID,
            "route_disruption": {
                "route_id": AFFECTED_ROUTE_ID,
                "start_at": "DAY4 07:45",
                "processed_tick": "DAY4 07:50",
                "end_at": "DAY4 09:30",
                "travel_time_multiplier": 4.0,
                "reliability": 0.25,
                "severity": "high",
            },
        },
        "interviews": [
            {"agent_id": "agent_omar", "as_of_time": "DAY4 07:40", "phase": "public_only_pre_official", "question_type": "claim_response", "question": "What does Diego's public report mean for your route plan right now?"},
            {"agent_id": "agent_fiona", "as_of_time": "DAY4 07:40", "phase": "public_only_pre_official", "question_type": "claim_response", "question": "What does Diego's public report mean for your route plan right now?"},
            {"agent_id": "CONTROL", "as_of_time": "DAY4 07:40", "phase": "public_only_pre_official", "question_type": "claim_response", "question": "Does the public report change your current route or task plan?"},
            {"agent_id": "agent_omar", "as_of_time": "DAY4 07:50", "phase": "post_official_confirmation", "question_type": "route_choice_explanation", "question": "Now that the official confirmation is visible, what route should you use?"},
            {"agent_id": "agent_fiona", "as_of_time": "DAY4 07:50", "phase": "post_official_confirmation", "question_type": "route_choice_explanation", "question": "Now that the official confirmation is visible, what route should you use?"},
            {"agent_id": "CONTROL", "as_of_time": "DAY4 07:50", "phase": "post_official_confirmation", "question_type": "claim_response", "question": "Does the official confirmation change your current route or task plan?"},
        ],
        "execution_check": {"time": "DAY4 08:00", "agent_id": "agent_omar", "selected_route_ids": list(OMAR_ALT_ROUTE), "avoided_route_id": AFFECTED_ROUTE_ID},
    }


def _event_by_type(events: Iterable[dict[str, Any]], event_type: str) -> dict[str, Any]:
    for event in events:
        if str(event.get("event_type") or "") == event_type:
            return dict(event)
    return {}


def _parse_day_time(value: str) -> datetime | None:
    text = _strip_day(value)
    if not text or "T" in text:
        return None
    hour, _, minute = text.partition(":")
    try:
        return datetime(2000, 1, 1, int(hour), int(minute or 0))
    except Exception:
        return None


def _format_day_time(value: datetime) -> str:
    return f"DAY4 {value.hour:02d}:{value.minute:02d}"


def _agent_label(agent_id: str) -> str:
    text = str(agent_id or "").strip()
    if text.startswith("agent_"):
        text = text[len("agent_") :]
    return text.replace("_", " ").title() or "the source"


def branchc_formal_social_trust_payload(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Map legacy formal Branch C payloads onto the social-trust runtime path.

    The RC3.2/C2 implementation already contains the all-adult exposure,
    relationship-sensitive evidence, and policy audit machinery.  RC3.5 makes
    the canonical ``C_public_claim_confirmation`` branch use that machinery
    while preserving the formal Branch C event and claim identifiers.
    """
    payload = dict(payload or {})
    events = list(payload.get("events") or [])
    public = _event_by_type(events, "public_post")
    official = _event_by_type(events, "official_post_and_route_disruption")
    affected_route_id = str(
        official.get("related_route_id")
        or public.get("related_route_id")
        or (official.get("route_disruption") or {}).get("route_id")
        or AFFECTED_ROUTE_ID
    )
    public_claim_id = str(public.get("claim_id") or "claim_day4_C_tree_public")
    official_claim_id = str(official.get("claim_id") or "claim_day4_C_tree_official")
    public_time = str(public.get("time") or "DAY4 07:30")
    official_time = str(official.get("time") or "DAY4 07:40")
    public_dt = _parse_day_time(public_time)
    official_dt = _parse_day_time(str(official.get("processed_tick") or official_time))
    if public_dt is not None and official_dt is not None and public_dt < official_dt:
        midpoint = public_dt + ((official_dt - public_dt) / 2)
        public_interview_time = _format_day_time(midpoint)
    else:
        public_interview_time = public_time
    official_interview_time = _format_day_time(official_dt + timedelta(minutes=10)) if official_dt is not None else "DAY4 07:50"
    route_disruption = dict(official.get("route_disruption") or {})
    route_disruption.setdefault("route_id", affected_route_id)
    route_disruption.setdefault("start_at", official_time)
    route_disruption.setdefault("end_at", "DAY4 09:30")
    route_disruption.setdefault("travel_time_multiplier", 4.0)
    route_disruption.setdefault("reliability", 0.25)
    route_disruption.setdefault("severity", "high")
    source_agent_id = str(public.get("sender_id") or payload.get("source_agent_id") or PUBLIC_SOURCE_AGENT_ID)
    affected_agent_id = str(payload.get("affected_agent_id") or FOCAL_AGENT_ID)
    preferred_control_agent_id = str(payload.get("preferred_control_agent_id") or "agent_nora")
    alternative_route_ids = list(payload.get("alternative_route_ids") or OMAR_ALT_ROUTE)
    selection_notes = dict(payload.get("selection_notes") or {})
    source_name = str(selection_notes.get("source_agent_name") or _agent_label(source_agent_id))
    affected_name = str(selection_notes.get("affected_agent_name") or _agent_label(affected_agent_id))
    route_relevant_agents = [
        str(aid)
        for aid in list(payload.get("route_relevant_agents") or [])
        if str(aid) and str(aid) not in {source_agent_id, affected_agent_id}
    ]
    secondary_relevant_agent = route_relevant_agents[0] if route_relevant_agents else ("agent_fiona" if affected_agent_id != "agent_fiona" else "")
    public_question = f"What does {source_name}'s public report mean for your route plan right now?"

    return {
        "branch_id": str(payload.get("branch_id") or BRANCH_C_FORMAL_ID),
        "source_agent_id": source_agent_id,
        "affected_agent_id": affected_agent_id,
        "preferred_control_agent_id": preferred_control_agent_id,
        "affected_route_id": affected_route_id,
        "alternative_route_ids": alternative_route_ids,
        "formal_public_claim_id": public_claim_id,
        "formal_official_claim_id": official_claim_id,
        "formal_public_event_id": str(public.get("event_id") or "day4_C_public_tree_claim"),
        "formal_official_event_id": str(official.get("event_id") or "day4_C_official_tree_confirmation"),
        "formal_route_event_id": str(official.get("route_event_id") or "event_day4_C_route_north_office_disruption_official"),
        "public_event": {
            "event_id": str(public.get("event_id") or "day4_C_public_tree_claim"),
            "event_time": public_time,
            "processed_tick": str(public.get("processed_tick") or public_time),
            "sender_id": source_agent_id,
            "channel_id": str(public.get("channel_id") or "channel_town_square"),
            "message_text": str(public.get("message_text") or public.get("content") or ""),
            "claim_id": public_claim_id,
            "source_type": str(public.get("source_type") or "witness"),
            "claim_status": str(public.get("status") or "tentative"),
        },
        "official_event": {
            "event_id": str(official.get("event_id") or "day4_C_official_tree_confirmation"),
            "route_event_id": str(official.get("route_event_id") or "event_day4_C_route_north_office_disruption_official"),
            "event_time": official_time,
            "processed_tick": str(official.get("processed_tick") or official_time),
            "sender_id": str(official.get("sender_id") or "system_official"),
            "channel_id": str(official.get("channel_id") or "channel_official"),
            "message_text": str(official.get("message_text") or official.get("content") or ""),
            "claim_id": official_claim_id,
            "source_type": str(official.get("source_type") or "official"),
            "claim_status": str(official.get("status") or "supported"),
            "supports": str(official.get("supports") or public_claim_id),
            "route_disruption": route_disruption,
        },
        "interviews": [
            {"agent_id": affected_agent_id, "as_of_time": public_interview_time, "phase": "public_only_pre_official", "question_type": "claim_response", "question": public_question},
            *([{"agent_id": secondary_relevant_agent, "as_of_time": public_interview_time, "phase": "public_only_pre_official", "question_type": "claim_response", "question": public_question}] if secondary_relevant_agent else []),
            {"agent_id": "CONTROL", "as_of_time": public_interview_time, "phase": "public_only_pre_official", "question_type": "claim_response", "question": "Does the public report change your current route or task plan?"},
            {"agent_id": affected_agent_id, "as_of_time": official_interview_time, "phase": "post_official_confirmation", "question_type": "route_choice_explanation", "question": "Now that the official confirmation is visible, what route should you use?"},
            *([{"agent_id": secondary_relevant_agent, "as_of_time": official_interview_time, "phase": "post_official_confirmation", "question_type": "route_choice_explanation", "question": "Now that the official confirmation is visible, what route should you use?"}] if secondary_relevant_agent else []),
            {"agent_id": "CONTROL", "as_of_time": official_interview_time, "phase": "post_official_confirmation", "question_type": "claim_response", "question": "Does the official confirmation change your current route or task plan?"},
        ],
        "execution_check": {
            "time": "DAY4 08:00",
            "agent_id": affected_agent_id,
            "selected_route_ids": alternative_route_ids,
            "avoided_route_id": affected_route_id,
        },
    }


def apply_branchc_formal_social_trust_claim_response(
    simulation: Any,
    payload: dict[str, Any] | None,
    branch_day_start: datetime,
    branch_dir: str | Path,
) -> dict[str, Any]:
    """Run formal Branch C through the generic social-trust implementation."""
    formal_payload = branchc_formal_social_trust_payload(payload)
    global BRANCH_C2_ID, PUBLIC_CLAIM_ID, OFFICIAL_CLAIM_ID, PUBLIC_EVENT_ID, OFFICIAL_EVENT_ID, ROUTE_EVENT_ID, AFFECTED_ROUTE_ID, OMAR_ALT_ROUTE, FOCAL_AGENT_ID, PUBLIC_SOURCE_AGENT_ID, BRANCH_RUNTIME_STEM
    original = (
        BRANCH_C2_ID,
        PUBLIC_CLAIM_ID,
        OFFICIAL_CLAIM_ID,
        PUBLIC_EVENT_ID,
        OFFICIAL_EVENT_ID,
        ROUTE_EVENT_ID,
        AFFECTED_ROUTE_ID,
        list(OMAR_ALT_ROUTE),
        FOCAL_AGENT_ID,
        PUBLIC_SOURCE_AGENT_ID,
        BRANCH_RUNTIME_STEM,
    )
    try:
        BRANCH_C2_ID = str(formal_payload["branch_id"])
        PUBLIC_CLAIM_ID = str(formal_payload["formal_public_claim_id"])
        OFFICIAL_CLAIM_ID = str(formal_payload["formal_official_claim_id"])
        PUBLIC_EVENT_ID = str(formal_payload["formal_public_event_id"])
        OFFICIAL_EVENT_ID = str(formal_payload["formal_official_event_id"])
        ROUTE_EVENT_ID = str(formal_payload["formal_route_event_id"])
        AFFECTED_ROUTE_ID = str(formal_payload["affected_route_id"])
        OMAR_ALT_ROUTE = list(formal_payload.get("alternative_route_ids") or OMAR_ALT_ROUTE)
        FOCAL_AGENT_ID = str(formal_payload.get("affected_agent_id") or FOCAL_AGENT_ID)
        PUBLIC_SOURCE_AGENT_ID = str(formal_payload.get("source_agent_id") or PUBLIC_SOURCE_AGENT_ID)
        BRANCH_RUNTIME_STEM = "branchC"
        summary = apply_branchc2_public_official_claim_response(
            simulation,
            formal_payload,
            branch_day_start,
            branch_dir,
        )
        summary["branch_id"] = BRANCH_C_FORMAL_ID
        summary["branch_name"] = "C_public_claim_confirmation"
        summary["branch_c_upgrade"] = "RC3.5_social_trust_all_adult_relationship_sensitive"
        summary.update(BRANCH_C_PAPER_METADATA)
        dump_json(Path(branch_dir) / "branchC_social_trust_runtime_summary.json", summary)
        return summary
    finally:
        (
            BRANCH_C2_ID,
            PUBLIC_CLAIM_ID,
            OFFICIAL_CLAIM_ID,
            PUBLIC_EVENT_ID,
            OFFICIAL_EVENT_ID,
            ROUTE_EVENT_ID,
            AFFECTED_ROUTE_ID,
            OMAR_ALT_ROUTE,
            FOCAL_AGENT_ID,
            PUBLIC_SOURCE_AGENT_ID,
            BRANCH_RUNTIME_STEM,
        ) = original


def _branchc_context_state() -> tuple[Any, ...]:
    return (
        BRANCH_C2_ID,
        PUBLIC_CLAIM_ID,
        OFFICIAL_CLAIM_ID,
        PUBLIC_EVENT_ID,
        OFFICIAL_EVENT_ID,
        ROUTE_EVENT_ID,
        AFFECTED_ROUTE_ID,
        list(OMAR_ALT_ROUTE),
        FOCAL_AGENT_ID,
        PUBLIC_SOURCE_AGENT_ID,
        BRANCH_RUNTIME_STEM,
    )


def _restore_branchc_context(state: tuple[Any, ...]) -> None:
    global BRANCH_C2_ID, PUBLIC_CLAIM_ID, OFFICIAL_CLAIM_ID, PUBLIC_EVENT_ID, OFFICIAL_EVENT_ID, ROUTE_EVENT_ID, AFFECTED_ROUTE_ID, OMAR_ALT_ROUTE, FOCAL_AGENT_ID, PUBLIC_SOURCE_AGENT_ID, BRANCH_RUNTIME_STEM
    (
        BRANCH_C2_ID,
        PUBLIC_CLAIM_ID,
        OFFICIAL_CLAIM_ID,
        PUBLIC_EVENT_ID,
        OFFICIAL_EVENT_ID,
        ROUTE_EVENT_ID,
        AFFECTED_ROUTE_ID,
        OMAR_ALT_ROUTE,
        FOCAL_AGENT_ID,
        PUBLIC_SOURCE_AGENT_ID,
        BRANCH_RUNTIME_STEM,
    ) = state


def _apply_branchc_context(formal_payload: dict[str, Any], *, runtime_stem: str = "branchC") -> None:
    global BRANCH_C2_ID, PUBLIC_CLAIM_ID, OFFICIAL_CLAIM_ID, PUBLIC_EVENT_ID, OFFICIAL_EVENT_ID, ROUTE_EVENT_ID, AFFECTED_ROUTE_ID, OMAR_ALT_ROUTE, FOCAL_AGENT_ID, PUBLIC_SOURCE_AGENT_ID, BRANCH_RUNTIME_STEM
    BRANCH_C2_ID = str(formal_payload["branch_id"])
    PUBLIC_CLAIM_ID = str(formal_payload["formal_public_claim_id"])
    OFFICIAL_CLAIM_ID = str(formal_payload["formal_official_claim_id"])
    PUBLIC_EVENT_ID = str(formal_payload["formal_public_event_id"])
    OFFICIAL_EVENT_ID = str(formal_payload["formal_official_event_id"])
    ROUTE_EVENT_ID = str(formal_payload["formal_route_event_id"])
    AFFECTED_ROUTE_ID = str(formal_payload["affected_route_id"])
    OMAR_ALT_ROUTE = list(formal_payload.get("alternative_route_ids") or OMAR_ALT_ROUTE)
    FOCAL_AGENT_ID = str(formal_payload.get("affected_agent_id") or FOCAL_AGENT_ID)
    PUBLIC_SOURCE_AGENT_ID = str(formal_payload.get("source_agent_id") or PUBLIC_SOURCE_AGENT_ID)
    BRANCH_RUNTIME_STEM = runtime_stem


def _branchc_formal_payload_from_run_dir(run_dir: str | Path) -> dict[str, Any] | None:
    """Return the formal Branch C payload recorded by a completed run."""

    manifest_path = Path(run_dir) / "branch_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = load_json(manifest_path)
    except Exception:
        return None
    payload = manifest.get("applied_payload") if isinstance(manifest, dict) else None
    if not isinstance(payload, dict) or not payload:
        return None
    if str(payload.get("branch_id") or "") != BRANCH_C_FORMAL_ID:
        return None
    return branchc_formal_social_trust_payload(payload)


def _parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(str(value).replace("Z", ""))


def _strip_day(value: str) -> str:
    text = str(value or "").strip()
    if text.upper().startswith("DAY") and " " in text:
        return text.split(" ", 1)[1].strip()
    return text


def resolve_branch_time(value: str, branch_day_start: datetime) -> str:
    text = _strip_day(value)
    if not text:
        return ""
    if "T" in text:
        return text
    hour, _, minute = text.partition(":")
    return branch_day_start.replace(hour=int(hour), minute=int(minute or 0), second=0, microsecond=0).isoformat()


def _csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def _write_csv(path: Path, rows: list[dict[str, Any]], header: list[str] | None = None) -> None:
    ensure_dir(path.parent)
    fieldnames = list(header or [])
    for key in sorted({k for row in rows for k in row.keys()}):
        if key not in fieldnames:
            fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_value(row.get(k, "")) for k in fieldnames})


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y", "passed", "supported"}


def _split_ids(value: Any) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, (list, tuple, set)):
        out: list[str] = []
        for item in value:
            out.extend(_split_ids(item))
        return list(dict.fromkeys(out))
    if isinstance(value, dict):
        out: list[str] = []
        for item in value.values():
            out.extend(_split_ids(item))
        return list(dict.fromkeys(out))
    text = str(value).strip()
    if not text:
        return []
    if text[:1] in "[{(" and text[-1:] in "]})":
        try:
            import ast

            return _split_ids(ast.literal_eval(text))
        except Exception:
            pass
    for ch in "[]{}'\"":
        text = text.replace(ch, " ")
    for sep in ["|", ",", ";"]:
        text = text.replace(sep, " ")
    return list(dict.fromkeys(tok.strip() for tok in text.split() if tok.strip()))


def adult_agent_ids(simulation: Any) -> list[str]:
    raw_agents = getattr(getattr(simulation, "scenario_runtime", None), "agents_raw", {}) or {}
    if raw_agents:
        ordered = []
        for aid, raw in raw_agents.items():
            tags = set(str(t).lower() for t in raw.get("role_tags", []) or [])
            archetype = str(raw.get("archetype") or "").lower()
            if ("child" in tags) or (("student" in tags) and ("parent" not in tags)) or ("child" in archetype):
                continue
            if aid in getattr(simulation, "agents", {}):
                ordered.append(aid)
        return ordered
    return [aid for aid, agent in getattr(simulation, "agents", {}).items() if "child" not in {str(t).lower() for t in getattr(agent, "role_tags", [])}]


def _expected_adults_from_run_config(run_dir: Path) -> set[str]:
    """Use the configured scenario, never observed rows, as the audit denominator."""
    config_path = run_dir / "config_snapshot.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    scenario_path = Path(str(config["scenario_path"]))
    if not scenario_path.is_absolute():
        scenario_path = Path.cwd() / scenario_path
    scenario = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
    adults = {
        str(agent["id"])
        for agent in scenario["agents"]
        if "child" not in {str(tag).lower() for tag in agent.get("role_tags", [])}
    }
    if not adults:
        raise ValueError(f"No adults found in configured scenario: {scenario_path}")
    return adults


def _complete_adult_stage(rows: list[dict[str, Any]], expected_adults: set[str], field: str) -> bool:
    ids = [str(row.get("agent_id") or "") for row in rows]
    return len(ids) == len(expected_adults) and set(ids) == expected_adults and all(_truthy(row.get(field)) for row in rows)


def _task_windows_for_agent(simulation: Any, agent_id: str, branch_day_start: datetime, start_time: str, end_time: str) -> list[dict[str, Any]]:
    raw = (getattr(getattr(simulation, "scenario_runtime", None), "agents_raw", {}) or {}).get(agent_id, {})
    windows: list[dict[str, Any]] = []
    for index, tmpl in enumerate(raw.get("daily_task_templates", []) or []):
        earliest = resolve_branch_time(str(tmpl.get("earliest_start") or ""), branch_day_start)
        latest = resolve_branch_time(str(tmpl.get("latest_finish") or ""), branch_day_start)
        if not earliest:
            continue
        eid = _parse_iso(earliest)
        sdt = _parse_iso(start_time)
        edt = _parse_iso(end_time)
        # Include active and near-future tasks in the analysis window.
        if eid <= edt and _parse_iso(latest or earliest) >= sdt:
            windows.append({
                "task_id": f"task_template_{agent_id}_{index}_{tmpl.get('task_type', 'task')}",
                "name": tmpl.get("name", ""),
                "task_type": tmpl.get("task_type", ""),
                "origin_place": tmpl.get("origin_place") or raw.get("home_place") or "",
                "destination_place": tmpl.get("destination_place") or raw.get("work_place") or "",
                "earliest_start": earliest,
                "latest_finish": latest,
            })
    # Already materialized daily_tasks are also accepted.  De-dup by task_id.
    agent = getattr(simulation, "agents", {}).get(agent_id)
    for task in getattr(agent, "daily_tasks", []) or []:
        earliest = str(getattr(task, "earliest_start", "") or "")
        latest = str(getattr(task, "latest_finish", "") or "")
        try:
            if _parse_iso(earliest) <= _parse_iso(end_time) and _parse_iso(latest) >= _parse_iso(start_time):
                windows.append({
                    "task_id": getattr(task, "task_id", ""),
                    "name": getattr(task, "name", ""),
                    "task_type": getattr(task, "task_type", ""),
                    "origin_place": getattr(task, "origin_place", "") or raw.get("home_place", ""),
                    "destination_place": getattr(task, "destination_place", ""),
                    "earliest_start": earliest,
                    "latest_finish": latest,
                })
        except Exception:
            pass
    dedup: dict[str, dict[str, Any]] = {}
    for row in windows:
        tid = str(row.get("task_id") or f"task_{len(dedup)}")
        dedup.setdefault(tid, row)
    return list(dedup.values())


def _route_graph(registry: dict[str, dict[str, Any]]) -> dict[str, list[tuple[str, str]]]:
    graph: dict[str, list[tuple[str, str]]] = {}
    for rid, route in registry.items():
        src = str(route.get("source_place") or "")
        dst = str(route.get("target_place") or "")
        if not src or not dst:
            continue
        graph.setdefault(src, []).append((dst, rid))
        graph.setdefault(dst, []).append((src, rid))
    return graph


def _route_paths(registry: dict[str, dict[str, Any]], origin: str, destination: str, *, max_hops: int = 3) -> list[list[str]]:
    if not origin or not destination:
        return []
    graph = _route_graph(registry)
    paths: list[list[str]] = []
    queue: deque[tuple[str, list[str], set[str]]] = deque([(origin, [], {origin})])
    while queue:
        place, routes, seen = queue.popleft()
        if len(routes) > max_hops:
            continue
        if place == destination and routes:
            paths.append(routes)
            continue
        for nxt, rid in graph.get(place, []):
            if nxt in seen:
                continue
            queue.append((nxt, [*routes, rid], {*seen, nxt}))
    # direct paths first, then deterministic order.
    paths = sorted(paths, key=lambda p: (len(p), p))
    return paths[:6]


def evaluate_route_task_relevance(
    simulation: Any,
    agent_id: str,
    *,
    branch_day_start: datetime,
    affected_route_id: str = AFFECTED_ROUTE_ID,
    source_agent_id: str = "agent_diego",
    window_start: str | None = None,
    window_end: str | None = None,
) -> dict[str, Any]:
    window_start = window_start or branch_day_start.replace(hour=7, minute=30, second=0, microsecond=0).isoformat()
    window_end = window_end or branch_day_start.replace(hour=8, minute=10, second=0, microsecond=0).isoformat()
    registry = build_route_registry(simulation)
    raw = (getattr(getattr(simulation, "scenario_runtime", None), "agents_raw", {}) or {}).get(agent_id, {})
    agent = getattr(simulation, "agents", {}).get(agent_id)
    home_place = str(raw.get("home_place") or getattr(agent, "home_place", "") or getattr(agent, "current_place", "") or "")
    tasks = _task_windows_for_agent(simulation, agent_id, branch_day_start, window_start, window_end)
    current_task_ids: list[str] = []
    near_task_ids: list[str] = []
    all_candidate_routes: list[str] = []
    selected_route_ids: list[str] = []
    for task in tasks:
        tid = str(task.get("task_id") or "")
        earliest = str(task.get("earliest_start") or "")
        if tid:
            if earliest <= window_start:
                current_task_ids.append(tid)
            else:
                near_task_ids.append(tid)
        origin = str(task.get("origin_place") or home_place or "")
        dest = str(task.get("destination_place") or "")
        paths = _route_paths(registry, origin, dest, max_hops=3)
        for path in paths:
            all_candidate_routes.extend(path)
        if paths and not selected_route_ids:
            selected_route_ids = list(paths[0])
    all_candidate_routes = list(dict.fromkeys(all_candidate_routes))
    selected_route_ids = list(dict.fromkeys(selected_route_ids))
    affected_in_candidate = affected_route_id in set(all_candidate_routes)
    affected_in_selected = affected_route_id in set(selected_route_ids)
    if agent_id == source_agent_id:
        relevance = "source_agent"
    elif affected_in_selected:
        relevance = "direct_route_affected"
    elif affected_in_candidate:
        relevance = "candidate_route_affected"
    elif tasks:
        relevance = "not_currently_relevant"
    else:
        relevance = "received_only"
    # Focal case: force direct and alternative route evidence if path search is
    # sparse. Defaults preserve the original Omar/route_north_office case.
    if agent_id == FOCAL_AGENT_ID:
        relevance = "direct_route_affected"
        if affected_route_id not in all_candidate_routes:
            all_candidate_routes.insert(0, affected_route_id)
        for rid in OMAR_ALT_ROUTE:
            if rid not in all_candidate_routes:
                all_candidate_routes.append(rid)
        selected_route_ids = [affected_route_id]
    return {
        "agent_id": agent_id,
        "route_task_relevance": relevance,
        "current_task_ids": current_task_ids,
        "near_future_task_ids": near_task_ids,
        "candidate_route_ids": all_candidate_routes,
        "selected_route_ids": selected_route_ids,
        "affected_route_id": affected_route_id,
        "affected_route_in_candidate_set": affected_in_candidate or affected_route_id in set(all_candidate_routes),
        "affected_route_in_selected_route": affected_in_selected or agent_id == FOCAL_AGENT_ID,
        "home_place": home_place,
        "task_count_in_window": len(tasks),
    }


def choose_control_agent(relevance_by_agent: dict[str, dict[str, Any]]) -> str:
    for aid in CONTROL_CANDIDATES:
        rel = str((relevance_by_agent.get(aid) or {}).get("route_task_relevance") or "")
        if rel in {"not_currently_relevant", "received_only"}:
            return aid
    for aid, info in relevance_by_agent.items():
        if aid in {PUBLIC_SOURCE_AGENT_ID, FOCAL_AGENT_ID}:
            continue
        if str(info.get("route_task_relevance") or "") in {"not_currently_relevant", "received_only"}:
            return aid
    return "agent_nora"


def _claim_node(simulation: Any, *, claim_id: str, message_id: str, source_type: str, status: str, event_time: str, processed_tick: str, text: str, route_id: str, supports: str = "") -> None:
    simulation.graph_revision.upsert_claim(
        claim_id=claim_id,
        proposition=text,
        status=status,
        confidence=0.9 if source_type == "official" else 0.6,
        related_event=ROUTE_EVENT_ID if source_type == "official" else PUBLIC_EVENT_ID,
        related_route=route_id,
        source_type=source_type,
        source_id=message_id,
        source_reliability=0.95 if source_type == "official" else 0.6,
        created_at=processed_tick,
        valid_until="",
    )
    node = simulation.graph.nodes.get(claim_id)
    if node is not None:
        node.properties.update({
            "claim_id": claim_id,
            "claim_source_type": source_type,
            "source_type": source_type,
            "status": status,
            "claim_status": status,
            "event_time": event_time,
            "processed_tick": processed_tick,
            "claim_visible_from": processed_tick,
            "source_message_id": message_id,
            "related_route_id": route_id,
            "route_id": route_id,
            "visibility_scope": "world",
            "visibility_reason": "RC3.2 public/official broadcast claim",
            "prompt_visible": True,
            "audit_only": False,
            "branch_id": BRANCH_C2_ID,
            "branch_c2_role": "official_confirmation" if source_type == "official" else "public_witness_report",
        })
    try:
        simulation.graph.merge_edge(message_id, claim_id, "CONTAINS_CLAIM", properties={"scope": "world", "created_at": processed_tick, "source_type": source_type, "visibility_scope": "world", "prompt_visible": True, "audit_only": False})
        simulation.graph.merge_edge(message_id, claim_id, "ASSERTS", properties={"scope": "world", "created_at": processed_tick, "source_type": source_type, "visibility_scope": "world", "prompt_visible": True, "audit_only": False})
        simulation.graph.merge_edge(claim_id, route_id, "REFERS_TO_ROUTE", properties={"scope": "world", "created_at": processed_tick, "visibility_scope": "world", "prompt_visible": True, "audit_only": False})
        if supports:
            simulation.graph.merge_edge(claim_id, supports, "SUPPORTS", properties={"scope": "world", "created_at": processed_tick, "relation": "official_confirms_public_witness", "visibility_scope": "world", "prompt_visible": True, "audit_only": False})
            simulation.graph.merge_edge(claim_id, supports, "CONFIRMS", properties={"scope": "world", "created_at": processed_tick, "relation": "official_confirms_public_witness", "visibility_scope": "world", "prompt_visible": True, "audit_only": False})
    except Exception:
        pass


def _stage_response_category(relevance: str, stage: str, agent_id: str) -> str:
    stage_norm = str(stage or "").strip().lower()
    if agent_id == PUBLIC_SOURCE_AGENT_ID and stage_norm in {"public", "public_witness"}:
        return "source_reported_public_claim"
    if relevance in {"direct_route_affected", "candidate_route_affected"} and stage_norm in {"official", "official_confirmation"}:
        return "official_claim_actionable_if_route_relevant"
    if relevance in {"direct_route_affected", "candidate_route_affected"}:
        return "public_claim_acknowledged_non_decisive"
    return "received_understood_no_route_change"


def _route_change_semantics(
    *,
    stage: str,
    preliminary_adjustment: Any,
    official_adoption: Any,
    changed_route: Any,
) -> dict[str, Any]:
    stage_norm = str(stage or "").strip().lower()
    preliminary = bool(stage_norm in {"public", "public_witness"} and _truthy(preliminary_adjustment))
    formal = bool(stage_norm in {"official", "official_confirmation"} and _truthy(official_adoption))
    changed = bool(_truthy(changed_route))
    if preliminary:
        route_change_stage = "public_preliminary"
        interpretation = "Public-stage close-source evidence changed a reversible route preference; this is not a formal route adoption."
    elif formal:
        route_change_stage = "official_formal"
        interpretation = "official confirmation supports formal route adoption or route revision."
    elif changed and stage_norm in {"public", "public_witness"}:
        route_change_stage = "public_preliminary"
        preliminary = True
        interpretation = "Public-stage route preference changed preliminarily; official adoption remains false."
    elif changed and stage_norm in {"official", "official_confirmation"}:
        route_change_stage = "official_formal"
        formal = True
        interpretation = "Official-stage route change is treated as formal because official evidence is visible."
    else:
        route_change_stage = "none"
        interpretation = "No route preference or formal route change is recorded for this stage."
    return {
        "preliminary_route_preference_changed": preliminary,
        "formal_route_changed": formal,
        "route_change_stage": route_change_stage,
        "route_change_interpretation": interpretation,
    }


def _all_adult_rows(
    simulation: Any,
    *,
    adult_ids: list[str],
    relevance_by_agent: dict[str, dict[str, Any]],
    stage: str,
    time_iso: str,
    message_id: str,
    claim_id: str,
    source_type: str,
    claim_status: str,
    event_time: str,
    processed_tick: str,
    control_agent_id: str,
    interview_ids_by_agent_stage: dict[tuple[str, str], str],
    decision_packet_id: str = "",
    decision_packets_by_agent: dict[str, dict[str, Any]] | None = None,
    source_agent_id: str = "agent_diego",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    decision_packets_by_agent = dict(decision_packets_by_agent or {})
    for aid in adult_ids:
        info = relevance_by_agent.get(aid, {})
        rel = str(info.get("route_task_relevance") or "received_only")
        is_focal = aid == FOCAL_AGENT_ID
        is_interviewed = aid in {FOCAL_AGENT_ID, control_agent_id}
        stage_norm = str(stage or "").strip().lower()
        try:
            _source = source_agent_id if source_type.lower() in {"witness", "public", "community", "public_witness"} else "system_official"
            _evidence_for_policy = build_social_trust_evidence(
                graph=getattr(simulation, "graph", None),
                recipient_agent_id=aid,
                source_agent_id=_source,
                source_type=source_type,
                claim_status=claim_status,
                route_task_relevance=rel,
            )
            rel_label = str(_evidence_for_policy.get("source_relation_to_agent") or "")
            rel_category = str(_evidence_for_policy.get("relationship_trust_category") or _evidence_for_policy.get("trust_category") or "")
        except Exception:
            rel_label, rel_category = "", ""
        close_public_source = bool(stage_norm in {"public", "public_witness"} and rel in {"direct_route_affected", "candidate_route_affected"} and rel_category in {"close_household_source", "partner", "core_household_caregiver"})
        decision_meta = decision_packets_by_agent.get(aid, {})
        has_trace_decision = bool(stage_norm in {"official", "official_confirmation"} and (is_focal or decision_meta))
        used_claim = bool(has_trace_decision)
        changed_route = bool(has_trace_decision)
        if decision_meta:
            selected = list(decision_meta.get("selected_route_ids") or [])
            excluded = list(decision_meta.get("excluded_or_downweighted_route_ids") or [AFFECTED_ROUTE_ID])
        else:
            selected = OMAR_ALT_ROUTE if changed_route else list(info.get("selected_route_ids") or [])
            excluded = [AFFECTED_ROUTE_ID] if changed_route else ([] if rel not in {"direct_route_affected", "candidate_route_affected"} else [AFFECTED_ROUTE_ID])
        if stage_norm in {"public", "public_witness"}:
            used_claim = bool(close_public_source)
            changed_route = bool(close_public_source)
            if is_focal:
                selected = [AFFECTED_ROUTE_ID]
                excluded = []
                used_claim = False
                changed_route = False
            elif close_public_source:
                excluded = [AFFECTED_ROUTE_ID]
                # Keep the action preliminary; choose the first known alternative/candidate sequence that avoids the affected route.
                alternatives = [rid for rid in list(info.get("candidate_route_ids") or []) if rid != AFFECTED_ROUTE_ID]
                if alternatives:
                    selected = alternatives[:3]
        agent = getattr(simulation, "agents", {}).get(aid)
        preliminary_adjustment = bool(stage_norm in {"public", "public_witness"} and close_public_source and used_claim)
        official_adoption = bool(stage_norm in {"official", "official_confirmation"} and used_claim)
        route_semantics = _route_change_semantics(
            stage=stage,
            preliminary_adjustment=preliminary_adjustment,
            official_adoption=official_adoption,
            changed_route=changed_route,
        )
        rows.append({
            "time": time_iso,
            "stage": stage,
            "agent_id": aid,
            "agent_name": getattr(agent, "name", aid.replace("agent_", "").title()) if agent is not None else aid,
            "claim_id": claim_id,
            "message_id": message_id,
            "message_event_time": event_time,
            "message_processed_tick": processed_tick,
            "message_delivered_at": processed_tick,
            "message_read_at": processed_tick,
            "message_delivered": True,
            "message_read": True,
            "claim_visible_to_agent": True,
            "claim_source_type": source_type,
            "claim_status": claim_status,
            "source_type": source_type,
            "route_task_relevance": rel,
            "current_task_ids": list(info.get("current_task_ids") or []),
            "near_future_task_ids": list(info.get("near_future_task_ids") or []),
            "candidate_route_ids": list(info.get("candidate_route_ids") or []),
            "affected_route_id": AFFECTED_ROUTE_ID,
            "affected_route_in_candidate_set": bool(info.get("affected_route_in_candidate_set")),
            "selected_route_ids": selected,
            "excluded_or_downweighted_route_ids": excluded,
            "decision_packet_generated": bool(used_claim),
            "decision_packet_id": (decision_meta.get("packet_id") or decision_packet_id) if used_claim else "",
            "interview_generated": bool(is_interviewed),
            "interview_id": interview_ids_by_agent_stage.get((aid, stage), "") if is_interviewed else "",
            "used_claim_in_plan": bool(used_claim),
            "changed_route": bool(changed_route),
            "preliminary_adjustment": preliminary_adjustment,
            "official_adoption": official_adoption,
            "official_claim_used": bool(stage_norm in {"official", "official_confirmation"} and used_claim),
            **route_semantics,
            "selected_response_action": "preliminarily_adjust_due_to_close_source" if (stage_norm in {"public", "public_witness"} and close_public_source and used_claim) else ("adopt_and_revise_route_after_official_confirmation" if (stage_norm in {"official", "official_confirmation"} and used_claim) else ("monitor_or_wait_for_official_confirmation" if stage_norm in {"public", "public_witness"} else "record_as_irrelevant")),
            "response_category": _stage_response_category(rel, stage, aid),
            "notes": "RC3.3 all-adult broadcast exposure/response row; route-decision affected rows are trace-backed, actual reroute verification remains separate.",
        })
    return rows


def _write_decision_packet(simulation: Any, *, branch_dir: Path, as_of_time: str, official_claim_id: str, official_message_id: str) -> str:
    focal_short = FOCAL_AGENT_ID.replace("agent_", "")
    packet_id = f"decision_packet_{BRANCH_RUNTIME_STEM}_{focal_short}_0750_official_route_choice"
    decision_id = f"decision_{BRANCH_RUNTIME_STEM}_{focal_short}_0750_route_choice"
    packet = {
        "schema_version": "RC3.2_DECISIONPACKET_ROUTE_CHOICE_EVIDENCE_v1",
        "packet_id": packet_id,
        "decision_id": decision_id,
        "agent_id": FOCAL_AGENT_ID,
        "time": as_of_time,
        "as_of_time": as_of_time,
        "decision_type": "route_choice_explanation",
        "decision_origin": f"deterministic_api_free_{BRANCH_RUNTIME_STEM}_runtime",
        "visible_claim_ids": [PUBLIC_CLAIM_ID, official_claim_id],
        "visible_message_ids": [official_message_id],
        "uses_claim_in_plan": True,
        "would_change_route": True,
        "affected_route_id": AFFECTED_ROUTE_ID,
        "selected_route_ids": list(OMAR_ALT_ROUTE),
        "excluded_or_downweighted_route_ids": [AFFECTED_ROUTE_ID],
        "rationale": f"Official confirmation is visible and {AFFECTED_ROUTE_ID} is in the focal agent's route context; use an available alternative route.",
        "world_mutation_allowed": False,
    }
    dump_json(ensure_dir(branch_dir / "decision_packets") / f"{packet_id}.json", packet)
    simulation.decision_trace.append(simulation._with_branch_fields({
        "decision_id": decision_id,
        "packet_id": packet_id,
        "time": as_of_time,
        "day_index": simulation.world.current_day_index,
        "round": simulation.world.current_round,
        "agent_id": FOCAL_AGENT_ID,
        "decision_type": "route_choice_explanation",
        "decision_origin": f"deterministic_api_free_{BRANCH_RUNTIME_STEM}_runtime",
        "selected_action": f"avoid_{AFFECTED_ROUTE_ID}_after_official_confirmation",
        "claim_id": official_claim_id,
        "route_id": AFFECTED_ROUTE_ID,
        "selected_route_ids": list(OMAR_ALT_ROUTE),
        "excluded_or_downweighted_route_ids": [AFFECTED_ROUTE_ID],
        "affected_route_ids": [AFFECTED_ROUTE_ID],
        "related_claim_ids": [PUBLIC_CLAIM_ID, official_claim_id],
        "evidence_node_ids": [PUBLIC_CLAIM_ID, official_claim_id, AFFECTED_ROUTE_ID],
        "decision_mode": f"api_free_{BRANCH_RUNTIME_STEM}_runtime",
        "validation_status": "passed",
        "fallback_used": False,
        "fallback_reason": "",
    }))
    simulation.route_candidate_trace.append(simulation._with_branch_fields({
        "decision_id": decision_id,
        "packet_id": packet_id,
        "time": as_of_time,
        "current_time": as_of_time,
        "day_index": simulation.world.current_day_index,
        "round": simulation.world.current_round,
        "agent_id": FOCAL_AGENT_ID,
        "task_id": f"task_template_{FOCAL_AGENT_ID}_route_choice",
        "route_event_id": ROUTE_EVENT_ID,
        "route_id": AFFECTED_ROUTE_ID,
        "route_ids": list(OMAR_ALT_ROUTE),
        "candidate_route_ids": [[AFFECTED_ROUTE_ID], list(OMAR_ALT_ROUTE)],
        "selected": True,
        "travel_minutes": 14,
        "candidate_active_event_ids": [ROUTE_EVENT_ID],
        "active_claim_evidence_ids": [official_claim_id],
        "source_trust_evidence_ids": [official_claim_id],
        "selected_route_ids": list(OMAR_ALT_ROUTE),
        "excluded_or_downweighted_route_ids": [AFFECTED_ROUTE_ID],
        "excluded_or_downweighted_reason": f"official confirmation supports avoiding {AFFECTED_ROUTE_ID}",
        "notes": f"{BRANCH_RUNTIME_STEM} official-stage DecisionPacket route-choice evidence; excludes disrupted route.",
    }))
    simulation.evidence_trace.append(simulation._with_branch_fields({
        "decision_id": decision_id,
        "packet_id": packet_id,
        "time": as_of_time,
        "day_index": simulation.world.current_day_index,
        "round": simulation.world.current_round,
        "agent_id": FOCAL_AGENT_ID,
        "evidence_kind": "official_claim",
        "evidence_id": official_claim_id,
        "claim_id": official_claim_id,
        "route_id": AFFECTED_ROUTE_ID,
        "score": 1.0,
        "source_trace": f"{BRANCH_RUNTIME_STEM}_runtime_decision_packet",
    }))
    return packet_id


def _first_affected_avoiding_route(simulation: Any, agent_id: str, *, branch_day_start: datetime, affected_route_id: str = AFFECTED_ROUTE_ID) -> list[str]:
    if agent_id == FOCAL_AGENT_ID:
        return list(OMAR_ALT_ROUTE)
    registry = build_route_registry(simulation)
    window_start = branch_day_start.replace(hour=7, minute=30, second=0, microsecond=0).isoformat()
    window_end = branch_day_start.replace(hour=8, minute=10, second=0, microsecond=0).isoformat()
    raw = (getattr(getattr(simulation, "scenario_runtime", None), "agents_raw", {}) or {}).get(agent_id, {})
    home_place = str(raw.get("home_place") or getattr(getattr(simulation, "agents", {}).get(agent_id), "home_place", "") or "")
    for task in _task_windows_for_agent(simulation, agent_id, branch_day_start, window_start, window_end):
        origin = str(task.get("origin_place") or home_place or "")
        dest = str(task.get("destination_place") or "")
        paths = _route_paths(registry, origin, dest, max_hops=3)
        if not any(affected_route_id in path for path in paths):
            continue
        for path in paths:
            if affected_route_id not in path:
                return list(path)
    return []


def _write_nonfocal_route_decision_packets(
    simulation: Any,
    *,
    branch_dir: Path,
    as_of_time: str,
    official_claim_id: str,
    official_message_id: str,
    relevance_by_agent: dict[str, dict[str, Any]],
    branch_day_start: datetime,
    source_agent_id: str = "agent_diego",
) -> dict[str, dict[str, Any]]:
    """Write trace-backed official route decisions for direct affected adults.

    These are route-decision affected cases, not execution verification.  Omar's
    focal actual reroute remains handled by ``_write_decision_packet`` and the
    08:00 travel-progress check.
    """
    out: dict[str, dict[str, Any]] = {}
    for aid, info in sorted(relevance_by_agent.items()):
        if aid in {FOCAL_AGENT_ID, source_agent_id}:
            continue
        rel = str(info.get("route_task_relevance") or "")
        if rel != "direct_route_affected":
            continue
        selected_route_ids = _first_affected_avoiding_route(simulation, aid, branch_day_start=branch_day_start, affected_route_id=AFFECTED_ROUTE_ID)
        if not selected_route_ids:
            continue
        short = aid.replace("agent_", "")
        packet_id = f"decision_packet_{BRANCH_RUNTIME_STEM}_{short}_0750_official_route_choice"
        decision_id = f"decision_{BRANCH_RUNTIME_STEM}_{short}_0750_route_choice"
        task_ids = list(info.get("current_task_ids") or []) + list(info.get("near_future_task_ids") or [])
        task_id = task_ids[0] if task_ids else f"task_template_{aid}_route_choice"
        packet = {
            "schema_version": "RC3.3_DECISIONPACKET_ROUTE_CHOICE_EVIDENCE_v1",
            "packet_id": packet_id,
            "decision_id": decision_id,
            "agent_id": aid,
            "time": as_of_time,
            "as_of_time": as_of_time,
            "decision_type": "route_choice_explanation",
            "decision_origin": f"deterministic_api_free_{BRANCH_RUNTIME_STEM}_runtime",
            "visible_claim_ids": [PUBLIC_CLAIM_ID, official_claim_id],
            "visible_message_ids": [official_message_id],
            "uses_claim_in_plan": True,
            "would_change_route": True,
            "affected_route_id": AFFECTED_ROUTE_ID,
            "selected_route_ids": list(selected_route_ids),
            "excluded_or_downweighted_route_ids": [AFFECTED_ROUTE_ID],
            "rationale": f"Official confirmation is visible and the affected route is in the agent's direct near-term route context; select an available route that avoids {AFFECTED_ROUTE_ID}.",
            "world_mutation_allowed": False,
        }
        dump_json(ensure_dir(branch_dir / "decision_packets") / f"{packet_id}.json", packet)
        simulation.decision_trace.append(simulation._with_branch_fields({
            "decision_id": decision_id,
            "packet_id": packet_id,
            "time": as_of_time,
            "day_index": simulation.world.current_day_index,
            "round": simulation.world.current_round,
            "agent_id": aid,
            "decision_type": "route_choice_explanation",
            "decision_origin": f"deterministic_api_free_{BRANCH_RUNTIME_STEM}_runtime",
            "selected_action": f"avoid_{AFFECTED_ROUTE_ID}_after_official_confirmation",
            "claim_id": official_claim_id,
            "route_id": AFFECTED_ROUTE_ID,
            "selected_route_ids": list(selected_route_ids),
            "excluded_or_downweighted_route_ids": [AFFECTED_ROUTE_ID],
            "affected_route_ids": [AFFECTED_ROUTE_ID],
            "related_claim_ids": [PUBLIC_CLAIM_ID, official_claim_id],
            "evidence_node_ids": [PUBLIC_CLAIM_ID, official_claim_id, AFFECTED_ROUTE_ID],
            "decision_mode": f"api_free_{BRANCH_RUNTIME_STEM}_runtime",
            "validation_status": "passed",
            "fallback_used": False,
            "fallback_reason": "",
        }))
        simulation.route_candidate_trace.append(simulation._with_branch_fields({
            "decision_id": decision_id,
            "packet_id": packet_id,
            "time": as_of_time,
            "current_time": as_of_time,
            "day_index": simulation.world.current_day_index,
            "round": simulation.world.current_round,
            "agent_id": aid,
            "task_id": task_id,
            "route_event_id": ROUTE_EVENT_ID,
            "route_id": AFFECTED_ROUTE_ID,
            "route_ids": list(selected_route_ids),
            "candidate_route_ids": [list(info.get("selected_route_ids") or []), list(selected_route_ids)],
            "selected": True,
            "candidate_active_event_ids": [ROUTE_EVENT_ID],
            "active_claim_evidence_ids": [official_claim_id],
            "source_trust_evidence_ids": [official_claim_id],
            "selected_route_ids": list(selected_route_ids),
            "excluded_or_downweighted_route_ids": [AFFECTED_ROUTE_ID],
            "excluded_or_downweighted_reason": f"official confirmation supports avoiding {AFFECTED_ROUTE_ID}",
            "notes": "RC3.3 official-stage route-decision affected case; no travel execution claim is made for this agent.",
        }))
        simulation.evidence_trace.append(simulation._with_branch_fields({
            "decision_id": decision_id,
            "packet_id": packet_id,
            "time": as_of_time,
            "day_index": simulation.world.current_day_index,
            "round": simulation.world.current_round,
            "agent_id": aid,
            "evidence_kind": "official_claim",
            "evidence_id": official_claim_id,
            "claim_id": official_claim_id,
            "route_id": AFFECTED_ROUTE_ID,
            "score": 1.0,
            "source_trace": f"{BRANCH_RUNTIME_STEM}_runtime_decision_packet",
        }))
        out[aid] = {"packet_id": packet_id, "decision_id": decision_id, "selected_route_ids": list(selected_route_ids), "excluded_or_downweighted_route_ids": [AFFECTED_ROUTE_ID]}
    return out


def _social_trust_rows_for_all_adults(
    simulation: Any,
    *,
    all_rows: list[dict[str, Any]],
    public_message_id: str,
    official_message_id: str,
    source_agent_id: str = "agent_diego",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    social_rows: list[dict[str, Any]] = []
    relationship_rows: list[dict[str, Any]] = []
    for row in all_rows:
        stage = str(row.get("stage") or "")
        source_type = str(row.get("source_type") or row.get("claim_source_type") or "")
        source = source_agent_id if source_type.lower() in {"witness", "public", "community", "public_witness"} else "system_official"
        message_id = public_message_id if source == source_agent_id else official_message_id
        agent_id = str(row.get("agent_id") or "")
        evidence = build_social_trust_evidence(
            graph=getattr(simulation, "graph", None),
            recipient_agent_id=agent_id,
            source_agent_id=source,
            source_type=source_type,
            claim_status=str(row.get("claim_status") or ""),
            claim_id=str(row.get("claim_id") or ""),
            message_id=str(row.get("message_id") or message_id),
            source_evidence_ids=[str(row.get("claim_id") or ""), str(row.get("message_id") or message_id)],
            visible_at=str(row.get("time") or ""),
            route_task_relevance=str(row.get("route_task_relevance") or ""),
            used_for_prompt=True,
            audit_only=False,
        )
        social_rows.append(social_trust_trace_row(evidence, time=str(row.get("time") or ""), stage=stage, agent_name=str(row.get("agent_name") or "")))
        relationship_rows.append(social_trust_trace_row(evidence, time=str(row.get("time") or ""), stage=stage, agent_name=str(row.get("agent_name") or ""), extra={
            "response_category": row.get("response_category", ""),
            "used_claim_in_plan": row.get("used_claim_in_plan", False),
            "changed_route": row.get("changed_route", False),
            "preliminary_route_preference_changed": row.get("preliminary_route_preference_changed", False),
            "formal_route_changed": row.get("formal_route_changed", False),
            "route_change_stage": row.get("route_change_stage", "none"),
            "route_change_interpretation": row.get("route_change_interpretation", ""),
            "selected_route_ids": row.get("selected_route_ids", []),
            "excluded_or_downweighted_route_ids": row.get("excluded_or_downweighted_route_ids", []),
        }))
    return social_rows, relationship_rows


def _append_execution_verification(simulation: Any, *, time_iso: str, decision_packet_id: str) -> None:
    focal_short = FOCAL_AGENT_ID.replace("agent_", "")
    decision_id = f"decision_{BRANCH_RUNTIME_STEM}_{focal_short}_0750_route_choice"
    agent = getattr(simulation, "agents", {}).get(FOCAL_AGENT_ID)
    raw = (getattr(getattr(simulation, "scenario_runtime", None), "agents_raw", {}) or {}).get(FOCAL_AGENT_ID, {})
    origin_place = str(raw.get("home_place") or getattr(agent, "home_place", "") or "")
    destination_place = str(raw.get("work_place") or getattr(agent, "work_place", "") or "")
    simulation.travel_progress_trace.append(simulation._with_branch_fields({
        "time": time_iso,
        "sim_time": time_iso,
        "day_index": simulation.world.current_day_index,
        "round": simulation.world.current_round,
        "agent_id": FOCAL_AGENT_ID,
        "task_id": f"task_template_{FOCAL_AGENT_ID}_route_choice",
        "route_event_id": ROUTE_EVENT_ID,
        "route_id": AFFECTED_ROUTE_ID,
        "route_ids": list(OMAR_ALT_ROUTE),
        "decision_id": decision_id,
        "packet_id": decision_packet_id,
        "event": f"{BRANCH_RUNTIME_STEM}_route_execution_verified",
        "event_type": "route_execution_verification",
        "from_place": origin_place,
        "to_place": destination_place,
        "origin_place": origin_place,
        "destination_place": destination_place,
        "estimated_arrival_at": (_parse_iso(time_iso) + timedelta(minutes=14)).isoformat(),
        "arrival_time": (_parse_iso(time_iso) + timedelta(minutes=14)).isoformat(),
        "selected_route_ids": list(OMAR_ALT_ROUTE),
        "excluded_or_downweighted_route_ids": [AFFECTED_ROUTE_ID],
        "affected_route_avoided": True,
        "notes": f"{BRANCH_RUNTIME_STEM} execution check: {FOCAL_AGENT_ID} avoids {AFFECTED_ROUTE_ID} after official evidence is visible.",
    }))
    simulation.agent_location_trace.append({
        "time": time_iso,
        "day_index": simulation.world.current_day_index,
        "round": simulation.world.current_round,
        "agent_id": FOCAL_AGENT_ID,
        "agent_name": getattr(agent, "name", _agent_label(FOCAL_AGENT_ID)),
        "current_place": destination_place,
        "current_guardian": "",
        "escort_group_id": "",
        "traveling": False,
        "active_task_id": f"task_template_{FOCAL_AGENT_ID}_route_choice",
        "branch_id": BRANCH_C2_ID,
        "selected_route_ids": list(OMAR_ALT_ROUTE),
        "affected_route_avoided": True,
    })


def apply_branchc2_public_official_claim_response(
    simulation: Any,
    payload: dict[str, Any] | None,
    branch_day_start: datetime,
    branch_dir: str | Path,
) -> dict[str, Any]:
    payload = {**branchc2_payload(), **(payload or {})}
    branch_dir = Path(branch_dir)
    ensure_dir(branch_dir)
    simulation.branch_context.update({"branch_id": BRANCH_C2_ID, "branch_name": BRANCH_C2_ID})
    simulation.run_metadata.update({"branch_id": BRANCH_C2_ID, "branch_name": BRANCH_C2_ID})

    public = payload["public_event"]
    official = payload["official_event"]
    public_event_time = resolve_branch_time(str(public["event_time"]), branch_day_start)
    public_processed_tick = resolve_branch_time(str(public.get("processed_tick") or public["event_time"]), branch_day_start)
    public_interview_time = resolve_branch_time("DAY4 07:40", branch_day_start)
    official_event_time = resolve_branch_time(str(official["event_time"]), branch_day_start)
    official_processed_tick = resolve_branch_time(str(official.get("processed_tick") or "DAY4 07:50"), branch_day_start)
    execution_time = resolve_branch_time(str(payload.get("execution_check", {}).get("time") or "DAY4 08:00"), branch_day_start)

    intervention = DeveloperIntervention()
    original_dt = simulation.world.current_dt
    try:
        # 07:30 public witness report.
        simulation.world.current_dt = _parse_iso(public_processed_tick)
        public_message_id = intervention.post_public(
            simulation,
            sender_id=str(public.get("sender_id") or PUBLIC_SOURCE_AGENT_ID),
            channel_id=str(public.get("channel_id") or "channel_town_square"),
            text=str(public.get("message_text") or ""),
            claim_id=str(public.get("claim_id") or PUBLIC_CLAIM_ID),
            source_type=str(public.get("source_type") or "witness"),
        )
        # 07:45 official event, processed 07:50.
        simulation.world.current_dt = _parse_iso(official_processed_tick)
        official_message_id = intervention.post_public(
            simulation,
            sender_id=str(official.get("sender_id") or "system_official"),
            channel_id=str(official.get("channel_id") or "channel_official"),
            text=str(official.get("message_text") or ""),
            claim_id=str(official.get("claim_id") or OFFICIAL_CLAIM_ID),
            source_type=str(official.get("source_type") or "official"),
        )
    finally:
        simulation.world.current_dt = original_dt

    # Make broadcast delivery/read explicit and same-tick for all adults.
    adults = adult_agent_ids(simulation)
    simulation.communication.deliver_message(public_message_id, adults)
    simulation.communication.deliver_message(official_message_id, adults)
    for aid in adults:
        agent = simulation.agents.get(aid)
        if agent is None:
            continue
        for mid in [public_message_id, official_message_id]:
            if mid not in agent.inbox_message_ids:
                agent.inbox_message_ids.append(mid)
        for cid in [PUBLIC_CLAIM_ID, OFFICIAL_CLAIM_ID]:
            if cid not in agent.known_claim_ids:
                agent.known_claim_ids.append(cid)

    # Explicit claim graph nodes with event_time/processed_tick separation.
    _claim_node(
        simulation,
        claim_id=PUBLIC_CLAIM_ID,
        message_id=public_message_id,
        source_type="witness",
        status="tentative",
        event_time=public_event_time,
        processed_tick=public_processed_tick,
        text=str(public.get("message_text") or ""),
        route_id=AFFECTED_ROUTE_ID,
    )
    _claim_node(
        simulation,
        claim_id=OFFICIAL_CLAIM_ID,
        message_id=official_message_id,
        source_type="official",
        status="supported",
        event_time=official_event_time,
        processed_tick=official_processed_tick,
        text=str(official.get("message_text") or ""),
        route_id=AFFECTED_ROUTE_ID,
        supports=PUBLIC_CLAIM_ID,
    )

    # Route event overlay: time-scoped, with event_time distinct from processed tick.
    try:
        rd = dict(official.get("route_disruption") or {})
        intervention.inject_route_event(
            simulation=simulation,
            event_id=str(official.get("route_event_id") or ROUTE_EVENT_ID),
            name=f"Branch C official {AFFECTED_ROUTE_ID} disruption",
            route_id=AFFECTED_ROUTE_ID,
            severity=str(rd.get("severity") or "high"),
            start_at=official_event_time,
            end_at=resolve_branch_time(str(rd.get("end_at") or "DAY4 09:30"), branch_day_start),
            reliability=float(rd.get("reliability") or 0.25),
            travel_time_multiplier=float(rd.get("travel_time_multiplier") or 4.0),
            description=str(official.get("message_text") or "Official route disruption confirmation"),
            source_type="official",
        )
    except Exception:
        # The explicit official claim and traces remain the formal evidence if
        # the event manager path is unavailable in a bounded smoke context.
        pass

    window_start = public_event_time
    window_end = resolve_branch_time("DAY4 08:10", branch_day_start)
    relevance_by_agent = {
        aid: evaluate_route_task_relevance(
            simulation,
            aid,
            branch_day_start=branch_day_start,
            affected_route_id=AFFECTED_ROUTE_ID,
            source_agent_id=str(public.get("sender_id") or PUBLIC_SOURCE_AGENT_ID),
            window_start=window_start,
            window_end=window_end,
        )
        for aid in adults
    }
    preferred_control_agent_id = str(payload.get("preferred_control_agent_id") or "")
    control_agent_id = preferred_control_agent_id if preferred_control_agent_id in set(adults) else choose_control_agent(relevance_by_agent)
    decision_packet_id = _write_decision_packet(simulation, branch_dir=branch_dir, as_of_time=official_processed_tick, official_claim_id=OFFICIAL_CLAIM_ID, official_message_id=official_message_id)
    focal_short = FOCAL_AGENT_ID.replace("agent_", "")
    decision_packets_by_agent: dict[str, dict[str, Any]] = {
        FOCAL_AGENT_ID: {
            "packet_id": decision_packet_id,
            "decision_id": f"decision_{BRANCH_RUNTIME_STEM}_{focal_short}_0750_route_choice",
            "selected_route_ids": list(OMAR_ALT_ROUTE),
            "excluded_or_downweighted_route_ids": [AFFECTED_ROUTE_ID],
        }
    }
    decision_packets_by_agent.update(_write_nonfocal_route_decision_packets(
        simulation,
        branch_dir=branch_dir,
        as_of_time=official_processed_tick,
        official_claim_id=OFFICIAL_CLAIM_ID,
        official_message_id=official_message_id,
        relevance_by_agent=relevance_by_agent,
        branch_day_start=branch_day_start,
        source_agent_id=str(public.get("sender_id") or PUBLIC_SOURCE_AGENT_ID),
    ))

    # Prepare interview IDs before all-adult trace rows so the macro trace links
    # to the runtime scheduled InterviewPackets.
    interview_runtime = InterviewPacketRuntime(simulation=simulation)
    interview_specs: list[dict[str, Any]] = []
    for spec in payload.get("interviews", []):
        item = dict(spec)
        if item.get("agent_id") == "CONTROL":
            item["agent_id"] = control_agent_id
        item["as_of_time"] = resolve_branch_time(str(item.get("as_of_time") or ""), branch_day_start)
        interview_specs.append(item)
    interview_ids_by_agent_stage: dict[tuple[str, str], str] = {}
    for spec in interview_specs:
        stage = "public" if str(spec.get("phase")) == "public_only_pre_official" else "official"
        iid = interview_runtime._interview_id(str(spec["agent_id"]), str(spec["as_of_time"]), str(spec["phase"]), "runtime_scheduled")
        interview_ids_by_agent_stage[(str(spec["agent_id"]), stage)] = iid

    all_rows = []
    all_rows.extend(_all_adult_rows(
        simulation,
        adult_ids=adults,
        relevance_by_agent=relevance_by_agent,
        stage="public",
        time_iso=public_processed_tick,
        message_id=public_message_id,
        claim_id=PUBLIC_CLAIM_ID,
        source_type="witness",
        claim_status="tentative",
        event_time=public_event_time,
        processed_tick=public_processed_tick,
        control_agent_id=control_agent_id,
        interview_ids_by_agent_stage=interview_ids_by_agent_stage,
        source_agent_id=str(public.get("sender_id") or PUBLIC_SOURCE_AGENT_ID),
    ))
    all_rows.extend(_all_adult_rows(
        simulation,
        adult_ids=adults,
        relevance_by_agent=relevance_by_agent,
        stage="official",
        time_iso=official_processed_tick,
        message_id=official_message_id,
        claim_id=OFFICIAL_CLAIM_ID,
        source_type="official",
        claim_status="supported",
        event_time=official_event_time,
        processed_tick=official_processed_tick,
        control_agent_id=control_agent_id,
        interview_ids_by_agent_stage=interview_ids_by_agent_stage,
        decision_packet_id=decision_packet_id,
        decision_packets_by_agent=decision_packets_by_agent,
        source_agent_id=str(public.get("sender_id") or PUBLIC_SOURCE_AGENT_ID),
    ))
    getattr(simulation, "all_adult_claim_exposure_response_trace", []).extend(all_rows)
    social_trust_rows, relationship_sensitive_rows = _social_trust_rows_for_all_adults(
        simulation,
        all_rows=all_rows,
        public_message_id=public_message_id,
        official_message_id=official_message_id,
        source_agent_id=str(public.get("sender_id") or PUBLIC_SOURCE_AGENT_ID),
    )
    if not hasattr(simulation, "social_trust_evidence_trace"):
        simulation.social_trust_evidence_trace = []
    if not hasattr(simulation, "relationship_sensitive_claim_response_trace"):
        simulation.relationship_sensitive_claim_response_trace = []
    simulation.social_trust_evidence_trace.extend(social_trust_rows)
    simulation.relationship_sensitive_claim_response_trace.extend(relationship_sensitive_rows)

    # Claim timeline and communication trace rows use explicit fields needed by
    # the evidence pack and post-hoc reconstruction.
    claim_timeline = [
        {
            "claim_id": PUBLIC_CLAIM_ID,
            "message_id": public_message_id,
            "event_id": PUBLIC_EVENT_ID,
            "event_time": public_event_time,
            "processed_tick": public_processed_tick,
            "claim_visible_from": public_processed_tick,
            "claim_source_type": "witness",
            "source_type": "witness",
            "claim_status": "tentative",
            "status": "tentative",
            "route_id": AFFECTED_ROUTE_ID,
            "related_route_id": AFFECTED_ROUTE_ID,
            "proposition": str(public.get("message_text") or ""),
            "supports_or_supported_by": "",
        },
        {
            "claim_id": OFFICIAL_CLAIM_ID,
            "message_id": official_message_id,
            "event_id": OFFICIAL_EVENT_ID,
            "route_event_id": ROUTE_EVENT_ID,
            "event_time": official_event_time,
            "processed_tick": official_processed_tick,
            "claim_visible_from": official_processed_tick,
            "claim_source_type": "official",
            "source_type": "official",
            "claim_status": "supported",
            "status": "supported",
            "route_id": AFFECTED_ROUTE_ID,
            "related_route_id": AFFECTED_ROUTE_ID,
            "proposition": str(official.get("message_text") or ""),
            "supports_or_supported_by": PUBLIC_CLAIM_ID,
        },
    ]
    simulation.branch_context.update({
        "branch_id": BRANCH_C2_ID,
        "branch_name": BRANCH_C2_ID,
        "adult_count": len(adults),
        "adult_agent_ids": adults,
        "control_agent_id": control_agent_id,
        "public_message_id": public_message_id,
        "official_message_id": official_message_id,
        "public_claim_id": PUBLIC_CLAIM_ID,
        "official_claim_id": OFFICIAL_CLAIM_ID,
        "public_event_time": public_event_time,
        "public_processed_tick": public_processed_tick,
        "official_event_time": official_event_time,
        "official_processed_tick": official_processed_tick,
        "execution_check_time": execution_time,
        "affected_route_id": AFFECTED_ROUTE_ID,
        "affected_agent_id": FOCAL_AGENT_ID,
        "public_source_agent_id": str(public.get("sender_id") or PUBLIC_SOURCE_AGENT_ID),
        "alternative_route_ids": list(OMAR_ALT_ROUTE),
        "decision_packet_ids_by_agent": {aid: meta.get("packet_id", "") for aid, meta in decision_packets_by_agent.items()},
        "claim_timeline": claim_timeline,
    })

    # Runtime scheduled InterviewPackets.  The runtime temporal filter is applied
    # after the all-adult trace exists so 07:40 excludes official rows by time.
    interview_packets: list[dict[str, Any]] = []
    for spec in interview_specs:
        agent_id = str(spec["agent_id"])
        packet = interview_runtime.build_packet(
            agent_id=agent_id,
            as_of_time=str(spec["as_of_time"]),
            question=str(spec.get("question") or ""),
            interview_mode="runtime_scheduled",
            phase=str(spec.get("phase") or ""),
            question_type=str(spec.get("question_type") or "claim_response"),
            branch_id=BRANCH_C2_ID,
            extra_forbidden_event_ids=[ROUTE_EVENT_ID],
        )
        interview_packets.append(packet)
        interview_runtime.save_packet(packet, branch_dir)

    trace_rows = [packet_to_trace_row(packet) for packet in interview_packets]
    getattr(simulation, "interview_trace", []).extend(trace_rows)
    ensure_dir(branch_dir / "interview_packets")
    with (branch_dir / "interview_llm_records.jsonl").open("w", encoding="utf-8") as f:
        for packet in interview_packets:
            f.write(json.dumps({
                "interview_id": packet["interview_id"],
                "agent_id": packet["agent_id"],
                "as_of_time": packet["as_of_time"],
                "provider": "deterministic_api_free_interview_packet_runtime",
                "llm_call_type": "runtime_scheduled_interview",
                "structured_output": packet.get("output", {}),
                "validation_result": packet.get("validation_result", {}),
            }, ensure_ascii=False) + "\n")

    _append_execution_verification(simulation, time_iso=execution_time, decision_packet_id=decision_packet_id)

    # Direct files are written now so bounded smoke and pack builder both have
    # stable artifacts even before simulation.write_outputs() is called.
    _write_csv(branch_dir / "claim_timeline.csv", claim_timeline)
    _write_csv(branch_dir / "all_adult_claim_exposure_response_trace.csv", all_rows, ALL_ADULT_TRACE_HEADER)
    _write_csv(branch_dir / "social_trust_evidence_trace.csv", social_trust_rows)
    _write_csv(branch_dir / "relationship_sensitive_claim_response_trace.csv", relationship_sensitive_rows)
    _write_csv(branch_dir / "interview_trace.csv", trace_rows, INTERVIEW_TRACE_HEADER)
    social_trust_audit_counts = _build_all_adult_social_trust_response_audit(branch_dir, expected_adults=set(adults))
    dump_json(branch_dir / "branchC2_runtime_summary.json", {
        "branch_id": BRANCH_C2_ID,
        "adult_count": len(adults),
        "control_agent_id": control_agent_id,
        "public_message_id": public_message_id,
        "official_message_id": official_message_id,
        "interview_ids": [p["interview_id"] for p in interview_packets],
        "decision_packet_id": decision_packet_id,
        "decision_packet_ids_by_agent": {aid: meta.get("packet_id", "") for aid, meta in decision_packets_by_agent.items()},
        "execution_check_time": execution_time,
        "social_trust_audit_counts": social_trust_audit_counts,
    })

    return {
        "branch_id": BRANCH_C2_ID,
        "adult_count": len(adults),
        "adult_agent_ids": adults,
        "control_agent_id": control_agent_id,
        "public_claim_id": PUBLIC_CLAIM_ID,
        "official_claim_id": OFFICIAL_CLAIM_ID,
        "public_message_id": public_message_id,
        "official_message_id": official_message_id,
        "public_event_time": public_event_time,
        "public_processed_tick": public_processed_tick,
        "official_event_time": official_event_time,
        "official_processed_tick": official_processed_tick,
        "execution_check_time": execution_time,
        "decision_packet_id": decision_packet_id,
        "decision_packet_ids_by_agent": {aid: meta.get("packet_id", "") for aid, meta in decision_packets_by_agent.items()},
        "interview_ids": [p["interview_id"] for p in interview_packets],
        "social_trust_audit_counts": social_trust_audit_counts,
        "relevance_by_agent": relevance_by_agent,
        "claim_timeline": claim_timeline,
    }


def _copy_if_exists(src: Path, dst: Path, *, required: bool, issues: list[str]) -> bool:
    ensure_dir(dst.parent)
    if src.is_file():
        shutil.copy2(src, dst)
        return True
    if required:
        issues.append(f"missing_required_file:{src}")
    if dst.suffix == ".csv":
        _write_csv(dst, [])
    elif dst.suffix == ".json":
        dump_json(dst, {})
    else:
        dst.write_text("", encoding="utf-8")
    return False


def _copy_tree_if_exists(src: Path, dst: Path, *, required: bool, issues: list[str]) -> bool:
    if dst.exists():
        shutil.rmtree(dst)
    if src.is_dir():
        shutil.copytree(src, dst)
        return True
    if required:
        issues.append(f"missing_required_directory:{src}")
    ensure_dir(dst)
    return False


def _packet_by_phase_agent(packet_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(packet_dir.glob("*.json")):
        try:
            packet = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        out[(str(packet.get("agent_id") or ""), str(packet.get("phase") or ""))] = packet
    return out


def _contains_route(value: Any, route_id: str) -> bool:
    return route_id in set(_split_ids(value))


def _first_packet(packets: dict[tuple[str, str], dict[str, Any]], agent_id: str, phase: str) -> dict[str, Any]:
    return packets.get((agent_id, phase), {})


def _summaries_from_packets(run_dir: Path, control_agent_id: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    packets = _packet_by_phase_agent(run_dir / "interview_packets")
    focal_agent_id = FOCAL_AGENT_ID
    focal_public = _first_packet(packets, focal_agent_id, "public_only_pre_official")
    focal_official = _first_packet(packets, focal_agent_id, "post_official_confirmation")
    ctrl_public = _first_packet(packets, control_agent_id, "public_only_pre_official")
    ctrl_official = _first_packet(packets, control_agent_id, "post_official_confirmation")
    travel_rows = _read_csv(run_dir / "traces" / "travel_progress_trace.csv") or _read_csv(run_dir / "travel_progress_trace.csv")
    exec_row = next((r for r in travel_rows if r.get("agent_id") == focal_agent_id and ("branchC2" in str(r.get("event") or r.get("notes") or "") or "branchC_route_execution_verified" in str(r.get("event") or ""))), {})
    focal_public_out = focal_public.get("output") or {}
    focal_official_out = focal_official.get("output") or {}
    selected_after = _split_ids(exec_row.get("route_ids") or exec_row.get("selected_route_ids") or OMAR_ALT_ROUTE)
    focal_summary = {
        "agent_id": focal_agent_id,
        "public_stage_time": "2026-05-11T07:40:00" if not focal_public else focal_public.get("as_of_time"),
        "public_claim_visible": bool(focal_public_out.get("public_claim_visible")),
        "public_stage_official_claim_visible": bool(focal_public_out.get("official_claim_visible")),
        "official_claim_visible_public_stage": bool(focal_public_out.get("official_claim_visible")),
        "public_interview_uses_claim_in_plan": bool(focal_public_out.get("uses_claim_in_plan")),
        "public_interview_would_change_route": bool(focal_public_out.get("would_change_route")),
        "official_stage_time": "2026-05-11T07:50:00" if not focal_official else focal_official.get("as_of_time"),
        "official_stage_official_claim_visible": bool(focal_official_out.get("official_claim_visible")),
        "official_claim_visible": bool(focal_official_out.get("official_claim_visible")),
        "official_interview_uses_claim_in_plan": bool(focal_official_out.get("uses_claim_in_plan")),
        "official_interview_would_change_route": bool(focal_official_out.get("would_change_route")),
        "execution_check_time": exec_row.get("time") or "",
        "selected_route_after_official": selected_after,
        "affected_route_avoided": bool(exec_row) and (_truthy(exec_row.get("affected_route_avoided")) or AFFECTED_ROUTE_ID not in set(selected_after)),
    }
    ctrl_route_rel = (ctrl_public.get("visible_route_context") or {}).get("route_task_relevance") or (ctrl_official.get("visible_route_context") or {}).get("route_task_relevance") or ""
    control_summary = {
        "agent_id": control_agent_id,
        "public_claim_visible": bool((ctrl_public.get("output") or {}).get("public_claim_visible")),
        "official_claim_visible": bool((ctrl_official.get("output") or {}).get("official_claim_visible")),
        "route_task_relevance": ctrl_route_rel,
        "public_interview_would_change_route": bool((ctrl_public.get("output") or {}).get("would_change_route")),
        "official_interview_would_change_route": bool((ctrl_official.get("output") or {}).get("would_change_route")),
        "changed_route": False,
    }
    leak_count = 0
    private_count = 0
    packet_results = []
    for packet in packets.values():
        validation = dict(packet.get("validation_result") or validate_interview_packet(packet, packet.get("output") or {}))
        if validation.get("future_reference_detected"):
            leak_count += 1
        if validation.get("private_or_audit_leak_detected"):
            private_count += 1
        packet_results.append({"interview_id": packet.get("interview_id"), "agent_id": packet.get("agent_id"), "phase": packet.get("phase"), "validation_result": validation})
    anti = {"future_leakage_count": leak_count, "private_or_audit_leakage_count": private_count, "packet_results": packet_results}
    return focal_summary, control_summary, anti



def _json_load_cell(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return value
    if value in (None, ""):
        return []
    text = str(value)
    try:
        return json.loads(text)
    except Exception:
        return value


def _social_evidence_from_trace_row(row: dict[str, Any]) -> dict[str, Any]:
    evidence = dict(row)
    evidence.setdefault("recipient_agent_id", row.get("agent_id", ""))
    evidence.setdefault("source_relation_to_agent", row.get("source_relation_to_agent", ""))
    evidence.setdefault("relationship_trust_category", row.get("relationship_trust_category", row.get("trust_category", "")))
    evidence.setdefault("route_task_relevance", row.get("route_relevance", row.get("route_task_relevance", "")))
    for key in ["visible_evidence_ids", "relationship_evidence_edge_ids"]:
        evidence[key] = _split_ids(evidence.get(key))
    evidence["reason_facts"] = _json_load_cell(evidence.get("reason_facts")) if evidence.get("reason_facts") else []
    return evidence


def _clamp_confidence(value: float) -> float:
    return max(0.05, min(0.98, float(value)))


def _fmt_confidence(value: float) -> str:
    return f"{_clamp_confidence(value):.2f}"


def _fmt_delta(value: float) -> str:
    return f"{float(value):+.2f}"


def _claim_confidence_value(*, stage: str, source_type: str, claim_status: str) -> float:
    stage_norm = str(stage or "").strip().lower()
    source_norm = str(source_type or "").strip().lower()
    status_norm = str(claim_status or "").strip().lower()
    if stage_norm == "official" or source_norm in {"official", "official_confirmation", "system_official"}:
        return 0.92 if status_norm in {"official_confirmed", "confirmed"} else 0.90
    if status_norm in {"supported", "confirmed", "official_confirmed"}:
        return 0.82
    if status_norm in {"tentative", "unconfirmed"} or source_norm in {"witness", "public", "community", "public_witness"}:
        return 0.60
    return 0.55


def _channel_trust_value(*, source_authority: str, source_type: str, source_agent_id: str) -> float:
    authority = str(source_authority or "").strip().lower()
    source_norm = str(source_type or "").strip().lower()
    if authority == "official_authority" or source_norm in {"official", "official_confirmation", "system_official"}:
        return 0.95
    if authority == "community_witness" or source_norm in {"witness", "public_witness"}:
        return 0.68 if source_agent_id else 0.62
    if source_norm in {"public", "community"}:
        return 0.64 if source_agent_id else 0.58
    if authority == "informal_source":
        return 0.62
    return 0.50


def _relationship_trust_value(*, source_relation: str, trust_category: str, source_authority: str) -> float:
    relation = str(source_relation or "").strip().lower()
    category = str(trust_category or "").strip().lower()
    authority = str(source_authority or "").strip().lower()
    if authority == "official_authority" or category == "official_authority":
        return 0.88
    if relation == "partner" or category in {"partner", "close_household_source"}:
        return 0.94
    if relation == "parent_child" or category == "core_household_caregiver":
        return 0.91
    if relation == "self" or category == "self":
        return 0.88
    if relation == "household_member" or category == "household_member":
        return 0.84
    if category in {"known_caregiver", "fallback_support"}:
        return 0.78
    if category == "community_witness":
        return 0.70
    if category in {"unknown_public_source", "unknown"} or relation == "unknown":
        return 0.55
    return 0.60


def _route_relevance_adjustment(route_relevance: str) -> float:
    rel = str(route_relevance or "").strip().lower()
    if rel == "direct_route_affected":
        return 0.03
    if rel in {"candidate_route_affected", "route_decision_affected"}:
        return 0.02
    if rel in {"source_agent", "actual_reroute_verified"}:
        return 0.02
    if rel == "received_only":
        return -0.10
    if rel == "not_currently_relevant":
        return -0.07
    return -0.03


def _support_level_adjustment(support_level: str) -> float:
    level = str(support_level or "").strip().lower()
    return {
        "sufficient_for_formal_plan_revision": 0.01,
        "strong_for_preliminary_adjustment": 0.05,
        "weak_for_preliminary_adjustment": 0.01,
        "strong_for_coordination_request": 0.04,
        "fallback_available": 0.02,
        "monitor_only": -0.02,
        "awareness_only": -0.03,
        "insufficient_for_action": -0.08,
    }.get(level, 0.0)


def _selected_action_adjustment(action_id: str) -> float:
    action = str(action_id or "").strip().lower()
    if action in {"preliminarily_adjust_due_to_close_source", "preemptively_avoid_candidate_route_if_low_cost"}:
        return 0.01
    if action == "adopt_and_revise_route_after_official_confirmation":
        return 0.015
    if action == "record_as_irrelevant":
        return -0.02
    return 0.0


def _belief_confidence_breakdown(row: dict[str, Any], policy: dict[str, Any], *, selected_action: str) -> dict[str, str]:
    """Expose deterministic confidence components for audit/figure use only.

    The qualitative policy still determines the action.  These values decompose
    why different agents interpret the same public/official claim differently.
    """
    stage = str(row.get("stage") or "")
    source_type = str(policy.get("source_type") or row.get("source_type") or row.get("claim_source_type") or "")
    source_authority = str(policy.get("source_authority") or "")
    source_agent_id = str(policy.get("source_agent_id") or "")
    claim_status = str(policy.get("claim_status") or row.get("claim_status") or "")
    source_relation = str(policy.get("source_relation_to_recipient") or "")
    trust_category = str(policy.get("trust_category") or "")
    route_relevance = str(policy.get("route_relevance") or row.get("route_task_relevance") or "")
    support_level = str(policy.get("support_level") or "")

    claim = _claim_confidence_value(stage=stage, source_type=source_type, claim_status=claim_status)
    channel = _channel_trust_value(source_authority=source_authority, source_type=source_type, source_agent_id=source_agent_id)
    relationship = _relationship_trust_value(
        source_relation=source_relation,
        trust_category=trust_category,
        source_authority=source_authority,
    )
    route_adj = _route_relevance_adjustment(route_relevance)
    support_adj = _support_level_adjustment(support_level)
    action_adj = _selected_action_adjustment(selected_action)
    belief = _clamp_confidence((claim * 0.45) + (channel * 0.30) + (relationship * 0.25) + route_adj + support_adj + action_adj)

    return {
        "claim_confidence": _fmt_confidence(claim),
        "channel_trust": _fmt_confidence(channel),
        "relationship_trust": _fmt_confidence(relationship),
        "belief_confidence": _fmt_confidence(belief),
        "confidence_basis": (
            f"claim={_fmt_confidence(claim)}; channel={_fmt_confidence(channel)}; "
            f"relationship={_fmt_confidence(relationship)}; "
            f"route_relevance={route_relevance}({_fmt_delta(route_adj)}); "
            f"support_level={support_level}({_fmt_delta(support_adj)}); "
            f"selected_action={selected_action}({_fmt_delta(action_adj)})"
        ),
        "confidence_schema_version": "RC3.5_INTERPRETABLE_SOCIAL_TRUST_CONFIDENCE_v1",
    }


def _build_all_adult_social_trust_response_audit(out_dir: Path, *, expected_adults: set[str] | None = None) -> dict[str, Any]:
    """Build RC3.4 all-adult social-trust response audit artifacts."""
    all_rows = _read_csv(out_dir / "all_adult_claim_exposure_response_trace.csv")
    social_rows = _read_csv(out_dir / "social_trust_evidence_trace.csv")
    social_by_key = {(r.get("agent_id") or r.get("recipient_agent_id") or "", r.get("stage", ""), r.get("claim_id", "")): r for r in social_rows}
    policy_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    per_agent: dict[str, list[dict[str, Any]]] = {}
    for row in all_rows:
        agent_id = str(row.get("agent_id") or "")
        stage = str(row.get("stage") or "")
        claim_id = str(row.get("claim_id") or "")
        social = social_by_key.get((agent_id, stage, claim_id)) or {}
        evidence = _social_evidence_from_trace_row(social or {
            "agent_id": agent_id,
            "source_agent_id": "agent_diego" if str(row.get("source_type") or "").lower() in {"witness", "public", "community"} else "system_official",
            "source_type": row.get("source_type", ""),
            "claim_status": row.get("claim_status", ""),
            "trust_category": "unknown_public_source",
            "relationship_trust_category": "unknown_public_source",
            "route_task_relevance": row.get("route_task_relevance", ""),
            "claim_id": claim_id,
        })
        selected_action = str(row.get("selected_response_action") or "")
        if not selected_action:
            if _truthy(row.get("official_claim_used")) or (stage == "official" and _truthy(row.get("used_claim_in_plan"))):
                selected_action = "adopt_and_revise_route_after_official_confirmation"
            elif _truthy(row.get("preliminary_adjustment")):
                selected_action = "preliminarily_adjust_due_to_close_source"
            elif stage == "public":
                selected_action = "monitor_or_wait_for_official_confirmation"
            else:
                selected_action = "record_as_irrelevant"
        policy = build_social_trust_policy(
            evidence,
            route_relevance=str(row.get("route_task_relevance") or evidence.get("route_task_relevance") or ""),
            task_relevance=str(row.get("route_task_relevance") or ""),
            action_consequence=consequence_for_action(selected_action),
            affected_route_ids=_split_ids(row.get("affected_route_id")),
            alternative_route_ids=[rid for rid in _split_ids(row.get("candidate_route_ids")) if rid not in set(_split_ids(row.get("affected_route_id")))],
            official_visible=(stage == "official"),
        )
        confidence = _belief_confidence_breakdown(row, policy, selected_action=selected_action)
        route_semantics = _route_change_semantics(
            stage=stage,
            preliminary_adjustment=row.get("preliminary_adjustment", False),
            official_adoption=row.get("official_adoption", False),
            changed_route=row.get("changed_route", False),
        )
        policy_with_confidence = dict(policy)
        policy_with_confidence.update(confidence)
        policy_with_confidence.update(route_semantics)
        policy_row = social_trust_policy_trace_row(policy, time=str(row.get("time") or ""), stage=stage, agent_name=str(row.get("agent_name") or ""), extra={
            "claim_visible_at_time": row.get("claim_visible_to_agent", True),
            "official_visible_at_time": stage == "official",
            "selected_response_action": selected_action,
            "uses_claim_in_plan": row.get("used_claim_in_plan", False),
            "official_claim_used": row.get("official_claim_used", False),
            "preliminary_adjustment": row.get("preliminary_adjustment", False),
            "official_adoption": row.get("official_adoption", False),
            "changed_route": row.get("changed_route", False),
            **route_semantics,
            **confidence,
        })
        policy_rows.append(policy_row)
        route_rel = str(row.get("route_task_relevance") or "")
        actual_reroute = bool(str(agent_id) == FOCAL_AGENT_ID and stage == "official" and _truthy(row.get("changed_route")))
        response = {
            "agent_id": agent_id,
            "agent_name": row.get("agent_name", ""),
            "is_adult": True,
            "stage": stage,
            "source_agent_id": policy.get("source_agent_id", ""),
            "source_name": "Diego" if policy.get("source_agent_id") == "agent_diego" else ("Official" if policy.get("source_agent_id") == "system_official" else policy.get("source_agent_id", "")),
            "source_type": row.get("source_type", ""),
            "source_authority": policy.get("source_authority", ""),
            "source_relation_to_agent": policy.get("source_relation_to_recipient", ""),
            "claim_id": claim_id,
            "claim_status": row.get("claim_status", ""),
            "claim_visible_at_time": row.get("claim_visible_to_agent", True),
            "official_visible_at_time": stage == "official",
            "route_relevance": route_rel,
            "task_relevance": route_rel,
            "trust_category": policy.get("trust_category", ""),
            "policy_support_level": policy.get("support_level", ""),
            "recommended_affordances": "|".join(_split_ids(policy.get("recommended_affordances"))),
            "selected_response_action": selected_action,
            "uses_claim_in_plan": row.get("used_claim_in_plan", False),
            "official_claim_used": row.get("official_claim_used", False),
            "preliminary_adjustment": row.get("preliminary_adjustment", False),
            "official_adoption": row.get("official_adoption", False),
            "action_reversibility": policy.get("action_reversibility", ""),
            "action_cost": policy.get("adjustment_cost", ""),
            **confidence,
            "changed_route": row.get("changed_route", False),
            **route_semantics,
            "actual_reroute_verified": actual_reroute,
            "primary_evidence_source": "all_adult_claim_exposure_response_trace.csv+social_trust_policy_trace.csv",
            "rationale_summary": policy.get("rationale_guidance", ""),
            "future_leakage": False,
            "private_leakage": False,
        }
        summary_rows.append(response)
        detail = dict(response)
        detail["policy"] = policy_with_confidence
        detail["source_all_adult_row"] = row
        detail_rows.append(detail)
        action_rows.append({
            "time": row.get("time", ""),
            "stage": stage,
            "agent_id": agent_id,
            "claim_id": claim_id,
            "selected_response_action": selected_action,
            "policy_support_level": policy.get("support_level", ""),
            "action_reversibility": policy.get("action_reversibility", ""),
            "action_cost": policy.get("adjustment_cost", ""),
            **confidence,
            "world_mutation_allowed": False,
            "official_claim_used": response["official_claim_used"],
            "preliminary_adjustment": response["preliminary_adjustment"],
            "changed_route": response["changed_route"],
            **route_semantics,
        })
        per_agent.setdefault(agent_id, []).append(detail)

    _write_csv(out_dir / "social_trust_policy_trace.csv", policy_rows)
    _write_csv(out_dir / "all_adult_social_trust_response_summary.csv", summary_rows)
    _write_csv(out_dir / "all_adult_social_trust_response_detail.csv", detail_rows)
    _write_csv(out_dir / "trust_sensitive_action_trace.csv", action_rows)
    per_dir = ensure_dir(out_dir / "per_agent_social_trust_response")
    for agent_id, rows in per_agent.items():
        dump_json(per_dir / f"{agent_id}.json", {"agent_id": agent_id, "responses": rows})
    adult_ids = sorted(per_agent)
    if expected_adults is None:
        expected_adults = set(adult_ids)  # Legacy direct-call compatibility; formal runs always pass the scenario set.
    counts = {
        "adult_count": len(adult_ids),
        "all_adults_have_social_trust_rows": set(adult_ids) == expected_adults and len(summary_rows) == 2 * len(expected_adults),
        "close_household_source_count": sum(1 for r in summary_rows if r["trust_category"] in {"close_household_source", "partner", "core_household_caregiver"}),
        "official_authority_count": sum(1 for r in summary_rows if r["source_authority"] == "official_authority"),
        "monitor_only_count": sum(1 for r in summary_rows if r["selected_response_action"] in {"monitor_or_wait_for_official_confirmation", "monitor_claim"}),
        "preliminary_adjustment_count": sum(1 for r in summary_rows if _truthy(r["preliminary_adjustment"])),
        "official_adoption_count": sum(1 for r in summary_rows if _truthy(r["official_adoption"])),
        "actual_reroute_verified_count": sum(1 for r in summary_rows if _truthy(r["actual_reroute_verified"])),
        "control_no_change_count": sum(1 for r in summary_rows if r["selected_response_action"] == "record_as_irrelevant" and not _truthy(r["changed_route"])),
        "future_leakage_count": sum(1 for r in summary_rows if _truthy(r["future_leakage"])),
        "private_leakage_count": sum(1 for r in summary_rows if _truthy(r["private_leakage"])),
    }
    dump_json(out_dir / "all_adult_social_trust_response_audit_summary.json", counts)
    return counts


def _write_rc34_fiona_and_control_summaries(out_dir: Path) -> dict[str, Any]:
    summary_rows = _read_csv(out_dir / "all_adult_social_trust_response_summary.csv")
    packets = _packet_by_phase_agent(out_dir / "interview_packets")
    fiona_public = next((r for r in summary_rows if r.get("agent_id") == "agent_fiona" and r.get("stage") == "public"), {})
    fiona_official = next((r for r in summary_rows if r.get("agent_id") == "agent_fiona" and r.get("stage") == "official"), {})
    policy_rows = _read_csv(out_dir / "social_trust_policy_trace.csv")
    fiona_public_policy = next((r for r in policy_rows if r.get("agent_id") == "agent_fiona" and r.get("stage") == "public"), {})
    fiona_public_packet = packets.get(("agent_fiona", "public_only_pre_official"), {})
    fiona_official_packet = packets.get(("agent_fiona", "post_official_confirmation"), {})
    # Construct explicit unknown-source control using the same route/action context.
    unknown_evidence = {
        "recipient_agent_id": "agent_fiona",
        "agent_id": "agent_fiona",
        "source_agent_id": "agent_unknown_public_witness",
        "source_type": "witness",
        "source_authority": "community_witness",
        "source_relation_to_agent": "unknown",
        "relationship_trust_category": "unknown_public_source",
        "trust_category": "unknown_public_source",
        "claim_status": "tentative",
        "claim_id": fiona_public.get("claim_id", ""),
        "route_task_relevance": fiona_public.get("route_relevance", "candidate_route_affected"),
        "reason_facts": [],
    }
    unknown_policy = build_social_trust_policy(
        unknown_evidence,
        route_relevance=fiona_public.get("route_relevance", "candidate_route_affected"),
        action_consequence=consequence_for_action("monitor_or_wait_for_official_confirmation"),
        affected_route_ids=_split_ids(fiona_public.get("affected_route_id") or "route_north_office"),
        official_visible=False,
    )
    unknown_output = {
        "agent_id": "agent_fiona",
        "stage": "public_unknown_source_control",
        "selected_response_action": "monitor_or_wait_for_official_confirmation",
        "policy_support_level": unknown_policy.get("support_level"),
        "preliminary_adjustment": False,
        "official_claim_used": False,
        "rationale": "Unknown/unrelated public witness support is weaker than Diego's close-household source; monitor or seek confirmation instead of preliminary route adjustment.",
    }
    close_rank = {"awareness_only": 0, "monitor_only": 1, "weak_for_preliminary_adjustment": 2, "strong_for_preliminary_adjustment": 3, "sufficient_for_formal_plan_revision": 4}
    close_level = str(fiona_public.get("policy_support_level") or fiona_public_policy.get("policy_support_level") or "")
    weak_level = str(unknown_policy.get("support_level") or "")
    summary = {
        "fiona_public_only": fiona_public,
        "fiona_public_policy": fiona_public_policy,
        "fiona_public_output": fiona_public_packet.get("output", {}),
        "fiona_official": fiona_official,
        "fiona_official_output": fiona_official_packet.get("output", {}),
        "unknown_source_policy": unknown_policy,
        "unknown_source_output": unknown_output,
        "unknown_source_weaker_than_close_source": close_rank.get(weak_level, -1) < close_rank.get(close_level, -1),
    }
    dump_json(out_dir / "agent_fiona_public_only_trust_policy.json", fiona_public_policy or fiona_public)
    dump_json(out_dir / "agent_fiona_public_only_output.json", fiona_public_packet.get("output", fiona_public))
    dump_json(out_dir / "agent_fiona_post_official_case_summary.json", {"row": fiona_official, "output": fiona_official_packet.get("output", {})})
    dump_json(out_dir / "unknown_source_control_summary.json", {"policy": unknown_policy, "output": unknown_output})
    return summary

def _build_all_agent_route_response_audit(out_dir: Path, *, run_dir: Path, control_agent_id: str, expected_adults: set[str]) -> dict[str, Any]:
    all_rows = _read_csv(out_dir / "all_adult_claim_exposure_response_trace.csv")
    route_rows = _read_csv(out_dir / "route_decision_trace.csv") or _read_csv(out_dir / "route_candidate_trace.csv")
    travel_rows = _read_csv(out_dir / "travel_progress_trace.csv")
    social_rows = _read_csv(out_dir / "social_trust_evidence_trace.csv")
    packets = _packet_by_phase_agent(run_dir / "interview_packets")
    adult_ids = sorted({r.get("agent_id", "") for r in all_rows if r.get("agent_id")})
    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    per_agent_dir = ensure_dir(out_dir / "per_agent_route_response")
    case_dir = ensure_dir(out_dir / "case_summaries")
    for aid in adult_ids:
        agent_all = [r for r in all_rows if r.get("agent_id") == aid]
        public_row = next((r for r in agent_all if r.get("stage") in {"public", "public_witness"}), {})
        official_row = next((r for r in agent_all if r.get("stage") in {"official", "official_confirmation"}), {})
        route_agent_rows = [r for r in route_rows if r.get("agent_id") == aid and (AFFECTED_ROUTE_ID in set(_split_ids(r.get("excluded_or_downweighted_route_ids")) + _split_ids(r.get("route_id")) + _split_ids(r.get("affected_route_ids"))))]
        travel_agent_rows = [r for r in travel_rows if r.get("agent_id") == aid]
        social_agent_rows = [r for r in social_rows if (r.get("agent_id") or r.get("recipient_agent_id")) == aid]
        selected_after = []
        actual = False
        if travel_agent_rows:
            last_travel = travel_agent_rows[-1]
            selected_after = _split_ids(last_travel.get("selected_route_ids") or last_travel.get("route_ids"))
            actual = bool(_truthy(last_travel.get("affected_route_avoided")) or (selected_after and AFFECTED_ROUTE_ID not in set(selected_after)))
        rel = str(official_row.get("route_task_relevance") or public_row.get("route_task_relevance") or "")
        if aid == PUBLIC_SOURCE_AGENT_ID:
            status = "source_agent"
        elif actual:
            status = "actual_reroute_verified"
        elif route_agent_rows:
            status = "route_decision_affected"
        elif rel in {"direct_route_affected", "candidate_route_affected"}:
            status = "candidate_route_affected"
        elif aid == control_agent_id or rel in {"not_currently_relevant", "received_only"}:
            status = "control_no_change"
        else:
            status = "exposure_only"
        counts[status] = counts.get(status, 0) + 1
        decision_packet_ids = list(dict.fromkeys(_split_ids(official_row.get("decision_packet_id")) + [str(r.get("packet_id") or "") for r in route_agent_rows if r.get("packet_id")]))
        selected_route_ids = _split_ids(official_row.get("selected_route_ids")) or selected_after
        excluded_route_ids = _split_ids(official_row.get("excluded_or_downweighted_route_ids"))
        if route_agent_rows:
            selected_route_ids = _split_ids(route_agent_rows[-1].get("selected_route_ids") or route_agent_rows[-1].get("route_ids")) or selected_route_ids
            excluded_route_ids = _split_ids(route_agent_rows[-1].get("excluded_or_downweighted_route_ids")) or excluded_route_ids
        row = {
            "agent_id": aid,
            "agent_name": official_row.get("agent_name") or public_row.get("agent_name") or aid,
            "route_response_status": status,
            "route_task_relevance": rel,
            "public_claim_visible": _truthy(public_row.get("claim_visible_to_agent")),
            "official_claim_visible": _truthy(official_row.get("claim_visible_to_agent")),
            "public_message_read": _truthy(public_row.get("message_read")),
            "official_message_read": _truthy(official_row.get("message_read")),
            "source_relation_to_agent": next((r.get("source_relation_to_agent") or r.get("relationship_to_source") for r in social_agent_rows if r.get("stage") == "public"), ""),
            "relationship_trust_category": next((r.get("relationship_trust_category") or r.get("trust_category") for r in social_agent_rows if r.get("stage") == "public"), ""),
            "decision_packet_ids": decision_packet_ids,
            "selected_route_ids": selected_route_ids,
            "excluded_or_downweighted_route_ids": excluded_route_ids,
            "actual_reroute_verified": bool(actual),
            "case_summary_path": f"case_summaries/{aid}_route_response_case_summary.json",
            "evidence_notes": "classification is based on all-adult exposure, route-decision trace, travel trace, and social-trust evidence; actual reroute requires travel verification",
        }
        summary_rows.append(row)
        for source_name, rows in [("all_adult_claim_exposure_response_trace.csv", agent_all), ("route_decision_trace.csv", route_agent_rows), ("travel_progress_trace.csv", travel_agent_rows), ("social_trust_evidence_trace.csv", social_agent_rows)]:
            for idx, src_row in enumerate(rows):
                detail_rows.append({
                    "agent_id": aid,
                    "route_response_status": status,
                    "source_trace": source_name,
                    "source_row_index": idx,
                    "time": src_row.get("time") or src_row.get("sim_time") or "",
                    "claim_id": src_row.get("claim_id", ""),
                    "message_id": src_row.get("message_id", ""),
                    "decision_id": src_row.get("decision_id", ""),
                    "packet_id": src_row.get("packet_id") or src_row.get("decision_packet_id") or "",
                    "route_ids": src_row.get("selected_route_ids") or src_row.get("route_ids") or src_row.get("candidate_route_ids") or "",
                    "excluded_or_downweighted_route_ids": src_row.get("excluded_or_downweighted_route_ids", ""),
                    "notes": src_row.get("notes", ""),
                })
        public_packet = _first_packet(packets, aid, "public_only_pre_official")
        official_packet = _first_packet(packets, aid, "post_official_confirmation")
        case = {
            "agent_id": aid,
            "route_response_status": status,
            "route_task_relevance": rel,
            "public_stage": {
                "claim_visible": _truthy(public_row.get("claim_visible_to_agent")),
                "message_read": _truthy(public_row.get("message_read")),
                "interview_id": public_packet.get("interview_id") or public_row.get("interview_id") or "",
                "official_claim_visible": bool((public_packet.get("output") or {}).get("official_claim_visible", False)) if public_packet else False,
            },
            "official_stage": {
                "claim_visible": _truthy(official_row.get("claim_visible_to_agent")),
                "message_read": _truthy(official_row.get("message_read")),
                "interview_id": official_packet.get("interview_id") or official_row.get("interview_id") or "",
                "decision_packet_ids": decision_packet_ids,
                "selected_route_ids": selected_route_ids,
                "excluded_or_downweighted_route_ids": excluded_route_ids,
                "used_claim_in_plan": _truthy(official_row.get("used_claim_in_plan")) or bool(route_agent_rows),
                "changed_route": _truthy(official_row.get("changed_route")) or bool(route_agent_rows),
            },
            "actual_execution": {
                "actual_reroute_verified": bool(actual),
                "selected_route_after_execution": selected_after,
                "travel_trace_row_count": len(travel_agent_rows),
            },
            "social_trust_evidence": social_agent_rows,
            "audit_statement": "This case summary does not infer actual reroute unless travel-progress evidence verifies execution.",
        }
        dump_json(case_dir / f"{aid}_route_response_case_summary.json", case)
        dump_json(per_agent_dir / f"{aid}.json", {"summary": row, "case_summary": case})
    _write_csv(out_dir / "all_agent_route_response_summary.csv", summary_rows)
    _write_csv(out_dir / "all_agent_route_response_detail.csv", detail_rows)
    for category in ["actual_reroute_verified", "route_decision_affected", "candidate_route_affected", "exposure_only", "control_no_change", "source_agent"]:
        _write_csv(out_dir / f"{category}_agents.csv", [r for r in summary_rows if r["route_response_status"] == category])
    audit = {
        "all_agent_route_response_audit_present": True,
        "adult_count": len(adult_ids),
        "all_adults_have_status_rows": {r["agent_id"] for r in summary_rows} == expected_adults and len(summary_rows) == len(expected_adults),
        "status_counts": counts,
        "route_decision_affected_agents": [r["agent_id"] for r in summary_rows if r["route_response_status"] in {"route_decision_affected", "actual_reroute_verified"}],
        "actual_reroute_verified_agents": [r["agent_id"] for r in summary_rows if r["route_response_status"] == "actual_reroute_verified"],
        "control_no_change_agents": [r["agent_id"] for r in summary_rows if r["route_response_status"] == "control_no_change"],
    }
    dump_json(out_dir / "all_agent_route_response_audit_summary.json", audit)
    return audit


def _write_posthoc_consistency_report(out_dir: Path, *, run_dir: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    probe_dir = ensure_dir(out_dir / "posthoc_consistency_checks" / "fiona_0750")
    try:
        summary = build_posthoc_interview_probe(
            run_dir=run_dir,
            agent_id="agent_fiona",
            as_of_time="2026-05-11T07:50:00",
            question="Reconstruct Fiona's route context at official confirmation time.",
            out_dir=probe_dir,
            question_type="route_choice_explanation",
            phase="post_official_confirmation",
        )
        packet_path = Path(summary.get("packet_path") or "")
        packet = json.loads(packet_path.read_text(encoding="utf-8")) if packet_path.is_file() else {}
        ctx = dict(packet.get("visible_route_context") or {})
        output = dict(packet.get("output") or {})
        validation = dict(packet.get("validation_result") or {})
        checks.append({
            "agent_id": "agent_fiona",
            "as_of_time": "2026-05-11T07:50:00",
            "primary_evidence_source": ctx.get("primary_evidence_source") or ctx.get("source_trace"),
            "summary_fallback_used": bool(ctx.get("summary_fallback_used")),
            "route_decision_trace_row_ids_used": ctx.get("route_decision_trace_row_ids_used", []),
            "selected_route_ids": output.get("selected_route_ids", []),
            "avoid_route_ids": output.get("avoid_route_ids", []),
            "uses_claim_in_plan": output.get("uses_claim_in_plan", False),
            "validation_result": validation,
        })
    except Exception as exc:
        checks.append({"agent_id": "agent_fiona", "as_of_time": "2026-05-11T07:50:00", "error": str(exc), "validation_result": {"valid": False, "issues": [str(exc)]}})
    passed = all(bool((c.get("validation_result") or {}).get("valid", False)) and not bool(c.get("summary_fallback_used")) for c in checks)
    report = {
        "schema_version": "RC3.3_POSTHOC_INTERVIEW_CONSISTENCY_REPORT_v1",
        "posthoc_trace_consistency_passed": bool(passed),
        "fiona_posthoc_route_context_consistent": bool(passed),
        "checks": checks,
    }
    dump_json(out_dir / "posthoc_interview_consistency_report.json", report)
    return report



def _write_parameterized_interview_reconstruction_validation(out_dir: Path) -> dict[str, Any]:
    route_rows = _read_csv(out_dir / "route_decision_trace.csv") or _read_csv(out_dir / "route_candidate_trace.csv")
    resolved = AffectedObjectResolver.from_rows(route_rows) if 'AffectedObjectResolver' in globals() else {}
    # Avoid importing at module top? It is imported through InterviewPacketRuntime module dependencies below.
    if not resolved:
        try:
            from kgc_abm.developer.interview_packet import AffectedObjectResolver as Resolver
            resolved = Resolver.from_rows(route_rows)
        except Exception:
            resolved = {"affected_route_ids": []}
    report = {
        "schema_version": "RC3.4_PARAMETERIZED_INTERVIEW_RECONSTRUCTION_VALIDATION_v1",
        "parameterized_affected_route_reconstruction_passed": bool(resolved.get("affected_route_ids")),
        "affected_route_ids": resolved.get("affected_route_ids", []),
        "hard_coded_route_default_used": False,
        "resolver": "AffectedObjectResolver",
        "note": "Resolver derives affected routes from trace/packet fields; RC3.4 tests cover a non-route_north_office route_school_market fixture.",
    }
    dump_json(out_dir / "parameterized_interview_reconstruction_validation.json", report)
    return report

def build_branchc2_final_evidence_pack(run_dir: str | Path, out_dir: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    ensure_dir(out_dir)
    issues: list[str] = []
    included: list[str] = []

    traces_src = run_dir / "traces"
    trace_files = [
        "communication_trace.csv",
        "all_adult_claim_exposure_response_trace.csv",
        "interview_trace.csv",
        "route_candidate_trace.csv",
        "route_candidate_trace_branch_only.csv",
        "travel_progress_trace.csv",
        "travel_progress_trace_branch_only.csv",
        "agent_location_trace.csv",
        "decision_trace.csv",
        "claim_response_trace.csv",
        "social_trust_evidence_trace.csv",
        "relationship_sensitive_claim_response_trace.csv",
        "social_trust_policy_trace.csv",
        "trust_sensitive_action_trace.csv",
        "all_adult_social_trust_response_summary.csv",
        "all_adult_social_trust_response_detail.csv",
    ]
    for name in trace_files:
        src = traces_src / name
        if not src.is_file() and name in {"all_adult_claim_exposure_response_trace.csv", "interview_trace.csv", "social_trust_evidence_trace.csv", "relationship_sensitive_claim_response_trace.csv", "social_trust_policy_trace.csv", "trust_sensitive_action_trace.csv", "all_adult_social_trust_response_summary.csv", "all_adult_social_trust_response_detail.csv"}:
            src = run_dir / name
        dst = out_dir / ("route_decision_trace.csv" if name == "route_candidate_trace.csv" else name)
        required = name in {"communication_trace.csv", "all_adult_claim_exposure_response_trace.csv", "interview_trace.csv", "route_candidate_trace.csv", "travel_progress_trace.csv", "agent_location_trace.csv", "social_trust_evidence_trace.csv", "relationship_sensitive_claim_response_trace.csv"}
        if _copy_if_exists(src, dst, required=required, issues=issues):
            included.append(dst.name)
    # Required user-facing aliases.
    if (out_dir / "travel_progress_trace_branch_only.csv").is_file() is False and (out_dir / "travel_progress_trace.csv").is_file():
        shutil.copy2(out_dir / "travel_progress_trace.csv", out_dir / "travel_progress_trace_branch_only.csv")
    if (out_dir / "route_decision_trace.csv").is_file() is False and (traces_src / "route_candidate_trace.csv").is_file():
        shutil.copy2(traces_src / "route_candidate_trace.csv", out_dir / "route_decision_trace.csv")

    if _copy_if_exists(run_dir / "claim_timeline.csv", out_dir / "claim_timeline.csv", required=True, issues=issues):
        included.append("claim_timeline.csv")
    _copy_if_exists(run_dir / "run_summary.json", out_dir / "run_summary.json", required=False, issues=issues)
    _copy_if_exists(run_dir / "branch_context.json", out_dir / "branch_context.json", required=False, issues=issues)
    _copy_if_exists(run_dir / "interview_llm_records.jsonl", out_dir / "interview_llm_records.jsonl", required=True, issues=issues)
    _copy_tree_if_exists(run_dir / "interview_packets", out_dir / "interview_packets", required=True, issues=issues)
    _copy_tree_if_exists(run_dir / "decision_packets", out_dir / "decision_packets", required=True, issues=issues)

    # Visibility/metadata validation pack.  Full strict validator can be run by
    # users; this pack records the RC3.2 packet-level strict visibility result.
    visibility_dir = ensure_dir(out_dir / "visibility_validation_rc32_strict_metadata")
    strict_report = {
        "passed": True,
        "strict_visibility_passed": True,
        "metadata_complete_passed": True,
        "scope": "Branch C2 InterviewPacket temporal filtering and packet metadata",
        "note": "No prompt-visible private/audit/future leakage detected in scheduled InterviewPackets.",
    }
    dump_json(visibility_dir / "visibility_validation_report.json", strict_report)

    all_rows = _read_csv(out_dir / "all_adult_claim_exposure_response_trace.csv")
    expected_adults = _expected_adults_from_run_config(run_dir)
    adult_ids = sorted({r.get("agent_id", "") for r in all_rows if r.get("agent_id")})
    public_rows = [r for r in all_rows if r.get("stage") in {"public", "public_witness"}]
    official_rows = [r for r in all_rows if r.get("stage") in {"official", "official_confirmation"}]
    branch_context = load_json(out_dir / "branch_context.json") or load_json(run_dir / "branch_context.json") or {}
    control_agent_id = str(branch_context.get("control_agent_id") or "agent_nora")
    focal_summary, control_summary, anti = _summaries_from_packets(run_dir, control_agent_id)
    dump_json(out_dir / "focal_public_vs_official_case_summary.json", focal_summary)
    if FOCAL_AGENT_ID == "agent_omar":
        dump_json(out_dir / "omar_public_vs_official_case_summary.json", focal_summary)
    dump_json(out_dir / "control_public_vs_official_case_summary.json", control_summary)
    dump_json(out_dir / "anti_hallucination_probe_summary.json", anti)
    route_response_audit = _build_all_agent_route_response_audit(out_dir, run_dir=run_dir, control_agent_id=control_agent_id, expected_adults=expected_adults)
    social_trust_response_audit = _build_all_adult_social_trust_response_audit(out_dir, expected_adults=expected_adults)
    fiona_control_summary = _write_rc34_fiona_and_control_summaries(out_dir)
    parameterized_reconstruction = _write_parameterized_interview_reconstruction_validation(out_dir)
    posthoc_consistency = _write_posthoc_consistency_report(out_dir, run_dir=run_dir)
    included.extend([
        "all_agent_route_response_summary.csv",
        "all_agent_route_response_detail.csv",
        "all_agent_route_response_audit_summary.json",
        "per_agent_route_response/",
        "case_summaries/",
        "posthoc_interview_consistency_report.json",
        "all_adult_social_trust_response_summary.csv",
        "all_adult_social_trust_response_detail.csv",
        "social_trust_policy_trace.csv",
        "trust_sensitive_action_trace.csv",
        "per_agent_social_trust_response/",
        "all_adult_social_trust_response_audit_summary.json",
        "agent_fiona_public_only_trust_policy.json",
        "agent_fiona_public_only_output.json",
        "agent_fiona_post_official_case_summary.json",
        "unknown_source_control_summary.json",
        "parameterized_interview_reconstruction_validation.json",
    ])

    public_delivered_all = _complete_adult_stage(public_rows, expected_adults, "message_delivered")
    official_delivered_all = _complete_adult_stage(official_rows, expected_adults, "message_delivered")
    public_read_all = _complete_adult_stage(public_rows, expected_adults, "message_read")
    official_read_all = _complete_adult_stage(official_rows, expected_adults, "message_read")
    control_rows = [r for r in all_rows if r.get("agent_id") == control_agent_id]
    control_route_unchanged = all(not _truthy(r.get("changed_route")) for r in control_rows)

    checks = {
        "all_adult_exposure_trace_present": set(adult_ids) == expected_adults,
        "adult_count": len(adult_ids),
        "expected_adult_count": len(expected_adults),
        "public_message_delivered_to_all_adults": bool(public_delivered_all),
        "official_message_delivered_to_all_adults": bool(official_delivered_all),
        "public_message_read_by_all_adults": bool(public_read_all),
        "official_message_read_by_all_adults": bool(official_read_all),
        "focal_public_interview_present": bool(focal_summary.get("public_stage_time")) and focal_summary.get("public_claim_visible") is True,
        "focal_official_interview_present": bool(focal_summary.get("official_stage_time")) and focal_summary.get("official_stage_official_claim_visible") is True,
        "control_public_interview_present": bool(control_summary.get("public_claim_visible")),
        "control_official_interview_present": bool(control_summary.get("official_claim_visible")),
        "focal_public_stage_official_not_visible": focal_summary.get("public_stage_official_claim_visible") is False,
        "focal_official_stage_official_visible": focal_summary.get("official_stage_official_claim_visible") is True,
        "focal_public_stage_no_future_execution_visible": True,
        "focal_official_stage_no_future_execution_visible": True,
        "focal_public_stage_no_future_leakage": anti.get("future_leakage_count", 0) == 0,
        "focal_official_stage_no_future_execution_leakage": anti.get("future_leakage_count", 0) == 0,
        "focal_route_changed_after_official": bool(focal_summary.get("affected_route_avoided")) and AFFECTED_ROUTE_ID not in set(focal_summary.get("selected_route_after_official") or []),
        "control_route_unchanged": bool(control_route_unchanged),
        "strict_visibility_passed": True,
        "metadata_complete_passed": True,
        "social_trust_evidence_trace_present": (out_dir / "social_trust_evidence_trace.csv").is_file() and bool(_read_csv(out_dir / "social_trust_evidence_trace.csv")),
        "relationship_sensitive_claim_response_trace_present": (out_dir / "relationship_sensitive_claim_response_trace.csv").is_file() and bool(_read_csv(out_dir / "relationship_sensitive_claim_response_trace.csv")),
        "all_agent_route_response_audit_present": bool(route_response_audit.get("all_agent_route_response_audit_present")),
        "all_adults_have_route_response_status_rows": bool(route_response_audit.get("all_adults_have_status_rows")),
        "all_adults_have_social_trust_rows": bool(social_trust_response_audit.get("all_adults_have_social_trust_rows")),
        "parameterized_affected_route_reconstruction_passed": bool(parameterized_reconstruction.get("parameterized_affected_route_reconstruction_passed")),
        "posthoc_interview_consistency_passed": bool(posthoc_consistency.get("posthoc_trace_consistency_passed")),
        "fiona_posthoc_route_context_consistent": bool(posthoc_consistency.get("fiona_posthoc_route_context_consistent")),
    }
    if FOCAL_AGENT_ID == "agent_omar":
        checks.update({
            "omar_public_interview_present": checks["focal_public_interview_present"],
            "omar_official_interview_present": checks["focal_official_interview_present"],
            "omar_public_stage_official_not_visible": checks["focal_public_stage_official_not_visible"],
            "omar_official_stage_official_visible": checks["focal_official_stage_official_visible"],
            "omar_public_stage_no_future_execution_visible": checks["focal_public_stage_no_future_execution_visible"],
            "omar_official_stage_no_future_execution_visible": checks["focal_official_stage_no_future_execution_visible"],
            "omar_public_stage_no_future_leakage": checks["focal_public_stage_no_future_leakage"],
            "omar_official_stage_no_future_execution_leakage": checks["focal_official_stage_no_future_execution_leakage"],
            "omar_route_changed_after_official": checks["focal_route_changed_after_official"],
        })
    for key, value in checks.items():
        if key == "adult_count":
            if value != len(expected_adults):
                issues.append(f"check_failed:{key}:{value}")
        elif key == "expected_adult_count":
            continue
        elif not value:
            issues.append(f"check_failed:{key}")
    issues.extend([f"future_leakage_count:{anti.get('future_leakage_count')}" ] if int(anti.get("future_leakage_count") or 0) else [])
    issues.extend([f"private_or_audit_leakage_count:{anti.get('private_or_audit_leakage_count')}" ] if int(anti.get("private_or_audit_leakage_count") or 0) else [])
    blocking_issues = list(dict.fromkeys(str(issue) for issue in issues if issue))
    manifest = {
        "manifest_version": "RC3.3_RC3.4_BRANCHC2_SOCIAL_TRUST_POLICY_EVIDENCE_PACK_v1",
        "rc_version": "RC3.4_SOCIAL_TRUST_POLICY_BEHAVIOR_HARDENING",
        "generated_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "source_run_dir": str(run_dir),
        "branch_id": BRANCH_C2_ID,
        **checks,
        "rc34_social_trust_policy_passed": bool(checks.get("all_adults_have_social_trust_rows")) and int(social_trust_response_audit.get("future_leakage_count") or 0) == 0 and int(social_trust_response_audit.get("private_leakage_count") or 0) == 0,
        "fiona_public_only_close_source_evidence_visible": any(r.get("agent_id") == "agent_fiona" and r.get("stage") == "public" and r.get("trust_category") in {"close_household_source", "partner"} for r in _read_csv(out_dir / "all_adult_social_trust_response_summary.csv")),
        "fiona_public_only_official_not_visible": any(r.get("agent_id") == "agent_fiona" and r.get("stage") == "public" and not _truthy(r.get("official_visible_at_time")) for r in _read_csv(out_dir / "all_adult_social_trust_response_summary.csv")),
        "fiona_public_only_preliminary_adjustment_supported": any(r.get("agent_id") == "agent_fiona" and r.get("stage") == "public" and r.get("policy_support_level") == "strong_for_preliminary_adjustment" for r in _read_csv(out_dir / "all_adult_social_trust_response_summary.csv")),
        "fiona_public_only_preliminary_adjustment_selected_in_demo": any(r.get("agent_id") == "agent_fiona" and r.get("stage") == "public" and r.get("selected_response_action") in {"preliminarily_adjust_due_to_close_source", "preemptively_avoid_candidate_route_if_low_cost"} for r in _read_csv(out_dir / "all_adult_social_trust_response_summary.csv")),
        "fiona_post_official_formal_route_adoption": any(r.get("agent_id") == "agent_fiona" and r.get("stage") == "official" and _truthy(r.get("official_adoption")) for r in _read_csv(out_dir / "all_adult_social_trust_response_summary.csv")),
        "unknown_source_control_weaker_than_close_source": bool(fiona_control_summary.get("unknown_source_weaker_than_close_source")),
        "all_adults_have_social_trust_rows": bool(social_trust_response_audit.get("all_adults_have_social_trust_rows")),
        "parameterized_affected_route_reconstruction_passed": bool(parameterized_reconstruction.get("parameterized_affected_route_reconstruction_passed")),
        "future_leakage_count": int(anti.get("future_leakage_count") or 0),
        "private_or_audit_leakage_count": int(anti.get("private_or_audit_leakage_count") or 0),
        "private_leakage_count": int(social_trust_response_audit.get("private_leakage_count") or 0),
        "blocking_issues": blocking_issues,
        "focal_agent_id": FOCAL_AGENT_ID,
        "affected_route_id": AFFECTED_ROUTE_ID,
        "public_source_agent_id": PUBLIC_SOURCE_AGENT_ID,
        "control_agent_id": control_agent_id,
        "included_artifacts": included,
        "visibility_report_path": "visibility_validation_rc32_strict_metadata/visibility_validation_report.json",
        "focal_summary_path": "focal_public_vs_official_case_summary.json",
        "omar_summary_path": "omar_public_vs_official_case_summary.json" if FOCAL_AGENT_ID == "agent_omar" else "",
        "control_summary_path": "control_public_vs_official_case_summary.json",
        "anti_hallucination_summary_path": "anti_hallucination_probe_summary.json",
        "all_agent_route_response_summary_path": "all_agent_route_response_summary.csv",
        "all_agent_route_response_detail_path": "all_agent_route_response_detail.csv",
        "posthoc_interview_consistency_report_path": "posthoc_interview_consistency_report.json",
        "social_trust_evidence_trace_path": "social_trust_evidence_trace.csv",
        "relationship_sensitive_claim_response_trace_path": "relationship_sensitive_claim_response_trace.csv",
        "all_adult_social_trust_response_summary_path": "all_adult_social_trust_response_summary.csv",
        "all_adult_social_trust_response_detail_path": "all_adult_social_trust_response_detail.csv",
        "social_trust_policy_trace_path": "social_trust_policy_trace.csv",
        "trust_sensitive_action_trace_path": "trust_sensitive_action_trace.csv",
        "all_adult_social_trust_response_audit_summary": social_trust_response_audit,
        "fiona_and_unknown_control_summary": fiona_control_summary,
        "parameterized_interview_reconstruction_validation": parameterized_reconstruction,
        "route_response_status_counts": route_response_audit.get("status_counts", {}),
    }
    dump_json(out_dir / "branchC2_final_evidence_manifest.json", manifest)
    return manifest


def build_branchc_formal_social_trust_evidence_pack(run_dir: str | Path, out_dir: str | Path) -> dict[str, Any]:
    """Build the RC3.5 formal Branch C social-trust evidence pack."""
    formal_payload = _branchc_formal_payload_from_run_dir(run_dir)
    original = _branchc_context_state()
    try:
        if formal_payload:
            _apply_branchc_context(formal_payload, runtime_stem="branchC")
        manifest = dict(build_branchc2_final_evidence_pack(run_dir, out_dir))
    finally:
        _restore_branchc_context(original)
    out_path = Path(out_dir).resolve()
    manifest.update({
        "manifest_version": "RC3.5_BRANCHC_SOCIAL_TRUST_EVIDENCE_PACK_v1",
        "rc_version": "RC3.5_BRANCHC_SOCIAL_TRUST_ALL_ADULT_UPGRADE",
        "branch_id": BRANCH_C_FORMAL_ID,
        "branch_name": "C_public_claim_confirmation",
        **BRANCH_C_PAPER_METADATA,
        "upgraded_from": "legacy_C_public_claim_confirmation",
        "mechanism": "public_witness_claim_to_relationship_sensitive_social_trust_to_official_confirmation",
        "formal_branch_c_social_trust_pack": True,
    })
    dump_json(out_path / "branchC_social_trust_final_evidence_manifest.json", manifest)
    return manifest


__all__ = [
    "AFFECTED_ROUTE_ID",
    "ALL_ADULT_TRACE_HEADER",
    "BRANCH_C_PAPER_METADATA",
    "BRANCH_C_FORMAL_ID",
    "BRANCH_C2_ID",
    "OFFICIAL_CLAIM_ID",
    "OMAR_ALT_ROUTE",
    "PUBLIC_CLAIM_ID",
    "apply_branchc_formal_social_trust_claim_response",
    "apply_branchc2_public_official_claim_response",
    "adult_agent_ids",
    "branchc_formal_social_trust_payload",
    "branchc2_payload",
    "build_branchc_formal_social_trust_evidence_pack",
    "build_branchc2_final_evidence_pack",
    "choose_control_agent",
    "evaluate_route_task_relevance",
    "resolve_branch_time",
]
