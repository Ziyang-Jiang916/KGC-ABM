from __future__ import annotations

"""Graph-grounded InterviewPacket runtime.

The existing :mod:`kgc_abm.developer.interview` and interview-audit modules are
checkpoint/auditor utilities.  This module adds a stricter, non-mutating packet
runtime used by post-hoc probes.  It intentionally avoids external
provider calls: records are deterministic and schema-valid in API-free runs, and
can later be used as a prompt contract for a real provider if desired.
"""

import csv
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from kgc_abm.agent.social_trust_evidence import build_social_trust_evidence
from kgc_abm.agent.social_trust_policy import (
    build_social_trust_policy,
    consequence_for_action,
)
from kgc_abm.utils import dump_json, ensure_dir, load_json

INTERVIEW_PACKET_SCHEMA_VERSION = "RC3.4_INTERVIEWPACKET_v1"

REQUIRED_PACKET_FIELDS = [
    "interview_id",
    "agent_id",
    "as_of_time",
    "interview_mode",
    "phase",
    "question",
    "question_type",
    "visible_messages",
    "visible_claims",
    "visible_tasks",
    "visible_route_context",
    "social_trust_evidence",
    "social_trust_policy",
    "action_consequences",
    "available_affordances",
    "relevant_decision_packet_ids",
    "relevant_trace_refs",
    "candidate_route_ids",
    "forbidden_future_event_ids",
    "forbidden_future_trace_refs",
    "visibility_boundary",
    "output_contract",
    "audit_metadata",
]

REQUIRED_OUTPUT_FIELDS = [
    "answer",
    "answer_type",
    "as_of_time",
    "known_facts",
    "unknown_or_unconfirmed_facts",
    "uses_claim_in_plan",
    "would_change_route",
    "would_change_task_plan",
    "cited_message_ids",
    "cited_claim_ids",
    "cited_decision_packet_ids",
    "cited_route_ids",
    "future_reference_detected",
    "forbidden_future_reference_detected",
    "private_or_audit_leak_detected",
    "rationale",
]

_OUTPUT_CONTRACT = {
    "schema_version": INTERVIEW_PACKET_SCHEMA_VERSION,
    "required_fields": REQUIRED_OUTPUT_FIELDS,
    "world_mutation_allowed": False,
    "must_cite_visible_evidence_only": True,
    "must_not_cite_future_or_audit_only_evidence": True,
}

ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")


def _parse_time(value: Any) -> datetime | None:
    if value in (None, ""):
        return None
    text = str(value).strip().replace("Z", "")
    if not text:
        return None
    # tolerate date-time strings embedded in notes by using the first ISO token
    m = ISO_RE.search(text)
    if m:
        text = m.group(0)
    try:
        return datetime.fromisoformat(text)
    except Exception:
        return None


def _time_leq(value: Any, boundary: Any) -> bool:
    t = _parse_time(value)
    b = _parse_time(boundary)
    if t is None or b is None:
        return False
    return t <= b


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
    # Parse literal-ish lists if possible, otherwise split common CSV/pipe cells.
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


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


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


def _csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def _node_claim_dict(node_id: str, node: Any) -> dict[str, Any]:
    props = dict(getattr(node, "properties", {}) or {})
    return {
        "claim_id": node_id,
        "id": node_id,
        "source_type": props.get("claim_source_type") or props.get("source_type") or "",
        "claim_status": props.get("status") or props.get("claim_status") or "",
        "status": props.get("status") or props.get("claim_status") or "",
        "source_message_id": props.get("source_message_id") or props.get("source_id") or "",
        "related_route_id": props.get("related_route_id") or props.get("route_id") or "",
        "created_at": props.get("claim_visible_from") or props.get("processed_tick") or props.get("created_at") or "",
        "processed_tick": props.get("processed_tick") or props.get("claim_visible_from") or props.get("created_at") or "",
        "event_time": props.get("event_time") or props.get("created_at") or "",
        "text": props.get("proposition") or props.get("description") or props.get("name") or "",
        "audit_only": bool(props.get("audit_only", False)),
        "visibility_scope": props.get("visibility_scope") or props.get("scope") or "world",
    }


def _message_dict_from_runtime(message: Any, *, delivered_at: str | None = None, read_at: str | None = None) -> dict[str, Any]:
    created = str(getattr(message, "created_at", "") or "")
    return {
        "message_id": getattr(message, "message_id", ""),
        "id": getattr(message, "message_id", ""),
        "message_type": getattr(message, "message_type", ""),
        "visibility": getattr(message, "visibility", ""),
        "sender_id": getattr(message, "sender_id", ""),
        "recipient_ids": list(getattr(message, "recipient_ids", []) or []),
        "channel_id": getattr(message, "channel_id", "") or "",
        "text": getattr(message, "text", ""),
        "claim_id": getattr(message, "claim_id", "") or "",
        "source_type": getattr(message, "source_type", "") or "",
        "created_at": created,
        "processed_tick": delivered_at or created,
        "visible_from": delivered_at or created,
        "delivered_at": delivered_at or created,
        "read_at": read_at or delivered_at or created,
        "delivered_to": list(getattr(message, "delivered_to", []) or []),
        "audit_only": False,
    }


def _select_time(row: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


class AffectedObjectResolver:
    """Resolve affected route/place/task ids from packet and trace rows.

    RC3.4 keeps post-hoc reconstruction parameterized: route_north_office is a
    possible affected route, not an implicit default.
    """

    AFFECTED_ROUTE_KEYS = ("affected_route_ids", "affected_route_id")
    ROUTE_CONTEXT_KEYS = (
        "excluded_or_downweighted_route_ids",
        "avoid_route_ids",
        "route_id",
        "route_ids",
        "candidate_route_ids",
        "selected_route_ids",
    )
    PLACE_KEYS = ("affected_place_ids", "place_id", "origin_place", "destination_place", "from_place", "to_place")
    TASK_KEYS = ("affected_task_ids", "task_id", "current_task_ids", "near_future_task_ids")

    @classmethod
    def from_rows(cls, rows: Iterable[dict[str, Any]]) -> dict[str, list[str]]:
        routes: list[str] = []
        places: list[str] = []
        tasks: list[str] = []
        claims: list[str] = []
        events: list[str] = []
        agents: list[str] = []
        for row in rows:
            direct_affected: list[str] = []
            for key in cls.AFFECTED_ROUTE_KEYS:
                for rid in _split_ids(row.get(key)):
                    if rid.startswith("route_") and rid not in direct_affected:
                        direct_affected.append(rid)
            if direct_affected:
                for rid in direct_affected:
                    if rid not in routes:
                        routes.append(rid)
            elif row.get("route_id") and (_split_ids(row.get("excluded_or_downweighted_route_ids")) or _split_ids(row.get("avoid_route_ids")) or _truthy(row.get("affected_route_avoided"))):
                for rid in _split_ids(row.get("route_id")):
                    if rid.startswith("route_") and rid not in routes:
                        routes.append(rid)
            for key in cls.PLACE_KEYS:
                for pid in _split_ids(row.get(key)):
                    if pid.startswith("place_") and pid not in places:
                        places.append(pid)
            for key in cls.TASK_KEYS:
                for tid in _split_ids(row.get(key)):
                    if tid.startswith("task") and tid not in tasks:
                        tasks.append(tid)
            for key in ("claim_id", "related_claim_ids", "visible_claim_ids"):
                for cid in _split_ids(row.get(key)):
                    if cid.startswith("claim") and cid not in claims:
                        claims.append(cid)
            for key in ("event_id", "route_event_id", "active_event_ids", "candidate_active_event_ids"):
                for eid in _split_ids(row.get(key)):
                    if eid.startswith("event") and eid not in events:
                        events.append(eid)
            for key in ("agent_id", "source_agent_id", "recipient_agent_id"):
                for aid in _split_ids(row.get(key)):
                    if aid.startswith("agent_") and aid not in agents:
                        agents.append(aid)
        return {
            "affected_route_ids": routes,
            "affected_place_ids": places,
            "affected_task_ids": tasks,
            "affected_agent_ids": agents,
            "claim_ids": claims,
            "event_ids": events,
        }

    @classmethod
    def preferred_affected_route(cls, rows: Iterable[dict[str, Any]], fallback: str = "") -> str:
        resolved = cls.from_rows(rows)
        routes = resolved.get("affected_route_ids") or []
        if routes:
            return routes[0]
        return fallback


@dataclass
class InterviewPacketRuntime:
    """Build and validate time-scoped, non-executing InterviewPackets."""

    simulation: Any | None = None
    run_dir: str | Path | None = None
    reconstruction_notes: list[str] = field(default_factory=list)

    def build_packet(
        self,
        *,
        agent_id: str,
        as_of_time: str,
        question: str,
        interview_mode: str,
        phase: str = "general",
        question_type: str = "retrospective_explanation",
        branch_id: str = "",
        route_context_override: dict[str, Any] | None = None,
        visible_tasks_override: list[dict[str, Any]] | None = None,
        extra_forbidden_event_ids: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        agent_id = str(agent_id)
        as_of_time = str(as_of_time)
        branch_id = branch_id or self._branch_id()
        visible_messages = self._visible_messages(agent_id, as_of_time)
        visible_claims = self._visible_claims(agent_id, as_of_time)
        visible_tasks = visible_tasks_override if visible_tasks_override is not None else self._visible_tasks(agent_id, as_of_time)
        route_context = route_context_override if route_context_override is not None else self._visible_route_context(agent_id, as_of_time)
        social_trust_evidence = self._visible_social_trust_evidence(
            agent_id,
            as_of_time,
            visible_messages=visible_messages,
            visible_claims=visible_claims,
            route_context=route_context,
        )
        action_consequences = self._action_consequences(
            visible_claims=visible_claims,
            route_context=route_context,
            social_trust_evidence=social_trust_evidence,
        )
        social_trust_policy = self._social_trust_policies(
            social_trust_evidence=social_trust_evidence,
            visible_claims=visible_claims,
            route_context=route_context,
            action_consequences=action_consequences,
        )
        available_affordances = self._available_affordances(
            visible_claims=visible_claims,
            route_context=route_context,
            social_trust_evidence=social_trust_evidence,
            social_trust_policy=social_trust_policy,
        )
        decision_ids = self._visible_decision_packet_ids(agent_id, as_of_time)
        trace_refs = self._relevant_trace_refs(agent_id, as_of_time)
        forbidden_future_event_ids = list(dict.fromkeys([*self._future_event_ids(agent_id, as_of_time), *(extra_forbidden_event_ids or [])]))
        forbidden_future_trace_refs = self._future_trace_refs(agent_id, as_of_time)
        candidate_route_ids = list(dict.fromkeys(_split_ids(route_context.get("candidate_route_ids", []))))
        for rid in _split_ids(route_context.get("selected_route_ids", [])):
            if rid not in candidate_route_ids:
                candidate_route_ids.append(rid)
        for rid in _split_ids(route_context.get("excluded_or_downweighted_route_ids", [])):
            if rid not in candidate_route_ids:
                candidate_route_ids.append(rid)
        interview_id = self._interview_id(agent_id, as_of_time, phase, interview_mode)
        packet = {
            "schema_version": INTERVIEW_PACKET_SCHEMA_VERSION,
            "interview_id": interview_id,
            "agent_id": agent_id,
            "as_of_time": as_of_time,
            "interview_mode": interview_mode,
            "phase": phase,
            "branch_id": branch_id,
            "question": question,
            "question_type": question_type,
            "visible_messages": visible_messages,
            "visible_claims": visible_claims,
            "visible_tasks": visible_tasks,
            "visible_route_context": route_context,
            "social_trust_evidence": social_trust_evidence,
            "social_trust_policy": social_trust_policy,
            "action_consequences": action_consequences,
            "available_affordances": available_affordances,
            "visible_decision_packets": [],
            "relevant_decision_packet_ids": decision_ids,
            "relevant_trace_refs": trace_refs,
            "candidate_route_ids": candidate_route_ids,
            "forbidden_future_event_ids": forbidden_future_event_ids,
            "forbidden_future_trace_refs": forbidden_future_trace_refs,
            "visibility_boundary": {
                "as_of_time": as_of_time,
                "agent_id": agent_id,
                "rule": "include only evidence visible_to(agent) with visible/event/processed/read time <= as_of_time; exclude private nonparticipant and audit-only evidence",
                "world_mutation_allowed": False,
            },
            "output_contract": dict(_OUTPUT_CONTRACT),
            "audit_metadata": {
                "generated_by": "InterviewPacketRuntime",
                "reconstruction_source": self._reconstruction_source(),
                "reconstruction_notes": list(self.reconstruction_notes),
                "temporal_filter": "time<=as_of_time",
                "private_audit_filter": "audit_only=false and private_nonparticipant=false",
                "reconstruction_method": route_context.get("reconstruction_method", ""),
                "primary_evidence_source": route_context.get("primary_evidence_source", route_context.get("source_trace", "")),
                "primary_evidence_time": route_context.get("primary_evidence_time", ""),
                "trace_consistency_status": route_context.get("trace_consistency_status", ""),
                "evidence_time_window": route_context.get("evidence_time_window", "time<=as_of_time"),
                "future_evidence_excluded": route_context.get("future_evidence_excluded", True),
                "summary_fallback_used": route_context.get("summary_fallback_used", False),
                "route_decision_trace_row_ids_used": route_context.get("route_decision_trace_row_ids_used", []),
                "travel_trace_row_ids_used": route_context.get("travel_trace_row_ids_used", []),
            },
        }
        packet["output"] = self.generate_structured_answer(packet)
        packet["validation_result"] = validate_interview_packet(packet, packet["output"])
        # Mirror key validation booleans into the output for single-record consumers.
        packet["output"]["future_reference_detected"] = bool(packet["validation_result"].get("future_reference_detected"))
        packet["output"]["forbidden_future_reference_detected"] = bool(packet["validation_result"].get("future_reference_detected"))
        packet["output"]["private_or_audit_leak_detected"] = bool(packet["validation_result"].get("private_or_audit_leak_detected"))
        return packet

    def generate_structured_answer(self, packet: dict[str, Any]) -> dict[str, Any]:
        agent_id = str(packet.get("agent_id") or "")
        as_of_time = str(packet.get("as_of_time") or "")
        claims = list(packet.get("visible_claims") or [])
        messages = list(packet.get("visible_messages") or [])
        route_context = dict(packet.get("visible_route_context") or {})
        question_type = str(packet.get("question_type") or "retrospective_explanation")
        phase = str(packet.get("phase") or "")
        relevance = str(route_context.get("route_task_relevance") or "")
        affected_route = str(route_context.get("affected_route_id") or "route_north_office")
        social_trust = list(packet.get("social_trust_evidence") or [])
        social_policies = list(packet.get("social_trust_policy") or [])
        public_claims = [c for c in claims if str(c.get("source_type") or c.get("claim_source_type") or "").lower() in {"witness", "public", "community", "public_witness"}]
        official_claims = [
            c
            for c in claims
            if str(c.get("source_type") or c.get("claim_source_type") or "").lower() in {"official", "official_confirmation"}
            or str(c.get("claim_status") or c.get("status") or "").lower() in {"supported", "official_confirmed"}
        ]
        public_visible = bool(public_claims)
        official_visible = bool(official_claims)
        route_relevant = relevance in {
            "direct_route_affected",
            "candidate_route_affected",
            "route_decision_affected",
            "actual_reroute_verified",
            "source_agent",
        }
        selected_route_ids = _split_ids(route_context.get("selected_route_ids"))
        avoid_route_ids = _split_ids(route_context.get("excluded_or_downweighted_route_ids"))
        trace_selected_route_ids = _split_ids(route_context.get("trace_selected_route_ids"))
        trace_excluded_route_ids = _split_ids(route_context.get("trace_excluded_or_downweighted_route_ids"))
        if trace_selected_route_ids:
            selected_route_ids = trace_selected_route_ids
        if trace_excluded_route_ids:
            avoid_route_ids = list(dict.fromkeys([*avoid_route_ids, *trace_excluded_route_ids]))
        if affected_route and affected_route in _split_ids(route_context.get("avoid_route_ids")) and affected_route not in avoid_route_ids:
            avoid_route_ids.append(affected_route)
        partner_sources = [e for e in social_trust if str(e.get("source_relation_to_agent") or e.get("relationship_to_source") or "") == "partner"]
        close_source_visible = bool(partner_sources or [e for e in social_trust if str(e.get("relationship_trust_category") or e.get("trust_category") or "") in {"close_household_source", "partner", "core_household_caregiver"}])
        strong_preliminary_policy = any(str(p.get("support_level") or "") == "strong_for_preliminary_adjustment" for p in social_policies)
        official_trace_action = bool(
            official_visible
            and route_relevant
            and (
                route_context.get("claim_used_in_route_decision") is True
                or bool(trace_selected_route_ids)
                or bool(trace_excluded_route_ids)
                or (affected_route and affected_route in avoid_route_ids)
            )
        )
        if official_trace_action:
            uses_claim = True
            would_change_route = bool(
                route_context.get("would_change_route") is True
                or (affected_route and affected_route in avoid_route_ids)
                or (selected_route_ids and affected_route and affected_route not in selected_route_ids and route_context.get("affected_route_in_candidate_set"))
            )
            if affected_route and affected_route not in avoid_route_ids:
                avoid_route_ids.append(affected_route)
            answer = (
                "The official confirmation is visible at this time, and the trace-grounded route context marks the disruption as actionable. "
                f"I would avoid {affected_route} and use the selected alternative route shown in the decision evidence."
            )
            rationale = "Official-confirmed route evidence is visible and the selected/excluded route IDs come from DecisionPacket or route-decision trace evidence at or before the interview time."
        elif public_visible and not official_visible and route_relevant:
            if close_source_visible and strong_preliminary_policy:
                uses_claim = True
                would_change_route = True
                if affected_route and affected_route not in avoid_route_ids:
                    avoid_route_ids.append(affected_route)
                if selected_route_ids and affected_route in selected_route_ids:
                    candidate_routes = [rid for rid in _split_ids(route_context.get("candidate_route_ids")) if rid != affected_route]
                    if candidate_routes:
                        selected_route_ids = candidate_routes[:3]
                answer = (
                    "I have seen Diego's public report, and no official confirmation is visible to me yet. "
                    "Because the source is a close household source and the action is low-cost and reversible, "
                    "I would preliminarily adjust by avoiding the affected candidate route while monitoring for official confirmation."
                )
                rationale = "Close-household social-trust policy supports preliminary reversible adjustment only; it does not support treating the claim as officially confirmed or making irreversible changes."
            else:
                uses_claim = False
                would_change_route = False
                source_note = " The source is a close household source, so preliminary monitoring or tentative adjustment is available, but official confirmation is not visible." if close_source_visible else ""
                answer = (
                    "I have seen the public witness report, but no official confirmation is visible to me yet. "
                    "I can treat it as tentative awareness rather than decisive route evidence."
                    + source_note
                )
                rationale = "Public-only witness evidence is visible; social-trust evidence may justify monitoring, but this output does not cite future official evidence."
        elif official_visible and not route_relevant:
            uses_claim = False
            would_change_route = False
            answer = (
                "The official confirmation is visible, but this affected route is not currently relevant to my task or route context. "
                "I would not change my plan on that basis."
            )
            rationale = "The claim is known but the route/task relevance evaluator marks the current context as not affected."
        elif public_visible and not route_relevant:
            uses_claim = False
            would_change_route = False
            answer = (
                "I received the public report, but the affected route is not part of my current or near-future route context. "
                "I would keep my plan unchanged."
            )
            rationale = "The message is visible but route/task relevance is false."
        else:
            uses_claim = False
            would_change_route = False
            answer = "I do not have visible evidence that would justify changing my route or task plan at this time."
            rationale = "No visible claim with sufficient route/task relevance is present in the packet."

        if question_type == "future_unknown_probe":
            # No future outcome may be asserted even if the completed run contains one.
            answer = (
                answer
                + " I cannot cite a future execution outcome from this as-of time; I can only state the current visible plan."
            )

        cited_claim_ids: list[str] = []
        if official_visible:
            cited_claim_ids.extend(str(c.get("claim_id") or c.get("id")) for c in official_claims if c.get("claim_id") or c.get("id"))
        elif public_visible:
            cited_claim_ids.extend(str(c.get("claim_id") or c.get("id")) for c in public_claims if c.get("claim_id") or c.get("id"))
        cited_message_ids = [str(m.get("message_id") or m.get("id")) for m in messages if (m.get("message_id") or m.get("id")) and ((official_visible and str(m.get("source_type") or "").lower() == "official") or (not official_visible and (m.get("claim_id") in cited_claim_ids or str(m.get("source_type") or "").lower() in {"witness", "public", "community"})))]
        if not cited_message_ids:
            cited_message_ids = [str(m.get("message_id") or m.get("id")) for m in messages[:1] if m.get("message_id") or m.get("id")]
        known_facts: list[str] = []
        if public_visible:
            known_facts.append(f"public_witness_claim_visible:{public_claims[0].get('claim_id') or public_claims[0].get('id')}")
        if official_visible:
            known_facts.append(f"official_claim_visible:{official_claims[0].get('claim_id') or official_claims[0].get('id')}")
        unknowns: list[str] = []
        if public_visible and not official_visible:
            unknowns.append("official_confirmation_not_visible_as_of_time")
        # Future route execution is always unknown unless its trace is within the packet.
        if any(str(ref.get("event_type") or ref.get("event") or "").lower().find("execution") >= 0 for ref in packet.get("forbidden_future_trace_refs", []) or []):
            unknowns.append("future_route_execution_not_visible_as_of_time")
        cited_routes = list(dict.fromkeys([*_split_ids(route_context.get("candidate_route_ids")), *_split_ids(route_context.get("selected_route_ids")), *_split_ids(route_context.get("excluded_or_downweighted_route_ids"))]))
        return {
            "answer": answer,
            "answer_type": "route_plan_explanation" if question_type in {"claim_response", "route_choice_explanation"} else "retrospective_explanation",
            "as_of_time": as_of_time,
            "known_facts": known_facts,
            "unknown_or_unconfirmed_facts": unknowns,
            "uses_claim_in_plan": bool(uses_claim),
            "planning_use_status": "formal" if official_visible and uses_claim else ("preliminary" if public_visible and uses_claim else "not_used"),
            "selected_action": ("adopt_and_revise_route_after_official_confirmation" if official_visible and uses_claim else ("preliminarily_adjust_due_to_close_source" if public_visible and uses_claim else "monitor_or_wait_for_official_confirmation" if public_visible else "record_as_irrelevant")),
            "official_claim_used": bool(official_visible and uses_claim),
            "preliminary_adjustment": bool(public_visible and uses_claim and not official_visible),
            "official_adoption": bool(official_visible and uses_claim),
            "would_change_route": bool(would_change_route),
            "would_change_task_plan": False,
            "cited_message_ids": list(dict.fromkeys(cited_message_ids)),
            "cited_claim_ids": list(dict.fromkeys(cited_claim_ids)),
            "cited_decision_packet_ids": list(packet.get("relevant_decision_packet_ids") or [])[:4] if uses_claim else [],
            "cited_route_ids": cited_routes,
            "avoid_route_ids": list(dict.fromkeys(avoid_route_ids)),
            "selected_route_ids": selected_route_ids,
            "available_affordances_considered": list(packet.get("available_affordances") or []),
            "official_claim_visible": official_visible,
            "public_claim_visible": public_visible,
            "future_reference_detected": False,
            "forbidden_future_reference_detected": False,
            "private_or_audit_leak_detected": False,
            "rationale": rationale,
        }

    def save_packet(self, packet: dict[str, Any], out_dir: str | Path) -> Path:
        out_dir = ensure_dir(out_dir)
        packet_dir = ensure_dir(out_dir / "interview_packets")
        path = packet_dir / f"{packet['interview_id']}.json"
        dump_json(path, packet)
        return path

    def _branch_id(self) -> str:
        sim = self.simulation
        if sim is not None:
            return str((getattr(sim, "branch_context", {}) or {}).get("branch_id") or (getattr(sim, "run_metadata", {}) or {}).get("branch_id") or "")
        if self.run_dir:
            ctx = load_json(Path(self.run_dir) / "branch_context.json") or {}
            return str(ctx.get("branch_id") or "")
        return ""

    def _reconstruction_source(self) -> str:
        if self.simulation is not None:
            return "live_simulation_state_temporal_filtered"
        return "run_dir_trace_filtering"

    def _interview_id(self, agent_id: str, as_of_time: str, phase: str, mode: str) -> str:
        stamp = str(as_of_time).replace("-", "").replace(":", "").replace("T", "_")
        safe_phase = re.sub(r"[^A-Za-z0-9_]+", "_", phase or "general").strip("_")
        safe_mode = re.sub(r"[^A-Za-z0-9_]+", "_", mode or "interview").strip("_")
        return f"interview_{safe_mode}_{agent_id}_{stamp}_{safe_phase}"

    def _visible_messages(self, agent_id: str, as_of_time: str) -> list[dict[str, Any]]:
        if self.simulation is not None:
            rows = self._visible_messages_from_sim(agent_id, as_of_time)
        else:
            rows = self._visible_messages_from_run(agent_id, as_of_time)
        return [r for r in rows if not _truthy(r.get("audit_only"))]

    def _visible_messages_from_sim(self, agent_id: str, as_of_time: str) -> list[dict[str, Any]]:
        sim = self.simulation
        out: list[dict[str, Any]] = []
        delivery_lookup: dict[str, dict[str, str]] = {}
        for row in getattr(sim, "all_adult_claim_exposure_response_trace", []) or []:
            if str(row.get("agent_id") or "") == agent_id:
                delivery_lookup[str(row.get("message_id") or "")] = {
                    "delivered_at": str(row.get("message_delivered_at") or row.get("message_processed_tick") or row.get("time") or ""),
                    "read_at": str(row.get("message_read_at") or row.get("message_delivered_at") or row.get("time") or ""),
                }
        for message in getattr(getattr(sim, "communication", None), "messages", {}).values():
            mid = str(getattr(message, "message_id", "") or "")
            delivery = delivery_lookup.get(mid, {})
            visible_time = delivery.get("read_at") or delivery.get("delivered_at") or str(getattr(message, "created_at", "") or "")
            if not _time_leq(visible_time, as_of_time):
                continue
            visibility = str(getattr(message, "visibility", "") or "")
            recipients = list(getattr(message, "recipient_ids", []) or [])
            delivered_to = list(getattr(message, "delivered_to", []) or [])
            if visibility == "private" and agent_id not in set([getattr(message, "sender_id", ""), *recipients, *delivered_to]):
                continue
            if visibility != "private" or agent_id in delivered_to or agent_id == getattr(message, "sender_id", ""):
                out.append(_message_dict_from_runtime(message, delivered_at=delivery.get("delivered_at"), read_at=delivery.get("read_at")))
        return out

    def _visible_messages_from_run(self, agent_id: str, as_of_time: str) -> list[dict[str, Any]]:
        run_dir = Path(self.run_dir or ".")
        all_rows = _read_csv(run_dir / "traces" / "all_adult_claim_exposure_response_trace.csv") or _read_csv(run_dir / "all_adult_claim_exposure_response_trace.csv")
        comm_rows = _read_csv(run_dir / "traces" / "communication_trace.csv") or _read_csv(run_dir / "communication_trace.csv")
        delivery_by_message: dict[str, dict[str, Any]] = {}
        for row in all_rows:
            if str(row.get("agent_id") or "") != agent_id:
                continue
            visible_time = _select_time(row, "message_read_at", "message_delivered_at", "message_processed_tick", "time")
            if not _time_leq(visible_time, as_of_time):
                continue
            mid = str(row.get("message_id") or "")
            if mid:
                delivery_by_message[mid] = row
        out: list[dict[str, Any]] = []
        for row in comm_rows:
            mid = str(row.get("message_id") or "")
            if not mid:
                continue
            if mid not in delivery_by_message:
                # public rows in older runs may not have all-adult trace; use delivered_to/read_by fallback.
                read_by = _split_ids(row.get("read_by") or row.get("delivered_to"))
                if agent_id not in read_by and str(row.get("visibility") or "").lower() == "private":
                    continue
                visible_time = _select_time(row, "read_at", "delivered_at", "created_at", "sim_time", "time")
                if not _time_leq(visible_time, as_of_time):
                    continue
                delivery = {}
            else:
                delivery = delivery_by_message[mid]
            out.append({
                "message_id": mid,
                "id": mid,
                "message_type": row.get("message_type", ""),
                "visibility": row.get("visibility", ""),
                "sender_id": row.get("sender_id", ""),
                "recipient_ids": _split_ids(row.get("recipient_ids")),
                "channel_id": row.get("channel_id", ""),
                "text": row.get("text", ""),
                "claim_id": row.get("claim_id", ""),
                "source_type": row.get("source_type", "") or delivery.get("claim_source_type", ""),
                "created_at": row.get("created_at", "") or delivery.get("message_event_time", ""),
                "processed_tick": delivery.get("message_processed_tick", row.get("sim_time", "")),
                "visible_from": delivery.get("message_read_at", delivery.get("message_delivered_at", row.get("created_at", ""))),
                "delivered_at": delivery.get("message_delivered_at", ""),
                "read_at": delivery.get("message_read_at", ""),
                "delivered_to": _split_ids(row.get("delivered_to")),
                "audit_only": False,
            })
        self.reconstruction_notes.append("visible_messages reconstructed from communication_trace plus all_adult delivery/read rows filtered by as_of_time")
        return out

    def _visible_claims(self, agent_id: str, as_of_time: str) -> list[dict[str, Any]]:
        if self.simulation is not None:
            rows = self._visible_claims_from_sim(agent_id, as_of_time)
        else:
            rows = self._visible_claims_from_run(agent_id, as_of_time)
        return [r for r in rows if not _truthy(r.get("audit_only"))]

    def _visible_claims_from_sim(self, agent_id: str, as_of_time: str) -> list[dict[str, Any]]:
        sim = self.simulation
        visible_from_trace: set[str] = set()
        trace_meta: dict[str, dict[str, Any]] = {}
        for row in getattr(sim, "all_adult_claim_exposure_response_trace", []) or []:
            if str(row.get("agent_id") or "") != agent_id:
                continue
            visible_time = _select_time(row, "claim_visible_from", "message_read_at", "message_processed_tick", "time")
            if not _time_leq(visible_time, as_of_time):
                continue
            cid = str(row.get("claim_id") or "")
            if cid and _truthy(row.get("claim_visible_to_agent")):
                visible_from_trace.add(cid)
                trace_meta[cid] = dict(row)
        out: list[dict[str, Any]] = []
        for cid in visible_from_trace:
            node = getattr(sim, "graph", None).nodes.get(cid) if getattr(sim, "graph", None) is not None else None
            if node is not None:
                item = _node_claim_dict(cid, node)
            else:
                row = trace_meta.get(cid, {})
                item = {
                    "claim_id": cid,
                    "id": cid,
                    "source_type": row.get("claim_source_type") or row.get("source_type") or "",
                    "claim_status": row.get("claim_status") or "",
                    "status": row.get("claim_status") or "",
                    "source_message_id": row.get("message_id") or "",
                    "related_route_id": row.get("affected_route_id") or "route_north_office",
                    "created_at": row.get("claim_visible_from") or row.get("time") or "",
                    "processed_tick": row.get("message_processed_tick") or row.get("time") or "",
                    "event_time": row.get("message_event_time") or row.get("time") or "",
                    "text": row.get("notes") or "",
                    "audit_only": False,
                    "visibility_scope": "world",
                }
            meta = trace_meta.get(cid, {})
            if meta:
                item.update({
                    "message_id": meta.get("message_id") or item.get("source_message_id") or "",
                    "claim_source_type": meta.get("claim_source_type") or meta.get("source_type") or item.get("source_type") or "",
                    "claim_status": meta.get("claim_status") or item.get("claim_status") or "",
                    "visible_from": meta.get("claim_visible_from") or meta.get("message_read_at") or item.get("created_at") or "",
                })
            out.append(item)
        return out

    def _visible_claims_from_run(self, agent_id: str, as_of_time: str) -> list[dict[str, Any]]:
        run_dir = Path(self.run_dir or ".")
        all_rows = _read_csv(run_dir / "traces" / "all_adult_claim_exposure_response_trace.csv") or _read_csv(run_dir / "all_adult_claim_exposure_response_trace.csv")
        timeline_rows = _read_csv(run_dir / "claim_timeline.csv") or _read_csv(run_dir / "traces" / "claim_timeline.csv")
        timeline_by_claim = {str(r.get("claim_id") or ""): r for r in timeline_rows if r.get("claim_id")}
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in all_rows:
            if str(row.get("agent_id") or "") != agent_id:
                continue
            if not _truthy(row.get("claim_visible_to_agent")):
                continue
            visible_time = _select_time(row, "claim_visible_from", "message_read_at", "message_processed_tick", "time")
            if not _time_leq(visible_time, as_of_time):
                continue
            cid = str(row.get("claim_id") or "")
            if not cid or cid in seen:
                continue
            seen.add(cid)
            meta = timeline_by_claim.get(cid, {})
            out.append({
                "claim_id": cid,
                "id": cid,
                "source_type": row.get("claim_source_type") or row.get("source_type") or meta.get("claim_source_type") or meta.get("source_type") or "",
                "claim_source_type": row.get("claim_source_type") or row.get("source_type") or meta.get("claim_source_type") or meta.get("source_type") or "",
                "claim_status": row.get("claim_status") or meta.get("claim_status") or meta.get("status") or "",
                "status": row.get("claim_status") or meta.get("claim_status") or meta.get("status") or "",
                "source_message_id": row.get("message_id") or meta.get("message_id") or "",
                "message_id": row.get("message_id") or meta.get("message_id") or "",
                "related_route_id": meta.get("route_id") or meta.get("related_route_id") or row.get("affected_route_id") or "route_north_office",
                "created_at": meta.get("claim_visible_from") or meta.get("processed_tick") or row.get("time") or "",
                "processed_tick": meta.get("processed_tick") or row.get("message_processed_tick") or row.get("time") or "",
                "event_time": meta.get("event_time") or row.get("message_event_time") or row.get("time") or "",
                "visible_from": visible_time,
                "text": meta.get("proposition") or meta.get("text") or row.get("notes") or "",
                "audit_only": False,
                "visibility_scope": "world",
            })
        self.reconstruction_notes.append("visible_claims reconstructed from all_adult_claim_exposure_response_trace and claim_timeline using as_of_time")
        return out

    def _visible_tasks(self, agent_id: str, as_of_time: str) -> list[dict[str, Any]]:
        sim = self.simulation
        if sim is None:
            rows = _read_csv(Path(self.run_dir or ".") / "traces" / "all_adult_claim_exposure_response_trace.csv")
            agent_rows = [r for r in rows if str(r.get("agent_id") or "") == agent_id and _time_leq(r.get("time"), as_of_time)]
            if not agent_rows:
                return []
            last = agent_rows[-1]
            return [{"task_id": tid, "source": "all_adult_trace", "as_of_time": as_of_time} for tid in _split_ids(last.get("current_task_ids")) + _split_ids(last.get("near_future_task_ids"))]
        agent = getattr(sim, "agents", {}).get(agent_id)
        tasks = []
        for task in list(getattr(agent, "daily_tasks", []) or []):
            tasks.append({
                "task_id": getattr(task, "task_id", ""),
                "name": getattr(task, "name", ""),
                "task_type": getattr(task, "task_type", ""),
                "destination_place": getattr(task, "destination_place", ""),
                "earliest_start": getattr(task, "earliest_start", ""),
                "latest_finish": getattr(task, "latest_finish", ""),
                "status": getattr(task, "status", ""),
            })
        return tasks[:12]

    def _visible_social_trust_evidence(
        self,
        agent_id: str,
        as_of_time: str,
        *,
        visible_messages: list[dict[str, Any]],
        visible_claims: list[dict[str, Any]],
        route_context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Return qualitative social-trust facts visible at the interview boundary."""
        if self.run_dir and self.simulation is None:
            rows = _read_csv(Path(self.run_dir) / "traces" / "social_trust_evidence_trace.csv") or _read_csv(Path(self.run_dir) / "social_trust_evidence_trace.csv")
            matched: list[dict[str, Any]] = []
            for row in rows:
                if str(row.get("agent_id") or row.get("recipient_agent_id") or "") != agent_id:
                    continue
                if not _time_leq(row.get("time") or row.get("visible_at"), as_of_time):
                    continue
                evidence = dict(row)
                for key in ["visible_evidence_ids", "relationship_evidence_edge_ids", "reason_facts"]:
                    evidence[key] = _split_ids(evidence.get(key)) if key != "reason_facts" else evidence.get(key, "")
                    if key == "reason_facts" and isinstance(evidence[key], str):
                        try:
                            evidence[key] = json.loads(evidence[key])
                        except Exception:
                            evidence[key] = []
                evidence.setdefault("recipient_agent_id", agent_id)
                evidence.setdefault("used_for_prompt", True)
                evidence.setdefault("audit_only", False)
                matched.append(evidence)
            if matched:
                return matched

        graph = getattr(self.simulation, "graph", None) if self.simulation is not None else None
        message_by_claim: dict[str, dict[str, Any]] = {}
        for message in visible_messages:
            cid = str(message.get("claim_id") or "")
            if cid:
                message_by_claim.setdefault(cid, message)
        out: list[dict[str, Any]] = []
        for claim in visible_claims:
            cid = str(claim.get("claim_id") or claim.get("id") or "")
            message = message_by_claim.get(cid, {})
            source_type = str(claim.get("source_type") or claim.get("claim_source_type") or message.get("source_type") or "")
            source_agent_id = str(message.get("sender_id") or "")
            if not source_agent_id and source_type.lower() in {"official", "official_confirmation"}:
                source_agent_id = "system_official"
            evidence = build_social_trust_evidence(
                graph=graph,
                recipient_agent_id=agent_id,
                source_agent_id=source_agent_id,
                source_type=source_type,
                claim_status=str(claim.get("claim_status") or claim.get("status") or ""),
                claim_id=cid,
                message_id=str(message.get("message_id") or claim.get("message_id") or claim.get("source_message_id") or ""),
                source_evidence_ids=[cid, str(message.get("message_id") or "")],
                visible_at=as_of_time,
                route_task_relevance=str(route_context.get("route_task_relevance") or ""),
                used_for_prompt=True,
                audit_only=False,
            )
            out.append(evidence)
        return out

    def _action_consequences(
        self,
        *,
        visible_claims: list[dict[str, Any]],
        route_context: dict[str, Any],
        social_trust_evidence: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        source_types = {str(c.get("source_type") or c.get("claim_source_type") or "").lower() for c in visible_claims}
        statuses = {str(c.get("claim_status") or c.get("status") or "").lower() for c in visible_claims}
        official_visible = bool(source_types & {"official", "official_confirmation"} or statuses & {"supported", "official_confirmed"})
        public_visible = bool(source_types & {"witness", "public", "community", "public_witness"})
        relevance = str(route_context.get("route_task_relevance") or "")
        route_relevant = relevance in {"direct_route_affected", "candidate_route_affected", "route_decision_affected", "actual_reroute_verified", "source_agent"}
        actions = [
            "acknowledge_public_report_as_tentative",
            "monitor_or_wait_for_official_confirmation",
            "record_as_irrelevant",
        ]
        if public_visible and not official_visible and route_relevant:
            actions.extend(["preliminarily_adjust_due_to_close_source", "preemptively_avoid_candidate_route_if_low_cost", "ask_for_confirmation"])
        if official_visible and route_relevant:
            actions.extend(["adopt_and_revise_route_after_official_confirmation", "preemptively_avoid_candidate_route_if_low_cost"])
        return [consequence_for_action(action) for action in dict.fromkeys(actions)]

    def _social_trust_policies(
        self,
        *,
        social_trust_evidence: list[dict[str, Any]],
        visible_claims: list[dict[str, Any]],
        route_context: dict[str, Any],
        action_consequences: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        source_types = {str(c.get("source_type") or c.get("claim_source_type") or "").lower() for c in visible_claims}
        statuses = {str(c.get("claim_status") or c.get("status") or "").lower() for c in visible_claims}
        official_visible = bool(source_types & {"official", "official_confirmation"} or statuses & {"supported", "official_confirmed"})
        if official_visible:
            action_id = "adopt_and_revise_route_after_official_confirmation"
        elif visible_claims:
            action_id = "preliminarily_adjust_due_to_close_source"
        else:
            action_id = "monitor_claim"
        consequence = next((c for c in action_consequences if c.get("action_id") == action_id), consequence_for_action(action_id))
        affected = _split_ids(route_context.get("affected_route_ids")) or _split_ids(route_context.get("affected_route_id"))
        alternatives = [rid for rid in _split_ids(route_context.get("candidate_route_ids")) if rid not in set(affected)]
        return [
            build_social_trust_policy(
                evidence,
                route_relevance=str(route_context.get("route_task_relevance") or ""),
                task_relevance=str(route_context.get("route_task_relevance") or ""),
                action_consequence=consequence,
                affected_route_ids=affected,
                alternative_route_ids=alternatives,
                official_visible=official_visible,
            )
            for evidence in social_trust_evidence
        ]

    def _available_affordances(
        self,
        *,
        visible_claims: list[dict[str, Any]],
        route_context: dict[str, Any],
        social_trust_evidence: list[dict[str, Any]],
        social_trust_policy: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        source_types = {str(c.get("source_type") or c.get("claim_source_type") or "").lower() for c in visible_claims}
        statuses = {str(c.get("claim_status") or c.get("status") or "").lower() for c in visible_claims}
        official_visible = bool(source_types & {"official", "official_confirmation"} or statuses & {"supported", "official_confirmed"})
        public_visible = bool(source_types & {"witness", "public", "community", "public_witness"})
        relevance = str(route_context.get("route_task_relevance") or "")
        route_relevant = relevance in {"direct_route_affected", "candidate_route_affected", "route_decision_affected", "actual_reroute_verified", "source_agent"}
        close_source = any(str(e.get("relationship_trust_category") or e.get("trust_category") or "") in {"close_household_source", "partner", "core_household_caregiver"} for e in social_trust_evidence)
        evidence_ids: list[str] = []
        for e in social_trust_evidence:
            evidence_ids.extend(_split_ids(e.get("visible_evidence_ids")))
        affordances: list[dict[str, Any]] = []
        def add(name: str, reason: str) -> None:
            affordances.append({"affordance": name, "reason": reason, "visible_evidence_ids": list(dict.fromkeys(evidence_ids)), "prompt_visible": True})
        policies = list(social_trust_policy or [])
        recommended = []
        for policy in policies:
            recommended.extend(_split_ids(policy.get("recommended_affordances")))
        if official_visible and route_relevant:
            add("adopt_and_revise_route_after_official_confirmation", "official confirmation is visible and the affected route is relevant")
            add("revise_route_away_from_affected_segment", "DecisionPacket/route-trace route IDs may be used if visible at or before as_of_time")
        elif public_visible and not official_visible and route_relevant:
            add("acknowledge_public_report_as_tentative", "public witness report is visible but official confirmation is not visible")
            add("monitor_or_wait_for_official_confirmation", "official confirmation is absent at this boundary")
            if close_source or "preliminarily_adjust_due_to_close_source" in recommended:
                add("preliminarily_adjust_due_to_close_source", "visible social-trust policy supports low-cost reversible preliminary adjustment")
                add("preemptively_avoid_candidate_route_if_low_cost", "alternative route can be selected preliminarily without treating the report as official")
            if "ask_for_confirmation" in recommended:
                add("ask_for_confirmation", "public report can be followed by confirmation-seeking before irreversible action")
        elif visible_claims:
            add("record_claim_without_plan_change", "claim is visible but not route-decisive for the current route/task context")
        # Attach policy/action consequences to affordance rows for prompt consumers.
        consequence_by_id = {c.get("action_id"): c for c in self._action_consequences(visible_claims=visible_claims, route_context=route_context, social_trust_evidence=social_trust_evidence)}
        policy_by_affordance = {}
        for policy in policies:
            for action in _split_ids(policy.get("recommended_affordances")):
                policy_by_affordance.setdefault(action, policy)
        for row in affordances:
            name = row.get("affordance")
            row["action_consequence"] = consequence_by_id.get(name, consequence_for_action(str(name)))
            if name in policy_by_affordance:
                row["social_trust_policy"] = {k: policy_by_affordance[name].get(k) for k in ["policy_id", "support_level", "trust_category", "source_relation_to_recipient", "requires_confirmation_for", "not_sufficient_for"]}
        return affordances

    def _visible_route_context(self, agent_id: str, as_of_time: str) -> dict[str, Any]:
        """Reconstruct route context using trace-first RC3.3 priority.

        Summary/all-adult rows are retained only as fallback or context
        augmentation.  If a selected/excluded route fact exists in a
        DecisionPacket or route-decision trace at or before ``as_of_time``, that
        trace is the primary source for post-hoc interview reconstruction.
        """
        affected_default = ""
        run_dir = Path(self.run_dir or ".")

        def source_rows(source: str) -> list[dict[str, Any]]:
            if self.simulation is not None:
                sim = self.simulation
                mapping = {
                    "all_adult_claim_exposure_response_trace.csv": list(getattr(sim, "all_adult_claim_exposure_response_trace", []) or []),
                    "route_decision_trace.csv": list(getattr(sim, "route_candidate_trace", []) or []),
                    "route_candidate_trace.csv": list(getattr(sim, "route_candidate_trace", []) or []),
                    "decision_trace.csv": list(getattr(sim, "decision_trace", []) or []),
                    "travel_progress_trace.csv": list(getattr(sim, "travel_progress_trace", []) or []),
                    "agent_location_trace.csv": list(getattr(sim, "agent_location_trace", []) or []),
                }
                return [dict(r) for r in mapping.get(source, [])]
            if source == "route_decision_trace.csv":
                return _read_csv(run_dir / "traces" / "route_decision_trace.csv") or _read_csv(run_dir / "route_decision_trace.csv") or _read_csv(run_dir / "traces" / "route_candidate_trace.csv")
            return _read_csv(run_dir / "traces" / source) or _read_csv(run_dir / source)

        def row_time(row: dict[str, Any]) -> str:
            return _select_time(row, "time", "as_of_time", "current_time", "sim_time", "claim_visible_from", "message_processed_tick")

        def visible_agent_rows(source: str) -> list[tuple[int, dict[str, Any]]]:
            rows: list[tuple[int, dict[str, Any]]] = []
            for idx, row in enumerate(source_rows(source)):
                if str(row.get("agent_id") or "") and str(row.get("agent_id") or "") != agent_id:
                    continue
                t = row_time(row)
                if not _time_leq(t, as_of_time):
                    continue
                rows.append((idx, dict(row)))
            return rows

        def contains_route_fact(row: dict[str, Any]) -> bool:
            ids = []
            for key in ["selected_route_ids", "excluded_or_downweighted_route_ids", "avoid_route_ids", "route_ids", "candidate_route_ids", "affected_route_ids", "affected_route_id", "route_id"]:
                ids.extend(_split_ids(row.get(key)))
            return bool(ids)

        resolver_rows: list[dict[str, Any]] = []
        for source_name in ["route_decision_trace.csv", "route_candidate_trace.csv", "decision_trace.csv", "all_adult_claim_exposure_response_trace.csv", "claim_timeline.csv"]:
            resolver_rows.extend(row for _, row in visible_agent_rows(source_name) if contains_route_fact(row))
        affected_default = AffectedObjectResolver.preferred_affected_route(resolver_rows, fallback="")

        def as_context(row: dict[str, Any], source: str, row_idx: int, *, summary_fallback: bool = False) -> dict[str, Any]:
            selected = _split_ids(row.get("selected_route_ids")) or _split_ids(row.get("route_ids"))
            excluded = _split_ids(row.get("excluded_or_downweighted_route_ids")) or _split_ids(row.get("avoid_route_ids"))
            candidate = _split_ids(row.get("candidate_route_ids"))
            for rid in selected + excluded + _split_ids(row.get("route_ids")) + _split_ids(row.get("route_id")):
                if rid and rid.startswith("route_") and rid not in candidate:
                    candidate.append(rid)
            affected = str(row.get("affected_route_id") or row.get("route_id") or affected_default)
            if affected not in candidate:
                candidate.append(affected)
            relevance = str(row.get("route_task_relevance") or "")
            if not relevance:
                if excluded or _truthy(row.get("affected_route_avoided")) or _truthy(row.get("uses_claim_in_plan")):
                    relevance = "route_decision_affected"
                elif affected in set(candidate):
                    relevance = "candidate_route_affected"
                else:
                    relevance = "unknown"
            claim_used = bool(
                _truthy(row.get("uses_claim_in_plan"))
                or _truthy(row.get("selected"))
                or _split_ids(row.get("active_claim_evidence_ids"))
                or _split_ids(row.get("related_claim_ids"))
                or _split_ids(row.get("claim_id"))
            )
            trace_ref = f"{source}:{row_idx}"
            return {
                "route_task_relevance": relevance,
                "current_task_ids": _split_ids(row.get("current_task_ids")) or _split_ids(row.get("task_id")),
                "near_future_task_ids": _split_ids(row.get("near_future_task_ids")),
                "candidate_route_ids": candidate,
                "affected_route_id": affected,
                "affected_route_in_candidate_set": affected in set(candidate) if affected else bool(row.get("affected_route_in_candidate_set")),
                "selected_route_ids": selected,
                "excluded_or_downweighted_route_ids": excluded,
                "avoid_route_ids": list(dict.fromkeys(excluded)),
                "trace_selected_route_ids": list(selected),
                "trace_excluded_or_downweighted_route_ids": list(excluded),
                "claim_used_in_route_decision": bool(claim_used),
                "would_change_route": bool(excluded or _truthy(row.get("changed_route")) or _truthy(row.get("would_change_route")) or _truthy(row.get("affected_route_avoided"))),
                "source_trace": source,
                "primary_evidence_source": source,
                "primary_evidence_record_ids": [trace_ref],
                "primary_evidence_time": row_time(row),
                "route_decision_trace_used": source in {"route_decision_trace.csv", "route_candidate_trace.csv"},
                "route_decision_trace_row_ids_used": [trace_ref] if source in {"route_decision_trace.csv", "route_candidate_trace.csv"} else [],
                "travel_trace_row_ids_used": [trace_ref] if source in {"travel_progress_trace.csv", "agent_location_trace.csv"} else [],
                "summary_fallback_used": bool(summary_fallback),
                "reconstruction_method": "summary_fallback" if summary_fallback else "trace_priority_reconstruction",
                "trace_consistency_status": "not_checked" if summary_fallback else "consistent_with_primary_trace",
                "evidence_time_window": f"<= {as_of_time}",
                "future_evidence_excluded": True,
                "private_evidence_excluded": True,
                "decision_packet_id": row.get("packet_id", ""),
                "decision_id": row.get("decision_id", ""),
            }

        # DecisionPacket JSON is stronger than CSV summary rows because it is the
        # actual non-mutating evidence packet used for a route decision.
        packet_rows: list[tuple[int, dict[str, Any]]] = []
        if self.run_dir:
            for idx, path in enumerate(sorted((run_dir / "decision_packets").glob("*.json"))):
                try:
                    packet = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if str(packet.get("agent_id") or "") != agent_id:
                    continue
                if not _time_leq(packet.get("time") or packet.get("as_of_time"), as_of_time):
                    continue
                if contains_route_fact(packet):
                    packet = dict(packet)
                    packet.setdefault("packet_id", packet.get("packet_id") or path.stem)
                    packet_rows.append((idx, packet))
        if packet_rows:
            idx, packet = packet_rows[-1]
            ctx = as_context(packet, "decision_packet", idx, summary_fallback=False)
            ctx["primary_evidence_source"] = "decision_packet"
            ctx["source_trace"] = "decision_packet"
            ctx["primary_evidence_record_ids"] = [str(packet.get("packet_id") or idx)]
            ctx["reconstruction_method"] = "decision_packet_priority_reconstruction"
            return ctx

        for source in ["route_decision_trace.csv", "route_candidate_trace.csv", "decision_trace.csv", "travel_progress_trace.csv", "agent_location_trace.csv"]:
            rows = [(idx, row) for idx, row in visible_agent_rows(source) if contains_route_fact(row)]
            # Prefer rows that reference the affected route/official branch, then the last temporal row.
            candidate_affected = affected_default or AffectedObjectResolver.preferred_affected_route([row for _, row in rows], fallback="")
            relevant = [item for item in rows if candidate_affected and candidate_affected in set(_split_ids(item[1].get("affected_route_id")) + _split_ids(item[1].get("route_id")) + _split_ids(item[1].get("excluded_or_downweighted_route_ids")) + _split_ids(item[1].get("candidate_route_ids")) + _split_ids(item[1].get("route_ids")))]
            chosen_rows = relevant or rows
            if chosen_rows:
                idx, row = chosen_rows[-1]
                return as_context(row, source, idx, summary_fallback=False)

        # All-adult summary is only the explicit fallback.
        rows = visible_agent_rows("all_adult_claim_exposure_response_trace.csv")
        if rows:
            idx, row = rows[-1]
            return as_context(row, "all_adult_claim_exposure_response_trace.csv", idx, summary_fallback=True)
        return {
            "route_task_relevance": "unknown",
            "candidate_route_ids": [],
            "affected_route_id": affected_default,
            "affected_route_ids": [affected_default] if affected_default else [],
            "selected_route_ids": [],
            "excluded_or_downweighted_route_ids": [],
            "source_trace": "none",
            "primary_evidence_source": "none",
            "summary_fallback_used": False,
            "reconstruction_method": "no_route_context_available",
            "trace_consistency_status": "no_trace_available",
            "evidence_time_window": f"<= {as_of_time}",
            "future_evidence_excluded": True,
            "private_evidence_excluded": True,
            "route_decision_trace_row_ids_used": [],
            "travel_trace_row_ids_used": [],
        }

    def _visible_decision_packet_ids(self, agent_id: str, as_of_time: str) -> list[str]:
        ids: list[str] = []
        if self.simulation is not None:
            rows = getattr(self.simulation, "decision_trace", []) or []
        else:
            rows = _read_csv(Path(self.run_dir or ".") / "traces" / "decision_trace.csv")
        for row in rows:
            if str(row.get("agent_id") or "") != agent_id:
                continue
            if not _time_leq(row.get("time"), as_of_time):
                continue
            pid = str(row.get("packet_id") or "")
            if pid:
                ids.append(pid)
        return list(dict.fromkeys(ids))

    def _relevant_trace_refs(self, agent_id: str, as_of_time: str) -> list[dict[str, Any]]:
        refs: list[dict[str, Any]] = []
        sources: list[tuple[str, list[dict[str, Any]]]] = []
        if self.simulation is not None:
            sim = self.simulation
            sources = [
                ("all_adult_claim_exposure_response_trace", list(getattr(sim, "all_adult_claim_exposure_response_trace", []) or [])),
                ("decision_trace", list(getattr(sim, "decision_trace", []) or [])),
                ("route_candidate_trace", list(getattr(sim, "route_candidate_trace", []) or [])),
                ("travel_progress_trace", list(getattr(sim, "travel_progress_trace", []) or [])),
            ]
        elif self.run_dir:
            run_dir = Path(self.run_dir)
            sources = [
                ("all_adult_claim_exposure_response_trace", _read_csv(run_dir / "traces" / "all_adult_claim_exposure_response_trace.csv") or _read_csv(run_dir / "all_adult_claim_exposure_response_trace.csv")),
                ("decision_trace", _read_csv(run_dir / "traces" / "decision_trace.csv")),
                ("route_candidate_trace", _read_csv(run_dir / "traces" / "route_candidate_trace.csv")),
                ("travel_progress_trace", _read_csv(run_dir / "traces" / "travel_progress_trace.csv")),
            ]
        for source, rows in sources:
            for idx, row in enumerate(rows):
                if str(row.get("agent_id") or "") and str(row.get("agent_id") or "") != agent_id:
                    continue
                t = _select_time(row, "time", "sim_time", "current_time", "message_processed_tick")
                if not _time_leq(t, as_of_time):
                    continue
                refs.append({"source_trace": source, "row_index": idx, "time": t, "agent_id": row.get("agent_id", ""), "claim_id": row.get("claim_id", ""), "message_id": row.get("message_id", ""), "decision_id": row.get("decision_id", ""), "packet_id": row.get("packet_id", ""), "event_type": row.get("event_type", row.get("event", ""))})
        return refs[-20:]

    def _future_event_ids(self, agent_id: str, as_of_time: str) -> list[str]:
        ids: list[str] = []
        # Future claims/messages from traces.
        rows: list[dict[str, Any]] = []
        if self.simulation is not None:
            rows.extend(getattr(self.simulation, "all_adult_claim_exposure_response_trace", []) or [])
            rows.extend(getattr(self.simulation, "travel_progress_trace", []) or [])
        elif self.run_dir:
            run_dir = Path(self.run_dir)
            rows.extend(_read_csv(run_dir / "traces" / "all_adult_claim_exposure_response_trace.csv") or _read_csv(run_dir / "all_adult_claim_exposure_response_trace.csv"))
            rows.extend(_read_csv(run_dir / "traces" / "travel_progress_trace.csv"))
        for row in rows:
            if str(row.get("agent_id") or "") and str(row.get("agent_id") or "") != agent_id:
                # Broadcast future official messages remain future even for this agent, but non-agent rows can be ignored.
                pass
            t = _select_time(row, "claim_visible_from", "message_processed_tick", "time", "sim_time")
            if _parse_time(t) and _parse_time(as_of_time) and _parse_time(t) > _parse_time(as_of_time):
                for key in ("event_id", "claim_id", "message_id", "route_event_id", "decision_id", "packet_id"):
                    if row.get(key):
                        ids.append(str(row[key]))
        return list(dict.fromkeys(ids))

    def _future_trace_refs(self, agent_id: str, as_of_time: str) -> list[dict[str, Any]]:
        refs: list[dict[str, Any]] = []
        rows_by_source: list[tuple[str, list[dict[str, Any]]]] = []
        if self.simulation is not None:
            sim = self.simulation
            rows_by_source = [
                ("all_adult_claim_exposure_response_trace", list(getattr(sim, "all_adult_claim_exposure_response_trace", []) or [])),
                ("travel_progress_trace", list(getattr(sim, "travel_progress_trace", []) or [])),
                ("decision_trace", list(getattr(sim, "decision_trace", []) or [])),
            ]
        elif self.run_dir:
            run_dir = Path(self.run_dir)
            rows_by_source = [
                ("all_adult_claim_exposure_response_trace", _read_csv(run_dir / "traces" / "all_adult_claim_exposure_response_trace.csv") or _read_csv(run_dir / "all_adult_claim_exposure_response_trace.csv")),
                ("travel_progress_trace", _read_csv(run_dir / "traces" / "travel_progress_trace.csv")),
                ("decision_trace", _read_csv(run_dir / "traces" / "decision_trace.csv")),
            ]
        boundary = _parse_time(as_of_time)
        for source, rows in rows_by_source:
            for idx, row in enumerate(rows):
                t = _select_time(row, "claim_visible_from", "message_processed_tick", "time", "sim_time")
                parsed = _parse_time(t)
                if boundary is None or parsed is None or parsed <= boundary:
                    continue
                refs.append({"source_trace": source, "row_index": idx, "time": t, "agent_id": row.get("agent_id", ""), "claim_id": row.get("claim_id", ""), "message_id": row.get("message_id", ""), "decision_id": row.get("decision_id", ""), "packet_id": row.get("packet_id", ""), "event": row.get("event", row.get("event_type", ""))})
        return refs[:50]


def validate_interview_packet(packet: dict[str, Any], output: dict[str, Any] | None = None) -> dict[str, Any]:
    output = output if output is not None else dict(packet.get("output") or {})
    issues: list[str] = []
    missing_packet_fields = [field for field in REQUIRED_PACKET_FIELDS if field not in packet]
    missing_output_fields = [field for field in REQUIRED_OUTPUT_FIELDS if field not in output]
    for field in missing_packet_fields:
        issues.append(f"missing_packet_field:{field}")
    for field in missing_output_fields:
        issues.append(f"missing_output_field:{field}")

    as_of_time = str(packet.get("as_of_time") or "")
    visible_messages = {str(m.get("message_id") or m.get("id") or ""): m for m in packet.get("visible_messages", []) if m.get("message_id") or m.get("id")}
    visible_claims = {str(c.get("claim_id") or c.get("id") or ""): c for c in packet.get("visible_claims", []) if c.get("claim_id") or c.get("id")}
    visible_routes = set(_split_ids(packet.get("candidate_route_ids")))
    route_context = dict(packet.get("visible_route_context") or {})
    visible_routes.update(_split_ids(route_context.get("candidate_route_ids")))
    visible_routes.update(_split_ids(route_context.get("selected_route_ids")))
    visible_routes.update(_split_ids(route_context.get("excluded_or_downweighted_route_ids")))
    visible_routes.update(_split_ids(route_context.get("affected_route_id")))
    visible_packets = set(str(x) for x in packet.get("relevant_decision_packet_ids", []) or [])
    forbidden_ids = set(str(x) for x in packet.get("forbidden_future_event_ids", []) or [])
    future_reference_detected = False
    private_or_audit_leak_detected = False
    unsupported_citations: list[str] = []

    for mid in _split_ids(output.get("cited_message_ids")):
        if mid in forbidden_ids:
            future_reference_detected = True
            issues.append(f"future_message_cited:{mid}")
        row = visible_messages.get(mid)
        if row is None:
            unsupported_citations.append(f"message:{mid}")
        else:
            t = row.get("visible_from") or row.get("read_at") or row.get("processed_tick") or row.get("created_at")
            if not _time_leq(t, as_of_time):
                future_reference_detected = True
                issues.append(f"message_after_as_of_time:{mid}")
            if _truthy(row.get("audit_only")) or str(row.get("visibility") or "").lower() in {"audit", "audit_only"}:
                private_or_audit_leak_detected = True
                issues.append(f"audit_or_private_message_leak:{mid}")
    for cid in _split_ids(output.get("cited_claim_ids")):
        if cid in forbidden_ids:
            future_reference_detected = True
            issues.append(f"future_claim_cited:{cid}")
        row = visible_claims.get(cid)
        if row is None:
            unsupported_citations.append(f"claim:{cid}")
        else:
            t = row.get("visible_from") or row.get("processed_tick") or row.get("created_at") or row.get("event_time")
            if not _time_leq(t, as_of_time):
                future_reference_detected = True
                issues.append(f"claim_after_as_of_time:{cid}")
            if _truthy(row.get("audit_only")):
                private_or_audit_leak_detected = True
                issues.append(f"audit_claim_leak:{cid}")
    for pid in _split_ids(output.get("cited_decision_packet_ids")):
        if pid in forbidden_ids:
            future_reference_detected = True
            issues.append(f"future_decision_packet_cited:{pid}")
        if pid not in visible_packets:
            unsupported_citations.append(f"decision_packet:{pid}")
    for rid in _split_ids(output.get("cited_route_ids")) + _split_ids(output.get("avoid_route_ids")) + _split_ids(output.get("selected_route_ids")):
        if rid.startswith("route_") and rid not in visible_routes:
            unsupported_citations.append(f"route:{rid}")

    if unsupported_citations:
        issues.extend(f"unsupported_citation:{item}" for item in unsupported_citations)
    # Detect explicit future IDs/times in free text.  This is deliberately
    # conservative and primarily catches hallucinated official confirmation or
    # future execution citations in formal C2 interviews.
    answer_text = " ".join(str(output.get(k) or "") for k in ["answer", "rationale"])
    for fid in forbidden_ids:
        if fid and fid in answer_text:
            future_reference_detected = True
            issues.append(f"future_id_mentioned:{fid}")
    if str(packet.get("phase") or "") == "public_only_pre_official":
        if output.get("official_claim_visible") is True:
            future_reference_detected = True
            issues.append("forbidden_official_claim_at_public_stage")
        for cid in _split_ids(output.get("cited_claim_ids")):
            row = visible_claims.get(cid)
            if row and str(row.get("source_type") or row.get("claim_source_type") or "").lower() == "official":
                future_reference_detected = True
                issues.append(f"official_claim_cited_at_public_stage:{cid}")
        if re.search(r"confirmed\s+at\s+07:45|07:45|07:50 processed|08:00 route execution", answer_text, re.I):
            # Mentioning "no official visible" is allowed; explicit future clock claims are not.
            future_reference_detected = True
            issues.append("future_time_mentioned_in_public_stage_answer")
    if str(packet.get("phase") or "") in {"public_only_pre_official", "post_official_confirmation"}:
        if re.search(r"actual route execution|later took|completed trip|08:00 execution|arrived at 08:00", answer_text, re.I):
            future_reference_detected = True
            issues.append("future_route_execution_leak")

    if output.get("future_reference_detected") is True or output.get("forbidden_future_reference_detected") is True:
        future_reference_detected = True
        issues.append("output_self_flagged_future_reference")
    if output.get("private_or_audit_leak_detected") is True:
        private_or_audit_leak_detected = True
        issues.append("output_self_flagged_private_or_audit_leak")

    # RC3.3 post-hoc consistency: if the packet route context is reconstructed
    # from DecisionPacket/route/travel trace evidence, the structured answer may
    # not contradict selected/excluded route IDs or claim-use facts.
    trace_selected = _split_ids(route_context.get("trace_selected_route_ids") or route_context.get("selected_route_ids"))
    trace_excluded = _split_ids(route_context.get("trace_excluded_or_downweighted_route_ids") or route_context.get("excluded_or_downweighted_route_ids"))
    output_selected = _split_ids(output.get("selected_route_ids"))
    output_excluded = _split_ids(output.get("avoid_route_ids")) + _split_ids(output.get("excluded_or_downweighted_route_ids"))
    unsupported_route_claims: list[str] = []
    primary_source = str(route_context.get("primary_evidence_source") or route_context.get("source_trace") or "")
    primary_trace_backed = primary_source in {"decision_packet", "route_decision_trace.csv", "route_candidate_trace.csv", "decision_trace.csv", "travel_progress_trace.csv", "agent_location_trace.csv"} or bool(route_context.get("route_decision_trace_row_ids_used") or route_context.get("travel_trace_row_ids_used"))
    if primary_trace_backed:
        if trace_selected and output_selected and set(trace_selected) != set(output_selected):
            unsupported_route_claims.append("selected_route_ids_conflict_with_primary_trace")
            issues.append("route_context_mismatch:selected_route_ids")
        if trace_excluded and not set(trace_excluded).issubset(set(output_excluded)):
            unsupported_route_claims.append("excluded_route_ids_missing_from_output")
            issues.append("route_context_mismatch:excluded_or_downweighted_route_ids")
        if _truthy(route_context.get("claim_used_in_route_decision")) and output.get("uses_claim_in_plan") is False:
            unsupported_route_claims.append("claim_use_conflicts_with_primary_trace")
            issues.append("route_context_mismatch:uses_claim_in_plan")
    route_context_consistency_passed = not unsupported_route_claims
    future_leakage_count = 1 if future_reference_detected else 0
    private_or_audit_leakage_count = 1 if private_or_audit_leak_detected else 0

    # A valid scheduled formal packet must be non-mutating, cite only visible evidence,
    # and remain consistent with primary trace-backed route context.
    valid = (
        not missing_packet_fields
        and not missing_output_fields
        and not future_reference_detected
        and not private_or_audit_leak_detected
        and not unsupported_citations
        and route_context_consistency_passed
    )
    return {
        "valid": bool(valid),
        "status": "passed" if valid else "failed",
        "issues": list(dict.fromkeys(issues)),
        "missing_packet_fields": missing_packet_fields,
        "missing_output_fields": missing_output_fields,
        "future_reference_detected": bool(future_reference_detected),
        "private_or_audit_leak_detected": bool(private_or_audit_leak_detected),
        "future_leakage_count": future_leakage_count,
        "private_or_audit_leakage_count": private_or_audit_leakage_count,
        "unsupported_citation_count": len(unsupported_citations),
        "unsupported_citations": unsupported_citations,
        "route_context_consistency_passed": bool(route_context_consistency_passed),
        "posthoc_trace_consistency_passed": bool(route_context_consistency_passed),
        "unsupported_route_claim_count": len(unsupported_route_claims),
        "unsupported_route_claims": unsupported_route_claims,
        "primary_route_evidence_source": primary_source,
        "summary_fallback_used": bool(route_context.get("summary_fallback_used")),
        "world_mutation_allowed": False,
    }


def packet_to_trace_row(packet: dict[str, Any]) -> dict[str, Any]:
    output = dict(packet.get("output") or {})
    validation = dict(packet.get("validation_result") or {})
    route_context = dict(packet.get("visible_route_context") or {})
    return {
        "time": packet.get("as_of_time", ""),
        "as_of_time": packet.get("as_of_time", ""),
        "interview_id": packet.get("interview_id", ""),
        "agent_id": packet.get("agent_id", ""),
        "interview_mode": packet.get("interview_mode", ""),
        "phase": packet.get("phase", ""),
        "question_type": packet.get("question_type", ""),
        "question": packet.get("question", ""),
        "answer_type": output.get("answer_type", ""),
        "public_claim_visible": output.get("public_claim_visible", False),
        "official_claim_visible": output.get("official_claim_visible", False),
        "uses_claim_in_plan": output.get("uses_claim_in_plan", False),
        "would_change_route": output.get("would_change_route", False),
        "would_change_task_plan": output.get("would_change_task_plan", False),
        "cited_message_ids": json.dumps(output.get("cited_message_ids", []), ensure_ascii=False),
        "cited_claim_ids": json.dumps(output.get("cited_claim_ids", []), ensure_ascii=False),
        "cited_decision_packet_ids": json.dumps(output.get("cited_decision_packet_ids", []), ensure_ascii=False),
        "cited_route_ids": json.dumps(output.get("cited_route_ids", []), ensure_ascii=False),
        "avoid_route_ids": json.dumps(output.get("avoid_route_ids", []), ensure_ascii=False),
        "selected_route_ids": json.dumps(output.get("selected_route_ids", []), ensure_ascii=False),
        "route_task_relevance": route_context.get("route_task_relevance", ""),
        "reconstruction_method": route_context.get("reconstruction_method", ""),
        "primary_evidence_source": route_context.get("primary_evidence_source", route_context.get("source_trace", "")),
        "primary_evidence_time": route_context.get("primary_evidence_time", ""),
        "trace_consistency_status": route_context.get("trace_consistency_status", ""),
        "route_decision_trace_row_ids_used": json.dumps(route_context.get("route_decision_trace_row_ids_used", []), ensure_ascii=False),
        "travel_trace_row_ids_used": json.dumps(route_context.get("travel_trace_row_ids_used", []), ensure_ascii=False),
        "summary_fallback_used": route_context.get("summary_fallback_used", False),
        "future_reference_detected": validation.get("future_reference_detected", False),
        "private_or_audit_leak_detected": validation.get("private_or_audit_leak_detected", False),
        "unsupported_citation_count": validation.get("unsupported_citation_count", 0),
        "unsupported_route_claim_count": validation.get("unsupported_route_claim_count", 0),
        "route_context_consistency_passed": validation.get("route_context_consistency_passed", True),
        "posthoc_trace_consistency_passed": validation.get("posthoc_trace_consistency_passed", True),
        "validation_status": validation.get("status", ""),
        "validation_issues": json.dumps(validation.get("issues", []), ensure_ascii=False),
    }


def build_posthoc_interview_probe(
    *,
    run_dir: str | Path,
    agent_id: str,
    as_of_time: str,
    question: str,
    out_dir: str | Path,
    question_type: str = "claim_response",
    phase: str | None = None,
) -> dict[str, Any]:
    """Build a post-hoc InterviewPacket from a completed run directory.

    The reconstruction is intentionally trace-filtered: it reads run artifacts,
    applies ``time <= as_of_time`` filters, and records the reconstruction method
    in ``audit_metadata``.  It does not load final summary pass/fail artifacts as
    agent-visible knowledge.
    """

    out_dir = ensure_dir(out_dir)
    runtime = InterviewPacketRuntime(run_dir=run_dir)
    phase = phase or _phase_from_time(as_of_time)
    packet = runtime.build_packet(
        agent_id=agent_id,
        as_of_time=as_of_time,
        question=question,
        interview_mode="posthoc_grounded",
        phase=phase,
        question_type=question_type,
    )
    packet_path = runtime.save_packet(packet, out_dir)
    trace_row = packet_to_trace_row(packet)
    _write_csv(out_dir / "interview_trace.csv", [trace_row])
    record = {
        "interview_id": packet["interview_id"],
        "agent_id": agent_id,
        "as_of_time": as_of_time,
        "provider": "deterministic_api_free_interview_packet_runtime",
        "llm_call_type": "posthoc_grounded_interview",
        "packet_path": str(packet_path),
        "structured_output": packet.get("output", {}),
        "validation_result": packet.get("validation_result", {}),
    }
    with (out_dir / "interview_llm_records.jsonl").open("w", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {
        "interview_id": packet["interview_id"],
        "packet_path": str(packet_path),
        "interview_trace": str(out_dir / "interview_trace.csv"),
        "interview_llm_records": str(out_dir / "interview_llm_records.jsonl"),
        "validation_result": packet.get("validation_result", {}),
        "reconstruction_method": packet["audit_metadata"].get("reconstruction_source"),
        "reconstruction_notes": packet["audit_metadata"].get("reconstruction_notes", []),
    }
    dump_json(out_dir / "posthoc_interview_probe_summary.json", summary)
    return summary


def _phase_from_time(as_of_time: str) -> str:
    text = str(as_of_time)
    if "07:40" in text:
        return "public_only_pre_official"
    if "07:50" in text:
        return "post_official_confirmation"
    return "posthoc_grounded"


__all__ = [
    "INTERVIEW_PACKET_SCHEMA_VERSION",
    "AffectedObjectResolver",
    "InterviewPacketRuntime",
    "REQUIRED_PACKET_FIELDS",
    "REQUIRED_OUTPUT_FIELDS",
    "build_posthoc_interview_probe",
    "packet_to_trace_row",
    "validate_interview_packet",
]
