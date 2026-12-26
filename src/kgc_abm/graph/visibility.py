from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping

VISIBILITY_POLICY_VERSION = "RC2.0_visibility_schema_shared_shell_v1"

OWNER_PATTERNS = [
    re.compile(r"^habit_(agent_[a-z0-9]+)(?:_|$)", re.I),
    re.compile(r"^route_exp_(agent_[a-z0-9]+)(?:_|$)", re.I),
    re.compile(r"^task_pattern_(agent_[a-z0-9]+)(?:_|$)", re.I),
    re.compile(r"^route_reliability_(agent_[a-z0-9]+)(?:_|$)", re.I),
    re.compile(r"^trust_pattern_(agent_[a-z0-9]+)(?:_|$)", re.I),
    re.compile(r"^reflection_(agent_[a-z0-9]+)(?:_|$)", re.I),
    re.compile(r"^route_pref(?:erence)?_(agent_[a-z0-9]+)(?:_|$)", re.I),
    re.compile(r"^plan(?:_snapshot)?_(agent_[a-z0-9]+)(?:_|$)", re.I),
]

PRIVATE_LABELS = {
    "Habit",
    "RouteExperience",
    "TaskPattern",
    "RoutePreference",
    "RouteReliabilityBelief",
    "TrustPattern",
    "Reflection",
    "ReflectionEpisode",
    "AgentAvailabilityBelief",
    "PrivateBelief",
    "Belief",
    "PlanSnapshot",
    "DecisionEpisode",
}
PRIVATE_EDGE_TYPES = {
    "AWARE_OF",
    "BELIEVES",
    "DOUBTS",
    "TRUSTS",
    "PREFERS_ROUTE",
    "HAS_HABIT",
    "USES_PRIVATE_PATTERN",
    "REFLECTS_ON_PRIVATE",
    "UPDATES_TRUST",
    "AFFECTS_BELIEF",
}
MESSAGE_LABELS = {"DirectMessage", "Message", "MessageEpisode", "PrivateMessage"}
COORDINATION_LABELS = {
    "Task",
    "Responsibility",
    "Obligation",
    "CoordinationEpisode",
    "HandoffEpisode",
    "TaskAssignment",
    "PlanCommitment",
    "CoordinationPlanShell",
    "FeasibilityShell",
}
SHELL_LABELS = {"TaskAssignment", "PlanCommitment", "CoordinationPlanShell", "FeasibilityShell", "AgentPublicShell"}
WORLD_LABELS = {
    "Agent",
    "Place",
    "Facility",
    "Route",
    "RoadSegment",
    "CommunicationChannel",
    "Event",
    "KnowledgeClaim",
    "InformationItem",
    "PublicPost",
    "OfficialMessage",
    "Resource",
    "Household",
    "Organization",
}
AUDIT_ONLY_SCOPES = {"audit_only", "audit", "offline_audit"}
PUBLIC_SCOPES = {"public", "shared", "world", "aggregate", "public_aggregate", "derived_summary"}
COORDINATION_SCOPES = {"coordination_visible", "task_visible", "beneficiary_visible", "participant_private"}
PRIVATE_SCOPES = {"private", "agent_private", "belief", "owner_private"}

REASON_ALLOWED = "allowed"


# ---------------------------------------------------------------------------
# Coercion helpers
# ---------------------------------------------------------------------------

def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if (text.startswith("[") and text.endswith("]")) or (text.startswith("{") and text.endswith("}")):
            try:
                loaded = json.loads(text)
                if isinstance(loaded, list):
                    return loaded
                if isinstance(loaded, dict):
                    return list(loaded.values())
            except Exception:
                pass
        return [p.strip() for p in re.split(r"[,;|]", text) if p.strip()]
    return [value]


def _normalize_agent_id(value: Any) -> str:
    value = str(value or "").strip()
    if not value:
        return ""
    if value.startswith("agent_"):
        return value.lower()
    if re.fullmatch(r"[a-z][a-z0-9_]*", value, flags=re.I):
        return "agent_" + value.lower()
    return value.lower()


def properties_from_any(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        if "properties" in obj and isinstance(obj.get("properties"), Mapping):
            props = dict(obj.get("properties") or {})
            # Keep selected top-level schema fields as properties for validator convenience.
            for key in (
                "owner_agent_id",
                "agent_id",
                "visibility_scope",
                "visibility",
                "scope",
                "private",
                "private_by_owner",
                "audit_only",
                "prompt_visible",
                "prompt_visible_to_owner",
                "visibility_reason",
                "visibility_policy_version",
                "metadata_source",
                "allowed_agent_ids",
                "participants",
                "participant_ids",
                "participant_agent_ids",
                "sender_agent_id",
                "recipient_agent_id",
                "recipient_ids",
                "source_agent_id",
                "target_agent_id",
                "requester_id",
                "assigned_to",
                "assigned_by",
                "assigned_agent_id",
                "committed_agent_id",
                "primary_agent_id",
                "backup_agent_id",
                "fallback_agent_id",
                "beneficiary_id",
                "child_id",
                "task_id",
                "responsibility_id",
                "coordination_id",
                "message_id",
                "route_id",
                "related_route_id",
                "event_id",
                "related_event_id",
                "source",
                "target",
                "type",
            ):
                if key in obj and key not in props:
                    props[key] = obj[key]
        else:
            props = dict(obj)
        pj = props.get("properties_json")
        if isinstance(pj, str) and pj.strip():
            try:
                loaded = json.loads(pj)
                if isinstance(loaded, Mapping):
                    props.update(loaded)
            except Exception:
                pass
        return props
    props = getattr(obj, "properties", None)
    if isinstance(props, Mapping):
        return dict(props)
    return {}


def labels_from_any(obj: Any, labels: Any = None) -> set[str]:
    raw = labels if labels is not None else None
    if raw is None and isinstance(obj, Mapping):
        raw = obj.get("labels") or obj.get(":LABEL") or obj.get("primary_label")
    if raw is None:
        raw = getattr(obj, "labels", None)
    result: set[str] = set()
    for item in _as_list(raw):
        if isinstance(item, str):
            for part in re.split(r"[;|,]", item):
                part = part.strip()
                if part:
                    result.add(part)
    return result


def node_id_from_any(obj: Any, node_id: str | None = None) -> str:
    if node_id:
        return str(node_id)
    if isinstance(obj, Mapping):
        for key in ("id", "node_id", "id:ID", ":ID"):
            if obj.get(key):
                return str(obj.get(key))
    return str(getattr(obj, "id", "") or "")


def edge_id_from_any(obj: Any, edge_id: str | None = None) -> str:
    if edge_id:
        return str(edge_id)
    if isinstance(obj, Mapping):
        for key in ("edge_id", "id", "object_id", ":ID", "id:ID"):
            if obj.get(key):
                return str(obj.get(key))
        props = obj.get("properties") if isinstance(obj.get("properties"), Mapping) else {}
        for key in ("edge_id", "id", "object_id", ":ID", "id:ID"):
            if props.get(key):
                return str(props.get(key))
    return str(getattr(obj, "id", "") or "")


def edge_type_from_any(obj: Any, edge_type: str | None = None) -> str:
    if edge_type:
        return str(edge_type)
    if isinstance(obj, Mapping):
        for key in ("edge_type", "type", ":TYPE", "relation"):
            if obj.get(key):
                return str(obj.get(key))
        props = obj.get("properties") if isinstance(obj.get("properties"), Mapping) else {}
        for key in ("edge_type", "type", ":TYPE", "relation"):
            if props.get(key):
                return str(props.get(key))
    return str(getattr(obj, "type", "") or "")


def source_target_from_edge(obj: Any) -> tuple[str, str]:
    if isinstance(obj, Mapping):
        source = obj.get("source") or obj.get("source_id") or obj.get(":START_ID") or obj.get("source_node_id") or obj.get("start_id")
        target = obj.get("target") or obj.get("target_id") or obj.get(":END_ID") or obj.get("target_node_id") or obj.get("end_id")
        props = obj.get("properties") if isinstance(obj.get("properties"), Mapping) else {}
        if not source:
            source = props.get("source") or props.get("source_id") or props.get(":START_ID") or props.get("source_node_id") or props.get("start_id")
        if not target:
            target = props.get("target") or props.get("target_id") or props.get(":END_ID") or props.get("target_node_id") or props.get("end_id")
        return str(source or ""), str(target or "")
    return str(getattr(obj, "source", "") or ""), str(getattr(obj, "target", "") or "")


@dataclass
class DecisionVisibilityContext:
    agent_id: str
    current_task_ids: set[str] = field(default_factory=set)
    beneficiary_ids: set[str] = field(default_factory=set)
    backup_candidate_ids: set[str] = field(default_factory=set)
    fallback_candidate_ids: set[str] = field(default_factory=set)
    responsibility_ids: set[str] = field(default_factory=set)
    coordination_ids: set[str] = field(default_factory=set)
    visible_agent_ids: set[str] = field(default_factory=set)
    visible_message_ids: set[str] = field(default_factory=set)
    related_route_ids: set[str] = field(default_factory=set)
    related_event_ids: set[str] = field(default_factory=set)
    strict_graph_semantic: bool = False

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any] | None, agent_id: str | None = None) -> "DecisionVisibilityContext":
        mapping = dict(mapping or {})
        aid = _normalize_agent_id(agent_id or mapping.get("agent_id"))
        ctx = cls(agent_id=aid)
        for attr, keys in {
            "current_task_ids": ("current_task_ids", "task_ids", "task_id", "active_task_id"),
            "beneficiary_ids": ("beneficiary_ids", "child_ids", "beneficiary_id", "child_id"),
            "backup_candidate_ids": ("backup_candidate_ids", "backup_candidates", "backup_agent_ids"),
            "fallback_candidate_ids": ("fallback_candidate_ids", "fallback_candidates", "fallback_agent_ids"),
            "responsibility_ids": ("responsibility_ids", "responsibility_id"),
            "coordination_ids": ("coordination_ids", "related_coordination_ids", "coordination_id"),
            "visible_agent_ids": ("visible_agent_ids", "participant_ids", "message_participant_ids", "candidate_agent_ids"),
            "visible_message_ids": ("visible_message_ids", "message_ids", "direct_message_ids"),
            "related_route_ids": ("related_route_ids", "selected_route_ids", "affected_route_ids", "route_ids", "route_id", "related_route_id"),
            "related_event_ids": ("related_event_ids", "event_ids", "event_id", "related_event_ids", "related_event_id"),
        }.items():
            values: list[Any] = []
            for key in keys:
                values.extend(_as_list(mapping.get(key)))
            if attr in {"beneficiary_ids", "backup_candidate_ids", "fallback_candidate_ids", "visible_agent_ids"}:
                setattr(ctx, attr, {_normalize_agent_id(v) for v in values if str(v or "")})
            else:
                setattr(ctx, attr, {str(v) for v in values if str(v or "")})
        ctx.strict_graph_semantic = bool(mapping.get("strict_graph_semantic") or mapping.get("strict_visibility") or mapping.get("strict"))
        if aid:
            ctx.visible_agent_ids.add(aid)
        ctx.visible_agent_ids.update(ctx.beneficiary_ids)
        ctx.visible_agent_ids.update(ctx.backup_candidate_ids)
        ctx.visible_agent_ids.update(ctx.fallback_candidate_ids)
        return ctx

    def as_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "current_task_ids": sorted(self.current_task_ids),
            "beneficiary_ids": sorted(self.beneficiary_ids),
            "backup_candidate_ids": sorted(self.backup_candidate_ids),
            "fallback_candidate_ids": sorted(self.fallback_candidate_ids),
            "responsibility_ids": sorted(self.responsibility_ids),
            "coordination_ids": sorted(self.coordination_ids),
            "visible_agent_ids": sorted(self.visible_agent_ids),
            "visible_message_ids": sorted(self.visible_message_ids),
            "related_route_ids": sorted(self.related_route_ids),
            "related_event_ids": sorted(self.related_event_ids),
            "strict_graph_semantic": self.strict_graph_semantic,
        }


def coerce_context(decision_context: Any, agent_id: str | None = None) -> DecisionVisibilityContext:
    if isinstance(decision_context, DecisionVisibilityContext):
        if agent_id and not decision_context.agent_id:
            decision_context.agent_id = _normalize_agent_id(agent_id)
        return decision_context
    if isinstance(decision_context, Mapping):
        return DecisionVisibilityContext.from_mapping(decision_context, agent_id=agent_id)
    return DecisionVisibilityContext(agent_id=_normalize_agent_id(agent_id or ""))


# ---------------------------------------------------------------------------
# Metadata and policy helpers
# ---------------------------------------------------------------------------

def get_node_owner(node_id: str, labels: Any = None, properties: Mapping[str, Any] | None = None) -> str | None:
    props = dict(properties or {})
    for key in (
        "owner_agent_id",
        "private_owner_agent_id",
        "agent_id",
        "source_agent_id",
        "subject_agent_id",
        "sender_agent_id",
        "from_agent_id",
        "requester_id",
    ):
        if props.get(key):
            return _normalize_agent_id(props.get(key))
    # Some patterns store the owner in a nested shell.
    shell = props.get("episode_shell") if isinstance(props.get("episode_shell"), Mapping) else {}
    for key in ("owner_agent_id", "agent_id", "source_agent_id"):
        if shell.get(key):
            return _normalize_agent_id(shell.get(key))
    nid = str(node_id or "")
    for pat in OWNER_PATTERNS:
        m = pat.search(nid)
        if m:
            return _normalize_agent_id(m.group(1))
    label_set = labels_from_any({}, labels)
    if label_set.intersection(PRIVATE_LABELS):
        m = re.search(r"(agent_[a-z0-9]+)", nid, flags=re.I)
        if m:
            return _normalize_agent_id(m.group(1))
    return None


def get_edge_owner(edge_type_or_edge: Any, properties: Mapping[str, Any] | None = None) -> str | None:
    # Backward-compatible signature: get_edge_owner(edge_type, props).
    props = properties_from_any(edge_type_or_edge) if isinstance(edge_type_or_edge, Mapping) and properties is None else dict(properties or {})
    for key in ("owner_agent_id", "private_owner_agent_id", "agent_id", "source_agent_id", "subject_agent_id", "sender_agent_id", "from_agent_id"):
        if props.get(key):
            return _normalize_agent_id(props.get(key))
    return None


def _raw_scope(properties: Mapping[str, Any]) -> str:
    # RC2.0 treats ``visibility_scope`` as the canonical machine-readable
    # contract. Legacy objects may still carry ``visibility`` or ``scope``;
    # those are fallbacks only. This prevents DirectMessage nodes with
    # visibility="private" and visibility_scope="participant_private" from
    # being downgraded to owner-private semantics.
    return str(properties.get("visibility_scope") or properties.get("scope") or properties.get("visibility") or "").strip().lower()


def get_visibility_scope(labels: Any = None, properties: Mapping[str, Any] | None = None) -> str:
    props = dict(properties or {})
    raw = _raw_scope(props)
    if raw:
        if raw == "belief":
            return "agent_private"
        if raw == "private":
            return "agent_private"
        if raw in PUBLIC_SCOPES | COORDINATION_SCOPES | PRIVATE_SCOPES | AUDIT_ONLY_SCOPES | {"unknown"}:
            return raw
    label_set = labels_from_any({}, labels)
    if label_set.intersection(SHELL_LABELS):
        return "coordination_visible"
    if label_set.intersection(MESSAGE_LABELS):
        if str(props.get("private", "")).lower() in {"true", "1", "yes"}:
            return "participant_private"
        return "shared"
    if label_set.intersection(PRIVATE_LABELS):
        return "agent_private"
    if label_set.intersection(COORDINATION_LABELS):
        return "task_visible"
    if label_set.intersection(WORLD_LABELS):
        return "world"
    return "unknown"


def is_private_pattern_node(labels: Any, node_id: str, properties: Mapping[str, Any] | None = None) -> bool:
    label_set = labels_from_any({}, labels)
    if label_set.intersection(PRIVATE_LABELS):
        return True
    nid = str(node_id or "").lower()
    return any(
        nid.startswith(prefix)
        for prefix in (
            "habit_agent_",
            "route_exp_agent_",
            "task_pattern_agent_",
            "route_reliability_agent_",
            "trust_pattern_agent_",
            "reflection_agent_",
            "route_pref_agent_",
            "route_preference_agent_",
            "plan_agent_",
            "plan_snapshot_agent_",
        )
    )


def is_message_node(labels: Any, node_id: str, properties: Mapping[str, Any] | None = None) -> bool:
    label_set = labels_from_any({}, labels)
    nid = str(node_id or "").lower()
    return bool(label_set.intersection(MESSAGE_LABELS)) or nid.startswith("dm_")


def is_shared_world_node(labels: Any, node_id: str, properties: Mapping[str, Any] | None = None) -> bool:
    label_set = labels_from_any({}, labels)
    props = dict(properties or {})
    scope = get_visibility_scope(labels, props)
    if scope in PUBLIC_SCOPES and not is_private_pattern_node(labels, node_id, props):
        return True
    if scope in {"world", "public", "shared"} and not is_private_pattern_node(labels, node_id, props):
        return True
    if label_set.intersection(WORLD_LABELS) and not is_message_node(labels, node_id, props):
        return True
    return False


def _participants(props: Mapping[str, Any]) -> set[str]:
    ids: set[str] = set()
    for key in (
        "sender",
        "sender_id",
        "sender_agent_id",
        "from_agent_id",
        "recipient",
        "recipient_id",
        "recipient_agent_id",
        "to_agent_id",
        "delivered_to",
        "read_by",
        "participants",
        "participant_ids",
        "participant_agent_ids",
        "recipient_ids",
        "allowed_agent_ids",
        "visible_agent_ids",
    ):
        for value in _as_list(props.get(key)):
            norm = _normalize_agent_id(value)
            if norm:
                ids.add(norm)
    return ids


def _node_private_reason(labels: set[str], nid: str, owner: str | None) -> str:
    lowered = nid.lower()
    if "DecisionEpisode" in labels or lowered.startswith("decision_"):
        return "owner_mismatch" if owner else "missing_owner_for_private_decision_episode"
    if "PlanSnapshot" in labels or lowered.startswith(("plan_agent_", "plan_snapshot_agent_")):
        return "other_agent_private_plan_snapshot" if owner else "missing_owner_for_private_plan_snapshot"
    if "Habit" in labels or lowered.startswith("habit_"):
        return "other_agent_private_habit" if owner else "missing_owner_for_private_habit"
    if "RouteExperience" in labels or lowered.startswith("route_exp_"):
        return "other_agent_private_route_experience" if owner else "missing_owner_for_private_route_experience"
    if "TaskPattern" in labels or lowered.startswith("task_pattern_"):
        return "other_agent_private_task_pattern" if owner else "missing_owner_for_private_task_pattern"
    if "RoutePreference" in labels or lowered.startswith(("route_pref_", "route_preference_")):
        return "other_agent_private_route_preference" if owner else "missing_owner_for_private_route_preference"
    if "RouteReliabilityBelief" in labels or "AgentAvailabilityBelief" in labels or "PrivateBelief" in labels or "Belief" in labels or lowered.startswith("route_reliability_"):
        return "other_agent_private_belief" if owner else "missing_owner_for_private_belief"
    if "TrustPattern" in labels or lowered.startswith("trust_pattern_"):
        return "other_agent_private_trust" if owner else "missing_owner_for_private_trust"
    if "Reflection" in labels or "ReflectionEpisode" in labels or lowered.startswith("reflection_"):
        return "other_agent_private_reflection" if owner else "missing_owner_for_private_reflection"
    return "owner_mismatch" if owner else "visibility_unknown_private_by_default"


def _coordination_refs(props: Mapping[str, Any]) -> set[str]:
    refs: set[str] = set()
    for key in (
        "agent_id",
        "assigned_agent_id",
        "primary_agent_id",
        "backup_agent_id",
        "fallback_agent_id",
        "beneficiary_id",
        "beneficiary_agent_id",
        "child_id",
        "target_agent_id",
        "requester_id",
        "assigned_by",
        "assigned_to",
        "committed_agent_id",
        "source_agent_id",
        "initiator_agent_id",
        "recipient_agent_id",
        "participant_ids",
        "allowed_agent_ids",
        "participants",
        "task_id",
        "active_task_id",
        "responsibility_id",
        "coordination_id",
        "message_id",
        "route_id",
        "related_route_id",
        "event_id",
        "related_event_id",
        "participant_ids",
    ):
        for value in _as_list(props.get(key)):
            text = str(value or "")
            if text:
                refs.add(_normalize_agent_id(text) if text.startswith("agent_") else text)
    return refs


SHELL_ALLOWED_PROPERTY_KEYS = {
    "name",
    "shell_kind",
    "task_id",
    "task_name",
    "assigned_to",
    "assigned_by",
    "assigned_agent_id",
    "committed_agent_id",
    "requester_id",
    "source_agent_id",
    "target_agent_id",
    "delegate_agent_id",
    "backup_agent_id",
    "fallback_agent_id",
    "beneficiary_id",
    "deadline",
    "pickup_deadline",
    "status",
    "created_at",
    "committed_at",
    "coordination_id",
    "commitment_id",
    "assignment_id",
    "message_id",
    "source_task_id",
    "delegated_task_id",
    "participant_ids",
    "participants",
    "allowed_agent_ids",
    "visibility_scope",
    "visibility_reason",
    "visibility_policy_version",
    "audit_only",
    "prompt_visible",
    "private_by_owner",
    "default_traversable",
}
SHELL_FORBIDDEN_PRIVATE_FIELDS = {
    "summary",
    "private_plan_note",
    "plan_note",
    "current_plan_note",
    "future_schedule",
    "route_preference",
    "route_preferences",
    "route_pref",
    "habit",
    "habits",
    "route_experience",
    "route_experiences",
    "route_exp",
    "task_pattern",
    "task_patterns",
    "trust_pattern",
    "trust_patterns",
    "private_belief",
    "belief_state",
    "reflection",
    "reflections",
    "full_plan_snapshot",
    "plan_snapshot",
}


def shell_forbidden_private_fields(properties: Mapping[str, Any]) -> list[str]:
    props = properties_from_any(properties)
    found: list[str] = []
    for key in props:
        low = str(key).strip().lower()
        if low in SHELL_FORBIDDEN_PRIVATE_FIELDS:
            found.append(str(key))
    return sorted(set(found))


def make_visibility_metadata(
    *,
    scope: str,
    owner_agent_id: str | None = None,
    allowed_agent_ids: list[str] | tuple[str, ...] | set[str] | None = None,
    visibility_reason: str = "",
    metadata_source: str = "explicit_visibility_metadata",
    audit_only: bool = False,
    prompt_visible: bool | None = None,
    private_by_owner: bool | None = None,
    participants: list[str] | tuple[str, ...] | set[str] | None = None,
) -> dict[str, Any]:
    allowed = [_normalize_agent_id(v) for v in _as_list(allowed_agent_ids) if str(v or "")]
    participant_values = [_normalize_agent_id(v) for v in _as_list(participants) if str(v or "")]
    payload: dict[str, Any] = {
        "visibility_scope": scope,
        "visibility_reason": visibility_reason or f"{scope} by {VISIBILITY_POLICY_VERSION}",
        "visibility_policy_version": VISIBILITY_POLICY_VERSION,
        "metadata_source": metadata_source or "explicit_visibility_metadata",
        "audit_only": bool(audit_only),
    }
    if owner_agent_id:
        payload["owner_agent_id"] = _normalize_agent_id(owner_agent_id)
    if allowed:
        payload["allowed_agent_ids"] = sorted(dict.fromkeys(allowed))
    if participant_values:
        payload["participant_ids"] = sorted(dict.fromkeys(participant_values))
        payload["participants"] = sorted(dict.fromkeys(participant_values))
    if prompt_visible is not None:
        payload["prompt_visible"] = bool(prompt_visible)
    else:
        payload["prompt_visible"] = not bool(audit_only) and scope not in AUDIT_ONLY_SCOPES
    if private_by_owner is not None:
        payload["private_by_owner"] = bool(private_by_owner)
    return payload


PROMPT_METADATA_COMPLETION_SOURCE = "rc2_3_prompt_visibility_metadata_completion"
EDGE_METADATA_FINALIZER_SOURCE = "rc2_3_1_prompt_visible_edge_metadata_finalizer"


def _merge_properties_json_into(props: dict[str, Any]) -> None:
    """Flatten JSON-encoded properties into a mutable surface without deleting the original."""

    pj = props.get("properties_json")
    if isinstance(pj, str) and pj.strip():
        try:
            loaded = json.loads(pj)
        except Exception:
            loaded = None
        if isinstance(loaded, Mapping):
            for key, value in loaded.items():
                if key not in props or props.get(key) in (None, ""):
                    props[key] = value


def _mutable_properties(obj: Any) -> dict[str, Any]:
    """Return the mutable property dict for graph records, ranked rows, or CSV-like rows.

    RC2.3.1 edge metadata hardening has to support both nested graph records and
    CSV-like/projected records.  When a record carries ``properties_json``, required
    visibility metadata is flattened into the mutable surface consumed by prompt,
    export, and validator paths.
    """

    if obj is None:
        return {}
    if isinstance(obj, dict):
        props = obj.get("properties")
        if isinstance(props, dict):
            _merge_properties_json_into(props)
            return props
        if isinstance(props, Mapping):
            obj["properties"] = dict(props)
            _merge_properties_json_into(obj["properties"])
            return obj["properties"]
        if "properties" in obj and props is None:
            obj["properties"] = {}
            return obj["properties"]
        # CSV-like rows and some tests use top-level metadata fields.
        _merge_properties_json_into(obj)
        return obj
    props = getattr(obj, "properties", None)
    if isinstance(props, dict):
        _merge_properties_json_into(props)
        return props
    if isinstance(props, Mapping):
        copied = dict(props)
        _merge_properties_json_into(copied)
        try:
            setattr(obj, "properties", copied)
            return copied
        except Exception:
            return copied
    return {}


def _nonempty(value: Any) -> bool:
    return bool(str(value or "").strip())


def _agent_values(values: Any) -> set[str]:
    result: set[str] = set()
    for value in _as_list(values):
        norm = _normalize_agent_id(value)
        if norm.startswith("agent_"):
            result.add(norm)
    return result


def _context_agent_ids(ctx: DecisionVisibilityContext) -> set[str]:
    ids = set(ctx.visible_agent_ids) | set(ctx.beneficiary_ids) | set(ctx.backup_candidate_ids) | set(ctx.fallback_candidate_ids)
    if ctx.agent_id:
        ids.add(ctx.agent_id)
    return {_normalize_agent_id(v) for v in ids if _normalize_agent_id(v).startswith("agent_")}


def _merge_agent_list(props: dict[str, Any], key: str, values: Any) -> None:
    merged = _agent_values(props.get(key)) | _agent_values(values)
    if merged:
        props[key] = sorted(merged)


def _sync_participant_fields(props: dict[str, Any], values: Any) -> None:
    participants = _agent_values(values) | _participants(props)
    if participants:
        sorted_values = sorted(participants)
        props["participant_ids"] = sorted_values
        props["participants"] = sorted_values
        props["participant_agent_ids"] = sorted_values
        _merge_agent_list(props, "allowed_agent_ids", sorted_values)


def _coordination_agent_refs(props: Mapping[str, Any], ctx: DecisionVisibilityContext) -> set[str]:
    refs = {_normalize_agent_id(v) for v in _coordination_refs(props) if str(v or "")}
    return {v for v in refs if v.startswith("agent_")} | _context_agent_ids(ctx)


def _id_prefix_scope(object_id: str) -> str:
    oid = str(object_id or "").lower()
    if oid.startswith(("habit_", "route_exp_", "task_pattern_", "route_reliability_", "trust_pattern_", "reflection_", "route_pref_", "route_preference_", "plan_agent_", "plan_snapshot_agent_", "decision_")):
        return "agent_private"
    if oid.startswith("dm_"):
        return "participant_private"
    if oid.startswith(("task_assignment_", "plan_commitment_", "coordination_plan_shell_", "coord_shell_", "coordination_shell_", "coord_", "handoff_")):
        return "coordination_visible"
    if oid.startswith(("task_", "resp_", "obl_")):
        return "task_visible"
    if oid.startswith(("agent_", "place_", "facility_", "route_", "road_", "event_", "claim_", "info_", "channel_", "household_", "org_")):
        return "world"
    return "unknown"


def _infer_node_scope(labels: set[str], node_id: str, props: Mapping[str, Any]) -> str:
    current = get_visibility_scope(labels, props)
    if labels.intersection(SHELL_LABELS):
        return "coordination_visible"
    if is_message_node(labels, node_id, props):
        if str(props.get("private", "")).lower() in {"true", "1", "yes"} or _participants(props):
            return "participant_private"
        return current if current != "unknown" else "participant_private"
    if is_private_pattern_node(labels, node_id, props) or "DecisionEpisode" in labels:
        return "agent_private"
    if current != "unknown":
        return current
    prefix_scope = _id_prefix_scope(node_id)
    if prefix_scope != "unknown":
        return prefix_scope
    if labels.intersection(COORDINATION_LABELS):
        return "task_visible"
    if labels.intersection(WORLD_LABELS):
        return "world"
    return "unknown"


def _node_reason(labels: set[str], node_id: str, scope: str) -> str:
    if labels.intersection(SHELL_LABELS):
        return "shared_coordination_shell"
    if is_message_node(labels, node_id, {}):
        return "participant_message_context"
    if is_private_pattern_node(labels, node_id, {}) or scope in PRIVATE_SCOPES or scope == "agent_private":
        return "owner_private_cognition"
    if "Responsibility" in labels or "Obligation" in labels:
        return "responsibility_relevant"
    if "Task" in labels or scope == "task_visible":
        return "task_context_visible"
    if "Agent" in labels:
        return "world_agent_context"
    if labels.intersection(WORLD_LABELS) or scope in PUBLIC_SCOPES or scope == "world":
        return "public_environment_context"
    if scope == "participant_private":
        return "participant_message_context"
    if scope == "coordination_visible":
        return "shared_coordination_shell"
    return f"{scope or 'unknown'} by {VISIBILITY_POLICY_VERSION}"


def _owner_from_context_or_props(object_id: str, labels: set[str], props: Mapping[str, Any], ctx: DecisionVisibilityContext) -> str:
    owner = get_node_owner(object_id, labels, props)
    if owner:
        return owner
    for key in ("assigned_to", "assigned_agent_id", "primary_agent_id", "committed_agent_id", "requester_id", "source_agent_id", "sender_agent_id"):
        if props.get(key):
            return _normalize_agent_id(props.get(key))
    if ctx.agent_id:
        return ctx.agent_id
    return ""


def complete_node_visibility_metadata(
    node: Any,
    *,
    agent_id: str | None = None,
    decision_context: Any = None,
    metadata_source: str = PROMPT_METADATA_COMPLETION_SOURCE,
) -> Any:
    """Complete explicit RC2.x visibility metadata for a prompt-visible node.

    The function is intentionally conservative: it does not turn private labels or
    owner-private prefixes into public/world objects.  It either fills missing
    fields or corrects an unsafe/private-incompatible scope to the stricter
    private/participant/coordination class already implied by the object itself.
    """

    if node is None:
        return node
    ctx = coerce_context(decision_context, agent_id)
    props = _mutable_properties(node)
    labels = labels_from_any(node)
    nid = node_id_from_any(node)
    inferred_scope = _infer_node_scope(labels, nid, props)
    current_scope = get_visibility_scope(labels, props)
    force_scope = False
    if labels.intersection(SHELL_LABELS) and current_scope != "coordination_visible":
        force_scope = True
    if (is_private_pattern_node(labels, nid, props) or "DecisionEpisode" in labels) and current_scope not in PRIVATE_SCOPES and current_scope != "agent_private":
        force_scope = True
    if is_message_node(labels, nid, props) and (str(props.get("private", "")).lower() in {"true", "1", "yes"} or _participants(props)) and current_scope != "participant_private":
        force_scope = True
    if force_scope or not _nonempty(props.get("visibility_scope")):
        props["visibility_scope"] = inferred_scope
    scope = get_visibility_scope(labels, props)
    if not _nonempty(props.get("visibility_reason")):
        props["visibility_reason"] = _node_reason(labels, nid, scope)
    if not _nonempty(props.get("visibility_policy_version")):
        props["visibility_policy_version"] = VISIBILITY_POLICY_VERSION
    if not _nonempty(props.get("metadata_source")):
        props["metadata_source"] = metadata_source

    owner_bound = is_private_pattern_node(labels, nid, props) or scope in PRIVATE_SCOPES or scope == "agent_private" or "DecisionEpisode" in labels
    if owner_bound:
        owner = _owner_from_context_or_props(nid, labels, props, ctx)
        if owner:
            props["owner_agent_id"] = owner
        props["private_by_owner"] = True
    elif is_message_node(labels, nid, props) or scope == "participant_private":
        owner = get_node_owner(nid, labels, props) or _normalize_agent_id(props.get("sender_agent_id") or props.get("from_agent_id") or "")
        if owner:
            props["owner_agent_id"] = owner
        participants = _participants(props) | ({owner} if owner else set())
        if not participants and ctx.agent_id:
            participants.add(ctx.agent_id)
        _sync_participant_fields(props, participants)
    elif labels.intersection(SHELL_LABELS) or scope in {"coordination_visible", "task_visible", "beneficiary_visible"}:
        refs = _coordination_agent_refs(props, ctx)
        if refs:
            _sync_participant_fields(props, refs)
        owner = get_node_owner(nid, labels, props)
        if owner and not _nonempty(props.get("owner_agent_id")):
            props["owner_agent_id"] = owner
    return node


def _is_private_node_like(node: Any) -> bool:
    if node is None:
        return False
    labels = labels_from_any(node)
    props = properties_from_any(node)
    nid = node_id_from_any(node)
    scope = get_visibility_scope(labels, props)
    return bool(is_private_pattern_node(labels, nid, props) or "DecisionEpisode" in labels or scope in PRIVATE_SCOPES or scope == "agent_private")


def _is_message_node_like(node: Any) -> bool:
    if node is None:
        return False
    return is_message_node(labels_from_any(node), node_id_from_any(node), properties_from_any(node))


def _is_coordination_node_like(node: Any) -> bool:
    if node is None:
        return False
    labels = labels_from_any(node)
    props = properties_from_any(node)
    scope = get_visibility_scope(labels, props)
    return bool(labels.intersection(SHELL_LABELS | COORDINATION_LABELS) or scope in COORDINATION_SCOPES)


def _infer_edge_scope(edge: Any, props: Mapping[str, Any], source_node: Any | None, target_node: Any | None) -> str:
    current = get_visibility_scope([], props)
    etype = edge_type_from_any(edge)
    if etype in PRIVATE_EDGE_TYPES or _is_private_node_like(source_node) or _is_private_node_like(target_node):
        return "agent_private"
    if _is_message_node_like(source_node) or _is_message_node_like(target_node) or _participants(props):
        return "participant_private"
    if _is_coordination_node_like(source_node) or _is_coordination_node_like(target_node):
        return "coordination_visible"
    source, target = source_target_from_edge(edge)
    if _id_prefix_scope(source) == "task_visible" or _id_prefix_scope(target) == "task_visible":
        return "task_visible"
    if current != "unknown":
        return current
    return "world"


def _edge_reason(edge_type: str, scope: str) -> str:
    normalized_scope = str(scope or "").strip().lower()
    normalized_type = str(edge_type or "").strip().upper()
    if normalized_scope in PRIVATE_SCOPES or normalized_scope == "agent_private" or normalized_type in PRIVATE_EDGE_TYPES:
        return "owner_private_relation"
    if normalized_scope == "participant_private":
        return "participant_message_relation"
    if normalized_scope == "coordination_visible":
        return "shared_coordination_relation"
    if normalized_scope == "task_visible":
        return "task_context_relation"
    if normalized_scope in PUBLIC_SCOPES or normalized_scope in {"world", "public", "public_context", "shared"}:
        return "public_relation_context"
    return "inferred_prompt_visible_edge_context"


def _edge_owner_from_endpoints(edge: Any, props: Mapping[str, Any], source_node: Any | None, target_node: Any | None, ctx: DecisionVisibilityContext) -> str:
    owner = get_edge_owner(edge, props)
    if owner:
        return owner
    endpoint_owners = [
        get_node_owner(node_id_from_any(source_node), labels_from_any(source_node), properties_from_any(source_node)) if source_node is not None else None,
        get_node_owner(node_id_from_any(target_node), labels_from_any(target_node), properties_from_any(target_node)) if target_node is not None else None,
    ]
    endpoint_owners = [o for o in endpoint_owners if o]
    if endpoint_owners:
        if len(set(endpoint_owners)) == 1:
            return endpoint_owners[0]
        if ctx.agent_id in endpoint_owners:
            return ctx.agent_id
        return endpoint_owners[0]
    source, target = source_target_from_edge(edge)
    for endpoint in (source, target):
        if str(endpoint).startswith("agent_"):
            norm = _normalize_agent_id(endpoint)
            if ctx.agent_id and norm == ctx.agent_id:
                return norm
    return ctx.agent_id or ""


def _edge_participants(edge: Any, props: Mapping[str, Any], source_node: Any | None, target_node: Any | None, ctx: DecisionVisibilityContext) -> set[str]:
    participants = _participants(props) | _context_agent_ids(ctx)
    for node in (source_node, target_node):
        if node is None:
            continue
        node_props = properties_from_any(node)
        participants |= _participants(node_props)
        owner = get_node_owner(node_id_from_any(node), labels_from_any(node), node_props)
        if owner:
            participants.add(owner)
    source, target = source_target_from_edge(edge)
    participants |= _agent_values([source, target])
    return participants


def _mirror_edge_metadata_to_record(edge: Any, props: Mapping[str, Any]) -> None:
    """Expose completed edge metadata on top-level dict surfaces as well as properties."""

    if not isinstance(edge, dict):
        return
    for key in (
        "visibility_scope",
        "visibility_reason",
        "visibility_policy_version",
        "metadata_source",
        "owner_agent_id",
        "private_by_owner",
        "allowed_agent_ids",
        "participants",
        "participant_ids",
        "participant_agent_ids",
    ):
        value = props.get(key)
        if value not in (None, "") and (key not in edge or edge.get(key) in (None, "")):
            edge[key] = value


def complete_edge_visibility_metadata(
    edge: Any,
    *,
    source_node: Any | None = None,
    target_node: Any | None = None,
    agent_id: str | None = None,
    decision_context: Any = None,
    metadata_source: str = EDGE_METADATA_FINALIZER_SOURCE,
) -> Any:
    """Complete explicit RC2.x visibility metadata for a prompt-visible edge.

    This finalizer is deliberately unconditional for required metadata fields: an
    edge that already has ``visibility_scope`` still receives
    ``visibility_reason`` and ``visibility_policy_version`` when either is absent.
    It does not decide visibility and must not add/remove prompt-visible edges.
    """

    if edge is None:
        return edge
    ctx = coerce_context(decision_context, agent_id)
    props = _mutable_properties(edge)
    etype = edge_type_from_any(edge).upper()
    current_scope = get_visibility_scope([], props)
    inferred_scope = _infer_edge_scope(edge, props, source_node, target_node)
    force_scope = False
    if inferred_scope == "agent_private" and current_scope not in PRIVATE_SCOPES and current_scope != "agent_private":
        force_scope = True
    if inferred_scope == "participant_private" and current_scope == "unknown":
        force_scope = True
    if force_scope or not _nonempty(props.get("visibility_scope")):
        props["visibility_scope"] = inferred_scope
    scope = get_visibility_scope([], props)
    if not _nonempty(props.get("visibility_reason")):
        props["visibility_reason"] = _edge_reason(etype, scope)
    if not _nonempty(props.get("visibility_policy_version")):
        props["visibility_policy_version"] = VISIBILITY_POLICY_VERSION
    if not _nonempty(props.get("metadata_source")):
        props["metadata_source"] = metadata_source or EDGE_METADATA_FINALIZER_SOURCE
    if scope in PRIVATE_SCOPES or scope == "agent_private" or etype in PRIVATE_EDGE_TYPES:
        owner = _edge_owner_from_endpoints(edge, props, source_node, target_node, ctx)
        if owner:
            props["owner_agent_id"] = owner
        props["private_by_owner"] = True
    if scope == "participant_private":
        owner = get_edge_owner(edge, props) or _edge_owner_from_endpoints(edge, props, source_node, target_node, ctx)
        if owner and not _nonempty(props.get("owner_agent_id")):
            props["owner_agent_id"] = owner
        _sync_participant_fields(props, _edge_participants(edge, props, source_node, target_node, ctx))
    elif scope in {"coordination_visible", "task_visible", "beneficiary_visible"}:
        participants = _edge_participants(edge, props, source_node, target_node, ctx)
        if participants:
            _sync_participant_fields(props, participants)
    _mirror_edge_metadata_to_record(edge, props)
    return edge


def ensure_prompt_visible_edge_metadata_complete(
    edge: Any,
    *,
    source_node: Any | None = None,
    target_node: Any | None = None,
    agent_id: str | None = None,
    decision_context: Any = None,
    metadata_source: str = EDGE_METADATA_FINALIZER_SOURCE,
) -> Any:
    """RC2.3.1 public wrapper for the prompt-visible edge metadata finalizer."""

    return complete_edge_visibility_metadata(
        edge,
        source_node=source_node,
        target_node=target_node,
        agent_id=agent_id,
        decision_context=decision_context,
        metadata_source=metadata_source,
    )


def _metadata_summary_from_record(record: Any, *, kind: str) -> dict[str, Any]:
    props = properties_from_any(record)
    object_id = node_id_from_any(record) if kind == "node" else edge_id_from_any(record)
    payload: dict[str, Any] = {
        f"{kind}_id": object_id,
        "visibility_scope": props.get("visibility_scope") or props.get("scope") or props.get("visibility") or "",
        "visibility_reason": props.get("visibility_reason") or "",
        "visibility_policy_version": props.get("visibility_policy_version") or "",
        "metadata_source": props.get("metadata_source") or "",
    }
    for key in ("owner_agent_id", "private_by_owner", "allowed_agent_ids", "participants", "participant_ids", "participant_agent_ids"):
        if key in props:
            payload[key] = props.get(key)
    if kind == "edge":
        source, target = source_target_from_edge(record)
        payload.update({"source": source, "target": target, "edge_type": edge_type_from_any(record)})
    else:
        payload["labels"] = sorted(labels_from_any(record))
    return payload


def complete_visibility_metadata_for_prompt_projection(
    *,
    agent_id: str | None = None,
    visible_nodes: list[Any] | None = None,
    visible_edges: list[Any] | None = None,
    decision_context: Any = None,
    node_lookup: Mapping[str, Any] | None = None,
    edge_lookup: Mapping[str, Any] | None = None,
) -> tuple[list[Any], list[Any]]:
    """Complete metadata in-place for already selected prompt-visible records.

    This function intentionally does **not** add or remove prompt-visible IDs.  It
    is called after the RC2.2 final visibility gate and before packet/export
    persistence so validation can audit explicit metadata instead of inferred-only
    semantics.
    """

    ctx = coerce_context(decision_context, agent_id)
    node_lookup = dict(node_lookup or {})
    edge_lookup = dict(edge_lookup or {})
    nodes = list(visible_nodes or [])
    edges = list(visible_edges or [])
    completed_nodes_by_id: dict[str, Any] = {}
    for node in nodes:
        complete_node_visibility_metadata(node, agent_id=ctx.agent_id, decision_context=ctx)
        nid = node_id_from_any(node)
        if nid:
            completed_nodes_by_id[nid] = node_lookup.get(nid, node)
            # Keep the policy object in sync if the caller supplied a graph record.
            if nid in node_lookup and node_lookup[nid] is not node:
                complete_node_visibility_metadata(node_lookup[nid], agent_id=ctx.agent_id, decision_context=ctx)
    for edge in edges:
        source, target = source_target_from_edge(edge)
        source_node = completed_nodes_by_id.get(source) or node_lookup.get(source)
        target_node = completed_nodes_by_id.get(target) or node_lookup.get(target)
        complete_edge_visibility_metadata(edge, source_node=source_node, target_node=target_node, agent_id=ctx.agent_id, decision_context=ctx)
        eid = edge_id_from_any(edge)
        backing_edge = edge_lookup.get(eid)
        if backing_edge is not None and backing_edge is not edge:
            complete_edge_visibility_metadata(backing_edge, source_node=source_node, target_node=target_node, agent_id=ctx.agent_id, decision_context=ctx)
    return nodes, edges


def ensure_prompt_visible_metadata_complete(packet: dict[str, Any], *, agent_id: str | None = None, decision_context: Any = None) -> dict[str, Any]:
    """Complete metadata on prompt-visible records already present in a packet dict."""

    aid = _normalize_agent_id(agent_id or packet.get("agent_id") or "")
    ctx = coerce_context(decision_context or packet.get("visibility_projection_manifest") or {}, aid)
    prompt_node_ids = set(_prompt_ids_from_packet(packet, "node"))
    prompt_edge_ids = set(_prompt_ids_from_packet(packet, "edge"))
    ranked_nodes = [item for item in list(packet.get("ranked_nodes") or []) if node_id_from_any(item) in prompt_node_ids]
    node_lookup = {node_id_from_any(item): item for item in ranked_nodes if node_id_from_any(item)}
    ranked_edges = [item for item in list(packet.get("ranked_edges") or []) if edge_id_from_any(item) in prompt_edge_ids]
    edge_lookup = {edge_id_from_any(item): item for item in ranked_edges if edge_id_from_any(item)}
    complete_visibility_metadata_for_prompt_projection(
        agent_id=aid,
        visible_nodes=ranked_nodes,
        visible_edges=ranked_edges,
        decision_context=ctx,
        node_lookup=node_lookup,
        edge_lookup=edge_lookup,
    )
    llm = packet.get("llm_prompt_packet")
    if isinstance(llm, dict):
        llm["prompt_visible_node_metadata"] = [_metadata_summary_from_record(item, kind="node") for item in ranked_nodes]
        llm["prompt_visible_edge_metadata"] = [_metadata_summary_from_record(item, kind="edge") for item in ranked_edges]
        llm.setdefault("visibility_projection_manifest", {})
        if isinstance(llm["visibility_projection_manifest"], dict):
            llm["visibility_projection_manifest"].setdefault("metadata_completion_source", EDGE_METADATA_FINALIZER_SOURCE)
    packet.setdefault("visibility_projection_manifest", {})
    if isinstance(packet["visibility_projection_manifest"], dict):
        packet["visibility_projection_manifest"].setdefault("metadata_completion_source", EDGE_METADATA_FINALIZER_SOURCE)
    return packet


def metadata_completeness_issues(obj: Any, object_kind: str, agent_id: str = "", decision_context: Any = None) -> list[str]:
    """Return RC2.0 metadata-completeness violations for prompt-visible objects.

    This check is deliberately stricter than ordinary visibility inference. It is
    used only when ``--require-metadata-complete`` is requested. Legacy runs can
    still be validated by inferred semantics, while RC2.0 prompt-visible objects
    must expose an explicit or high-confidence visibility contract.
    """
    props = properties_from_any(obj)
    labels = labels_from_any(obj)
    object_id = node_id_from_any(obj) if object_kind == "node" else edge_id_from_any(obj)
    issues: list[str] = []
    scope_raw = _raw_scope(props)
    scope = get_visibility_scope(labels if object_kind == "node" else [], props)
    if not scope_raw:
        issues.append("missing_visibility_scope")
    if scope in AUDIT_ONLY_SCOPES or bool(props.get("audit_only")):
        issues.append("audit_only_object_in_prompt")
    if not str(props.get("visibility_reason") or "").strip():
        issues.append("missing_visibility_reason")
    if not str(props.get("visibility_policy_version") or "").strip():
        issues.append("missing_visibility_policy_version")
    if not str(props.get("metadata_source") or "").strip():
        issues.append("missing_metadata_source")

    if object_kind == "node":
        if labels.intersection(SHELL_LABELS):
            refs = _coordination_refs(props)
            allowed = {_normalize_agent_id(v) for v in _as_list(props.get("allowed_agent_ids")) if str(v or "")}
            participants = _participants(props)
            if not (allowed or participants or refs):
                issues.append("missing_allowed_agent_ids_for_coordination_shell")
            forbidden = shell_forbidden_private_fields(props)
            for field in forbidden:
                issues.append(f"forbidden_private_field_in_shared_shell:{field}")
            if scope != "coordination_visible":
                issues.append("coordination_shell_scope_not_coordination_visible")
        elif is_message_node(labels, object_id, props):
            if scope == "participant_private" and not _participants(props):
                issues.append("missing_message_participants")
        elif is_private_pattern_node(labels, object_id, props) or scope in PRIVATE_SCOPES or scope == "agent_private":
            owner = get_node_owner(object_id, labels, props)
            if not owner:
                issues.append("missing_owner_agent_id_for_private_object")
            if "PlanSnapshot" in labels or str(object_id).lower().startswith(("plan_agent_", "plan_snapshot_agent_")):
                if not props.get("private_by_owner"):
                    issues.append("plan_snapshot_missing_private_by_owner")
                if props.get("prompt_visible_to_other_agent") is True:
                    issues.append("plan_snapshot_prompt_visible_to_other_agent")
        elif scope == "unknown":
            issues.append("unknown_visibility_scope")
    else:
        source, target = source_target_from_edge(obj)
        etype = edge_type_from_any(obj)
        if source or target:
            # Prompt-visible edges also need a contract. Public/world defaults
            # are not enough under the RC2.x metadata-complete gate.
            if (etype in PRIVATE_EDGE_TYPES or scope in PRIVATE_SCOPES or scope == "agent_private") and not get_edge_owner(obj, props):
                issues.append("missing_owner_agent_id_for_private_edge")
            if scope == "participant_private" and not _participants(props):
                issues.append("missing_edge_participants")
        if scope == "unknown":
            issues.append("unknown_visibility_scope")
    return list(dict.fromkeys(issues))


def node_visibility_reason(node: Any, agent_id: str, decision_context: Any = None) -> tuple[bool, str]:
    ctx = coerce_context(decision_context, agent_id)
    props = properties_from_any(node)
    labels = labels_from_any(node)
    nid = node_id_from_any(node)
    aid = ctx.agent_id
    if not nid:
        return False, "missing_node_id"

    scope = get_visibility_scope(labels, props)
    if scope in AUDIT_ONLY_SCOPES or bool(props.get("audit_only")):
        return False, "audit_only_object_not_prompt_visible"

    owner = get_node_owner(nid, labels, props)
    if "DecisionEpisode" in labels:
        # Raw DecisionEpisode nodes can contain full private cognition and full
        # evidence payloads. The Event label is retained for audit/history, but
        # it must never promote the raw episode to world/public visibility.
        if owner == aid:
            return True, REASON_ALLOWED
        return False, "owner_mismatch" if owner else "missing_owner_for_private_decision_episode"

    if nid == aid:
        return True, REASON_ALLOWED
    if nid in ctx.current_task_ids or nid in ctx.beneficiary_ids or nid in ctx.responsibility_ids or nid in ctx.coordination_ids or nid in ctx.visible_agent_ids or nid in ctx.visible_message_ids:
        return True, REASON_ALLOWED

    # Agent nodes are public shells. The agent's private cognition is represented by separate nodes.
    if "Agent" in labels:
        return True, REASON_ALLOWED

    if is_message_node(labels, nid, props):
        participants = _participants(props)
        if aid in participants:
            return True, REASON_ALLOWED
        if nid in ctx.visible_message_ids:
            return True, REASON_ALLOWED
        if scope in PUBLIC_SCOPES or (scope in {"world", "shared", "public"} and str(props.get("private", "")).lower() not in {"true", "1", "yes"}):
            return True, REASON_ALLOWED
        return False, "private_message_not_visible"

    if is_private_pattern_node(labels, nid, props):
        if owner == aid:
            return True, REASON_ALLOWED
        if owner:
            return False, _node_private_reason(labels, nid, owner)
        return False, _node_private_reason(labels, nid, owner)

    if scope in PRIVATE_SCOPES or scope == "agent_private":
        if owner == aid:
            return True, REASON_ALLOWED
        return False, "owner_mismatch" if owner else "visibility_unknown_private_by_default"

    if is_shared_world_node(labels, nid, props):
        return True, REASON_ALLOWED

    if labels.intersection(SHELL_LABELS):
        forbidden_shell_fields = shell_forbidden_private_fields(props)
        if forbidden_shell_fields:
            return False, "shared_shell_contains_forbidden_private_fields:" + ";".join(forbidden_shell_fields)
        refs = _coordination_refs(props)
        context_refs = ctx.visible_agent_ids | ctx.current_task_ids | ctx.beneficiary_ids | ctx.responsibility_ids | ctx.coordination_ids | ctx.related_route_ids | ctx.related_event_ids
        if not refs or aid in refs or refs.intersection(context_refs):
            return True, REASON_ALLOWED
        return False, "coordination_shell_not_relevant_to_current_agent"

    if labels.intersection(COORDINATION_LABELS) or scope in COORDINATION_SCOPES:
        # Visibility is a legality contract, not a relevance scorer. Task,
        # responsibility, obligation, and shell objects are prompt-visible when
        # they are not marked private/audit-only. Relevance is enforced by the
        # subgraph extractor and packet builder.
        return True, REASON_ALLOWED

    if scope in PUBLIC_SCOPES or scope in {"public", "shared", "world"}:
        return True, REASON_ALLOWED

    if ctx.strict_graph_semantic:
        return False, "visibility_unknown_strict_graph_semantic"
    return True, REASON_ALLOWED


def is_visible_to_agent(*args: Any, **kwargs: Any) -> bool:
    """Return node visibility while supporting RC1.8 and RC1.9 call shapes.

    Supported forms:
    - is_visible_to_agent(node, agent_id, decision_context=None)
    - is_visible_to_agent(agent_id, node_id, labels, properties, decision_context=None)
    """
    if args and isinstance(args[0], str) and len(args) >= 4:
        agent_id = args[0]
        node_id = args[1]
        labels = args[2]
        properties = args[3]
        decision_context = args[4] if len(args) > 4 else kwargs.get("decision_context")
        node = {"node_id": node_id, "labels": labels, "properties": properties or {}}
        return node_visibility_reason(node, agent_id, decision_context)[0]
    if "node_id" in kwargs and "labels" in kwargs:
        agent_id = kwargs.get("agent_id") or (args[0] if args else "")
        node = {"node_id": kwargs.get("node_id"), "labels": kwargs.get("labels"), "properties": kwargs.get("properties") or {}}
        return node_visibility_reason(node, agent_id, kwargs.get("decision_context"))[0]
    node = args[0] if args else kwargs.get("node")
    agent_id = args[1] if len(args) > 1 else kwargs.get("agent_id")
    decision_context = args[2] if len(args) > 2 else kwargs.get("decision_context")
    return node_visibility_reason(node, agent_id, decision_context)[0]


def edge_visibility_reason(edge: Any, source_node: Any | None, target_node: Any | None, agent_id: str, decision_context: Any = None) -> tuple[bool, str]:
    ctx = coerce_context(decision_context, agent_id)
    props = properties_from_any(edge)
    etype = edge_type_from_any(edge)
    source, target = source_target_from_edge(edge)
    scope = get_visibility_scope([], props)
    if scope in AUDIT_ONLY_SCOPES or bool(props.get("audit_only")):
        return False, "audit_only_edge_not_prompt_visible"
    if source_node is not None:
        ok, reason = node_visibility_reason(source_node, ctx.agent_id, ctx)
        if not ok:
            return False, f"source_{reason}"
    if target_node is not None:
        ok, reason = node_visibility_reason(target_node, ctx.agent_id, ctx)
        if not ok:
            return False, f"target_{reason}"
    owner = get_edge_owner(etype, props)
    if etype in PRIVATE_EDGE_TYPES or scope in PRIVATE_SCOPES or scope == "agent_private":
        if owner == ctx.agent_id:
            return True, REASON_ALLOWED
        endpoints = {source, target}
        context_ids = ctx.current_task_ids | ctx.beneficiary_ids | ctx.responsibility_ids | ctx.coordination_ids | ctx.visible_message_ids | ctx.visible_agent_ids | ctx.related_route_ids | ctx.related_event_ids
        if endpoints.intersection(context_ids) and not owner:
            return True, REASON_ALLOWED
        if owner:
            if etype in {"BELIEVES", "DOUBTS", "AWARE_OF", "AFFECTS_BELIEF"}:
                return False, "other_agent_private_belief_edge"
            if etype in {"TRUSTS", "UPDATES_TRUST"}:
                return False, "other_agent_private_trust_edge"
            return False, "owner_mismatch_edge"
        return False, "visibility_unknown_private_edge_by_default"
    if ctx.strict_graph_semantic and source_node is None and source:
        return False, "source_metadata_missing_strict_graph_semantic"
    if ctx.strict_graph_semantic and target_node is None and target:
        return False, "target_metadata_missing_strict_graph_semantic"
    return True, REASON_ALLOWED


def is_edge_visible_to_agent(*args: Any, **kwargs: Any) -> bool:
    """Return edge visibility while supporting old and schema-level call shapes."""
    if args and isinstance(args[0], str) and len(args) >= 6:
        agent_id, edge_id, edge_type, source_id, target_id, properties = args[:6]
        decision_context = args[6] if len(args) > 6 else kwargs.get("decision_context")
        edge = {"edge_id": edge_id, "type": edge_type, "source": source_id, "target": target_id, "properties": properties or {}}
        return edge_visibility_reason(edge, None, None, agent_id, decision_context)[0]
    edge = args[0] if args else kwargs.get("edge")
    source_node = args[1] if len(args) > 1 else kwargs.get("source_node")
    target_node = args[2] if len(args) > 2 else kwargs.get("target_node")
    agent_id = args[3] if len(args) > 3 else kwargs.get("agent_id")
    decision_context = args[4] if len(args) > 4 else kwargs.get("decision_context")
    return edge_visibility_reason(edge, source_node, target_node, agent_id, decision_context)[0]


def make_visibility_context_from_task(graph: Any, agent_id: str, active_task: Any = None, extra: Mapping[str, Any] | None = None) -> DecisionVisibilityContext:
    data = dict(extra or {})
    data["agent_id"] = agent_id
    if active_task is not None:
        for src, dest in (("task_id", "task_id"), ("beneficiary_id", "beneficiary_id"), ("child_id", "child_id"), ("responsibility_id", "responsibility_id")):
            value = getattr(active_task, src, None)
            if value:
                data.setdefault(dest, value)
        for key in ("backup_candidate_ids", "fallback_candidate_ids", "responsibility_ids", "selected_route_ids"):
            value = getattr(active_task, key, None)
            if value:
                data.setdefault(key, value)
    ctx = coerce_context(data, agent_id)
    try:
        for tid in list(ctx.current_task_ids):
            for edge, neighbor in graph.neighbors(tid, direction="both"):
                if edge.type == "BENEFITS" and "Agent" in neighbor.labels:
                    ctx.beneficiary_ids.add(neighbor.id)
                    ctx.visible_agent_ids.add(neighbor.id)
                if edge.type in {"ASSIGNED_TO", "RESPONSIBLE_FOR", "BACKUP_FOR"} and "Agent" in neighbor.labels:
                    ctx.visible_agent_ids.add(neighbor.id)
                if "Responsibility" in neighbor.labels:
                    ctx.responsibility_ids.add(neighbor.id)
        for rid in list(ctx.responsibility_ids):
            for edge, neighbor in graph.neighbors(rid, direction="both"):
                if "Agent" in neighbor.labels and edge.type in {"BACKUP_FOR", "RESPONSIBLE_FOR", "ASSIGNED_TO", "BENEFITS", "RELATED_TO"}:
                    ctx.visible_agent_ids.add(neighbor.id)
                    if edge.type == "BACKUP_FOR":
                        ctx.backup_candidate_ids.add(neighbor.id)
    except Exception:
        pass
    return ctx



@dataclass
class PromptVisibilityGateResult:
    """Final prompt-view projection after all enrichment/scoring stages.

    The gate is intentionally generic: it evaluates every candidate node against
    the node policy and then evaluates every candidate edge against its own policy
    plus the final prompt-visible source/target endpoints. The original candidate
    records are retained in audit/full packet fields by callers; filtered rows
    carry stable reasons for CSV/audit exports.
    """

    visible_nodes: list[Any] = field(default_factory=list)
    visible_edges: list[Any] = field(default_factory=list)
    filtered_nodes: list[dict[str, str]] = field(default_factory=list)
    filtered_edges: list[dict[str, str]] = field(default_factory=list)

    @property
    def visible_node_ids(self) -> list[str]:
        return [node_id_from_any(node) for node in self.visible_nodes if node_id_from_any(node)]

    @property
    def visible_edge_ids(self) -> list[str]:
        return [edge_id_from_any(edge) for edge in self.visible_edges if edge_id_from_any(edge)]


def _dedupe_records(records: list[Any], id_func: Any) -> list[Any]:
    seen: set[str] = set()
    result: list[Any] = []
    for record in records:
        rid = str(id_func(record) or "")
        if not rid or rid in seen:
            continue
        seen.add(rid)
        result.append(record)
    return result


def _edge_endpoint_filter_reason(source: str, target: str, visible_node_ids: set[str]) -> str | None:
    if source and source not in visible_node_ids:
        return "source_not_prompt_visible"
    if target and target not in visible_node_ids:
        return "target_not_prompt_visible"
    if not source or not target:
        return "missing_edge_endpoint_metadata"
    return None


def gate_prompt_visible_records(
    *,
    agent_id: str,
    candidate_nodes: list[Any],
    candidate_edges: list[Any],
    decision_context: Any = None,
    node_lookup: Mapping[str, Any] | None = None,
    edge_lookup: Mapping[str, Any] | None = None,
) -> PromptVisibilityGateResult:
    """Apply the final RC2.2 prompt-visible node/edge gate.

    Rules enforced here:
    - raw agent_private DecisionEpisode records are owner-only;
    - a prompt-visible edge must be visible itself and must have prompt-visible
      source and target nodes;
    - filtered nodes/edges are returned with audit reasons and are not silently
      dropped.
    """

    ctx = coerce_context(decision_context, agent_id)
    node_lookup = dict(node_lookup or {})
    edge_lookup = dict(edge_lookup or {})
    result = PromptVisibilityGateResult()

    visible_node_metadata_by_id: dict[str, Any] = {}
    for node in _dedupe_records(list(candidate_nodes or []), node_id_from_any):
        nid = node_id_from_any(node)
        policy_node = node_lookup.get(nid, node)
        ok, reason = node_visibility_reason(policy_node, ctx.agent_id, ctx)
        if ok:
            result.visible_nodes.append(node)
            visible_node_metadata_by_id[nid] = policy_node
        else:
            result.filtered_nodes.append({"kind": "node", "node_id": nid, "reason": reason})

    visible_node_ids = set(visible_node_metadata_by_id)
    for edge in _dedupe_records(list(candidate_edges or []), edge_id_from_any):
        eid = edge_id_from_any(edge)
        policy_edge = edge_lookup.get(eid, edge)
        source, target = source_target_from_edge(policy_edge)
        if (not source or not target) and policy_edge is not edge:
            cand_source, cand_target = source_target_from_edge(edge)
            source = source or cand_source
            target = target or cand_target
        endpoint_reason = _edge_endpoint_filter_reason(source, target, visible_node_ids)
        if endpoint_reason:
            result.filtered_edges.append({"kind": "edge", "edge_id": eid, "source": source, "target": target, "reason": endpoint_reason})
            continue
        ok, reason = edge_visibility_reason(
            policy_edge,
            visible_node_metadata_by_id.get(source),
            visible_node_metadata_by_id.get(target),
            ctx.agent_id,
            ctx,
        )
        if ok:
            result.visible_edges.append(edge)
        else:
            result.filtered_edges.append({"kind": "edge", "edge_id": eid, "source": source, "target": target, "reason": reason})
    return result


def _unique_filtered_rows(rows: list[Mapping[str, Any]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str, str, str, str]] = set()
    result: list[dict[str, str]] = []
    for raw in rows:
        row = {str(k): str(v) for k, v in dict(raw or {}).items() if v is not None}
        kind = row.get("kind") or ("node" if row.get("node_id") else "edge" if row.get("edge_id") else "")
        if kind:
            row["kind"] = kind
        oid = row.get("node_id") or row.get("edge_id") or row.get("object_id") or ""
        if not oid:
            continue
        key = (kind, oid, row.get("reason", ""), row.get("source", ""), row.get("target", ""))
        if key in seen:
            continue
        seen.add(key)
        result.append(row)
    return result


def _prompt_ids_from_packet(packet: Mapping[str, Any], kind: str) -> list[str]:
    suffix = "node_ids" if kind == "node" else "edge_ids"
    key = f"prompt_visible_{suffix}"
    ids: list[str] = []
    for value in _as_list(packet.get(key)):
        if str(value or ""):
            ids.append(str(value))
    llm = packet.get("llm_prompt_packet")
    if isinstance(llm, Mapping):
        for value in _as_list(llm.get(key)):
            if str(value or ""):
                ids.append(str(value))
    return list(dict.fromkeys(ids))


def _records_by_id(records: list[Any], id_func: Any) -> dict[str, Any]:
    by_id: dict[str, Any] = {}
    for record in records or []:
        rid = str(id_func(record) or "")
        if rid and rid not in by_id:
            by_id[rid] = record
    return by_id


def _candidate_records_for_prompt_ids(prompt_ids: list[str], records: list[Any], id_func: Any, kind: str) -> tuple[list[Any], list[dict[str, str]]]:
    by_id = _records_by_id(records, id_func)
    selected: list[Any] = []
    missing: list[dict[str, str]] = []
    for oid in prompt_ids:
        if oid in by_id:
            selected.append(by_id[oid])
        else:
            missing.append({"kind": kind, f"{kind}_id": oid, "reason": f"missing_{kind}_metadata"})
    return selected, missing


def _blocked_reference_exact(value: Any, blocked_ids: set[str]) -> bool:
    if not blocked_ids:
        return False
    if isinstance(value, str):
        return value in blocked_ids
    if isinstance(value, (int, float, bool)) or value is None:
        return False
    if isinstance(value, (list, tuple, set)):
        return any(_blocked_reference_exact(v, blocked_ids) for v in value)
    return False


def _record_references_blocked(value: Any, blocked_ids: set[str]) -> bool:
    if not blocked_ids:
        return False
    if isinstance(value, Mapping):
        for key in (
            "id",
            "node_id",
            "edge_id",
            "source",
            "target",
            "source_node_id",
            "target_node_id",
            "decision_id",
            "event_id",
            "related_event_id",
        ):
            if key in value and _blocked_reference_exact(value.get(key), blocked_ids):
                return True
    elif isinstance(value, str):
        return value in blocked_ids
    return False


def scrub_prompt_payload_for_filtered_ids(value: Any, *, blocked_node_ids: set[str] | None = None, blocked_edge_ids: set[str] | None = None) -> Any:
    """Remove or redact filtered prompt-invisible IDs from an LLM prompt payload.

    The full audit DecisionPacket still retains filtered_from_prompt_* fields;
    this helper is only for prompt-view representations such as llm_prompt_packet.
    """

    blocked_ids = {str(x) for x in (blocked_node_ids or set()) if str(x)} | {str(x) for x in (blocked_edge_ids or set()) if str(x)}
    if not blocked_ids:
        return value
    if isinstance(value, Mapping):
        if _record_references_blocked(value, blocked_ids):
            return None
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            scrubbed = scrub_prompt_payload_for_filtered_ids(item, blocked_node_ids=blocked_node_ids, blocked_edge_ids=blocked_edge_ids)
            if scrubbed is not None:
                cleaned[key] = scrubbed
        return cleaned
    if isinstance(value, list):
        cleaned_list = []
        for item in value:
            scrubbed = scrub_prompt_payload_for_filtered_ids(item, blocked_node_ids=blocked_node_ids, blocked_edge_ids=blocked_edge_ids)
            if scrubbed is not None:
                cleaned_list.append(scrubbed)
        return cleaned_list
    if isinstance(value, tuple):
        return tuple(x for x in (scrub_prompt_payload_for_filtered_ids(item, blocked_node_ids=blocked_node_ids, blocked_edge_ids=blocked_edge_ids) for item in value) if x is not None)
    if isinstance(value, str):
        text = value
        for token in sorted(blocked_ids, key=len, reverse=True):
            text = text.replace(token, "[filtered_prompt_invisible]")
        return text
    return value


def _fact_allowed_for_prompt(fact: Mapping[str, Any], visible_node_ids: set[str], visible_edge_ids: set[str]) -> bool:
    kind = str(fact.get("kind") or "").lower()
    fid = str(fact.get("id") or fact.get("node_id") or fact.get("edge_id") or "")
    if kind == "node" or fact.get("node_id"):
        return bool(fid and fid in visible_node_ids)
    if kind == "edge" or fact.get("edge_id") or fact.get("source") or fact.get("target"):
        source = str(fact.get("source") or "")
        target = str(fact.get("target") or "")
        return bool(fid and fid in visible_edge_ids and (not source or source in visible_node_ids) and (not target or target in visible_node_ids))
    for key in ("id", "decision_id", "event_id", "related_event_id"):
        if str(fact.get(key) or "") and str(fact.get(key)) not in visible_node_ids and str(fact.get(key)) not in visible_edge_ids:
            return False
    return True


def _update_prompt_manifest_counts(container: dict[str, Any], visible_node_ids: list[str], visible_edge_ids: list[str], filtered_node_ids: list[str], filtered_edge_ids: list[str]) -> None:
    manifest = container.get("visibility_projection_manifest")
    if not isinstance(manifest, dict):
        return
    manifest["visibility_policy_version"] = VISIBILITY_POLICY_VERSION
    manifest["prompt_visible_node_count"] = len(visible_node_ids)
    manifest["prompt_visible_edge_count"] = len(visible_edge_ids)
    manifest["filtered_from_prompt_node_count"] = len(filtered_node_ids)
    manifest["filtered_from_prompt_edge_count"] = len(filtered_edge_ids)
    manifest["strict_graph_semantic_contract"] = True


def apply_final_prompt_visibility_gate_to_packet_dict(
    packet: dict[str, Any],
    *,
    agent_id: str | None = None,
    candidate_nodes: list[Any] | None = None,
    candidate_edges: list[Any] | None = None,
    decision_context: Any = None,
) -> dict[str, Any]:
    """Mutate and return a DecisionPacket dict with the final prompt gate applied.

    This function is used by tests/repair tooling and mirrors the production gate:
    it never adds new prompt-visible IDs, it only removes non-visible candidates,
    records filtered reasons in the audit packet, and keeps packet-level IDs,
    llm_prompt_packet IDs, and prompt-visible export inputs aligned.
    """

    aid = _normalize_agent_id(agent_id or packet.get("agent_id") or "")
    ctx = coerce_context(decision_context or packet.get("visibility_projection_manifest") or {}, aid)
    original_node_ids = _prompt_ids_from_packet(packet, "node")
    original_edge_ids = _prompt_ids_from_packet(packet, "edge")
    ranked_nodes = list(candidate_nodes if candidate_nodes is not None else packet.get("ranked_nodes") or [])
    ranked_edges = list(candidate_edges if candidate_edges is not None else packet.get("ranked_edges") or [])
    node_candidates, missing_node_rows = _candidate_records_for_prompt_ids(original_node_ids, ranked_nodes, node_id_from_any, "node")
    edge_candidates, missing_edge_rows = _candidate_records_for_prompt_ids(original_edge_ids, ranked_edges, edge_id_from_any, "edge")
    gate = gate_prompt_visible_records(
        agent_id=aid,
        candidate_nodes=node_candidates,
        candidate_edges=edge_candidates,
        decision_context=ctx,
    )
    visible_node_ids = gate.visible_node_ids
    visible_edge_ids = gate.visible_edge_ids
    blocked_node_ids = set(original_node_ids) - set(visible_node_ids)
    blocked_edge_ids = set(original_edge_ids) - set(visible_edge_ids)

    existing_reasons = list(packet.get("filtered_from_prompt_reasons") or [])
    all_filtered_rows = _unique_filtered_rows([*existing_reasons, *missing_node_rows, *missing_edge_rows, *gate.filtered_nodes, *gate.filtered_edges])
    filtered_node_ids = list(dict.fromkeys([str(row.get("node_id")) for row in all_filtered_rows if row.get("node_id")]))
    filtered_edge_ids = list(dict.fromkeys([str(row.get("edge_id")) for row in all_filtered_rows if row.get("edge_id")]))

    visible_node_set = set(visible_node_ids)
    visible_edge_set = set(visible_edge_ids)
    packet["prompt_visible_node_ids"] = visible_node_ids
    packet["prompt_visible_edge_ids"] = visible_edge_ids
    packet["filtered_from_prompt_node_ids"] = filtered_node_ids
    packet["filtered_from_prompt_edge_ids"] = filtered_edge_ids
    packet["filtered_from_prompt_reasons"] = all_filtered_rows
    for key in ("top_facts", "evidence_facts"):
        facts = [fact for fact in list(packet.get(key) or []) if isinstance(fact, Mapping) and _fact_allowed_for_prompt(fact, visible_node_set, visible_edge_set)]
        packet[key] = facts

    _update_prompt_manifest_counts(packet, visible_node_ids, visible_edge_ids, filtered_node_ids, filtered_edge_ids)
    llm = packet.get("llm_prompt_packet")
    if not isinstance(llm, dict):
        llm = {}
    llm["prompt_visible_node_ids"] = visible_node_ids
    llm["prompt_visible_edge_ids"] = visible_edge_ids
    llm["visible_top_facts"] = [fact for fact in list(llm.get("visible_top_facts") or packet.get("top_facts") or []) if isinstance(fact, Mapping) and _fact_allowed_for_prompt(fact, visible_node_set, visible_edge_set)]
    llm["visible_evidence_facts"] = [fact for fact in list(llm.get("visible_evidence_facts") or packet.get("evidence_facts") or []) if isinstance(fact, Mapping) and _fact_allowed_for_prompt(fact, visible_node_set, visible_edge_set)]
    llm["filtered_from_prompt_counts"] = {"nodes": len(filtered_node_ids), "edges": len(filtered_edge_ids)}
    reason_counts: dict[str, int] = {}
    for row in all_filtered_rows:
        reason = str(row.get("reason") or "")
        if reason:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    llm["filtered_from_prompt_reason_counts"] = dict(sorted(reason_counts.items()))
    _update_prompt_manifest_counts(llm, visible_node_ids, visible_edge_ids, filtered_node_ids, filtered_edge_ids)
    packet["llm_prompt_packet"] = llm
    ensure_prompt_visible_metadata_complete(packet, agent_id=aid, decision_context=ctx)
    llm = scrub_prompt_payload_for_filtered_ids(packet.get("llm_prompt_packet") or {}, blocked_node_ids=blocked_node_ids, blocked_edge_ids=blocked_edge_ids) or {}
    packet["llm_prompt_packet"] = llm
    return packet

def sanitize_records_for_agent(records: Mapping[str, Any], agent_id: str, decision_context: Any = None) -> tuple[dict[str, Any], dict[str, list[dict[str, str]]]]:
    gate = gate_prompt_visible_records(
        agent_id=agent_id,
        candidate_nodes=list(records.get("nodes") or []),
        candidate_edges=[*list(records.get("edges") or []), *list(records.get("relationships") or [])],
        decision_context=decision_context,
    )
    return {"nodes": gate.visible_nodes, "edges": gate.visible_edges}, {"nodes": gate.filtered_nodes, "edges": gate.filtered_edges}


def derive_visible_node_ids(agent_id: str, nodes: list[Any], decision_context: Any = None) -> tuple[list[str], list[dict[str, str]]]:
    ctx = coerce_context(decision_context, agent_id)
    visible: list[str] = []
    filtered: list[dict[str, str]] = []
    for node in nodes:
        nid = node_id_from_any(node)
        ok, reason = node_visibility_reason(node, ctx.agent_id, ctx)
        if ok:
            visible.append(nid)
        else:
            filtered.append({"kind": "node", "node_id": nid, "reason": reason})
    return visible, filtered


def derive_visible_edge_ids(agent_id: str, edges: list[Any], node_by_id: Mapping[str, Any], decision_context: Any = None) -> tuple[list[str], list[dict[str, str]]]:
    ctx = coerce_context(decision_context, agent_id)
    visible: list[str] = []
    filtered: list[dict[str, str]] = []
    for edge in edges:
        eid = edge_id_from_any(edge)
        source, target = source_target_from_edge(edge)
        source_node = node_by_id.get(source)
        target_node = node_by_id.get(target)
        ok, reason = edge_visibility_reason(edge, source_node, target_node, ctx.agent_id, ctx)
        if ok:
            visible.append(eid)
        else:
            filtered.append({"kind": "edge", "edge_id": eid, "reason": reason})
    return visible, filtered
