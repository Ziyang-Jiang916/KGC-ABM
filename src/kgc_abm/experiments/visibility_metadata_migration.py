from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from kgc_abm.graph.visibility import (
    COORDINATION_LABELS,
    MESSAGE_LABELS,
    PRIVATE_EDGE_TYPES,
    PRIVATE_LABELS,
    SHELL_LABELS,
    VISIBILITY_POLICY_VERSION,
    WORLD_LABELS,
    edge_type_from_any,
    get_node_owner,
    get_visibility_scope,
    labels_from_any,
    make_visibility_metadata,
    node_id_from_any,
    properties_from_any,
    source_target_from_edge,
)
from kgc_abm.utils import ensure_dir

SAFE_PUBLIC_LABELS = set(WORLD_LABELS) | {"Route", "Place", "Facility", "RoadSegment", "CommunicationChannel"}
SENSITIVE_ID_RE = re.compile(r"^(habit|route_exp|task_pattern|route_reliability|trust_pattern|reflection|route_pref(?:erence)?|plan(?:_snapshot)?)_agent_", re.I)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, set)):
        return list(value)
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
            try:
                loaded = json.loads(s)
                if isinstance(loaded, list):
                    return loaded
                if isinstance(loaded, dict):
                    return list(loaded.values())
            except Exception:
                pass
        return [p.strip() for p in re.split(r"[,;|\s]+", s) if p.strip()]
    return [value]


def _normalize_agent(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    if text.startswith("agent_"):
        return text
    if re.fullmatch(r"[a-z][a-z0-9_]*", text):
        return f"agent_{text}"
    return text


def _participants_from_props(props: Mapping[str, Any]) -> list[str]:
    values: list[str] = []
    for key in (
        "participants",
        "participant_ids",
        "allowed_agent_ids",
        "sender_agent_id",
        "recipient_agent_id",
        "recipient_ids",
        "delivered_to",
        "read_by",
        "source_agent_id",
        "target_agent_id",
        "requester_id",
        "assigned_to",
        "assigned_by",
        "assigned_agent_id",
        "committed_agent_id",
        "backup_agent_id",
        "fallback_agent_id",
        "beneficiary_id",
        "child_id",
    ):
        for value in _as_list(props.get(key)):
            text = _normalize_agent(value)
            if text.startswith("agent_"):
                values.append(text)
    return sorted(dict.fromkeys(values))


def _iter_graph_lists(payload: dict[str, Any]) -> tuple[list[Any], list[Any], str]:
    graph = payload.get("graph") if isinstance(payload.get("graph"), dict) else payload
    nodes = graph.get("nodes") if isinstance(graph, dict) else []
    edges = graph.get("edges") if isinstance(graph, dict) else []
    shape = "simulation_graph" if graph is not payload else "root_graph"
    if isinstance(nodes, dict):
        node_list = []
        for node_id, node in nodes.items():
            item = dict(node) if isinstance(node, dict) else {"properties": {}}
            item.setdefault("id", node_id)
            node_list.append(item)
    elif isinstance(nodes, list):
        node_list = nodes
    else:
        node_list = []
    if isinstance(edges, dict):
        edge_list = []
        for edge_id, edge in edges.items():
            item = dict(edge) if isinstance(edge, dict) else {"properties": {}}
            item.setdefault("id", edge_id)
            edge_list.append(item)
    elif isinstance(edges, list):
        edge_list = edges
    else:
        edge_list = []
    return node_list, edge_list, shape


def _set_graph_lists(payload: dict[str, Any], nodes: list[Any], edges: list[Any], shape: str) -> dict[str, Any]:
    if shape == "simulation_graph" and isinstance(payload.get("graph"), dict):
        payload["graph"]["nodes"] = nodes
        payload["graph"]["edges"] = edges
    else:
        payload["nodes"] = nodes
        payload["edges"] = edges
    return payload


def _ensure_props(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, dict):
        return {}
    props = obj.get("properties")
    if isinstance(props, dict):
        return props
    props = {}
    obj["properties"] = props
    return props


def _node_labels(obj: Any) -> set[str]:
    labels = labels_from_any(obj)
    if labels:
        return labels
    nid = node_id_from_any(obj)
    low = nid.lower()
    if low.startswith("task_assignment_"):
        return {"TaskAssignment"}
    if low.startswith("plan_commitment_"):
        return {"PlanCommitment"}
    if low.startswith(("coordination_plan_shell_", "coord_shell_", "coordination_shell_")):
        return {"CoordinationPlanShell"}
    if low.startswith("habit_"):
        return {"Habit"}
    if low.startswith("route_exp_"):
        return {"RouteExperience"}
    if low.startswith("task_pattern_"):
        return {"TaskPattern"}
    if low.startswith(("route_pref_", "route_preference_")):
        return {"RoutePreference"}
    if low.startswith("plan") and "agent_" in low:
        return {"PlanSnapshot"}
    if low.startswith("agent_"):
        return {"Agent"}
    if low.startswith("dm_"):
        return {"DirectMessage"}
    if low.startswith("task_"):
        return {"Task"}
    if low.startswith(("resp_", "responsibility_")):
        return {"Responsibility"}
    if low.startswith(("route_", "ave_", "connector_", "st_")):
        return {"Route"}
    return set()


def _apply_node_metadata(node: dict[str, Any], counters: Counter, unresolved: list[dict[str, Any]]) -> dict[str, Any]:
    nid = node_id_from_any(node)
    labels = _node_labels(node)
    if labels and not labels_from_any(node):
        node["labels"] = sorted(labels)
    props = _ensure_props(node)
    owner = get_node_owner(nid, labels, props)
    participants = _participants_from_props(props)
    existing_scope = get_visibility_scope(labels, props)
    was_missing = not props.get("visibility_scope") and not props.get("visibility_reason")

    if labels.intersection(SHELL_LABELS):
        allowed = participants or _participants_from_props({**props, "task_id": props.get("task_id")})
        props.update(make_visibility_metadata(scope="coordination_visible", owner_agent_id=owner or props.get("requester_id"), allowed_agent_ids=allowed, participants=allowed, visibility_reason="RC2.0 migrated shared coordination shell", audit_only=False, prompt_visible=True))
        counters["coordination_shell_count"] += 1
    elif labels.intersection(MESSAGE_LABELS) or nid.lower().startswith("dm_"):
        participants = participants
        if participants:
            props.update(make_visibility_metadata(scope="participant_private", owner_agent_id=owner or props.get("sender_agent_id"), allowed_agent_ids=participants, participants=participants, visibility_reason="RC2.0 migrated private message visible to participants", audit_only=False, prompt_visible=True))
            counters["participant_private_count"] += 1
        else:
            props.update(make_visibility_metadata(scope="audit_only", owner_agent_id=owner or props.get("sender_agent_id"), visibility_reason="RC2.0 migration blocked message without participants", audit_only=True, prompt_visible=False))
            unresolved.append({"object_kind": "node", "object_id": nid, "reason": "message_missing_participants"})
            counters["audit_only_default_count"] += 1
    elif labels.intersection(PRIVATE_LABELS) or SENSITIVE_ID_RE.search(nid):
        if owner:
            props.update(make_visibility_metadata(scope="agent_private", owner_agent_id=owner, visibility_reason="RC2.0 migrated private-by-owner cognition", private_by_owner=True, audit_only=False, prompt_visible=True))
            if "PlanSnapshot" in labels or nid.lower().startswith(("plan_agent_", "plan_snapshot_agent_", "plan_")):
                props["prompt_visible_to_owner"] = True
                props["prompt_visible_to_other_agent"] = False
            counters["private_owner_inferred_count"] += 1
        else:
            props.update(make_visibility_metadata(scope="audit_only", visibility_reason="RC2.0 migration blocked sensitive object with no inferable owner", audit_only=True, prompt_visible=False))
            unresolved.append({"object_kind": "node", "object_id": nid, "reason": "missing_owner_sensitive_object"})
            counters["audit_only_default_count"] += 1
            counters["unresolved_sensitive_count"] += 1
    elif labels.intersection(COORDINATION_LABELS):
        allowed = participants
        props.update(make_visibility_metadata(scope="coordination_visible", owner_agent_id=owner or props.get("requester_id"), allowed_agent_ids=allowed, participants=allowed, visibility_reason="RC2.0 migrated coordination object", audit_only=False, prompt_visible=True))
        counters["coordination_visible_count"] += 1
    elif labels.intersection(SAFE_PUBLIC_LABELS):
        props.update(make_visibility_metadata(scope="world", owner_agent_id=owner or None, visibility_reason="RC2.0 migrated safe world/public object", audit_only=False, prompt_visible=True))
        counters["public_inferred_count"] += 1
    else:
        props.update(make_visibility_metadata(scope="audit_only", owner_agent_id=owner or None, visibility_reason="RC2.0 migration conservative default for unknown object", audit_only=True, prompt_visible=False))
        unresolved.append({"object_kind": "node", "object_id": nid, "reason": f"unknown_object_not_prompt_visible:{','.join(sorted(labels)) or 'unlabeled'}"})
        counters["audit_only_default_count"] += 1
        counters["unknown_object_count"] += 1

    if was_missing or existing_scope == "unknown":
        counters["migrated_node_count"] += 1
    props["visibility_policy_version"] = VISIBILITY_POLICY_VERSION
    return node


def _node_scope_by_id(nodes: Iterable[dict[str, Any]]) -> dict[str, str]:
    return {node_id_from_any(n): get_visibility_scope(_node_labels(n), properties_from_any(n)) for n in nodes if node_id_from_any(n)}


def _node_owner_by_id(nodes: Iterable[dict[str, Any]]) -> dict[str, str]:
    return {node_id_from_any(n): get_node_owner(node_id_from_any(n), _node_labels(n), properties_from_any(n)) or "" for n in nodes if node_id_from_any(n)}


def _apply_edge_metadata(edge: dict[str, Any], node_scopes: dict[str, str], node_owners: dict[str, str], counters: Counter, unresolved: list[dict[str, Any]]) -> dict[str, Any]:
    props = _ensure_props(edge)
    eid = str(edge.get("id") or edge.get("edge_id") or "")
    etype = edge_type_from_any(edge)
    source, target = source_target_from_edge(edge)
    owner = str(props.get("owner_agent_id") or props.get("agent_id") or node_owners.get(source) or node_owners.get(target) or "")
    participants = _participants_from_props(props)
    for endpoint in (source, target):
        if endpoint.startswith("agent_"):
            participants.append(endpoint)
    participants = sorted(dict.fromkeys(_normalize_agent(p) for p in participants if p))
    old_missing = not props.get("visibility_scope") and not props.get("visibility_reason")

    endpoint_scopes = {node_scopes.get(source, "unknown"), node_scopes.get(target, "unknown")}
    if etype in PRIVATE_EDGE_TYPES or endpoint_scopes.intersection({"agent_private", "owner_private", "private", "belief"}):
        if owner:
            props.update(make_visibility_metadata(scope="agent_private", owner_agent_id=owner, visibility_reason="RC2.0 migrated private edge owned by agent", private_by_owner=True, audit_only=False, prompt_visible=True))
            counters["private_edge_owner_inferred_count"] += 1
        else:
            props.update(make_visibility_metadata(scope="audit_only", visibility_reason="RC2.0 migration blocked private/sensitive edge with no owner", audit_only=True, prompt_visible=False))
            unresolved.append({"object_kind": "edge", "object_id": eid, "reason": "missing_owner_sensitive_edge"})
            counters["audit_only_default_count"] += 1
            counters["unresolved_sensitive_count"] += 1
    elif endpoint_scopes.intersection({"coordination_visible", "participant_private"}) or etype in {"ASSIGNED_TO", "REQUESTED_BY", "COMMITS_TO", "HAS_COMMITMENT", "REFERENCES_TASK", "REFERENCES_MESSAGE", "DERIVED_FROM_COORDINATION", "TARGETS", "TRIGGERS_COORDINATION", "BENEFITS"}:
        props.update(make_visibility_metadata(scope="coordination_visible", owner_agent_id=owner or None, allowed_agent_ids=participants, participants=participants, visibility_reason="RC2.0 migrated coordination/shared edge", audit_only=False, prompt_visible=True))
        counters["coordination_edge_count"] += 1
    else:
        props.update(make_visibility_metadata(scope="world", owner_agent_id=owner or None, visibility_reason="RC2.0 migrated world/public edge", audit_only=False, prompt_visible=True))
        counters["public_edge_inferred_count"] += 1
    if old_missing:
        counters["migrated_edge_count"] += 1
    props["visibility_policy_version"] = VISIBILITY_POLICY_VERSION
    return edge


def _write_csv(path: Path, fieldnames: list[str], rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def migrate_visibility_metadata(checkpoint: str | Path, out: str | Path, report: str | Path) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint)
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a JSON object")
    nodes, edges, shape = _iter_graph_lists(payload)
    counters: Counter = Counter()
    unresolved: list[dict[str, Any]] = []
    migrated_nodes = [_apply_node_metadata(dict(n), counters, unresolved) if isinstance(n, dict) else n for n in nodes]
    node_scopes = _node_scope_by_id([n for n in migrated_nodes if isinstance(n, dict)])
    node_owners = _node_owner_by_id([n for n in migrated_nodes if isinstance(n, dict)])
    migrated_edges = [_apply_edge_metadata(dict(e), node_scopes, node_owners, counters, unresolved) if isinstance(e, dict) else e for e in edges]
    migrated_payload = _set_graph_lists(dict(payload), migrated_nodes, migrated_edges, shape)
    out_path = Path(out)
    if out_path.parent:
        ensure_dir(out_path.parent)
    out_path.write_text(json.dumps(migrated_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    report_dir = ensure_dir(Path(report))
    node_rows = []
    for node in migrated_nodes:
        if not isinstance(node, dict):
            continue
        props = properties_from_any(node)
        nid = node_id_from_any(node)
        node_rows.append({
            "node_id": nid,
            "labels": ";".join(sorted(_node_labels(node))),
            "owner_agent_id": props.get("owner_agent_id", ""),
            "visibility_scope": props.get("visibility_scope", ""),
            "prompt_visible": props.get("prompt_visible", ""),
            "audit_only": props.get("audit_only", ""),
            "visibility_reason": props.get("visibility_reason", ""),
        })
    edge_rows = []
    for edge in migrated_edges:
        if not isinstance(edge, dict):
            continue
        props = properties_from_any(edge)
        source, target = source_target_from_edge(edge)
        edge_rows.append({
            "edge_id": edge.get("id") or edge.get("edge_id") or "",
            "source": source,
            "target": target,
            "edge_type": edge_type_from_any(edge),
            "owner_agent_id": props.get("owner_agent_id", ""),
            "visibility_scope": props.get("visibility_scope", ""),
            "prompt_visible": props.get("prompt_visible", ""),
            "audit_only": props.get("audit_only", ""),
            "visibility_reason": props.get("visibility_reason", ""),
        })
    _write_csv(report_dir / "visibility_metadata_migration_nodes.csv", ["node_id", "labels", "owner_agent_id", "visibility_scope", "prompt_visible", "audit_only", "visibility_reason"], node_rows)
    _write_csv(report_dir / "visibility_metadata_migration_edges.csv", ["edge_id", "source", "target", "edge_type", "owner_agent_id", "visibility_scope", "prompt_visible", "audit_only", "visibility_reason"], edge_rows)
    _write_csv(report_dir / "visibility_metadata_unresolved.csv", ["object_kind", "object_id", "reason"], unresolved)
    summary = {
        "passed": int(counters.get("unresolved_sensitive_count", 0)) == 0,
        "visibility_policy_version": VISIBILITY_POLICY_VERSION,
        "checkpoint": str(checkpoint_path),
        "out": str(out_path),
        "report_dir": str(report_dir),
        "node_count": len(migrated_nodes),
        "edge_count": len(migrated_edges),
        "migrated_node_count": int(counters.get("migrated_node_count", 0)),
        "migrated_edge_count": int(counters.get("migrated_edge_count", 0)),
        "public_inferred_count": int(counters.get("public_inferred_count", 0)),
        "private_owner_inferred_count": int(counters.get("private_owner_inferred_count", 0)),
        "audit_only_default_count": int(counters.get("audit_only_default_count", 0)),
        "unresolved_sensitive_count": int(counters.get("unresolved_sensitive_count", 0)),
        "blocking_issue_count": int(counters.get("unresolved_sensitive_count", 0)),
        "unknown_object_count": int(counters.get("unknown_object_count", 0)),
        "unresolved_count": len(unresolved),
    }
    (report_dir / "visibility_metadata_migration_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
