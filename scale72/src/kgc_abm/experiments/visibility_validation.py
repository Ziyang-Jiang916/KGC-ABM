from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from kgc_abm.graph.visibility import (
    VISIBILITY_POLICY_VERSION,
    complete_edge_visibility_metadata,
    complete_node_visibility_metadata,
    coerce_context,
    edge_id_from_any,
    edge_visibility_reason,
    edge_type_from_any,
    get_node_owner,
    get_visibility_scope,
    is_private_pattern_node,
    labels_from_any,
    metadata_completeness_issues,
    node_id_from_any,
    node_visibility_reason,
    properties_from_any,
    source_target_from_edge,
)
from kgc_abm.utils import ensure_dir

PRIVATE_TOKEN_RE = re.compile(
    r"\b((?:habit|route_exp|task_pattern|route_reliability|trust_pattern|reflection|route_pref(?:erence)?|plan_snapshot|plan)_agent_[a-z0-9]+[a-z0-9_\-]*)\b",
    re.I,
)
FORBIDDEN_PROMPT_FIELDS = {
    "ranked_nodes",
    "ranked_edges",
    "selected_node_ids",
    "selected_edge_ids",
    "full_evidence_node_ids",
    "full_evidence_edge_ids",
}
DM_RE = re.compile(r"\b(dm_[a-f0-9]{6,}|dm_[a-z0-9_\-]+)\b", re.I)
PRIVATE_REASON_RE = re.compile(r"private|owner_mismatch|visibility_unknown|missing_owner", re.I)
MESSAGE_REASON_RE = re.compile(r"private_message", re.I)
AUDIT_ONLY_REASON_RE = re.compile(r"audit_only", re.I)


def _read_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any], str]]:
    if not path.exists():
        return []
    rows: list[tuple[int, dict[str, Any], str]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for lineno, line in enumerate(handle, 1):
            text = line.rstrip("\n")
            if not text:
                continue
            try:
                payload = json.loads(text)
            except Exception:
                payload = {}
            rows.append((lineno, payload, text))
    return rows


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
        return [p.strip() for p in re.split(r"[,;|]", s) if p.strip()]
    return [value]


def _safe_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except Exception:
        return str(value)


def _lower_labels(labels: Any) -> set[str]:
    if isinstance(labels, str):
        parts = re.split(r"[,;|]", labels)
    elif isinstance(labels, (list, tuple, set)):
        parts = list(labels)
    else:
        parts = []
    return {str(p).strip().lower() for p in parts if str(p).strip()}


def _owner_from_token(token: str) -> str:
    return get_node_owner(token, [], {}) or ""


def _classify_token(token: str) -> str:
    t = token.lower()
    if t.startswith("habit_"):
        return "other_agent_private_habit_in_prompt"
    if t.startswith("route_exp_"):
        return "other_agent_private_route_experience_in_prompt"
    if t.startswith("task_pattern_"):
        return "other_agent_private_task_pattern_in_prompt"
    if t.startswith(("route_reliability_", "trust_pattern_", "reflection_", "route_pref", "plan_", "plan_snapshot_")):
        return "other_agent_private_belief_in_prompt"
    return "prompt_violation_count"


def _participant_map_from_communication(run_dir: Path) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = defaultdict(set)
    for rel in ["traces/communication_trace.csv", "communication_trace.csv"]:
        p = run_dir / rel
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8-sig", errors="ignore", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                mid = str(row.get("message_id") or row.get("id") or row.get("node_id") or "")
                if not mid:
                    continue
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
                    "recipient_ids",
                ):
                    value = row.get(key)
                    if not value:
                        continue
                    for part in re.split(r"[,;|\s]+", str(value)):
                        if part.startswith("agent_"):
                            mapping[mid].add(part)
    return mapping


def _prompt_text(payload: dict[str, Any], raw: str) -> str:
    parts = []
    for key in ("user_prompt", "messages", "decision_packet", "raw_request"):
        if key in payload:
            try:
                parts.append(json.dumps(payload[key], ensure_ascii=False))
            except Exception:
                parts.append(str(payload[key]))
    if parts:
        return "\n".join(parts)
    return raw


def _agent_id(payload: dict[str, Any], text: str) -> str:
    for key in ("agent_id",):
        if payload.get(key):
            return str(payload.get(key))
    dp = payload.get("decision_packet")
    if isinstance(dp, dict) and dp.get("agent_id"):
        return str(dp.get("agent_id"))
    m = re.search(r'"agent_id"\s*:\s*"(agent_[a-z0-9_]+)"', text)
    return m.group(1) if m else ""


def _scan_prompts(run_dir: Path) -> tuple[list[dict[str, Any]], Counter, list[dict[str, Any]]]:
    violations: list[dict[str, Any]] = []
    counters: Counter = Counter()
    allowed_coordination: list[dict[str, Any]] = []
    msg_participants = _participant_map_from_communication(run_dir)
    prompt_path = run_dir / "traces" / "llm_prompt_records.jsonl"
    for lineno, payload, raw in _read_jsonl(prompt_path):
        text = _prompt_text(payload, raw)
        agent_id = _agent_id(payload, text)
        for field in FORBIDDEN_PROMPT_FIELDS:
            if re.search(rf'"{re.escape(field)}"\s*:', text):
                violations.append({"source": "llm_prompt_records", "line_no": lineno, "agent_id": agent_id, "violation_type": "forbidden_prompt_field", "object_id": field, "owner_agent_id": "", "reason": f"forbidden LLM prompt field {field}"})
                counters["prompt_violation_count"] += 1
        seen_tokens: set[str] = set()
        for match in PRIVATE_TOKEN_RE.finditer(text):
            token = match.group(1)
            if token in seen_tokens:
                continue
            seen_tokens.add(token)
            owner = _owner_from_token(token)
            if owner and agent_id and owner == agent_id:
                continue
            vtype = _classify_token(token)
            violations.append({"source": "llm_prompt_records", "line_no": lineno, "agent_id": agent_id, "violation_type": vtype, "object_id": token, "owner_agent_id": owner, "reason": "other-agent private pattern token in LLM-visible prompt/log payload"})
            counters[vtype] += 1
            counters["prompt_violation_count"] += 1
        for dm in sorted(set(m.group(1) for m in DM_RE.finditer(text))):
            participants = msg_participants.get(dm, set())
            if participants and agent_id and agent_id in participants:
                allowed_coordination.append({"message_id": dm, "agent_id": agent_id, "participants": ";".join(sorted(participants)), "reason": "private message involving current agent"})
            elif participants and agent_id and agent_id not in participants:
                violations.append({"source": "llm_prompt_records", "line_no": lineno, "agent_id": agent_id, "violation_type": "private_message_leak", "object_id": dm, "owner_agent_id": "", "reason": "private message not involving current agent"})
                counters["private_message_leak_count"] += 1
                counters["prompt_violation_count"] += 1
    return violations, counters, allowed_coordination


def _scan_decision_packets(run_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    pdir = run_dir / "decision_packets"
    if not pdir.exists():
        return rows
    for path in sorted(pdir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for key in ("filtered_from_prompt_reasons",):
            for row in data.get(key) or []:
                if isinstance(row, dict):
                    rows.append({"packet_id": data.get("packet_id") or path.stem, "agent_id": data.get("agent_id", ""), "kind": row.get("kind", ""), "object_id": row.get("node_id") or row.get("edge_id") or "", "reason": row.get("reason", "")})
        prompt_packet = data.get("llm_prompt_packet") or {}
        if isinstance(prompt_packet, dict):
            for nid in prompt_packet.get("filtered_from_prompt_node_ids") or []:
                rows.append({"packet_id": data.get("packet_id") or path.stem, "agent_id": data.get("agent_id", ""), "kind": "node", "object_id": nid, "reason": "filtered_from_prompt_node_ids"})
            for eid in prompt_packet.get("filtered_from_prompt_edge_ids") or []:
                rows.append({"packet_id": data.get("packet_id") or path.stem, "agent_id": data.get("agent_id", ""), "kind": "edge", "object_id": eid, "reason": "filtered_from_prompt_edge_ids"})
    return rows


def _scan_activated_subgraphs(run_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base = run_dir / "activated_subgraphs"
    if not base.exists():
        return rows
    for nodes_path in base.glob("*/nodes.csv"):
        folder = nodes_path.parent.name
        try:
            with nodes_path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    node_id = row.get("id:ID") or row.get("node_id") or row.get("id") or ""
                    labels = row.get("labels") or row.get("primary_label") or ""
                    if is_private_pattern_node(labels, node_id, row):
                        owner = get_node_owner(node_id, labels, row) or ""
                        rows.append({"subgraph_folder": folder, "node_id": node_id, "primary_label": row.get("primary_label", labels), "owner_agent_id": owner, "reason": "private_pattern_present_in_activated_subgraph"})
        except Exception:
            continue
    return rows


# ---------------------------------------------------------------------------
# Strict graph-semantic metadata extraction
# ---------------------------------------------------------------------------

def _load_decision_packets(run_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    packets: list[tuple[Path, dict[str, Any]]] = []
    pdir = run_dir / "decision_packets"
    if not pdir.exists():
        return packets
    for path in sorted(pdir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                packets.append((path, data))
        except Exception:
            continue
    return packets


def _labels_list(value: Any) -> list[str]:
    return sorted(labels_from_any({"labels": value}))


def _node_from_ranked(item: Mapping[str, Any], source: str) -> dict[str, Any]:
    props = dict(item.get("properties") or {})
    for key in (
        "name",
        "score",
        "inclusion_reason",
        "visibility_scope",
        "visibility_reason",
        "visibility_policy_version",
        "metadata_source",
        "owner_agent_id",
        "agent_id",
        "private_by_owner",
        "allowed_agent_ids",
        "participants",
        "participant_ids",
        "participant_agent_ids",
    ):
        if key in item and key not in props:
            props[key] = item.get(key)
    labels = item.get("labels") or item.get("primary_label") or []
    return {
        "node_id": str(item.get("node_id") or item.get("id") or ""),
        "labels": _labels_list(labels),
        "properties": props,
        "metadata_source": str(props.get("metadata_source") or source),
    }


def _edge_from_ranked(item: Mapping[str, Any], source: str) -> dict[str, Any]:
    props = dict(item.get("properties") or {})
    pj = item.get("properties_json")
    if isinstance(pj, str) and pj.strip():
        try:
            loaded = json.loads(pj)
        except Exception:
            loaded = None
        if isinstance(loaded, Mapping):
            for key, value in loaded.items():
                props.setdefault(key, value)
    for key in (
        "visibility_scope",
        "visibility_reason",
        "visibility_policy_version",
        "metadata_source",
        "owner_agent_id",
        "agent_id",
        "private_by_owner",
        "allowed_agent_ids",
        "participants",
        "participant_ids",
        "participant_agent_ids",
    ):
        if key in item and key not in props:
            props[key] = item.get(key)
    return {
        "edge_id": str(item.get("edge_id") or item.get("id") or item.get("object_id") or props.get("edge_id") or props.get("id") or ""),
        "type": str(item.get("edge_type") or item.get("type") or item.get(":TYPE") or item.get("relation") or props.get("edge_type") or props.get("type") or props.get(":TYPE") or props.get("relation") or ""),
        "source": str(item.get("source") or item.get("source_id") or item.get("source_node_id") or item.get(":START_ID") or props.get("source") or props.get("source_id") or props.get("source_node_id") or props.get(":START_ID") or ""),
        "target": str(item.get("target") or item.get("target_id") or item.get("target_node_id") or item.get(":END_ID") or props.get("target") or props.get("target_id") or props.get("target_node_id") or props.get(":END_ID") or ""),
        "properties": props,
        "metadata_source": str(props.get("metadata_source") or source),
    }


def _metadata_quality(record: Mapping[str, Any], kind: str) -> tuple[int, int, int]:
    """Score persisted metadata records so complete packet/prompt records beat stale ranked rows."""

    props = properties_from_any(record)
    required_present = sum(
        1
        for key in ("visibility_scope", "visibility_reason", "visibility_policy_version", "metadata_source")
        if str(props.get(key) or record.get(key, "")).strip()
    )
    try:
        issue_count = len(metadata_completeness_issues(record, kind))
    except Exception:
        issue_count = 99
    source = str(props.get("metadata_source") or record.get("metadata_source") or "")
    prompt_bonus = 1 if "llm_prompt" in source or "prompt_visible" in source or "rc2_3" in source else 0
    return (-issue_count, required_present, prompt_bonus)


def _put_best_record(index: dict[str, dict[str, Any]], key: str, record: dict[str, Any], kind: str) -> None:
    if not key:
        return
    existing = index.get(key)
    if existing is None or _metadata_quality(record, kind) > _metadata_quality(existing, kind):
        index[key] = record


def _index_packet_metadata_surfaces(packet: Mapping[str, Any], source: str, node_by_id: dict[str, dict[str, Any]], edge_by_id: dict[str, dict[str, Any]]) -> None:
    """Index all packet-local prompt-visible metadata surfaces.

    Order matters less than metadata quality: prompt metadata and fact payloads are
    preferred over older/stale ranked rows when they carry the complete RC2.x
    visibility contract.
    """

    prompt_packet = packet.get("llm_prompt_packet") if isinstance(packet.get("llm_prompt_packet"), Mapping) else {}
    for item in prompt_packet.get("prompt_visible_node_metadata") or []:
        if isinstance(item, Mapping):
            node = _node_from_ranked(item, source + ":llm_prompt_node_metadata")
            _put_best_record(node_by_id, node.get("node_id", ""), node, "node")
    for item in prompt_packet.get("prompt_visible_edge_metadata") or []:
        if isinstance(item, Mapping):
            edge = _edge_from_ranked(item, source + ":llm_prompt_edge_metadata")
            _put_best_record(edge_by_id, edge.get("edge_id", ""), edge, "edge")

    for item in packet.get("ranked_nodes") or []:
        if isinstance(item, Mapping):
            node = _node_from_ranked(item, source)
            _put_best_record(node_by_id, node.get("node_id", ""), node, "node")

    for fact in list(packet.get("top_facts") or []) + list(packet.get("evidence_facts") or []) + list(prompt_packet.get("visible_top_facts") or []) + list(prompt_packet.get("visible_evidence_facts") or []):
        if not isinstance(fact, Mapping):
            continue
        kind = str(fact.get("kind") or "").lower()
        if kind == "edge" or fact.get("edge_id") or (fact.get("source") and fact.get("target")):
            edge = _edge_from_ranked(fact, source + ":facts")
            _put_best_record(edge_by_id, edge.get("edge_id", ""), edge, "edge")
            continue
        if fact.get("id") or fact.get("node_id"):
            labels = fact.get("labels") or fact.get("primary_label") or []
            props = dict(fact.get("salient_properties") or fact.get("properties") or {})
            node = {"node_id": str(fact.get("node_id") or fact.get("id")), "labels": _labels_list(labels), "properties": props, "metadata_source": source + ":facts"}
            _put_best_record(node_by_id, node.get("node_id", ""), node, "node")

    for item in packet.get("ranked_edges") or []:
        if isinstance(item, Mapping):
            edge = _edge_from_ranked(item, source)
            _put_best_record(edge_by_id, edge.get("edge_id", ""), edge, "edge")


def _build_packet_metadata_index(path: Path, packet: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    node_by_id: dict[str, dict[str, Any]] = {}
    edge_by_id: dict[str, dict[str, Any]] = {}
    source = f"decision_packet:{packet.get('packet_id') or path.stem}"
    _index_packet_metadata_surfaces(packet, source, node_by_id, edge_by_id)
    return node_by_id, edge_by_id


def _parse_properties_json(row: Mapping[str, Any]) -> dict[str, Any]:
    props = dict(row)
    pj = row.get("properties_json")
    if isinstance(pj, str) and pj.strip():
        try:
            loaded = json.loads(pj)
            if isinstance(loaded, dict):
                props.update(loaded)
        except Exception:
            pass
    return props


def _infer_node_metadata(node_id: str) -> dict[str, Any] | None:
    nid = str(node_id or "")
    low = nid.lower()
    labels: list[str] = []
    if low.startswith("task_assignment_"):
        labels = ["TaskAssignment"]
    elif low.startswith("plan_commitment_"):
        labels = ["PlanCommitment"]
    elif low.startswith(("coordination_plan_shell_", "coord_shell_", "coordination_shell_")):
        labels = ["CoordinationPlanShell"]
    elif low.startswith("habit_"):
        labels = ["Habit"]
    elif low.startswith("route_exp_"):
        labels = ["RouteExperience"]
    elif low.startswith("task_pattern_"):
        labels = ["TaskPattern"]
    elif low.startswith(("route_pref_", "route_preference_")):
        labels = ["RoutePreference"]
    elif low.startswith("route_reliability_"):
        labels = ["RouteReliabilityBelief"]
    elif low.startswith("trust_pattern_"):
        labels = ["TrustPattern"]
    elif low.startswith("reflection_"):
        labels = ["Reflection"]
    elif low.startswith(("plan_agent_", "plan_snapshot_agent_")):
        labels = ["PlanSnapshot"]
    elif low.startswith("agent_"):
        labels = ["Agent"]
    elif low.startswith("task_"):
        labels = ["Task"]
    elif low.startswith(("resp_", "obl_")):
        labels = ["Responsibility"]
    elif low.startswith(("route_", "ave_", "connector_", "st_")):
        labels = ["Route"]
    elif low.startswith("dm_"):
        labels = ["DirectMessage"]
    elif low.startswith("claim_"):
        labels = ["KnowledgeClaim"]
    elif low.startswith("event_") or "congestion" in low or "unavailable" in low:
        labels = ["Event"]
    if not labels:
        return None
    props: dict[str, Any] = {"inferred_metadata": True}
    owner = get_node_owner(nid, labels, {})
    if owner:
        props["owner_agent_id"] = owner
    if labels and labels[0] in {"TaskAssignment", "PlanCommitment", "CoordinationPlanShell"}:
        props.setdefault("visibility_scope", "coordination_visible")
        props.setdefault("visibility_reason", "inferred RC2.0 shared shell metadata from id")
    return {"node_id": nid, "labels": labels, "properties": props, "metadata_source": "inferred_from_id"}


def _build_metadata_index(run_dir: Path, packets: list[tuple[Path, dict[str, Any]]] | None = None) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    node_by_id: dict[str, dict[str, Any]] = {}
    edge_by_id: dict[str, dict[str, Any]] = {}
    packets = packets if packets is not None else _load_decision_packets(run_dir)
    for _path, packet in packets:
        source = f"decision_packet:{packet.get('packet_id') or _path.stem}"
        _index_packet_metadata_surfaces(packet, source, node_by_id, edge_by_id)
    base = run_dir / "activated_subgraphs"
    if base.exists():
        for nodes_path in base.glob("*/nodes.csv"):
            folder = nodes_path.parent.name
            try:
                with nodes_path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as handle:
                    for row in csv.DictReader(handle):
                        nid = str(row.get("id:ID") or row.get("node_id") or row.get("id") or "")
                        if not nid:
                            continue
                        props = _parse_properties_json(row)
                        labels = _labels_list(row.get("labels") or row.get("primary_label") or [])
                        _put_best_record(node_by_id, nid, {"node_id": nid, "labels": labels, "properties": props, "metadata_source": f"activated_subgraph:{folder}"}, "node")
            except Exception:
                continue
        for rel_path in base.glob("*/relationships.csv"):
            folder = rel_path.parent.name
            try:
                with rel_path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as handle:
                    for idx, row in enumerate(csv.DictReader(handle), 1):
                        props = _parse_properties_json(row)
                        eid = str(row.get("edge_id") or row.get("id") or props.get("edge_id") or props.get("id") or "")
                        if not eid:
                            # Relationship CSVs often omit edge ids. Keep only indexed synthetic records for export fallback.
                            eid = f"{folder}:relationship:{idx}"
                        _put_best_record(edge_by_id, eid, {
                            "edge_id": eid,
                            "type": str(row.get(":TYPE") or row.get("edge_type") or row.get("type") or props.get("edge_type") or props.get("type") or ""),
                            "source": str(row.get(":START_ID") or row.get("source") or row.get("source_id") or props.get("source") or props.get("source_id") or ""),
                            "target": str(row.get(":END_ID") or row.get("target") or row.get("target_id") or props.get("target") or props.get("target_id") or ""),
                            "properties": props,
                            "metadata_source": f"activated_subgraph:{folder}",
                        }, "edge")
            except Exception:
                continue
    return node_by_id, edge_by_id


def _packet_id(packet: Mapping[str, Any], path: Path | None = None) -> str:
    return str(packet.get("packet_id") or (path.stem if path else ""))


def _extract_action_agent_ids(packet: Mapping[str, Any]) -> set[str]:
    ids: set[str] = set()
    for action in packet.get("candidate_actions") or []:
        if not isinstance(action, Mapping):
            continue
        aid_text = " ".join(str(action.get(k) or "") for k in ("action_id", "kind", "summary", "description"))
        for m in re.finditer(r"agent_[a-z0-9]+", aid_text, flags=re.I):
            ids.add(m.group(0).lower())
        params = action.get("parameters") if isinstance(action.get("parameters"), Mapping) else {}
        for key in ("target_agent_id", "backup_agent_id", "agent_id", "recipient_agent_id", "to_agent_id", "beneficiary_id", "child_id"):
            for value in _as_list(params.get(key)):
                if str(value).startswith("agent_"):
                    ids.add(str(value).lower())
    return ids


def _packet_visibility_context(packet: Mapping[str, Any], strict: bool = False) -> dict[str, Any]:
    ctx: dict[str, Any] = {
        "agent_id": packet.get("agent_id", ""),
        "strict_graph_semantic": strict,
        "current_task_ids": [],
        "beneficiary_ids": [],
        "backup_candidate_ids": [],
        "fallback_candidate_ids": [],
        "responsibility_ids": [],
        "coordination_ids": list(packet.get("related_coordination_ids") or []),
        "visible_agent_ids": [],
        "visible_message_ids": [],
        "related_route_ids": list(packet.get("affected_route_ids") or []),
        "related_event_ids": list(packet.get("related_event_ids") or []),
    }
    if packet.get("task_id"):
        ctx["current_task_ids"].append(packet.get("task_id"))
    for key in ("beneficiary_id", "child_id"):
        if packet.get(key):
            ctx["beneficiary_ids"].append(packet.get(key))
    # Extract from task/evidence/current_task shell.
    for container_key in ("llm_prompt_packet", "route_disruption_summary", "availability_disruption_summary", "route_candidate_reason"):
        obj = packet.get(container_key)
        if not isinstance(obj, Mapping):
            continue
        if isinstance(obj.get("current_task"), Mapping):
            task = obj["current_task"]
            if task.get("task_id"):
                ctx["current_task_ids"].append(task.get("task_id"))
        for key, dest in (("beneficiary_id", "beneficiary_ids"), ("child_id", "beneficiary_ids"), ("task_id", "current_task_ids"), ("responsibility_id", "responsibility_ids"), ("route_id", "related_route_ids"), ("related_route_id", "related_route_ids"), ("event_id", "related_event_ids")):
            if obj.get(key):
                ctx[dest].append(obj.get(key))
    for fact in list(packet.get("top_facts") or []) + list(packet.get("evidence_facts") or []) + list((packet.get("llm_prompt_packet") or {}).get("visible_evidence_facts") or []):
        if not isinstance(fact, Mapping):
            continue
        props = fact.get("salient_properties") if isinstance(fact.get("salient_properties"), Mapping) else fact.get("properties") if isinstance(fact.get("properties"), Mapping) else {}
        for key, dest in (("beneficiary_id", "beneficiary_ids"), ("child_id", "beneficiary_ids"), ("task_id", "current_task_ids"), ("responsibility_id", "responsibility_ids"), ("assigned_to", "visible_agent_ids"), ("assigned_agent_id", "visible_agent_ids"), ("backup_agent_id", "backup_candidate_ids"), ("fallback_agent_id", "fallback_candidate_ids"), ("route_id", "related_route_ids"), ("related_route_id", "related_route_ids"), ("event_id", "related_event_ids"), ("related_event_id", "related_event_ids")):
            for value in _as_list(props.get(key)):
                ctx[dest].append(value)
    action_agent_ids = _extract_action_agent_ids(packet)
    ctx["visible_agent_ids"].extend(sorted(action_agent_ids))
    ctx["backup_candidate_ids"].extend(sorted(action_agent_ids))
    # Include IDs already in prompt-visible shell that are ordinary agents/messages.
    for nid in list(packet.get("prompt_visible_node_ids") or []) + list((packet.get("llm_prompt_packet") or {}).get("prompt_visible_node_ids") or []):
        if str(nid).startswith("agent_"):
            ctx["visible_agent_ids"].append(str(nid))
        if str(nid).startswith("dm_"):
            ctx["visible_message_ids"].append(str(nid))
    return ctx


def _prompt_visible_ids(packet: Mapping[str, Any], kind: str) -> list[str]:
    if kind == "node":
        keys = ["prompt_visible_node_ids"]
        prompt_keys = ["prompt_visible_node_ids"]
        legacy = ["evidence_node_ids"]
    else:
        keys = ["prompt_visible_edge_ids"]
        prompt_keys = ["prompt_visible_edge_ids"]
        legacy = ["evidence_edge_ids"]
    ids: list[str] = []
    for key in keys:
        ids.extend(str(x) for x in _as_list(packet.get(key)) if str(x or ""))
    pp = packet.get("llm_prompt_packet") or {}
    if isinstance(pp, Mapping):
        for key in prompt_keys:
            ids.extend(str(x) for x in _as_list(pp.get(key)) if str(x or ""))
    if not ids:
        for key in legacy:
            ids.extend(str(x) for x in _as_list(packet.get(key)) if str(x or ""))
    return list(dict.fromkeys(ids))


def _primary_label(node: Mapping[str, Any] | None) -> str:
    if not node:
        return ""
    labels = labels_from_any(node)
    if labels:
        return sorted(labels)[0]
    return str(node.get("primary_label") or "")


def _missing_metadata_row(packet_id: str, agent_id: str, object_kind: str, object_id: str, reason: str) -> dict[str, Any]:
    return {"packet_id": packet_id, "agent_id": agent_id, "object_kind": object_kind, "object_id": object_id, "reason": reason}


def _strict_graph_semantic_scan(run_dir: Path, prompt_violations: list[dict[str, Any]], prompt_counters: Counter, require_metadata_complete: bool = False) -> dict[str, Any]:
    packets = _load_decision_packets(run_dir)
    node_by_id, edge_by_id = _build_metadata_index(run_dir, packets)
    node_rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []
    violation_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    counters: Counter = Counter()

    for row in prompt_violations:
        vrow = {
            "packet_id": row.get("packet_id", ""),
            "decision_id": "",
            "agent_id": row.get("agent_id", ""),
            "object_kind": "prompt_text",
            "object_id": row.get("object_id", ""),
            "violation_type": row.get("violation_type", "prompt_text_violation"),
            "reason": row.get("reason", ""),
            "owner_agent_id": row.get("owner_agent_id", ""),
            "metadata_source": row.get("source", "llm_prompt_records"),
        }
        violation_rows.append(vrow)
    counters["semantic_visibility_violation_count"] += len(prompt_violations)
    counters["private_message_leak_count"] += int(prompt_counters.get("private_message_leak_count", 0))
    counters["private_object_leak_count"] += sum(int(prompt_counters.get(k, 0)) for k in (
        "other_agent_private_habit_in_prompt",
        "other_agent_private_route_experience_in_prompt",
        "other_agent_private_task_pattern_in_prompt",
        "other_agent_private_belief_in_prompt",
    ))

    for path, packet in packets:
        pid = _packet_id(packet, path)
        aid = str(packet.get("agent_id") or "")
        ctx_map = _packet_visibility_context(packet, strict=True)
        ctx = coerce_context(ctx_map, aid)
        packet_node_by_id, packet_edge_by_id = _build_packet_metadata_index(path, packet)
        prompt_node_ids = _prompt_visible_ids(packet, "node")
        prompt_edge_ids = _prompt_visible_ids(packet, "edge")
        counters["prompt_visible_node_count"] += len(prompt_node_ids)
        counters["prompt_visible_edge_count"] += len(prompt_edge_ids)

        for nid in prompt_node_ids:
            node = packet_node_by_id.get(nid) or node_by_id.get(nid)
            metadata_source = ""
            if node is None:
                inferred = _infer_node_metadata(nid)
                if inferred is not None:
                    node = inferred
                    metadata_source = node.get("metadata_source", "inferred_from_id")
                else:
                    missing = _missing_metadata_row(pid, aid, "node", nid, "missing_node_metadata")
                    missing_rows.append(missing)
                    violation_rows.append({**missing, "decision_id": "", "violation_type": "missing_node_metadata", "owner_agent_id": "", "metadata_source": "missing"})
                    counters["missing_metadata_count"] += 1
                    counters["semantic_visibility_violation_count"] += 1
                    node_rows.append({"packet_id": pid, "decision_id": "", "agent_id": aid, "node_id": nid, "primary_label": "", "owner_agent_id": "", "visibility_scope": "unknown", "visible": False, "reason": "missing_node_metadata", "metadata_source": "missing"})
                    continue
            props = properties_from_any(node)
            metadata_source = str(props.get("metadata_source") or metadata_source or node.get("metadata_source") or "")
            labels = labels_from_any(node)
            owner = get_node_owner(nid, labels, props) or ""
            scope = get_visibility_scope(labels, props)
            ok, reason = node_visibility_reason(node, aid, ctx)
            node_rows.append({"packet_id": pid, "decision_id": "", "agent_id": aid, "node_id": nid, "primary_label": _primary_label(node), "owner_agent_id": owner, "visibility_scope": scope, "visible": ok, "reason": reason, "metadata_source": metadata_source})
            if not ok:
                violation_rows.append({"packet_id": pid, "decision_id": "", "agent_id": aid, "object_kind": "node", "object_id": nid, "violation_type": "node_not_visible_to_agent", "reason": reason, "owner_agent_id": owner, "metadata_source": metadata_source})
                counters["semantic_visibility_violation_count"] += 1
                if PRIVATE_REASON_RE.search(reason):
                    counters["private_object_leak_count"] += 1
                if MESSAGE_REASON_RE.search(reason):
                    counters["private_message_leak_count"] += 1
                if AUDIT_ONLY_REASON_RE.search(reason):
                    counters["audit_only_object_in_prompt_count"] += 1
                if "owner_mismatch" in reason:
                    counters["owner_mismatch_count"] += 1
                if "missing_owner" in reason or "visibility_unknown" in reason:
                    missing_rows.append(_missing_metadata_row(pid, aid, "node", nid, reason))
                    counters["missing_metadata_count"] += 1
            if require_metadata_complete:
                metadata_issues = metadata_completeness_issues(node, "node", aid, ctx)
                for issue in metadata_issues:
                    violation_rows.append({"packet_id": pid, "decision_id": "", "agent_id": aid, "object_kind": "node", "object_id": nid, "violation_type": "metadata_completeness_violation", "reason": issue, "owner_agent_id": owner, "metadata_source": metadata_source})
                    missing_rows.append(_missing_metadata_row(pid, aid, "node", nid, issue))
                    counters["metadata_completeness_violation_count"] += 1
                    counters["missing_metadata_count"] += 1
                    counters["semantic_visibility_violation_count"] += 1
                    if "audit_only" in issue:
                        counters["audit_only_object_in_prompt_count"] += 1
                    if "private" in issue or "forbidden_private_field" in issue:
                        counters["private_object_leak_count"] += 1

        for eid in prompt_edge_ids:
            edge = packet_edge_by_id.get(eid) or edge_by_id.get(eid)
            if edge is None:
                missing = _missing_metadata_row(pid, aid, "edge", eid, "missing_edge_metadata")
                missing_rows.append(missing)
                violation_rows.append({**missing, "decision_id": "", "violation_type": "missing_edge_metadata", "owner_agent_id": "", "metadata_source": "missing"})
                counters["missing_metadata_count"] += 1
                counters["semantic_visibility_violation_count"] += 1
                edge_rows.append({"packet_id": pid, "decision_id": "", "agent_id": aid, "edge_id": eid, "source": "", "target": "", "edge_type": "", "owner_agent_id": "", "visibility_scope": "unknown", "visible": False, "reason": "missing_edge_metadata", "metadata_source": "missing"})
                continue
            source, target = source_target_from_edge(edge)
            source_node = packet_node_by_id.get(source) or node_by_id.get(source) or _infer_node_metadata(source)
            target_node = packet_node_by_id.get(target) or node_by_id.get(target) or _infer_node_metadata(target)
            complete_edge_visibility_metadata(
                edge,
                source_node=source_node,
                target_node=target_node,
                agent_id=aid,
                decision_context=ctx,
                metadata_source="rc2_3_1_visibility_semantic_audit_reconstruction",
            )
            props = properties_from_any(edge)
            owner = str(props.get("owner_agent_id") or props.get("agent_id") or "")
            scope = get_visibility_scope([], props)
            ok, reason = edge_visibility_reason(edge, source_node, target_node, aid, ctx)
            metadata_source = str(props.get("metadata_source") or edge.get("metadata_source", ""))
            edge_rows.append({"packet_id": pid, "decision_id": "", "agent_id": aid, "edge_id": eid, "source": source, "target": target, "edge_type": edge_type_from_any(edge), "owner_agent_id": owner, "visibility_scope": scope, "visible": ok, "reason": reason, "metadata_source": metadata_source})
            if not ok:
                violation_rows.append({"packet_id": pid, "decision_id": "", "agent_id": aid, "object_kind": "edge", "object_id": eid, "violation_type": "edge_not_visible_to_agent", "reason": reason, "owner_agent_id": owner, "metadata_source": metadata_source})
                counters["semantic_visibility_violation_count"] += 1
                if PRIVATE_REASON_RE.search(reason):
                    counters["private_edge_leak_count"] += 1
                if "owner_mismatch" in reason:
                    counters["owner_mismatch_count"] += 1
                if AUDIT_ONLY_REASON_RE.search(reason):
                    counters["audit_only_object_in_prompt_count"] += 1
                if "metadata_missing" in reason or "visibility_unknown" in reason:
                    missing_rows.append(_missing_metadata_row(pid, aid, "edge", eid, reason))
                    counters["missing_metadata_count"] += 1
            if require_metadata_complete:
                metadata_issues = metadata_completeness_issues(edge, "edge", aid, ctx)
                for issue in metadata_issues:
                    violation_rows.append({"packet_id": pid, "decision_id": "", "agent_id": aid, "object_kind": "edge", "object_id": eid, "violation_type": "metadata_completeness_violation", "reason": issue, "owner_agent_id": owner, "metadata_source": metadata_source})
                    missing_rows.append(_missing_metadata_row(pid, aid, "edge", eid, issue))
                    counters["metadata_completeness_violation_count"] += 1
                    counters["missing_metadata_count"] += 1
                    counters["semantic_visibility_violation_count"] += 1
                    if "audit_only" in issue:
                        counters["audit_only_object_in_prompt_count"] += 1

    return {
        "node_rows": node_rows,
        "edge_rows": edge_rows,
        "violation_rows": violation_rows,
        "missing_rows": missing_rows,
        "counters": counters,
        "packet_count": len(packets),
    }


def _write_csv(path: Path, fieldnames: list[str], rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def validate_visibility_run(run_dir: str | Path, out_dir: str | Path, strict_graph_semantic: bool = False, require_metadata_complete: bool = False) -> dict[str, Any]:
    run = Path(run_dir)
    out = ensure_dir(Path(out_dir))
    violations, counters, allowed = _scan_prompts(run)
    filtered_rows = _scan_decision_packets(run)
    subgraph_private = _scan_activated_subgraphs(run)
    # Do not count activated_subgraph private rows as prompt violations; report for audit.
    filtered_rows.extend(subgraph_private[:5000])

    _write_csv(
        out / "visibility_prompt_violations.csv",
        ["source", "line_no", "agent_id", "violation_type", "object_id", "owner_agent_id", "reason"],
        violations,
    )
    _write_csv(
        out / "visibility_filtered_nodes_audit.csv",
        ["packet_id", "agent_id", "kind", "object_id", "reason", "subgraph_folder", "node_id", "primary_label", "owner_agent_id"],
        filtered_rows,
    )
    _write_csv(
        out / "visibility_allowed_coordination_context.csv",
        ["message_id", "agent_id", "participants", "reason"],
        allowed,
    )

    report = {
        "passed": int(counters.get("prompt_violation_count", 0)) == 0,
        "visibility_policy_version": VISIBILITY_POLICY_VERSION,
        "strict_graph_semantic": False,
        "require_metadata_complete": bool(require_metadata_complete),
        "prompt_violation_count": int(counters.get("prompt_violation_count", 0)),
        "other_agent_private_habit_in_prompt": int(counters.get("other_agent_private_habit_in_prompt", 0)),
        "other_agent_private_route_experience_in_prompt": int(counters.get("other_agent_private_route_experience_in_prompt", 0)),
        "other_agent_private_task_pattern_in_prompt": int(counters.get("other_agent_private_task_pattern_in_prompt", 0)),
        "other_agent_private_belief_in_prompt": int(counters.get("other_agent_private_belief_in_prompt", 0)),
        "private_message_leak_count": int(counters.get("private_message_leak_count", 0)),
        "allowed_coordination_context_count": len(allowed),
        "warnings": [],
        "run_dir": str(run),
        "out_dir": str(out),
        "filtered_audit_row_count": len(filtered_rows),
    }

    if strict_graph_semantic:
        strict = _strict_graph_semantic_scan(run, violations, counters, require_metadata_complete=bool(require_metadata_complete))
        strict_counters: Counter = strict["counters"]
        _write_csv(
            out / "visibility_semantic_node_audit.csv",
            ["packet_id", "decision_id", "agent_id", "node_id", "primary_label", "owner_agent_id", "visibility_scope", "visible", "reason", "metadata_source"],
            strict["node_rows"],
        )
        _write_csv(
            out / "visibility_semantic_edge_audit.csv",
            ["packet_id", "decision_id", "agent_id", "edge_id", "source", "target", "edge_type", "owner_agent_id", "visibility_scope", "visible", "reason", "metadata_source"],
            strict["edge_rows"],
        )
        _write_csv(
            out / "visibility_semantic_violations.csv",
            ["packet_id", "decision_id", "agent_id", "object_kind", "object_id", "violation_type", "reason", "owner_agent_id", "metadata_source"],
            strict["violation_rows"],
        )
        _write_csv(
            out / "visibility_missing_metadata.csv",
            ["packet_id", "agent_id", "object_kind", "object_id", "reason"],
            strict["missing_rows"],
        )
        blocking_issues: list[str] = []
        for metric in (
            "semantic_visibility_violation_count",
            "missing_metadata_count",
            "owner_mismatch_count",
            "private_object_leak_count",
            "private_edge_leak_count",
            "private_message_leak_count",
            "audit_only_object_in_prompt_count",
            "metadata_completeness_violation_count",
        ):
            if int(strict_counters.get(metric, 0)) > 0:
                blocking_issues.append(metric)
        strict_report = {
            **report,
            "visibility_policy_version": VISIBILITY_POLICY_VERSION,
            "strict_graph_semantic": True,
            "require_metadata_complete": bool(require_metadata_complete),
            "packet_count": int(strict.get("packet_count", 0)),
            "prompt_visible_node_count": int(strict_counters.get("prompt_visible_node_count", 0)),
            "prompt_visible_edge_count": int(strict_counters.get("prompt_visible_edge_count", 0)),
            "semantic_visibility_violation_count": int(strict_counters.get("semantic_visibility_violation_count", 0)),
            "missing_metadata_count": int(strict_counters.get("missing_metadata_count", 0)),
            "owner_mismatch_count": int(strict_counters.get("owner_mismatch_count", 0)),
            "private_object_leak_count": int(strict_counters.get("private_object_leak_count", 0)),
            "private_edge_leak_count": int(strict_counters.get("private_edge_leak_count", 0)),
            "private_message_leak_count": int(strict_counters.get("private_message_leak_count", 0)),
            "audit_only_object_in_prompt_count": int(strict_counters.get("audit_only_object_in_prompt_count", 0)),
            "metadata_completeness_violation_count": int(strict_counters.get("metadata_completeness_violation_count", 0)),
            "blocking_issues": blocking_issues,
        }
        strict_report["passed"] = not blocking_issues
        (out / "visibility_semantic_report.json").write_text(json.dumps(strict_report, ensure_ascii=False, indent=2), encoding="utf-8")
        report = strict_report

    (out / "visibility_validation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
