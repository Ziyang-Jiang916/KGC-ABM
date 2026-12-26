from __future__ import annotations

"""Qualitative, graph-grounded social-trust evidence facts.

RC3.3 introduces a shared evidence layer for claim response and care/backup
coordination.  The layer deliberately exposes relationship and authority facts,
not numeric trust scores, so downstream prompts and audits can cite visible graph
reasons without smuggling a hard-coded scalar preference.
"""

import json
from typing import Any, Iterable


_TRUST_RELATION_TYPES = {
    "PARTNER_OF",
    "PARENT_OF",
    "CHILD_OF",
    "HOUSEHOLD_MEMBER_OF",
    "LIVES_WITH",
    "CAREGIVER_OF",
    "BACKUP_FOR",
    "FALLBACK_FOR",
    "KNOWS",
}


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


def _edge_visible(edge: Any) -> bool:
    props = dict(getattr(edge, "properties", {}) or {})
    if bool(props.get("audit_only")):
        return False
    scope = str(props.get("scope") or props.get("visibility_scope") or "world").lower()
    return scope not in {"audit", "audit_only", "private_audit"}


def _edge_ids(edges: Iterable[Any]) -> list[str]:
    return list(dict.fromkeys(str(getattr(edge, "id", "") or "") for edge in edges if getattr(edge, "id", "")))


def _find_edges(graph: Any, *, edge_type: str | None = None, source: str | None = None, target: str | None = None) -> list[Any]:
    if graph is None:
        return []
    try:
        return [e for e in graph.find_edges(edge_type=edge_type, source=source, target=target) if _edge_visible(e)]
    except Exception:
        return []


def _edges_between(graph: Any, a: str, b: str, types: set[str] | None = None) -> list[Any]:
    if not a or not b or graph is None:
        return []
    edges: list[Any] = []
    for edge in list(getattr(graph, "edges", {}) or {}).values() if False else []:
        pass
    try:
        raw_edges = list(getattr(graph, "edges", {}) .values())
    except Exception:
        raw_edges = []
    for edge in raw_edges:
        if not _edge_visible(edge):
            continue
        if types and getattr(edge, "type", "") not in types:
            continue
        if {str(getattr(edge, "source", "")), str(getattr(edge, "target", ""))} == {a, b}:
            edges.append(edge)
    if edges:
        return edges
    # Fallback to indexed exact queries.
    for typ in sorted(types or _TRUST_RELATION_TYPES):
        edges.extend(_find_edges(graph, edge_type=typ, source=a, target=b))
        edges.extend(_find_edges(graph, edge_type=typ, source=b, target=a))
    return list({getattr(e, "id", id(e)): e for e in edges}.values())


def _relation_between(graph: Any, a: str, b: str) -> tuple[str, str, list[str], list[dict[str, Any]]]:
    """Return (relation_label, trust_category, evidence_edge_ids, reason_facts)."""
    if not a or not b:
        return "unknown", "unknown_public_source", [], []
    if a == b:
        return "self", "self", [], [{"fact_type": "self_source", "subject_id": a, "object_id": b, "reason_text": "source and recipient are the same agent", "evidence_edge_ids": []}]
    edges = _edges_between(graph, a, b, _TRUST_RELATION_TYPES)
    edge_ids = _edge_ids(edges)
    types = {str(getattr(e, "type", "")) for e in edges}
    facts: list[dict[str, Any]] = []
    for edge in edges:
        typ = str(getattr(edge, "type", ""))
        source = str(getattr(edge, "source", ""))
        target = str(getattr(edge, "target", ""))
        facts.append({
            "fact_type": "relationship_edge",
            "edge_type": typ,
            "subject_id": source,
            "object_id": target,
            "reason_text": f"visible graph edge {typ} links {source} and {target}",
            "evidence_edge_ids": [str(getattr(edge, "id", ""))] if getattr(edge, "id", "") else [],
            "used_for_prompt": True,
            "audit_only": False,
        })
    if "PARTNER_OF" in types:
        return "partner", "close_household_source", edge_ids, facts
    if "PARENT_OF" in types or "CHILD_OF" in types:
        return "parent_child", "core_household_caregiver", edge_ids, facts
    if types & {"HOUSEHOLD_MEMBER_OF", "LIVES_WITH"}:
        return "household_member", "household_member", edge_ids, facts
    if types & {"CAREGIVER_OF"}:
        return "known_caregiver", "known_caregiver", edge_ids, facts
    if types & {"BACKUP_FOR", "FALLBACK_FOR"}:
        return "fallback_support", "fallback_support", edge_ids, facts
    if types:
        return "known_community_member", "community_witness", edge_ids, facts
    return "unknown", "unknown_public_source", [], []


def _responsibility_edges(graph: Any, agent_id: str, responsibility_id: str) -> list[Any]:
    if graph is None or not agent_id or not responsibility_id:
        return []
    edges: list[Any] = []
    for typ in ["BACKUP_FOR", "FALLBACK_FOR", "CAREGIVER_OF", "RESPONSIBLE_FOR"]:
        edges.extend(_find_edges(graph, edge_type=typ, source=agent_id, target=responsibility_id))
        edges.extend(_find_edges(graph, edge_type=typ, source=responsibility_id, target=agent_id))
    return list({getattr(e, "id", id(e)): e for e in edges}.values())


def build_social_trust_evidence(
    *,
    graph: Any | None,
    recipient_agent_id: str,
    source_agent_id: str = "",
    source_type: str = "",
    claim_status: str = "",
    claim_id: str = "",
    message_id: str = "",
    beneficiary_agent_id: str = "",
    requester_agent_id: str = "",
    candidate_agent_id: str = "",
    responsibility_id: str = "",
    fallback_candidate_ids: Iterable[str] | None = None,
    source_evidence_ids: Iterable[str] | None = None,
    visible_at: str = "",
    route_task_relevance: str = "",
    used_for_prompt: bool = True,
    audit_only: bool = False,
) -> dict[str, Any]:
    """Construct one qualitative social-trust evidence record.

    The return value is JSON-serializable and has stable field names for prompt
    packets, traces, and evidence-pack audits.
    """
    recipient_agent_id = str(recipient_agent_id or "")
    source_agent_id = str(source_agent_id or "")
    source_type = str(source_type or "")
    claim_status = str(claim_status or "")
    candidate_agent_id = str(candidate_agent_id or "")
    requester_agent_id = str(requester_agent_id or recipient_agent_id or "")
    beneficiary_agent_id = str(beneficiary_agent_id or "")
    responsibility_id = str(responsibility_id or "")
    source_type_norm = source_type.lower()
    fallback_set = set(str(x) for x in (fallback_candidate_ids or []))

    source_relation, relationship_trust_category, rel_edge_ids, reason_facts = _relation_between(graph, recipient_agent_id, source_agent_id)
    source_authority = "none"
    trust_category = relationship_trust_category
    if source_type_norm in {"official", "official_confirmation", "system_official"} or source_agent_id.startswith("system"):
        source_authority = "official_authority"
        if source_relation == "unknown":
            source_relation = "official_authority"
        trust_category = "official_authority"
        relationship_trust_category = "official_authority"
        reason_facts.append({
            "fact_type": "source_authority",
            "source_agent_id": source_agent_id,
            "source_type": source_type,
            "reason_text": "source is an official confirmation channel",
            "evidence_edge_ids": [],
            "used_for_prompt": used_for_prompt,
            "audit_only": audit_only,
        })
    elif source_type_norm in {"witness", "public", "community", "public_witness"}:
        source_authority = "community_witness"
        if source_relation == "unknown":
            trust_category = "community_witness" if source_agent_id else "unknown_public_source"
            relationship_trust_category = "community_witness" if source_agent_id else "unknown_public_source"
    elif source_agent_id:
        source_authority = "informal_source"
    else:
        source_authority = "not_applicable"
        trust_category = "not_applicable"
        relationship_trust_category = "not_applicable"

    relationship_to_requester = ""
    relationship_to_beneficiary = ""
    coordination_edge_ids: list[str] = []
    if candidate_agent_id:
        relationship_to_requester, requester_trust, requester_edge_ids, requester_facts = _relation_between(graph, requester_agent_id, candidate_agent_id)
        relationship_to_beneficiary, beneficiary_trust, beneficiary_edge_ids, beneficiary_facts = _relation_between(graph, candidate_agent_id, beneficiary_agent_id) if beneficiary_agent_id else ("", "", [], [])
        responsibility_edges = _responsibility_edges(graph, candidate_agent_id, responsibility_id)
        responsibility_edge_ids = _edge_ids(responsibility_edges)
        coordination_edge_ids.extend(requester_edge_ids + beneficiary_edge_ids + responsibility_edge_ids)
        reason_facts.extend(requester_facts + beneficiary_facts)
        for edge in responsibility_edges:
            reason_facts.append({
                "fact_type": "responsibility_edge",
                "edge_type": str(getattr(edge, "type", "")),
                "subject_id": str(getattr(edge, "source", "")),
                "object_id": str(getattr(edge, "target", "")),
                "reason_text": f"visible graph edge {getattr(edge, 'type', '')} links candidate to responsibility {responsibility_id}",
                "evidence_edge_ids": [str(getattr(edge, "id", ""))] if getattr(edge, "id", "") else [],
                "used_for_prompt": used_for_prompt,
                "audit_only": audit_only,
            })
        if candidate_agent_id in fallback_set:
            reason_facts.append({
                "fact_type": "fallback_candidate",
                "candidate_agent_id": candidate_agent_id,
                "reason_text": "candidate is listed as fallback support for this responsibility",
                "evidence_edge_ids": responsibility_edge_ids,
                "used_for_prompt": used_for_prompt,
                "audit_only": audit_only,
            })
        # Candidate-specific category precedence.
        if relationship_to_requester == "partner" and relationship_to_beneficiary == "parent_child":
            trust_category = "core_household_caregiver"
            relationship_trust_category = "core_household_caregiver"
        elif relationship_to_requester == "partner":
            trust_category = "partner"
            relationship_trust_category = "partner"
        elif relationship_to_beneficiary == "parent_child":
            trust_category = "core_household_caregiver"
            relationship_trust_category = "core_household_caregiver"
        elif candidate_agent_id in fallback_set or responsibility_edge_ids:
            trust_category = "fallback_support" if candidate_agent_id in fallback_set else (beneficiary_trust or requester_trust or "fallback_support")
            relationship_trust_category = trust_category
        elif requester_trust and requester_trust != "unknown_public_source":
            trust_category = requester_trust
            relationship_trust_category = requester_trust

    visible_evidence_ids = list(dict.fromkeys([*rel_edge_ids, *coordination_edge_ids, *[str(x) for x in (source_evidence_ids or []) if str(x)], *([claim_id] if claim_id else []), *([message_id] if message_id else [])]))
    for fact in reason_facts:
        fact.setdefault("used_for_prompt", used_for_prompt)
        fact.setdefault("audit_only", audit_only)
        fact.setdefault("visible_to_agent", recipient_agent_id)
        fact.setdefault("edge_type", str(fact.get("fact_type") or "SOCIAL_TRUST_EVIDENCE").upper())
        fact.setdefault("source_id", fact.get("subject_id") or fact.get("source_agent_id") or fact.get("candidate_agent_id") or source_agent_id or candidate_agent_id or "")
        fact.setdefault("target_id", fact.get("object_id") or recipient_agent_id or requester_agent_id or beneficiary_agent_id or "")
        nodes = [str(fact.get("source_id") or ""), str(fact.get("target_id") or "")]
        fact.setdefault("evidence_node_ids", [n for n in nodes if n])
        fact.setdefault("reason_origin", "graph_visible_evidence")
    return {
        "schema_version": "RC3.3_SOCIAL_TRUST_EVIDENCE_v1",
        "recipient_agent_id": recipient_agent_id,
        "agent_id": recipient_agent_id,
        "source_agent_id": source_agent_id,
        "candidate_agent_id": candidate_agent_id,
        "requester_agent_id": requester_agent_id,
        "beneficiary_agent_id": beneficiary_agent_id,
        "responsibility_id": responsibility_id,
        "source_type": source_type,
        "source_authority": source_authority,
        "source_relation_to_agent": source_relation,
        "relationship_to_source": source_relation,
        "relationship_to_requester": relationship_to_requester,
        "relationship_to_beneficiary": relationship_to_beneficiary,
        "relationship_trust_category": relationship_trust_category,
        "trust_category": trust_category,
        "claim_status": claim_status,
        "claim_id": claim_id,
        "message_id": message_id,
        "route_task_relevance": route_task_relevance,
        "visible_evidence_ids": visible_evidence_ids,
        "relationship_evidence_edge_ids": rel_edge_ids,
        "reason_facts": reason_facts,
        "visibility_status": "visible" if not audit_only else "audit_only",
        "visible_at": visible_at,
        "used_for_prompt": bool(used_for_prompt),
        "audit_only": bool(audit_only),
    }


def social_trust_trace_row(evidence: dict[str, Any], *, time: str = "", stage: str = "", agent_name: str = "", extra: dict[str, Any] | None = None) -> dict[str, Any]:
    row = {
        "time": time or evidence.get("visible_at", ""),
        "stage": stage,
        "agent_id": evidence.get("recipient_agent_id") or evidence.get("agent_id") or "",
        "recipient_agent_id": evidence.get("recipient_agent_id") or evidence.get("agent_id") or "",
        "agent_name": agent_name,
        "source_agent_id": evidence.get("source_agent_id", ""),
        "candidate_agent_id": evidence.get("candidate_agent_id", ""),
        "requester_agent_id": evidence.get("requester_agent_id", ""),
        "beneficiary_agent_id": evidence.get("beneficiary_agent_id", ""),
        "responsibility_id": evidence.get("responsibility_id", ""),
        "source_type": evidence.get("source_type", ""),
        "source_authority": evidence.get("source_authority", ""),
        "source_relation_to_agent": evidence.get("source_relation_to_agent", ""),
        "relationship_to_source": evidence.get("relationship_to_source", ""),
        "relationship_to_requester": evidence.get("relationship_to_requester", ""),
        "relationship_to_beneficiary": evidence.get("relationship_to_beneficiary", ""),
        "relationship_trust_category": evidence.get("relationship_trust_category", ""),
        "trust_category": evidence.get("trust_category", ""),
        "claim_id": evidence.get("claim_id", ""),
        "message_id": evidence.get("message_id", ""),
        "claim_status": evidence.get("claim_status", ""),
        "route_task_relevance": evidence.get("route_task_relevance", ""),
        "visible_evidence_ids": json.dumps(evidence.get("visible_evidence_ids", []), ensure_ascii=False),
        "relationship_evidence_edge_ids": json.dumps(evidence.get("relationship_evidence_edge_ids", []), ensure_ascii=False),
        "reason_facts": json.dumps(evidence.get("reason_facts", []), ensure_ascii=False),
        "visibility_status": evidence.get("visibility_status", ""),
        "used_for_prompt": evidence.get("used_for_prompt", True),
        "audit_only": evidence.get("audit_only", False),
    }
    if extra:
        row.update(extra)
    return row


__all__ = ["build_social_trust_evidence", "social_trust_trace_row"]
