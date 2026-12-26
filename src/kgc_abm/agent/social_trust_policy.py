from __future__ import annotations

"""Qualitative social-trust policy layer for RC3.4.

The policy layer interprets :mod:`social_trust_evidence` in action context.  It
is deliberately qualitative: support levels and action salience are exposed as
prompt/audit guidance, but no total trust score is allowed to choose an action
for the LLM or for the engine.
"""

from dataclasses import dataclass, asdict
from typing import Any, Iterable


SUPPORT_LEVELS = {
    "awareness_only",
    "monitor_only",
    "weak_for_preliminary_adjustment",
    "strong_for_preliminary_adjustment",
    "sufficient_for_formal_plan_revision",
    "strong_for_coordination_request",
    "fallback_available",
    "insufficient_for_action",
}


@dataclass(frozen=True)
class ActionConsequenceDescriptor:
    action_id: str
    action_reversibility: str = "reversible"
    action_cost: str = "low"
    action_scope: str = "awareness_only"
    confirmation_required: str = "none"
    world_mutation_allowed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_ACTION_CONSEQUENCES: dict[str, ActionConsequenceDescriptor] = {
    "acknowledge_public_report_as_tentative": ActionConsequenceDescriptor(
        action_id="acknowledge_public_report_as_tentative",
        action_reversibility="reversible",
        action_cost="low",
        action_scope="awareness_only",
        confirmation_required="none",
    ),
    "monitor_claim": ActionConsequenceDescriptor(
        action_id="monitor_claim",
        action_reversibility="reversible",
        action_cost="low",
        action_scope="awareness_only",
        confirmation_required="none",
    ),
    "monitor_or_wait_for_official_confirmation": ActionConsequenceDescriptor(
        action_id="monitor_or_wait_for_official_confirmation",
        action_reversibility="reversible",
        action_cost="low",
        action_scope="awareness_only",
        confirmation_required="official_required",
    ),
    "preliminarily_adjust_due_to_close_source": ActionConsequenceDescriptor(
        action_id="preliminarily_adjust_due_to_close_source",
        action_reversibility="reversible",
        action_cost="low_or_moderate",
        action_scope="route_preference",
        confirmation_required="close_source_sufficient",
    ),
    "preemptively_avoid_candidate_route_if_low_cost": ActionConsequenceDescriptor(
        action_id="preemptively_avoid_candidate_route_if_low_cost",
        action_reversibility="reversible",
        action_cost="low_or_moderate",
        action_scope="route_preference",
        confirmation_required="close_source_sufficient",
    ),
    "ask_for_confirmation": ActionConsequenceDescriptor(
        action_id="ask_for_confirmation",
        action_reversibility="reversible",
        action_cost="low",
        action_scope="awareness_only",
        confirmation_required="none",
    ),
    "adopt_and_revise_route_after_official_confirmation": ActionConsequenceDescriptor(
        action_id="adopt_and_revise_route_after_official_confirmation",
        action_reversibility="partially_reversible",
        action_cost="moderate",
        action_scope="route_preference",
        confirmation_required="official_required",
    ),
    "record_as_irrelevant": ActionConsequenceDescriptor(
        action_id="record_as_irrelevant",
        action_reversibility="reversible",
        action_cost="low",
        action_scope="awareness_only",
        confirmation_required="none",
    ),
    "send_coordination_request": ActionConsequenceDescriptor(
        action_id="send_coordination_request",
        action_reversibility="partially_reversible",
        action_cost="moderate",
        action_scope="coordination_commitment",
        confirmation_required="close_source_sufficient",
        world_mutation_allowed=True,
    ),
}


def consequence_for_action(action_id: str) -> dict[str, Any]:
    descriptor = DEFAULT_ACTION_CONSEQUENCES.get(str(action_id), ActionConsequenceDescriptor(action_id=str(action_id or "unknown")))
    return descriptor.to_dict()


def _norm(value: Any) -> str:
    return str(value or "").strip().lower()


def _split_list(value: Any) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v) for v in value if str(v)]
    return [str(value)]


def _route_relevant(route_relevance: str) -> bool:
    return str(route_relevance or "") in {
        "direct_route_affected",
        "candidate_route_affected",
        "route_decision_affected",
        "actual_reroute_verified",
        "source_agent",
    }


def build_social_trust_policy(
    evidence: dict[str, Any],
    *,
    route_relevance: str = "",
    task_relevance: str = "",
    action_consequence: dict[str, Any] | None = None,
    affected_route_ids: Iterable[str] | None = None,
    alternative_route_ids: Iterable[str] | None = None,
    official_visible: bool | None = None,
    policy_id: str | None = None,
) -> dict[str, Any]:
    """Return a qualitative, action-aware policy interpretation.

    The returned object is suitable for DecisionPacket/InterviewPacket prompt
    guidance and CSV audit.  It intentionally excludes fields named
    ``total_score`` or ``trust_score``.
    """

    route_relevance = str(route_relevance or evidence.get("route_task_relevance") or "")
    task_relevance = str(task_relevance or route_relevance)
    claim_status = str(evidence.get("claim_status") or "")
    source_authority = str(evidence.get("source_authority") or "")
    trust_category = str(evidence.get("trust_category") or evidence.get("relationship_trust_category") or "")
    source_relation = str(evidence.get("source_relation_to_agent") or evidence.get("relationship_to_source") or "")
    source_type = str(evidence.get("source_type") or "")
    action_consequence = dict(action_consequence or consequence_for_action("monitor_claim"))
    official = bool(official_visible) if official_visible is not None else (
        _norm(source_authority) == "official_authority" or _norm(source_type) in {"official", "official_confirmation"} or _norm(claim_status) in {"supported", "official_confirmed"}
    )
    route_is_relevant = _route_relevant(route_relevance)
    close_source = trust_category in {"close_household_source", "partner", "core_household_caregiver", "household_member"} or source_relation == "partner"
    unknown_source = trust_category in {"unknown_public_source", "unknown", "community_witness"} and not close_source and not official

    recommended: list[str] = []
    not_sufficient_for: list[str] = []
    requires_confirmation_for: list[str] = []
    support_level = "awareness_only"

    if official and route_is_relevant:
        support_level = "sufficient_for_formal_plan_revision"
        recommended = ["adopt_and_revise_route_after_official_confirmation", "preemptively_avoid_candidate_route_if_low_cost"]
        not_sufficient_for = []
        requires_confirmation_for = []
    elif official:
        support_level = "monitor_only"
        recommended = ["record_as_irrelevant", "monitor_claim"]
        requires_confirmation_for = []
    elif route_is_relevant and close_source:
        support_level = "strong_for_preliminary_adjustment"
        recommended = [
            "preliminarily_adjust_due_to_close_source",
            "preemptively_avoid_candidate_route_if_low_cost",
            "monitor_or_wait_for_official_confirmation",
            "ask_for_confirmation",
        ]
        not_sufficient_for = ["official_route_closure_conclusion", "irreversible_task_cancellation", "permanent_plan_rewrite"]
        requires_confirmation_for = ["formal_claim_adoption", "permanent_plan_rewrite", "irreversible_task_cancellation"]
    elif route_is_relevant and unknown_source:
        support_level = "weak_for_preliminary_adjustment"
        recommended = ["monitor_or_wait_for_official_confirmation", "ask_for_confirmation", "acknowledge_public_report_as_tentative"]
        not_sufficient_for = ["official_route_closure_conclusion", "preliminary_route_change_without_other_support", "irreversible_task_cancellation"]
        requires_confirmation_for = ["formal_claim_adoption", "route_revision", "permanent_plan_rewrite"]
    elif route_is_relevant:
        support_level = "monitor_only"
        recommended = ["acknowledge_public_report_as_tentative", "monitor_or_wait_for_official_confirmation"]
        not_sufficient_for = ["official_route_closure_conclusion", "irreversible_task_cancellation"]
        requires_confirmation_for = ["formal_claim_adoption", "route_revision"]
    else:
        support_level = "awareness_only" if not official else "monitor_only"
        recommended = ["record_as_irrelevant", "monitor_claim"]
        not_sufficient_for = ["route_change", "task_reschedule"]
        requires_confirmation_for = ["route_revision"]

    if evidence.get("candidate_agent_id"):
        if trust_category == "core_household_caregiver":
            support_level = "strong_for_coordination_request"
            recommended = ["send_coordination_request", "request_household_backup"]
        elif trust_category == "fallback_support":
            support_level = "fallback_available"
            recommended = ["send_coordination_request_if_primary_unavailable", "retain_as_fallback"]

    reason_facts = list(evidence.get("reason_facts") or [])
    route_fact_text = []
    if affected_route_ids:
        route_fact_text.append("Affected route(s): " + ",".join(str(r) for r in affected_route_ids))
    if alternative_route_ids:
        route_fact_text.append("Alternative route(s) available: " + ",".join(str(r) for r in alternative_route_ids))
    visible_reason_facts = [
        *(fact for fact in reason_facts if isinstance(fact, dict)),
        *({"fact_type": "policy_context", "reason_text": text, "used_for_prompt": True, "audit_only": False} for text in route_fact_text),
    ]

    return {
        "schema_version": "RC3.4_SOCIAL_TRUST_POLICY_v1",
        "policy_id": policy_id or f"policy_{evidence.get('recipient_agent_id') or evidence.get('agent_id')}_{evidence.get('claim_id') or evidence.get('candidate_agent_id') or 'social'}",
        "recipient_agent_id": evidence.get("recipient_agent_id") or evidence.get("agent_id") or "",
        "source_agent_id": evidence.get("source_agent_id", ""),
        "source_relation_to_recipient": source_relation,
        "source_authority": source_authority,
        "source_type": source_type,
        "claim_id": evidence.get("claim_id", ""),
        "claim_status": claim_status,
        "trust_category": trust_category,
        "route_relevance": route_relevance,
        "task_relevance": task_relevance,
        "affected_route_ids": list(affected_route_ids or []),
        "alternative_route_ids": list(alternative_route_ids or []),
        "action_reversibility": action_consequence.get("action_reversibility", "reversible"),
        "adjustment_cost": action_consequence.get("action_cost", "low"),
        "action_scope": action_consequence.get("action_scope", "awareness_only"),
        "confirmation_required": action_consequence.get("confirmation_required", "none"),
        "support_level": support_level,
        "recommended_affordances": recommended,
        "not_sufficient_for": not_sufficient_for,
        "requires_confirmation_for": requires_confirmation_for,
        "visible_reason_facts": visible_reason_facts,
        "rationale_guidance": _rationale_guidance(support_level, trust_category, official=official),
        "llm_must_choose_selected_action": True,
        "hard_decision_rule": False,
        "score_used_for_decision": False,
    }


def _rationale_guidance(support_level: str, trust_category: str, *, official: bool) -> str:
    if support_level == "strong_for_preliminary_adjustment":
        return "Close household witness evidence may justify low-cost reversible preliminary route adjustment, while official confirmation remains required for formal adoption."
    if support_level == "sufficient_for_formal_plan_revision":
        return "Official confirmation supports formal route revision if the route/task context is affected."
    if support_level == "weak_for_preliminary_adjustment":
        return "Unknown or unrelated public witness support is weaker; prefer monitoring or confirmation unless another visible factor justifies action."
    if support_level == "strong_for_coordination_request":
        return "Core household caregiver relationship strongly supports a coordination request, subject to engine validation."
    if support_level == "fallback_available":
        return "Fallback support is available but should not replace the selected primary support unless chosen and validated."
    if official:
        return "Official source is credible, but route/task relevance controls whether it should affect planning."
    return f"Qualitative support level is {support_level}; no hard trust score decides the action."


def build_policies_for_evidence(
    evidence_rows: Iterable[dict[str, Any]],
    *,
    route_relevance: str = "",
    task_relevance: str = "",
    affected_route_ids: Iterable[str] | None = None,
    alternative_route_ids: Iterable[str] | None = None,
    action_id: str = "monitor_claim",
    official_visible: bool | None = None,
) -> list[dict[str, Any]]:
    consequence = consequence_for_action(action_id)
    return [
        build_social_trust_policy(
            dict(e),
            route_relevance=route_relevance or str(e.get("route_task_relevance") or ""),
            task_relevance=task_relevance,
            action_consequence=consequence,
            affected_route_ids=affected_route_ids,
            alternative_route_ids=alternative_route_ids,
            official_visible=official_visible,
        )
        for e in evidence_rows
    ]


def social_trust_policy_trace_row(policy: dict[str, Any], *, time: str = "", stage: str = "", agent_name: str = "", extra: dict[str, Any] | None = None) -> dict[str, Any]:
    row = {
        "time": time,
        "stage": stage,
        "agent_id": policy.get("recipient_agent_id", ""),
        "agent_name": agent_name,
        "policy_id": policy.get("policy_id", ""),
        "source_agent_id": policy.get("source_agent_id", ""),
        "source_type": policy.get("source_type", ""),
        "source_authority": policy.get("source_authority", ""),
        "source_relation_to_agent": policy.get("source_relation_to_recipient", ""),
        "claim_id": policy.get("claim_id", ""),
        "claim_status": policy.get("claim_status", ""),
        "route_relevance": policy.get("route_relevance", ""),
        "task_relevance": policy.get("task_relevance", ""),
        "trust_category": policy.get("trust_category", ""),
        "policy_support_level": policy.get("support_level", ""),
        "recommended_affordances": "|".join(_split_list(policy.get("recommended_affordances"))),
        "not_sufficient_for": "|".join(_split_list(policy.get("not_sufficient_for"))),
        "requires_confirmation_for": "|".join(_split_list(policy.get("requires_confirmation_for"))),
        "action_reversibility": policy.get("action_reversibility", ""),
        "action_cost": policy.get("adjustment_cost", ""),
        "action_scope": policy.get("action_scope", ""),
        "hard_decision_rule": policy.get("hard_decision_rule", False),
    }
    if extra:
        row.update(extra)
    return row


__all__ = [
    "ActionConsequenceDescriptor",
    "DEFAULT_ACTION_CONSEQUENCES",
    "build_social_trust_policy",
    "build_policies_for_evidence",
    "consequence_for_action",
    "social_trust_policy_trace_row",
]
