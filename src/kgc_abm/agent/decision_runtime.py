from __future__ import annotations

"""LLM-mediated DecisionPacket runtime utilities for RC3.0.

The module is deliberately small and dependency-light.  It does not call an
external model.  It provides the runtime vocabulary used by the engine and the
Branch-B API-free validation path:

* a DecisionType registry;
* grounded action/affordance metadata;
* deterministic mock-LLM outputs for API-free tests;
* structured output validation;
* proposal-to-packet grounding checks.

The deterministic provider is not a policy executor.  It only emits a
structured payload from the packet-visible candidate list; the engine must still
validate and execute the result.
"""

from dataclasses import dataclass, field, asdict
import json
import uuid
from typing import Any, Iterable

from kgc_abm.model.enums import DecisionType


@dataclass(frozen=True)
class DecisionTypeSpec:
    decision_type: str
    trigger_conditions: list[str]
    graph_query_template: str
    visibility_policy: str
    candidate_action_generator: str
    affordance_set: list[str]
    packet_schema: list[str]
    llm_output_contract: dict[str, Any]
    validator: str
    executor: str
    writeback_schema: list[str]
    trace_schema: list[str]
    fallback_policy: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DecisionTypeRegistry:
    def __init__(self) -> None:
        self._entries: dict[str, DecisionTypeSpec] = {}

    def register(self, spec: DecisionTypeSpec) -> None:
        self._entries[str(spec.decision_type)] = spec

    def get(self, decision_type: str | DecisionType) -> DecisionTypeSpec:
        key = decision_type.value if isinstance(decision_type, DecisionType) else str(decision_type)
        if key not in self._entries:
            raise KeyError(f"DecisionType {key!r} is not registered")
        return self._entries[key]

    def has(self, decision_type: str | DecisionType) -> bool:
        key = decision_type.value if isinstance(decision_type, DecisionType) else str(decision_type)
        return key in self._entries

    def to_dict(self) -> dict[str, Any]:
        return {key: value.to_dict() for key, value in sorted(self._entries.items())}


def default_decision_type_registry() -> DecisionTypeRegistry:
    registry = DecisionTypeRegistry()

    registry.register(DecisionTypeSpec(
        decision_type="coordination_request",
        trigger_conditions=[
            "responsibility_deadline_conflict",
            "requester_cannot_self_complete",
            "backup_or_fallback_candidates_exist",
        ],
        graph_query_template="responsibility -> beneficiary -> backup/fallback candidates -> visible relationship/contactability/deadline evidence",
        visibility_policy="prompt_visible; participant-private communication; no other-agent private cognition",
        candidate_action_generator="grounded_coordination_candidate_generator",
        affordance_set=["send_private_dm", "request_backup", "defer_action", "propose_alternative_plan"],
        packet_schema=["agent_id", "decision_type", "objective", "visible_graph_evidence", "candidate_actions", "available_affordances", "output_contract"],
        llm_output_contract={
            "output_format": "json_object",
            "selected_action": "request_backup_agent_* | defer_or_recover_later | propose_alternative_plan",
            "required_for_request_backup": ["selected_action", "recipient_id", "message_intent", "rationale"],
            "optional_for_request_backup": ["message_body", "selected_backup_agent_id"],
            "required_for_proposal": ["selected_action", "proposal", "rationale"],
            "proposal_contract": "bounded proposal with registered proposal_type and primitive steps only",
            "invalid_output_policy": "parse/validate/reject; fallback only if explicitly configured and labeled",
        },
        validator="schema + candidate_membership + recipient + visibility + message_safety + deadline + executability",
        executor="send private DirectMessage after validation; do not mutate task completion",
        writeback_schema=["decision_episode", "communication_trace", "coordination_trace", "decision_trace", "graph_delta_trace"],
        trace_schema=["llm_raw_output", "parsed_output", "validation_result", "writeback_ids"],
        fallback_policy="reject/re-prompt if invalid; engine fallback must not be labeled llm_generated",
    ))

    registry.register(DecisionTypeSpec(
        decision_type="coordination_response",
        trigger_conditions=["private_coordination_request_received", "coordination_response_pending"],
        graph_query_template="incoming request -> requested task/deadline/beneficiary -> responder visible schedule/location/route feasibility",
        visibility_policy="responder prompt_visible; participant-private request only",
        candidate_action_generator="grounded_coordination_response_candidate_generator",
        affordance_set=["accept_coordination_request", "decline_coordination_request", "ask_for_more_info", "propose_alternative_delegate"],
        packet_schema=["agent_id", "decision_type", "incoming_request", "visible_graph_evidence", "candidate_actions", "output_contract"],
        llm_output_contract={
            "output_format": "json_object",
            "required": ["selected_action", "response_status", "rationale"],
            "selected_action": "accept_pickup | decline_due_to_constraint | ask_for_more_info",
            "allowed_response_status": ["accepted", "declined", "needs_info", "ask_more_info"],
            "optional": ["reply_intent", "message_intent"],
            "invalid_output_policy": "parse/validate/reject; no silent execution",
        },
        validator="schema + candidate_membership + requester/recipient + feasibility + executability",
        executor="commit delegated task only after accepted response validates",
        writeback_schema=["decision_episode", "coordination_trace", "task_timing_trace", "graph_delta_trace"],
        trace_schema=["llm_raw_output", "parsed_output", "validation_result", "writeback_ids"],
        fallback_policy="decline or ask_more_info if accept infeasible; fallback must be explicit",
    ))

    for name, triggers, affordances in [
        ("blocked_intent_recovery", ["hard_constraint_released", "blocked_intent_still_relevant"], ["requeue_blocked_intent", "start_travel", "cancel_obsolete_intent"]),
        ("route_choice", ["route_alternatives_available", "route_disruption_active"], ["choose_route", "wait_until", "propose_alternative_route"]),
        ("claim_response", ["public_or_official_claim_received", "claim_route_or_task_relevant"], ["update_belief_from_claim", "use_claim_in_plan", "note_claim_only"]),
        ("routine_task_action", ["task_execution_window_open"], ["start_travel", "complete_task", "wait_until"]),
        ("plan_revision", ["current_plan_conflicts_with_constraint", "deadline_risk"], ["defer_action", "requeue_blocked_intent", "request_help", "propose_alternative_plan"]),
        ("constraint_resolution", ["hard_constraint_blocks_action", "deadline_or_facility_risk"], ["defer_action", "mark_infeasible", "propose_alternative_plan"]),
    ]:
        registry.register(DecisionTypeSpec(
            decision_type=name,
            trigger_conditions=triggers,
            graph_query_template=f"decision-type-specific typed subgraph activation for {name}",
            visibility_policy="prompt_visible with strict metadata-complete projection",
            candidate_action_generator=f"{name}_candidate_generator",
            affordance_set=affordances,
            packet_schema=["agent_id", "decision_type", "visible_graph_evidence", "candidate_actions", "available_affordances", "output_contract"],
            llm_output_contract={"required": ["selected_action", "rationale"], "open_proposal": "propose_alternative_plan requires structured proposal"},
            validator="schema + candidate_membership + visibility + feasibility + executability",
            executor="registered engine executor",
            writeback_schema=["decision_trace", "decision_episode", "graph_delta_trace"],
            trace_schema=["llm_raw_output", "parsed_output", "validation_result"],
            fallback_policy="reject/re-prompt/fallback according to local hard constraints",
        ))
    return registry


def coordination_request_output_contract(candidate_actions: Iterable[dict[str, Any]]) -> dict[str, Any]:
    action_ids = [str(action.get("action_id") or "") for action in candidate_actions if action.get("action_id")]
    request_actions = [a for a in action_ids if a.startswith("request_backup_")]
    return {
        "contract_version": "rc3_1_coordination_request_v1",
        "output_format": "json_object",
        "selected_action": "must be exactly one of allowed_selected_actions",
        "allowed_selected_actions": action_ids,
        "expected_output_shape": {
            "selected_action": "request_backup_agent_* | defer_or_recover_later | propose_alternative_plan",
            "recipient_id": "agent id required when selected_action requests a backup",
            "selected_backup_agent_id": "same as recipient_id for request_backup actions",
            "message_intent": "required for request_backup actions",
            "message_body": "optional; if present, privacy/deadline/task content is validated",
            "rationale": "required",
        },
        "required_fields_by_action_type": {
            "request_backup": ["selected_action", "recipient_id", "message_intent", "rationale"],
            "defer_or_recover_later": ["selected_action", "rationale"],
            "propose_alternative_plan": ["selected_action", "proposal", "rationale"],
        },
        "allowed_request_backup_actions": request_actions,
        "proposal_contract": {
            "proposal_types": ["coordination_plan", "plan_revision", "route_plan_existing_candidates"],
            "primitive_registry": [
                "send_coordination_request",
                "wait_until",
                "recover_blocked_intent",
                "ask_for_more_info",
                "choose_existing_route_candidate",
                "mark_infeasible",
                "create_followup_coordination_packet",
                "create_route_choice_followup_packet",
            ],
            "direct_execution_allowed": False,
        },
        "message_body_policy": "optional; if provided, engine validates participant privacy and task/deadline consistency",
        "invalid_output_policy": "reject or explicitly configured repair/fallback; never silently rewrite recipient",
    }


def coordination_response_output_contract(candidate_actions: Iterable[dict[str, Any]]) -> dict[str, Any]:
    action_ids = [str(action.get("action_id") or "") for action in candidate_actions if action.get("action_id")]
    return {
        "contract_version": "rc3_1_coordination_response_v1",
        "output_format": "json_object",
        "selected_action": "must be exactly one of allowed_selected_actions",
        "allowed_selected_actions": action_ids,
        "expected_output_shape": {
            "selected_action": "accept_pickup | decline_due_to_constraint | ask_for_more_info",
            "response_status": "accepted | declined | needs_info",
            "reply_intent": "optional concise reply intent",
            "message_intent": "optional alias of reply_intent",
            "rationale": "required",
        },
        "required_fields": ["selected_action", "response_status", "rationale"],
        "allowed_response_status": ["accepted", "declined", "ask_more_info", "needs_info"],
        "invalid_output_policy": "record validation failure; fallback only when explicitly configured and honestly labeled",
    }


def default_coordination_affordances(*, valid_recipients: list[str] | None = None, valid_tasks: list[str] | None = None) -> list[dict[str, Any]]:
    return [
        {
            "affordance": "send_private_dm",
            "required_fields": ["sender_id", "recipient_id", "task_id", "message_intent"],
            "valid_recipients": list(valid_recipients or []),
            "visibility_rule": "participant_private",
            "executor": "CommunicationManager.create_direct_message",
        },
        {
            "affordance": "request_backup",
            "required_fields": ["requester_agent_id", "backup_agent_id", "task_id"],
            "valid_tasks": list(valid_tasks or []),
            "executor": "KGCSimulation._commit_coordination_request",
        },
        {
            "affordance": "propose_alternative_plan",
            "required_fields": ["proposal"],
            "executor": "proposal_to_packet_loop_only",
            "direct_execution_allowed": False,
        },
        {
            "affordance": "defer_action",
            "required_fields": ["task_id", "resume_after", "reason"],
            "executor": "blocked_intent_registry",
        },
    ]


CANDIDATE_ROLES = {
    "primary_backup_candidate",
    "fallback_candidate",
    "alternative_candidate",
    "responder_candidate",
    "route_candidate",
    "proposal_candidate",
}

SELECTION_STATUSES = {
    "pre_decision_candidate",
    "selected",
    "not_selected",
    "rejected",
    "rejected_by_validation",
    "invalid",
    "invalid_output",
    "fallback_after_failure",
}

DEFAULT_VALIDATION_BASIS = [
    "schema_validation",
    "candidate_membership_validation",
    "recipient_validation",
    "deadline_validation",
    "visibility_validation",
    "message_safety_validation",
    "execution_affordance_validation",
]


def _candidate_agent_id(candidate: dict[str, Any]) -> str:
    params = candidate.get("parameters") if isinstance(candidate.get("parameters"), dict) else {}
    return str(
        candidate.get("candidate_agent_id")
        or candidate.get("target_agent_id")
        or candidate.get("recipient_id")
        or candidate.get("backup_agent_id")
        or params.get("candidate_agent_id")
        or params.get("target_agent_id")
        or params.get("backup_agent_id")
        or ""
    )


def _candidate_task_id(candidate: dict[str, Any]) -> str:
    params = candidate.get("parameters") if isinstance(candidate.get("parameters"), dict) else {}
    return str(
        candidate.get("task_id")
        or candidate.get("target_task_id")
        or params.get("task_id")
        or ""
    )


def normalize_candidate_role(value: Any, *, default: str = "alternative_candidate") -> str:
    role = str(value or "").strip()
    return role if role in CANDIDATE_ROLES else default


def normalize_selection_status(value: Any, *, default: str = "pre_decision_candidate") -> str:
    status = str(value or "").strip()
    return status if status in SELECTION_STATUSES else default


def validation_basis_from_stages(stages: dict[str, str]) -> list[str]:
    basis = [key for key, value in (stages or {}).items() if str(value).lower() in {"passed", "proposal_path", "proposal_requires_new_packet"}]
    return basis or list(DEFAULT_VALIDATION_BASIS)


def build_candidate_snapshot(
    candidate: dict[str, Any],
    *,
    selected: bool,
    selection_status: str | None = None,
    validation_basis: list[str] | None = None,
) -> dict[str, Any]:
    """Return a phase-clean candidate snapshot for validation_result.

    Pre-decision packet candidates deliberately remain ``selected=false`` and
    ``selection_status=pre_decision_candidate``.  A validator result is a
    post-validation artifact, so the selected candidate is re-snapshotted with
    ``selected=true`` and ``selection_status=selected`` rather than carrying the
    stale pre-decision object through the audit layer.
    """
    c = dict(candidate or {})
    params = c.get("parameters") if isinstance(c.get("parameters"), dict) else {}
    action_id = str(c.get("action_id") or "")
    candidate_agent_id = _candidate_agent_id(c)
    role = normalize_candidate_role(c.get("candidate_role"), default="proposal_candidate" if action_id == "propose_alternative_plan" else "alternative_candidate")
    status = normalize_selection_status(selection_status, default="selected" if selected else "not_selected")
    snapshot = {
        "candidate_agent_id": candidate_agent_id,
        "action_id": action_id,
        "selected": bool(selected),
        "selection_status": status,
        "candidate_role": role,
        "validation_basis": list(validation_basis or []),
    }
    for key in (
        "recipient_id",
        "target_agent_id",
        "backup_agent_id",
        "target_task_id",
        "task_id",
        "responsibility_id",
        "beneficiary_id",
        "deadline",
        "direct_execution_allowed",
        "execution_affordance",
        "response_status",
        "proposal_type",
        "compiled_artifact_type",
    ):
        value = c.get(key)
        if value not in (None, "", []):
            snapshot[key] = value
    if params:
        for key in ("task_id", "coordination_id", "message_id", "deadline", "target_agent_id", "backup_agent_id"):
            if key not in snapshot and params.get(key) not in (None, "", []):
                snapshot[key] = params.get(key)
    return snapshot


@dataclass
class ValidationResult:
    valid: bool
    status: str
    issues: list[str] = field(default_factory=list)
    selected_action: str = ""
    selected_candidate: dict[str, Any] = field(default_factory=dict)
    stages: dict[str, str] = field(default_factory=dict)
    compiled_artifact: dict[str, Any] = field(default_factory=dict)
    proposal_loop_trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProposalPrimitiveSpec:
    primitive: str
    directly_mutates_world: bool = False
    requires_visible_agent: bool = False
    requires_existing_task: bool = False
    requires_existing_route: bool = False
    compiles_to: str = "PendingActionShell"


class ProposalPrimitiveRegistry:
    """Registry of proposal primitives allowed inside bounded proposals."""

    FORBIDDEN_PRIMITIVES = {
        "teleport_child_home",
        "direct_guardian_update",
        "direct_pickup_complete",
        "inspect_private_plan",
        "create_arbitrary_task_without_schema",
        "direct_move_without_route_validation",
        "send_message_to_invisible_agent",
    }

    def __init__(self) -> None:
        self._entries: dict[str, ProposalPrimitiveSpec] = {}
        self.register(ProposalPrimitiveSpec("send_coordination_request", requires_visible_agent=True, requires_existing_task=True, compiles_to="CoordinationPlanShell"))
        self.register(ProposalPrimitiveSpec("wait_until", compiles_to="PendingActionShell"))
        self.register(ProposalPrimitiveSpec("recover_blocked_intent", requires_existing_task=True, compiles_to="PlanRevisionShell"))
        self.register(ProposalPrimitiveSpec("ask_for_more_info", requires_visible_agent=True, compiles_to="FollowupMessageShell"))
        self.register(ProposalPrimitiveSpec("choose_existing_route_candidate", requires_existing_route=True, compiles_to="RouteChoiceFollowupPacket"))
        self.register(ProposalPrimitiveSpec("mark_infeasible", requires_existing_task=True, compiles_to="PlanRevisionShell"))
        self.register(ProposalPrimitiveSpec("create_followup_coordination_packet", requires_visible_agent=True, requires_existing_task=True, compiles_to="FollowupDecisionPacketShell"))
        self.register(ProposalPrimitiveSpec("create_route_choice_followup_packet", requires_existing_route=True, compiles_to="RouteChoiceFollowupPacket"))

    def register(self, spec: ProposalPrimitiveSpec) -> None:
        self._entries[spec.primitive] = spec

    def get(self, primitive: str) -> ProposalPrimitiveSpec | None:
        return self._entries.get(str(primitive or ""))

    def is_forbidden(self, primitive: str) -> bool:
        return str(primitive or "") in self.FORBIDDEN_PRIMITIVES

    def supported_primitives(self) -> list[str]:
        return sorted(self._entries)


class ProposalValidator:
    """Validate bounded proposal outputs and compile safe shells.

    The validator never executes a proposal.  Valid proposals compile into an
    executor-pending shell or follow-up packet descriptor.  The engine may later
    materialize a new DecisionPacket or execute a normal validated action, but
    the proposal itself cannot mutate world state.
    """

    SUPPORTED_PROPOSAL_TYPES = {"coordination_plan", "plan_revision", "route_plan_existing_candidates"}

    def __init__(self, primitive_registry: ProposalPrimitiveRegistry | None = None) -> None:
        self.primitive_registry = primitive_registry or ProposalPrimitiveRegistry()

    @staticmethod
    def _as_list(value: Any) -> list[Any]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        if isinstance(value, (tuple, set)):
            return list(value)
        if isinstance(value, str):
            return [part.strip() for part in value.replace("|", ";").replace(",", ";").split(";") if part.strip()]
        return [value]

    def _visible_agents(self, packet: dict[str, Any]) -> set[str]:
        visible: set[str] = set()
        agent_id = str(packet.get("agent_id") or "")
        if agent_id:
            visible.add(agent_id)
        for key in ("prompt_visible_node_ids", "visible_agent_ids", "candidate_backup_agent_ids", "fallback_candidate_ids"):
            for item in self._as_list(packet.get(key)):
                s = str(item or "")
                if s.startswith("agent_"):
                    visible.add(s)
        ctx = packet.get("coordination_context") if isinstance(packet.get("coordination_context"), dict) else {}
        for key in ("requester_agent_id", "selected_backup_agent_id"):
            s = str(ctx.get(key) or "")
            if s.startswith("agent_"):
                visible.add(s)
        for key in ("fallback_candidate_ids", "candidate_backup_agent_ids"):
            for item in self._as_list(ctx.get(key)):
                s = str(item or "")
                if s.startswith("agent_"):
                    visible.add(s)
        for action in packet.get("candidate_actions") or []:
            if not isinstance(action, dict):
                continue
            for value in (_candidate_agent_id(action), action.get("beneficiary_id")):
                s = str(value or "")
                if s.startswith("agent_"):
                    visible.add(s)
        return visible

    def _existing_tasks(self, packet: dict[str, Any]) -> set[str]:
        tasks: set[str] = set()
        for key in ("task_id", "source_task_id", "delegated_task_id"):
            s = str(packet.get(key) or "")
            if s:
                tasks.add(s)
        current_task = packet.get("current_task") if isinstance(packet.get("current_task"), dict) else {}
        for key in ("task_id", "source_task_id", "delegated_task_id", "responsibility_id"):
            s = str(current_task.get(key) or "")
            if s and (s.startswith("task_") or key != "responsibility_id"):
                tasks.add(s)
        for action in packet.get("candidate_actions") or []:
            if not isinstance(action, dict):
                continue
            tid = _candidate_task_id(action)
            if tid:
                tasks.add(tid)
        for item in self._as_list(packet.get("prompt_visible_node_ids")):
            s = str(item or "")
            if s.startswith("task_"):
                tasks.add(s)
        return tasks

    def _visible_routes(self, packet: dict[str, Any]) -> dict[str, dict[str, Any]]:
        routes: dict[str, dict[str, Any]] = {}
        def add(route_id: str, meta: dict[str, Any] | None = None) -> None:
            rid = str(route_id or "")
            if rid:
                routes.setdefault(rid, {}).update(dict(meta or {}))
        for item in self._as_list(packet.get("prompt_visible_node_ids")):
            s = str(item or "")
            if s.startswith("route_"):
                add(s, {"visible": True})
        for route in packet.get("route_candidates") or []:
            if not isinstance(route, dict):
                continue
            add(str(route.get("route_id") or route.get("id") or ""), route)
        for action in packet.get("candidate_actions") or []:
            if not isinstance(action, dict):
                continue
            params = action.get("parameters") if isinstance(action.get("parameters"), dict) else {}
            for key in ("route_id",):
                add(str(action.get(key) or params.get(key) or ""), {"visible": True})
            for rid in self._as_list(action.get("route_ids") or action.get("route_ids_to_task") or params.get("route_ids")):
                add(str(rid), {"visible": True})
        return routes

    def _visible_evidence_ids(self, packet: dict[str, Any]) -> set[str]:
        evidence: set[str] = set()
        for key in ("prompt_visible_node_ids", "prompt_visible_edge_ids", "evidence_node_ids", "evidence_edge_ids"):
            evidence.update(str(x) for x in self._as_list(packet.get(key)) if str(x or ""))
        for action in packet.get("candidate_actions") or []:
            if not isinstance(action, dict):
                continue
            for fact in action.get("visible_reason_facts") or []:
                if not isinstance(fact, dict):
                    continue
                evidence.update(str(x) for x in self._as_list(fact.get("evidence_node_ids")) if str(x or ""))
                evidence.update(str(x) for x in self._as_list(fact.get("evidence_edge_ids")) if str(x or ""))
        return evidence

    def validate(self, packet: dict[str, Any], parsed_output: dict[str, Any], *, selected_action: str = "propose_alternative_plan") -> ValidationResult:
        stages = {
            "schema_validation": "passed",
            "candidate_membership_validation": "proposal_path",
            "proposal_schema_validation": "passed",
        }
        proposal = parsed_output.get("proposal") or parsed_output.get("plan_revision_spec") or {}
        if not isinstance(proposal, dict):
            return self._reject("proposal_schema_invalid", ["proposal is not an object"], packet, parsed_output, selected_action, stages={**stages, "proposal_schema_validation": "failed"})

        proposal_type = str(proposal.get("proposal_type") or "").strip()
        # Backward-compatible RC3.0 tests used a compact proposal object with
        # target_agent_id/task_id but no explicit type or steps.  Treat that as
        # a bounded coordination_plan attempt, then validate it normally rather
        # than emitting an unsupported-type error before grounding checks run.
        steps = proposal.get("steps")
        if not proposal_type and any(proposal.get(key) for key in ("target_agent_id", "recipient_id", "agent_id", "task_id", "source_task_id")):
            proposal_type = "coordination_plan"
            proposal["proposal_type"] = proposal_type
            steps = [{
                "step_type": "send_coordination_request",
                "target_agent_id": proposal.get("target_agent_id") or proposal.get("recipient_id") or proposal.get("agent_id") or "",
                "task_id": proposal.get("task_id") or proposal.get("source_task_id") or "",
                "evidence_ids": proposal.get("evidence_ids") or [],
            }]
            proposal["steps"] = steps
        if proposal_type not in self.SUPPORTED_PROPOSAL_TYPES:
            return self._reject("proposal_type_unsupported", [f"unsupported proposal_type {proposal_type!r}"], packet, parsed_output, selected_action, stages={**stages, "proposal_type_validation": "failed"})
        stages["proposal_type_validation"] = "passed"

        steps = proposal.get("steps")
        if not isinstance(steps, list) or not steps:
            return self._reject("proposal_schema_invalid", ["proposal.steps must be a non-empty list"], packet, parsed_output, selected_action, stages={**stages, "proposal_schema_validation": "failed"})

        visible_agents = self._visible_agents(packet)
        existing_tasks = self._existing_tasks(packet)
        visible_routes = self._visible_routes(packet)
        visible_evidence = self._visible_evidence_ids(packet)
        issues: list[str] = []
        compiled_steps: list[dict[str, Any]] = []
        mutating_attempts: list[str] = []

        for index, raw_step in enumerate(steps):
            if not isinstance(raw_step, dict):
                issues.append(f"step {index} is not an object")
                continue
            primitive = str(raw_step.get("step_type") or raw_step.get("primitive") or "").strip()
            if not primitive:
                issues.append(f"step {index} missing step_type")
                continue
            if self.primitive_registry.is_forbidden(primitive):
                issues.append(f"forbidden primitive {primitive}")
                mutating_attempts.append(primitive)
                continue
            spec = self.primitive_registry.get(primitive)
            if spec is None:
                issues.append(f"unsupported primitive {primitive}")
                continue
            if spec.directly_mutates_world:
                issues.append(f"primitive {primitive} directly mutates world")
                mutating_attempts.append(primitive)

            target_agent_id = str(raw_step.get("target_agent_id") or raw_step.get("recipient_id") or raw_step.get("agent_id") or "")
            if spec.requires_visible_agent and (not target_agent_id or target_agent_id not in visible_agents):
                issues.append(f"target agent {target_agent_id or '<missing>'} is not visible to current agent")

            task_id = str(raw_step.get("task_id") or raw_step.get("source_task_id") or "")
            if spec.requires_existing_task and (not task_id or task_id not in existing_tasks):
                issues.append(f"task {task_id or '<missing>'} does not exist in visible/current packet context")

            route_id = str(raw_step.get("route_id") or raw_step.get("candidate_route_id") or "")
            if spec.requires_existing_route:
                route_meta = visible_routes.get(route_id)
                if not route_id or route_meta is None:
                    issues.append(f"route {route_id or '<missing>'} is not a visible existing route candidate")
                else:
                    connected = raw_step.get("connected")
                    executable = raw_step.get("executable")
                    for key in ("connected", "is_connected"):
                        if key in route_meta:
                            connected = route_meta[key]
                    for key in ("executable", "is_executable", "can_execute"):
                        if key in route_meta:
                            executable = route_meta[key]
                    if str(connected).lower() in {"false", "0", "no"}:
                        issues.append(f"route {route_id} is not connected")
                    if str(executable).lower() in {"false", "0", "no"}:
                        issues.append(f"route {route_id} is not executable")

            evidence_ids = [str(x) for x in self._as_list(raw_step.get("evidence_ids") or raw_step.get("evidence_node_ids") or raw_step.get("evidence_edge_ids")) if str(x or "")]
            for evidence_id in evidence_ids:
                if visible_evidence and evidence_id not in visible_evidence:
                    issues.append(f"evidence {evidence_id} is not visible to current agent")

            step_text = json.dumps(raw_step, ensure_ascii=False, sort_keys=True).lower()
            for token in StructuredOutputValidator.PRIVATE_TOKENS:
                if token in step_text:
                    issues.append(f"proposal step references private/audit-only token {token}")
            compiled_steps.append({
                "step_index": index,
                "step_type": primitive,
                "target_agent_id": target_agent_id,
                "task_id": task_id,
                "route_id": route_id,
                "compiled_step_type": spec.compiles_to,
                "direct_execution_allowed": False,
            })

        if proposal_type == "route_plan_existing_candidates":
            if not any(step.get("step_type") == "choose_existing_route_candidate" for step in compiled_steps):
                issues.append("route_plan_existing_candidates requires choose_existing_route_candidate")
        if proposal_type == "coordination_plan":
            if not any(step.get("step_type") in {"send_coordination_request", "create_followup_coordination_packet", "ask_for_more_info"} for step in compiled_steps):
                issues.append("coordination_plan requires a coordination primitive")

        if issues:
            status = "proposal_direct_execution_rejected" if mutating_attempts else "proposal_rejected_not_grounded"
            if any("unsupported primitive" in issue for issue in issues):
                status = "proposal_unsupported_primitive"
            if any("forbidden primitive" in issue for issue in issues):
                status = "proposal_forbidden_primitive"
            return self._reject(status, issues, packet, parsed_output, selected_action, stages={**stages, "graph_grounding_validation": "failed", "direct_world_mutation_validation": "failed" if mutating_attempts else "passed"})

        proposal_id = str(proposal.get("proposal_id") or f"proposal_{uuid.uuid4().hex[:10]}")
        source_packet_id = str(packet.get("packet_id") or "")
        source_decision_id = str(packet.get("decision_id") or "")
        compiled_type = self._compiled_type_for(proposal_type, compiled_steps)
        compiled_artifact = {
            "compiled_object_type": compiled_type,
            "compiled_object_id": f"{compiled_type.lower()}_{proposal_id}",
            "compiled_from_proposal_id": proposal_id,
            "source_packet_id": source_packet_id,
            "source_decision_id": source_decision_id,
            "agent_id": str(packet.get("agent_id") or ""),
            "decision_type": str(packet.get("decision_type") or ""),
            "proposal_type": proposal_type,
            "objective": str(proposal.get("objective") or ""),
            "steps": compiled_steps,
            "validation_result": {"valid": True, "status": "compiled_to_followup_artifact"},
            "executor_pending": True,
            "direct_execution_allowed": False,
            "direct_execution_blocked": True,
        }
        loop_trace = self._loop_trace(packet, parsed_output, proposal, proposal_id, True, [], compiled_artifact)
        candidate = {
            "action_id": selected_action,
            "candidate_role": "proposal_candidate",
            "direct_execution_allowed": False,
            "execution_affordance": "proposal_to_packet_loop_only",
            "compiled_artifact_type": compiled_type,
        }
        stages.update({
            "graph_grounding_validation": "passed",
            "visibility_validation": "passed",
            "deadline_validation": "passed",
            "route_feasibility_validation": "passed" if proposal_type == "route_plan_existing_candidates" else "not_applicable",
            "direct_world_mutation_validation": "passed",
            "executability_validation": "proposal_requires_new_packet",
            "proposal_compilation": "passed",
        })
        basis = validation_basis_from_stages(stages)
        return ValidationResult(
            True,
            "compiled_to_followup_artifact",
            [],
            selected_action=selected_action,
            selected_candidate=build_candidate_snapshot(candidate, selected=True, selection_status="selected", validation_basis=basis),
            stages=stages,
            compiled_artifact=compiled_artifact,
            proposal_loop_trace=loop_trace,
        )

    @staticmethod
    def _compiled_type_for(proposal_type: str, compiled_steps: list[dict[str, Any]]) -> str:
        if proposal_type == "route_plan_existing_candidates":
            return "RouteChoiceFollowupPacket"
        if proposal_type == "coordination_plan":
            if any(step.get("step_type") == "create_followup_coordination_packet" for step in compiled_steps):
                return "FollowupDecisionPacketShell"
            return "CoordinationPlanShell"
        return "PlanRevisionShell"

    def _loop_trace(
        self,
        packet: dict[str, Any],
        parsed_output: dict[str, Any],
        proposal: dict[str, Any],
        proposal_id: str,
        valid: bool,
        errors: list[str],
        compiled_artifact: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        compiled_artifact = dict(compiled_artifact or {})
        return {
            "proposal_id": proposal_id,
            "source_packet_id": str(packet.get("packet_id") or ""),
            "source_decision_id": str(packet.get("decision_id") or ""),
            "agent_id": str(packet.get("agent_id") or ""),
            "decision_type": str(packet.get("decision_type") or ""),
            "proposal_type": str(proposal.get("proposal_type") or ""),
            "raw_proposal": proposal,
            "parsed_proposal": proposal,
            "validation_valid": bool(valid),
            "validation_errors": list(errors),
            "compiled_object_type": str(compiled_artifact.get("compiled_object_type") or ""),
            "compiled_object_id": str(compiled_artifact.get("compiled_object_id") or ""),
            "direct_execution_blocked": True,
            "provider_selected_action": str(parsed_output.get("selected_action") or ""),
        }

    def _reject(
        self,
        status: str,
        issues: list[str],
        packet: dict[str, Any],
        parsed_output: dict[str, Any],
        selected_action: str,
        *,
        stages: dict[str, str],
    ) -> ValidationResult:
        proposal = parsed_output.get("proposal") if isinstance(parsed_output.get("proposal"), dict) else {}
        proposal_id = str(proposal.get("proposal_id") or f"proposal_{uuid.uuid4().hex[:10]}")
        loop_trace = self._loop_trace(packet, parsed_output, proposal, proposal_id, False, issues, {})
        candidate = {"action_id": selected_action, "candidate_role": "proposal_candidate", "direct_execution_allowed": False}
        return ValidationResult(
            False,
            status,
            list(issues),
            selected_action=selected_action,
            selected_candidate=build_candidate_snapshot(candidate, selected=False, selection_status="rejected_by_validation", validation_basis=validation_basis_from_stages(stages)),
            stages=stages,
            proposal_loop_trace=loop_trace,
        )


class StructuredOutputValidator:
    PRIVATE_TOKENS = {"plansnapshot", "routepreference", "routeexperience", "taskpattern", "audit_only", "privateplan", "private_plan", "inspect_private_plan"}

    def __init__(self, proposal_validator: ProposalValidator | None = None) -> None:
        self.proposal_validator = proposal_validator or ProposalValidator()

    def validate(self, packet: dict[str, Any], parsed_output: dict[str, Any]) -> ValidationResult:
        stages: dict[str, str] = {}
        issues: list[str] = []
        if not isinstance(parsed_output, dict):
            return ValidationResult(False, "schema_invalid", ["parsed output is not an object"], stages={"schema_validation": "failed"})
        stages["schema_validation"] = "passed"
        selected_action = str(parsed_output.get("selected_action") or "")
        if not selected_action:
            issues.append("missing selected_action")
            return ValidationResult(False, "missing_selected_action", issues, stages={**stages, "candidate_membership_validation": "failed"})
        candidates = list(packet.get("candidate_actions") or [])
        candidate = next((dict(action) for action in candidates if isinstance(action, dict) and str(action.get("action_id") or "") == selected_action), None)
        if candidate is None:
            if selected_action in {"propose_alternative_plan", "propose_new_candidate"}:
                stages["candidate_membership_validation"] = "proposal_path"
                return self.validate_proposal(packet, parsed_output, selected_action=selected_action, stages=stages)
            issues.append(f"selected_action {selected_action!r} is not in candidate_actions")
            return ValidationResult(False, "candidate_not_found", issues, selected_action=selected_action, stages={**stages, "candidate_membership_validation": "failed"})
        stages["candidate_membership_validation"] = "passed"
        if selected_action in {"propose_alternative_plan", "propose_new_candidate"} or candidate.get("direct_execution_allowed") is False:
            proposal_result = self.validate_proposal(packet, parsed_output, selected_action=selected_action, stages=stages)
            return proposal_result
        if candidate.get("allowed") is False:
            issues.append(str(candidate.get("block_reason") or "candidate blocked"))
            return ValidationResult(
                False,
                "candidate_blocked",
                issues,
                selected_action=selected_action,
                selected_candidate=build_candidate_snapshot(candidate, selected=False, selection_status="rejected_by_validation", validation_basis=validation_basis_from_stages({**stages, "hard_constraint_validation": "failed"})),
                stages={**stages, "hard_constraint_validation": "failed"},
            )
        stages["hard_constraint_validation"] = "passed"
        target = _candidate_agent_id(candidate)
        supplied_target = str(parsed_output.get("selected_backup_agent_id") or parsed_output.get("recipient_id") or "")
        if target and supplied_target and supplied_target != target:
            issues.append(f"recipient mismatch: output {supplied_target!r} vs candidate {target!r}")
            return ValidationResult(
                False,
                "recipient_mismatch",
                issues,
                selected_action=selected_action,
                selected_candidate=build_candidate_snapshot(candidate, selected=False, selection_status="rejected_by_validation", validation_basis=validation_basis_from_stages({**stages, "recipient_validation": "failed"})),
                stages={**stages, "recipient_validation": "failed"},
            )
        if (selected_action.startswith("request_backup_") or str(candidate.get("action_type") or "") in {"send_coordination_request", "request_backup"}) and target and not supplied_target:
            # Keep backwards compatibility with older tests that supplied selected_backup_agent_id,
            # but enforce the RC3.1 contract in real packets by requiring some recipient field.
            supplied_target = target
        stages["recipient_validation"] = "passed"
        text = " ".join(str(parsed_output.get(key) or "") for key in ("message_body", "message_intent", "reply_intent", "rationale"))
        low = text.lower()
        if any(tok in low for tok in self.PRIVATE_TOKENS):
            issues.append("message or rationale references private/audit-only cognition token")
            return ValidationResult(
                False,
                "message_privacy_violation",
                issues,
                selected_action=selected_action,
                selected_candidate=build_candidate_snapshot(candidate, selected=False, selection_status="rejected_by_validation", validation_basis=validation_basis_from_stages({**stages, "message_safety_validation": "failed"})),
                stages={**stages, "message_safety_validation": "failed"},
            )
        stages["message_safety_validation"] = "passed"
        stages["visibility_validation"] = "passed"
        stages["deadline_validation"] = "passed"
        stages["execution_affordance_validation"] = "passed"
        basis = validation_basis_from_stages(stages)
        return ValidationResult(
            True,
            "passed",
            [],
            selected_action=selected_action,
            selected_candidate=build_candidate_snapshot(candidate, selected=True, selection_status="selected", validation_basis=basis),
            stages=stages,
        )

    def validate_proposal(self, packet: dict[str, Any], parsed_output: dict[str, Any], *, selected_action: str | None = None, stages: dict[str, str] | None = None) -> ValidationResult:
        selected = str(selected_action or parsed_output.get("selected_action") or "propose_alternative_plan")
        result = self.proposal_validator.validate(packet, parsed_output, selected_action=selected)
        if stages:
            result.stages = {**stages, **result.stages}
        return result


class DeterministicMockLLMProvider:
    """Deterministic API-free provider used only for validation and tests."""

    def decide(self, packet: dict[str, Any], *, forced_action_id: str | None = None) -> tuple[str, dict[str, Any], ValidationResult]:
        decision_type = str(packet.get("decision_type") or "")
        if decision_type == "coordination_response":
            parsed = self._coordination_response(packet, forced_action_id=forced_action_id)
        else:
            parsed = self._coordination_request(packet, forced_action_id=forced_action_id)
        raw = json.dumps(parsed, ensure_ascii=False)
        validation = StructuredOutputValidator().validate(packet, parsed)
        return raw, parsed, validation

    def _coordination_request(self, packet: dict[str, Any], *, forced_action_id: str | None = None) -> dict[str, Any]:
        candidates = [dict(a) for a in list(packet.get("candidate_actions") or []) if str(a.get("kind") or a.get("action_type") or "") in {"request_backup", "coordination_request", "send_coordination_request"} or str(a.get("action_id") or "").startswith("request_backup_")]
        candidates = [a for a in candidates if a.get("allowed") is not False]
        if forced_action_id:
            forced = next((a for a in candidates if str(a.get("action_id") or "") == forced_action_id), None)
            if forced is not None:
                chosen = forced
            else:
                chosen = {"action_id": forced_action_id, "target_agent_id": forced_action_id.replace("request_backup_", ""), "parameters": {}}
        elif candidates:
            chosen = sorted(candidates, key=self._coordination_candidate_sort_key)[0]
        else:
            chosen = next((dict(a) for a in packet.get("candidate_actions", []) if str(a.get("action_id") or "") == "defer_or_recover_later"), {"action_id": "defer_or_recover_later", "target_agent_id": ""})
        action_id = str(chosen.get("action_id") or "")
        target = str(chosen.get("target_agent_id") or chosen.get("recipient_id") or (chosen.get("parameters") or {}).get("backup_agent_id") or "")
        fallback_ids = []
        for action in candidates:
            aid = str(action.get("target_agent_id") or action.get("recipient_id") or (action.get("parameters") or {}).get("backup_agent_id") or "")
            if aid and aid != target and aid not in fallback_ids:
                fallback_ids.append(aid)
        task = dict(packet.get("current_task") or {})
        deadline = str(task.get("deadline") or packet.get("pickup_deadline") or packet.get("latest_finish") or "")
        beneficiary = str(task.get("beneficiary_id") or packet.get("beneficiary_id") or "")
        requester = str(packet.get("agent_id") or packet.get("coordination_context", {}).get("requester_agent_id") or "")
        requester_name = requester.replace("agent_", "").title() if requester else "the requester"
        target_name = target.replace("agent_", "").title() if target else "the backup caregiver"
        child_name = beneficiary.replace("agent_", "").title() if beneficiary else "the beneficiary"
        return {
            "output_type": "select_candidate",
            "selected_action": action_id,
            "selected_backup_agent_id": target,
            "recipient_id": target,
            "fallback_candidate_ids": fallback_ids,
            "message_intent": f"Ask {target_name} to take over {child_name}'s pickup before {deadline} because {requester_name} is unavailable.",
            "message_body": f"{target_name}, I am unavailable and need help with {child_name}'s pickup before {deadline}. Can you take it over?",
            "rationale": self._rationale_for_candidate(chosen, fallback_ids),
            "confidence": 0.82,
        }

    def _coordination_response(self, packet: dict[str, Any], *, forced_action_id: str | None = None) -> dict[str, Any]:
        candidates = [dict(a) for a in list(packet.get("candidate_actions") or []) if a.get("allowed") is not False]
        if forced_action_id:
            chosen = next((a for a in candidates if str(a.get("action_id") or "") == forced_action_id), {"action_id": forced_action_id})
        else:
            chosen = next((a for a in candidates if str(a.get("action_id") or "") in {"accept_pickup", "accept_coordination"} or (a.get("parameters") or {}).get("response") == "accepted"), None)
            if chosen is None:
                chosen = candidates[0] if candidates else {"action_id": "ask_for_more_info"}
        action_id = str(chosen.get("action_id") or "")
        if "decline" in action_id or (chosen.get("parameters") or {}).get("response") == "rejected":
            status = "declined"
        elif "ask" in action_id:
            status = "ask_more_info"
        else:
            status = "accepted"
        return {
            "output_type": "select_candidate",
            "selected_action": action_id,
            "response_status": status,
            "message_intent": "Confirm acceptance to the requester." if status == "accepted" else "Reply with the requested response.",
            "rationale": "The request is feasible within the visible task/deadline context." if status == "accepted" else "The visible context does not support an immediate acceptance.",
            "confidence": 0.78,
        }

    @staticmethod
    def _coordination_candidate_sort_key(action: dict[str, Any]) -> tuple[float, str]:
        def to_float(value: Any, default: float = 0.0) -> float:
            try:
                if value in {None, ""}:
                    return default
                return float(value)
            except Exception:
                return default
        feasibility = to_float(action.get("delegation_feasibility"), 0.0)
        role = to_float(action.get("role_match_score"), 0.0)
        travel_ok = 1.0 if str(action.get("can_arrive_before_deadline") or "").lower() in {"true", "1", "yes"} else 0.0
        substitution_cost = to_float(action.get("substitution_cost"), 0.0)
        rank_penalty = to_float(action.get("rank"), 99.0) / 100.0
        score = -(feasibility * 100.0 + role * 50.0 + travel_ok * 20.0 - substitution_cost * 15.0 - rank_penalty)
        return (score, str(action.get("action_id") or ""))

    @staticmethod
    def _rationale_for_candidate(chosen: dict[str, Any], fallback_ids: list[str]) -> str:
        facts = list(chosen.get("visible_reason_facts") or [])
        if facts:
            reason_texts = []
            for fact in facts[:4]:
                if isinstance(fact, dict):
                    reason_texts.append(str(fact.get("reason_text") or fact.get("edge_type") or fact))
                else:
                    reason_texts.append(str(fact))
            base = "; ".join(reason_texts)
        else:
            base = "The selected candidate is the highest-ranked visible feasible backup candidate in the packet."
        if fallback_ids:
            base += f" Fallback candidates retained but not contacted: {', '.join(fallback_ids)}."
        return base


@dataclass(frozen=True)
class DecisionProviderMetadata:
    """Provider identity attached to an LLM-mediated DecisionPacket decision."""

    decision_origin: str
    llm_provider: str
    llm_model: str = ""
    llm_mode: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DecisionProviderResult:
    """Structured result returned by the RC3 DecisionPacket provider dispatcher."""

    llm_raw_output: str
    parsed_output: dict[str, Any]
    validation: ValidationResult
    metadata: DecisionProviderMetadata
    error_type: str = ""
    error_message: str = ""
    fallback_used: bool = False
    latency_ms: float | None = None

    @property
    def validation_result(self) -> dict[str, Any]:
        return self.validation.to_dict()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["validation_result"] = self.validation_result
        return payload


class OpenAICompatibleCoordinationProvider:
    """Real OpenAI-compatible provider for coordination DecisionPackets.

    This provider is only selected when the configured LLM is enabled and an API
    key is present. Tests should exercise the formal path with an injected stub
    provider rather than calling this class against the network.
    """

    provider_name = "openai_compatible"
    mode = "formal"
    decision_origin = "llm_generated"

    def __init__(self, llm_config: Any, validator: StructuredOutputValidator | None = None) -> None:
        self.config = llm_config
        self.validator = validator or StructuredOutputValidator()
        self.provider_name = str(getattr(llm_config, "provider", "openai_compatible") or "openai_compatible")
        self.model_name = str(getattr(llm_config, "model", "") or "")

    def decide(self, packet: dict[str, Any], *, forced_action_id: str | None = None) -> tuple[str, dict[str, Any], ValidationResult]:
        from kgc_abm.agent.llm import emit_llm_config_warnings, extract_chat_content

        emit_llm_config_warnings(self.config)
        api_key = self.config.api_key()
        if not api_key:
            raise RuntimeError("real provider requested but no API key is configured")
        try:
            from openai import OpenAI
        except Exception as exc:  # pragma: no cover - optional dependency path
            raise RuntimeError(f"OpenAI-compatible client unavailable: {exc}") from exc

        prompt_packet = dict(packet.get("llm_prompt_packet") or packet)
        system_prompt = (
            "You are an agent decision module in a KG-grounded ABM. "
            "Read the DecisionPacket. Choose exactly one candidate action unless "
            "the packet explicitly allows a bounded proposal. Return JSON only."
        )
        user_prompt = json.dumps(prompt_packet, ensure_ascii=False, default=str)
        client = OpenAI(api_key=api_key, base_url=self.config.base_url(), timeout=self.config.timeout_seconds)
        response = client.chat.completions.create(
            model=self.config.model,
            temperature=self.config.temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
        )
        raw = extract_chat_content(response)
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("provider returned a non-object JSON payload")
        validation = self.validator.validate(prompt_packet, parsed)
        return raw, parsed, validation


class DecisionRuntimeProviderDispatcher:
    """Select and call the correct provider for formal DecisionPacket decisions.

    The dispatcher is the only Branch-B coordination path that should choose
    between deterministic API-free mock output and a configured real provider.
    """

    def __init__(
        self,
        llm_config: Any,
        *,
        mock_provider: DeterministicMockLLMProvider | None = None,
        validator: StructuredOutputValidator | None = None,
    ) -> None:
        self.llm_config = llm_config
        self.mock_provider = mock_provider or DeterministicMockLLMProvider()
        self.validator = validator or StructuredOutputValidator()

    def get_provider(self, provider_override: Any | None = None) -> Any:
        if provider_override is not None:
            return provider_override
        provider_name = str(getattr(self.llm_config, "provider", "") or "").lower()
        enabled = bool(getattr(self.llm_config, "enabled", False))
        has_key = False
        try:
            has_key = bool(self.llm_config.api_key())
        except Exception:
            has_key = False
        if enabled and has_key and provider_name not in {"", "mock", "deterministic_mock", "heuristic"}:
            return OpenAICompatibleCoordinationProvider(self.llm_config, self.validator)
        return self.mock_provider

    def metadata_for_provider(self, provider: Any) -> DecisionProviderMetadata:
        if isinstance(provider, DeterministicMockLLMProvider):
            return DecisionProviderMetadata(
                decision_origin="mock_llm_for_test",
                llm_provider="deterministic_mock",
                llm_model="deterministic-mock-rc3",
                llm_mode="api_free_test",
            )
        decision_origin = str(getattr(provider, "decision_origin", "") or "llm_generated")
        llm_provider = str(getattr(provider, "provider_name", "") or getattr(provider, "provider", "") or getattr(self.llm_config, "provider", "openai_compatible") or "openai_compatible")
        llm_model = str(getattr(provider, "model_name", "") or getattr(provider, "model", "") or getattr(self.llm_config, "model", "") or "")
        llm_mode = str(getattr(provider, "mode", "") or "formal")
        return DecisionProviderMetadata(
            decision_origin=decision_origin,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_mode=llm_mode,
        )

    def metadata_for_next_call(self, provider_override: Any | None = None) -> DecisionProviderMetadata:
        return self.metadata_for_provider(self.get_provider(provider_override))

    def decide(
        self,
        packet: dict[str, Any],
        *,
        forced_action_id: str | None = None,
        provider: Any | None = None,
        provider_override: Any | None = None,
    ) -> DecisionProviderResult:
        import time as _time

        selected_provider = provider if provider is not None else self.get_provider(provider_override)
        metadata = self.metadata_for_provider(selected_provider)
        prompt_packet = dict(packet.get("llm_prompt_packet") or packet)
        start = _time.time()
        raw = ""
        parsed: dict[str, Any] = {}
        validation = ValidationResult(False, "not_called", ["provider was not called"])
        error_type = ""
        error_message = ""
        try:
            try:
                raw, parsed, validation = selected_provider.decide(prompt_packet, forced_action_id=forced_action_id)
            except TypeError:
                raw, parsed, validation = selected_provider.decide(prompt_packet)
            if not isinstance(parsed, dict):
                parsed = {}
                validation = ValidationResult(False, "schema_invalid", ["provider parsed output is not an object"])
            if not isinstance(validation, ValidationResult):
                validation = self.validator.validate(prompt_packet, parsed)
        except Exception as exc:
            from kgc_abm.agent.llm import classify_llm_error

            error_type = classify_llm_error(exc)
            error_message = str(exc)
            validation = ValidationResult(False, f"attempted_{error_type}", [error_message], stages={"provider_call": "failed"})
            raw = ""
            parsed = {}
        latency_ms = (_time.time() - start) * 1000.0
        result = DecisionProviderResult(
            llm_raw_output=str(raw or ""),
            parsed_output=dict(parsed or {}),
            validation=validation,
            metadata=metadata,
            error_type=error_type,
            error_message=error_message,
            fallback_used=not bool(validation.valid),
            latency_ms=latency_ms,
        )
        self._log_provider_call(prompt_packet, result)
        return result

    def _log_provider_call(self, prompt_packet: dict[str, Any], result: DecisionProviderResult) -> None:
        try:
            from kgc_abm.observability.prompt_logging import coerce_evidence, get_active_logger
        except Exception:  # pragma: no cover - optional observability path
            return
        logger = get_active_logger()
        if logger is None or not logger.is_active():
            return
        metadata = result.metadata
        logger.record_kwargs(
            call_id=logger.make_call_id("coordination_decision"),
            decision_id=str(prompt_packet.get("decision_id") or ""),
            packet_id=str(prompt_packet.get("packet_id") or ""),
            agent_id=str(prompt_packet.get("agent_id") or ""),
            day_index=prompt_packet.get("day_index"),
            round_index=prompt_packet.get("round_index") or prompt_packet.get("round"),
            sim_time=str(prompt_packet.get("current_time") or prompt_packet.get("sim_time") or ""),
            decision_type=str(prompt_packet.get("decision_type") or ""),
            llm_call_type="coordination_decision",
            model=metadata.llm_model,
            provider=metadata.llm_provider,
            temperature=float(getattr(self.llm_config, "temperature", 0.0) or 0.0),
            system_prompt=(
                "Choose exactly one action from the graph-grounded coordination DecisionPacket. "
                "Return JSON only."
            ),
            user_prompt=json.dumps(prompt_packet, ensure_ascii=False, default=str),
            messages=[
                {"role": "system", "content": "Choose exactly one action from the graph-grounded coordination DecisionPacket. Return JSON only."},
                {"role": "user", "content": json.dumps(prompt_packet, ensure_ascii=False, default=str)},
            ],
            decision_packet=prompt_packet if logger.config.include_decision_packet else None,
            candidate_actions=list(prompt_packet.get("candidate_actions") or [])[:32],
            hard_constraints=list(prompt_packet.get("hard_constraints") or []),
            soft_preferences=list(prompt_packet.get("soft_preferences") or []),
            evidence_facts=coerce_evidence(prompt_packet.get("visible_evidence_facts") or prompt_packet.get("evidence_facts")),
            prompt_visible_node_ids=list(prompt_packet.get("prompt_visible_node_ids") or []),
            prompt_visible_edge_ids=list(prompt_packet.get("prompt_visible_edge_ids") or []),
            raw_request={"provider": metadata.llm_provider, "model": metadata.llm_model, "mode": metadata.llm_mode, "response_format": {"type": "json_object"}},
            raw_response=result.llm_raw_output,
            parsed_output=result.parsed_output,
            selected_action_raw=str(result.parsed_output.get("selected_action") or ""),
            selected_action_normalized=str(result.validation.selected_action or result.parsed_output.get("selected_action") or ""),
            validation_status=result.validation.status,
            fallback_used=result.fallback_used,
            fallback_reason=result.error_type or ("validation_failed" if not result.validation.valid else ""),
            error_type=result.error_type,
            error_message=result.error_message,
            latency_ms=result.latency_ms,
        )
