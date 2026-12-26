from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields
from datetime import datetime, timezone
from typing import Any

from .enums import ActionKind, ClaimStatus, CoordinationAcceptance, DecisionType, EventSeverity


JSONDict = dict[str, Any]


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class NodeRecord:
    id: str
    labels: list[str]
    properties: JSONDict = field(default_factory=dict)
    created_at: str = field(default_factory=utcnow_iso)
    updated_at: str = field(default_factory=utcnow_iso)

    def to_dict(self) -> JSONDict:
        payload = asdict(self)
        return payload

    @classmethod
    def from_dict(cls, payload: JSONDict) -> "NodeRecord":
        return cls(
            id=str(payload["id"]),
            labels=list(payload.get("labels", [])),
            properties=dict(payload.get("properties", {})),
            created_at=str(payload.get("created_at", utcnow_iso())),
            updated_at=str(payload.get("updated_at", utcnow_iso())),
        )


@dataclass
class EdgeRecord:
    id: str
    source: str
    target: str
    type: str
    properties: JSONDict = field(default_factory=dict)
    created_at: str = field(default_factory=utcnow_iso)
    updated_at: str = field(default_factory=utcnow_iso)

    def to_dict(self) -> JSONDict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: JSONDict) -> "EdgeRecord":
        return cls(
            id=str(payload["id"]),
            source=str(payload["source"]),
            target=str(payload["target"]),
            type=str(payload["type"]),
            properties=dict(payload.get("properties", {})),
            created_at=str(payload.get("created_at", utcnow_iso())),
            updated_at=str(payload.get("updated_at", utcnow_iso())),
        )


@dataclass
class TravelLeg:
    origin_place: str
    destination_place: str
    route_ids: list[str]
    travel_minutes: int
    departure_time: str
    arrival_time: str

    def to_dict(self) -> JSONDict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: JSONDict) -> "TravelLeg":
        return cls(**payload)


@dataclass
class TaskState:
    task_id: str
    name: str
    task_type: str
    destination_place: str
    earliest_start: str
    latest_finish: str
    priority_level: int
    deadline_rigidity: float
    failure_cost: float
    beneficiary_id: str | None = None
    responsibility_id: str = ""
    child_id: str = ""
    deadline_type: str = ""
    facility_id: str = ""
    origin_place: str = ""
    arrival_deadline: str = ""
    shift_end: str = ""
    latest_departure: str = ""
    pickup_start: str = ""
    pickup_deadline: str = ""
    latest_safe_departure: str = ""
    auto_generated_task: bool = False
    child_attached: bool = False
    escort_group_id: str = ""
    status: str = "pending"
    assigned_to: str | None = None
    selected_route_ids: list[str] = field(default_factory=list)
    current_plan_note: str = ""
    obligation_strength: float = 0.6
    responsibility_criticality: float = 0.6
    transferability: float = 0.3
    blocking_reason: str | None = None
    route_reliability: float = 1.0
    delegated_to: str | None = None
    delegated_task_id: str | None = None
    coordination_id: str | None = None
    resolved_by: str | None = None
    handoff_committed_at: str | None = None
    source_task_id: str | None = None
    handoff_coordination_id: str | None = None
    is_future_task: bool = False

    def to_dict(self) -> JSONDict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: JSONDict) -> "TaskState":
        return cls(**payload)


@dataclass
class PlanSnapshotState:
    plan_id: str
    agent_id: str
    day_index: int
    generated_at: str
    task_ids: list[str]
    summary: str

    def to_dict(self) -> JSONDict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: JSONDict) -> "PlanSnapshotState":
        return cls(**payload)


@dataclass
class CoordinationState:
    episode_id: str
    task_id: str
    requester_id: str
    target_id: str
    beneficiary_id: str | None
    created_at: str
    available_backups: list[str] = field(default_factory=list)
    delegation_feasibility: float = 0.0
    acceptance_status: CoordinationAcceptance = CoordinationAcceptance.PENDING
    coordination_load: float = 0.0
    unresolved_dependencies: list[str] = field(default_factory=list)
    substitution_cost: float = 0.0
    role_match_score: float = 0.0
    handoff_deadline: str = ""
    evidence_claim_ids: list[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> JSONDict:
        payload = asdict(self)
        payload["acceptance_status"] = self.acceptance_status.value
        return payload

    @classmethod
    def from_dict(cls, payload: JSONDict) -> "CoordinationState":
        raw = dict(payload)
        raw["acceptance_status"] = CoordinationAcceptance(raw.get("acceptance_status", "pending"))
        return cls(**raw)


@dataclass
class AgentState:
    agent_id: str
    name: str
    household_id: str
    archetype: str
    current_place: str
    home_place: str
    role_tags: list[str]
    mobility_preference: str
    work_place: str | None = None
    subscribed_channels: list[str] = field(default_factory=list)
    daily_tasks: list[TaskState] = field(default_factory=list)
    plan_history: list[PlanSnapshotState] = field(default_factory=list)
    active_task_id: str | None = None
    travel_leg: TravelLeg | None = None
    unavailable_until: str | None = None
    unavailable_from: str | None = None
    unavailable_reason: str | None = None
    inbox_message_ids: list[str] = field(default_factory=list)
    known_claim_ids: list[str] = field(default_factory=list)
    belief_state: JSONDict = field(default_factory=dict)
    claim_review_state: JSONDict = field(default_factory=dict)
    last_active_subgraph: JSONDict = field(default_factory=dict)
    last_decision_packet: JSONDict = field(default_factory=dict)
    coordination_load: float = 0.0
    route_familiarity: JSONDict = field(default_factory=dict)
    habit_scores: JSONDict = field(default_factory=dict)
    trust_overrides: JSONDict = field(default_factory=dict)
    current_guardian: str = ""
    escort_group_id: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> JSONDict:
        payload = asdict(self)
        payload["daily_tasks"] = [task.to_dict() for task in self.daily_tasks]
        payload["plan_history"] = [plan.to_dict() for plan in self.plan_history]
        payload["travel_leg"] = self.travel_leg.to_dict() if self.travel_leg else None
        return payload

    @classmethod
    def from_dict(cls, payload: JSONDict) -> "AgentState":
        raw = dict(payload)
        raw["daily_tasks"] = [TaskState.from_dict(item) for item in raw.get("daily_tasks", [])]
        raw["plan_history"] = [PlanSnapshotState.from_dict(item) for item in raw.get("plan_history", [])]
        if raw.get("travel_leg"):
            raw["travel_leg"] = TravelLeg.from_dict(raw["travel_leg"])
        # v5.2: tolerate older checkpoints that may not carry the
        # `unavailable_from` / `unavailable_reason` fields. Missing keys are
        # fine because the dataclass supplies defaults; extra keys on disk
        # would raise TypeError, so we drop anything we do not know about.
        allowed = {f.name for f in fields(cls)}
        cleaned = {k: v for k, v in raw.items() if k in allowed}
        return cls(**cleaned)


@dataclass
class EventState:
    event_id: str
    name: str
    event_type: str
    severity: EventSeverity
    description: str
    starts_at: str
    ends_at: str | None = None
    route_ids: list[str] = field(default_factory=list)
    place_ids: list[str] = field(default_factory=list)
    resource_ids: list[str] = field(default_factory=list)
    source_agent_id: str | None = None
    source_type: str = "system"
    active: bool = False
    emitted_message_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> JSONDict:
        payload = asdict(self)
        payload["severity"] = self.severity.value
        return payload

    @classmethod
    def from_dict(cls, payload: JSONDict) -> "EventState":
        raw = dict(payload)
        raw["severity"] = EventSeverity(raw.get("severity", "low"))
        return cls(**raw)


@dataclass
class DecisionPacket:
    agent_id: str
    decision_type: DecisionType
    trigger: str
    current_problem: str
    current_time: str
    agent_role_summary: str
    active_subgraph_types: list[str]
    top_facts: list[JSONDict]
    hard_constraints: list[str]
    soft_preferences: list[str]
    candidate_actions: list[JSONDict]
    # RC2.1: coordination_request materialization metadata.
    # These fields are optional for legacy packets but are first-class for
    # engine/materialized handoff decisions so downstream trace readers do not
    # have to infer origin/selection from CSV-only rows.
    decision_id: str = ""
    decision_origin: str = ""  # llm_generated | policy_routed | engine_synthetic
    selected_action: str = ""
    selected_backup_agent_id: str = ""
    fallback_candidate_ids: list[str] = field(default_factory=list)
    beneficiary_id: str = ""
    coordination_id: str = ""
    message_id: str = ""
    source_task_id: str = ""
    replacement_task_id: str = ""
    delegated_task_id: str = ""
    candidate_backup_agent_ids: list[str] = field(default_factory=list)
    coordination_type: str = ""
    graph_delta_ids: list[str] = field(default_factory=list)
    execution_action: JSONDict = field(default_factory=dict)
    current_place: str = ""
    task_id: str = ""
    task_name: str = ""
    task_type: str = ""
    earliest_start: str = ""
    latest_finish: str = ""
    estimated_arrival_time: str = ""
    estimated_travel_minutes: int | str = ""
    deadline_margin_minutes: int | str = ""
    safety_buffer_minutes: int | str = ""
    latest_safe_departure_time: str = ""
    wait_one_tick_arrival_time: str = ""
    will_be_late_if_wait: bool | str = ""
    task_window_state: str = ""
    target_facility: str = ""
    facility_open_time: str = ""
    facility_close_time: str = ""
    agent_shift_end: str = ""
    student_arrival_deadline: str = ""
    pickup_start: str = ""
    pickup_deadline: str = ""
    risk_level: str = ""
    related_claim_ids: list[str] = field(default_factory=list)
    related_event_ids: list[str] = field(default_factory=list)
    related_coordination_ids: list[str] = field(default_factory=list)
    affected_route_ids: list[str] = field(default_factory=list)
    route_disruption_summary: JSONDict = field(default_factory=dict)
    availability_disruption_summary: JSONDict = field(default_factory=dict)
    route_candidate_reason: JSONDict = field(default_factory=dict)
    claim_review_needed: bool = False
    claim_review_reason: str = ""
    already_reviewed_claim_ids: list[str] = field(default_factory=list)
    new_or_updated_claim_ids: list[str] = field(default_factory=list)
    reviewed_claim_ids: list[str] = field(default_factory=list)
    claim_review_cooldown_active: bool = False
    claim_review_state_key: str = ""
    claim_review_suppressed_claim_ids: list[str] = field(default_factory=list)
    route_candidates: list[JSONDict] = field(default_factory=list)
    active_evidence: list[JSONDict] = field(default_factory=list)
    historical_evidence: list[JSONDict] = field(default_factory=list)
    soft_context: list[JSONDict] = field(default_factory=list)
    source_trust_evidence: list[JSONDict] = field(default_factory=list)
    claim_confidence_evidence: list[JSONDict] = field(default_factory=list)
    packet_id: str = ""
    selected_node_ids: list[str] = field(default_factory=list)
    selected_edge_ids: list[str] = field(default_factory=list)
    ranked_node_ids: list[str] = field(default_factory=list)
    ranked_edge_ids: list[str] = field(default_factory=list)
    evidence_node_ids: list[str] = field(default_factory=list)
    evidence_edge_ids: list[str] = field(default_factory=list)
    evidence_facts: list[JSONDict] = field(default_factory=list)
    full_evidence_node_ids: list[str] = field(default_factory=list)
    full_evidence_edge_ids: list[str] = field(default_factory=list)
    ranked_nodes: list[JSONDict] = field(default_factory=list)
    ranked_edges: list[JSONDict] = field(default_factory=list)
    subgraph_summaries: list[JSONDict] = field(default_factory=list)
    # RC1.8 visibility-control: keep audit evidence separate from the
    # LLM-visible prompt payload. The full packet can still be exported for
    # offline audit; the LLM prompt must use llm_prompt_packet.
    prompt_visible_node_ids: list[str] = field(default_factory=list)
    prompt_visible_edge_ids: list[str] = field(default_factory=list)
    audit_full_node_ids: list[str] = field(default_factory=list)
    audit_full_edge_ids: list[str] = field(default_factory=list)
    filtered_from_prompt_node_ids: list[str] = field(default_factory=list)
    filtered_from_prompt_edge_ids: list[str] = field(default_factory=list)
    filtered_from_prompt_reasons: list[JSONDict] = field(default_factory=list)
    # RC1.9 graph-semantic visibility: records the packet projection contract.
    # The full DecisionPacket remains the offline audit artifact, while
    # llm_prompt_packet is the prompt-view projection.
    visibility_projection_manifest: JSONDict = field(default_factory=dict)
    llm_prompt_packet: JSONDict = field(default_factory=dict)
    # RC3.0 LLM-mediated DecisionPacket Runtime additions.  These fields are
    # optional so legacy packets/checkpoints continue to deserialize.
    available_affordances: list[JSONDict] = field(default_factory=list)
    output_contract: JSONDict = field(default_factory=dict)
    decision_type_registry_entry: JSONDict = field(default_factory=dict)
    decision_origin_expected: str = ""
    llm_provider: str = ""
    llm_model: str = ""
    llm_mode: str = ""
    llm_call_type: str = ""
    llm_raw_output: str = ""
    parsed_output: JSONDict = field(default_factory=dict)
    validation_result: JSONDict = field(default_factory=dict)
    proposal_loop_trace: list[JSONDict] = field(default_factory=list)
    writeback_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> JSONDict:
        payload = asdict(self)
        payload["decision_type"] = self.decision_type.value
        return payload

    @classmethod
    def from_dict(cls, payload: JSONDict) -> "DecisionPacket":
        raw = dict(payload)
        raw["decision_type"] = DecisionType(raw["decision_type"])
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in allowed})


@dataclass
class DecisionEpisode:
    decision_id: str
    agent_id: str
    day: int
    round: int
    decision_type: str
    packet_id: str
    selected_action: str
    candidate_actions: list[JSONDict] = field(default_factory=list)
    decision_origin: str = ""
    llm_provider: str = ""
    llm_model: str = ""
    llm_mode: str = ""
    llm_call_type: str = ""
    llm_raw_output: str = ""
    parsed_output: JSONDict = field(default_factory=dict)
    validation_result: JSONDict = field(default_factory=dict)
    writeback_ids: list[str] = field(default_factory=list)
    hard_constraints_checked: list[str] = field(default_factory=list)
    soft_preferences_considered: list[str] = field(default_factory=list)
    used_node_ids: list[str] = field(default_factory=list)
    used_edge_ids: list[str] = field(default_factory=list)
    core_anchor_node_ids: list[str] = field(default_factory=list)
    supporting_evidence_node_ids: list[str] = field(default_factory=list)
    supporting_evidence_edge_ids: list[str] = field(default_factory=list)
    evidence_facts: list[JSONDict] = field(default_factory=list)
    full_evidence_node_ids: list[str] = field(default_factory=list)
    full_evidence_edge_ids: list[str] = field(default_factory=list)
    missing_core_anchors: list[str] = field(default_factory=list)
    rejected_actions: list[JSONDict] = field(default_factory=list)
    risk_assessment: str = ""
    fallback_plan: str = ""
    explanation: str = ""
    decision_mode: str = "heuristic"
    valid: bool = True
    validation_status: str = "valid"
    fallback_used: bool = False
    active_task_id: str = ""
    task_name: str = ""
    task_type: str = ""
    beneficiary_id: str = ""
    selected_route_ids: list[str] = field(default_factory=list)
    selected_route_names: list[str] = field(default_factory=list)
    related_event_ids: list[str] = field(default_factory=list)
    related_claim_ids: list[str] = field(default_factory=list)
    route_candidate_reason: JSONDict = field(default_factory=dict)
    route_disruption_summary: JSONDict = field(default_factory=dict)
    availability_disruption_summary: JSONDict = field(default_factory=dict)
    result: str = ""
    outcome: str = ""
    completed_on_time: bool = False
    deadline_missed: bool = False
    lateness_minutes: int = 0
    invalid_decision: bool = False
    short_rationale: str = ""
    episode_shell: JSONDict = field(default_factory=dict)
    evidence_detail_available: bool = True
    default_traversable: bool = True
    evidence_default_traversable: bool = False
    archived_for_default_traversal: bool = False
    drilldown_allowed_reasons: list[str] = field(default_factory=list)
    llm_proposed_action: str = ""
    executed_action: str = ""
    validator_override: bool = False
    override_reason: str = ""
    counterfactual_lateness_minutes: int = 0
    unsafe_proposal_penalty: float = 0.0
    learning_update_refs: list[str] = field(default_factory=list)

    def to_dict(self) -> JSONDict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: JSONDict) -> "DecisionEpisode":
        return cls(**dict(payload))


@dataclass
class ActionDecision:
    kind: ActionKind
    rationale: str
    confidence: float = 0.5
    parameters: JSONDict = field(default_factory=dict)
    follow_up: list[JSONDict] = field(default_factory=list)

    def to_dict(self) -> JSONDict:
        payload = asdict(self)
        payload["kind"] = self.kind.value
        return payload

    @classmethod
    def from_dict(cls, payload: JSONDict) -> "ActionDecision":
        raw = dict(payload)
        raw["kind"] = ActionKind(raw["kind"])
        return cls(**raw)


@dataclass
class ClaimState:
    claim_id: str
    proposition: str
    status: ClaimStatus
    confidence: float
    support_count: int
    contradiction_count: int
    source_diversity: int
    freshness: float
    related_event: str | None = None
    last_updated_at: str = field(default_factory=utcnow_iso)

    def to_dict(self) -> JSONDict:
        payload = asdict(self)
        payload["status"] = self.status.value
        return payload

    @classmethod
    def from_dict(cls, payload: JSONDict) -> "ClaimState":
        raw = dict(payload)
        raw["status"] = ClaimStatus(raw["status"])
        return cls(**raw)
