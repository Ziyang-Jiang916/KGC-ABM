from __future__ import annotations

import csv
import logging
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from kgc_abm.agent.decision_engine import ConstraintDecisionEngine
from kgc_abm.agent.decision_runtime import (
    DecisionRuntimeProviderDispatcher,
    DeterministicMockLLMProvider,
    StructuredOutputValidator,
    build_candidate_snapshot,
    coordination_request_output_contract,
    coordination_response_output_contract,
    default_coordination_affordances,
    default_decision_type_registry,
    normalize_candidate_role,
    normalize_selection_status,
    validation_basis_from_stages,
)
from kgc_abm.agent.planner import DecisionPacketBuilder
from kgc_abm.agent.social_trust_evidence import build_social_trust_evidence
from kgc_abm.agent.router import DecisionTypeRouter
from kgc_abm.config import BeliefRevisionConfig, DecisionEvidenceConfig, ExportConfig, ExperimentModeConfig, HabitPolicyConfig, LLMConfig, LoggingConfig, MaintenanceConfig, RuntimeConfig, ScoringConfig, SimulationConfig, SubgraphActivationConfig, SubgraphTraversalConfig, RetrievalControlConfig
from kgc_abm.developer.checkpoint import CheckpointManager
from kgc_abm.environment.communication import CommunicationManager
from kgc_abm.environment.events import EventManager
from kgc_abm.environment.temporal import event_temporal_status, is_event_active
from kgc_abm.environment.scenario import ScenarioBuilder, ScenarioRuntime
from kgc_abm.environment.world import EnvironmentModel
from kgc_abm.graph.export import Neo4jExporter
from kgc_abm.graph.overlay import BeliefOverlayManager
from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.graph.scoring import RelevanceScorer
from kgc_abm.graph.subgraph import SubgraphExtractor
from kgc_abm.graph.visibility import (
    VISIBILITY_POLICY_VERSION,
    edge_id_from_any,
    make_visibility_context_from_task,
    node_id_from_any,
    sanitize_records_for_agent,
)
from kgc_abm.maintenance.graph_revision import GraphRevisionEngine
from kgc_abm.maintenance.maintenance import MaintenanceEngine
from kgc_abm.maintenance.event_reflection import EventReflectionEngine, ReflectionRequest
from kgc_abm.model.enums import ActionKind, ClaimStatus, CoordinationAcceptance, DecisionType
from kgc_abm.model.records import ActionDecision, AgentState, CoordinationState, DecisionEpisode, DecisionPacket, TaskState, TravelLeg
from kgc_abm.utils import dump_json, ensure_dir, is_agent_unavailable, parse_clock_minutes, parse_dt, short_id, resolve_agent_id


LOGGER = logging.getLogger(__name__)


VALID_DECISION_STATUSES = {
    "ok",
    "accepted",
    "matched_candidate",
    "attempted_success",
    "repaired_success",
    "heuristic",
    "follow_up",
    "skipped_no_llm",
    "disabled",
    "disabled_no_api_key_or_not_enabled",
    "not_called",
}

INVALID_DECISION_STATUSES = {
    "attempted_invalid_action",
    "attempted_invalid_action_kind",
    "attempted_invalid_json",
    "attempted_invalid_json_missing_selected_action",
    "attempted_invalid_json_missing_confidence",
    "attempted_invalid_json_missing_explanation",
    "rejected_by_validator",
    "action_rejected",
}

INVALID_FALLBACK_REASONS = {
    "invalid_action",
    "invalid_json",
    "selected_action_not_in_candidates",
    "validator_rejection",
    "action_rejected",
}


TRACE_HEADER_FIELDS: dict[str, list[str]] = {
    "agent_location_trace.csv": ["time", "day_index", "round", "agent_id", "agent_name", "current_place", "current_guardian", "escort_group_id", "traveling", "active_task_id"],
    "task_trace.csv": ["time", "day_index", "round", "branch_id", "event_id", "perturbation_id", "scenario_event_id", "created_by_branch", "created_at_sim_time", "agent_id", "task_id", "source_task_id", "replacement_task_id", "delegated_task_id", "superseded_by_task_id", "coordination_id", "task_type", "status", "event", "completed_at", "lateness_minutes"],
    "task_timing_trace.csv": ["task_id", "task_type", "agent_id", "assigned_to", "status", "earliest_start", "latest_finish", "deadline_time", "completed_at", "lateness_minutes", "is_late", "beneficiary_id", "child_id", "beneficiary_place_before", "beneficiary_place_after", "beneficiary_location_after_completion", "beneficiary_state_update_applied", "child_attached", "escort_group_id", "branch_id", "event_id", "perturbation_id", "scenario_event_id", "created_by_branch", "created_at_sim_time", "source_task_id", "replacement_task_id", "delegated_task_id", "superseded_by_task_id", "coordination_id"],
    "decision_trace.csv": ["decision_id", "packet_id", "time", "day_index", "round", "branch_id", "event_id", "perturbation_id", "scenario_event_id", "created_by_branch", "created_at_sim_time", "agent_id", "task_id", "source_task_id", "replacement_task_id", "coordination_id", "claim_id", "route_event_id", "route_id", "communication_id", "evidence_node_ids", "evidence_edge_ids", "subgraph_node_ids", "subgraph_edge_ids", "decision_type", "decision_origin", "llm_provider", "llm_model", "llm_mode", "selected_action", "selected_backup_agent_id", "fallback_candidate_ids", "candidate_action_ids", "decision_mode", "validation_status", "fallback_used", "fallback_reason"],
    "proposal_loop_trace.csv": ["proposal_id", "source_packet_id", "source_decision_id", "agent_id", "decision_type", "proposal_type", "validation_valid", "validation_errors", "compiled_object_type", "compiled_object_id", "direct_execution_blocked", "provider_selected_action", "branch_id", "event_id", "perturbation_id", "scenario_event_id", "created_by_branch", "created_at_sim_time"],
    "decision_quality_trace.csv": ["decision_id", "time", "day_index", "round", "agent_id", "fallback_used", "fallback_reason", "validation_status", "invalid_decision"],
    "evidence_trace.csv": ["decision_id", "packet_id", "time", "day_index", "round", "agent_id", "evidence_kind", "evidence_id", "score", "source_trace"],
    "subgraph_activation_trace.csv": ["packet_id", "decision_id", "time", "day_index", "round", "branch_id", "event_id", "perturbation_id", "scenario_event_id", "agent_id", "task_id", "claim_id", "route_id", "decision_type", "selected_node_ids", "selected_edge_ids", "evidence_node_ids", "evidence_edge_ids", "subgraph_node_ids", "subgraph_edge_ids", "node_count", "edge_count"],
    "route_candidate_trace.csv": ["decision_id", "time", "current_time", "day_index", "round", "branch_id", "event_id", "perturbation_id", "scenario_event_id", "agent_id", "task_id", "route_event_id", "route_id", "route_ids", "selected", "travel_minutes", "candidate_active_event_ids", "candidate_historical_event_ids", "active_evidence_ids", "historical_evidence_ids", "active_claim_evidence_ids", "historical_claim_evidence_ids", "source_trust_evidence_ids", "claim_confidence_evidence_ids", "selected_route_ids", "excluded_or_downweighted_reason", "notes"],
    "coordination_trace.csv": ["time", "sim_time", "day_index", "round", "branch_id", "event_id", "perturbation_id", "scenario_event_id", "created_by_branch", "created_at_sim_time", "coordination_id", "trigger_type", "task_id", "source_task_id", "replacement_task_id", "source_agent_id", "target_agent_id", "requester_id", "target_id", "beneficiary_id", "message_id", "communication_id", "claim_id", "route_event_id", "route_id", "decision_id", "packet_id", "related_request_packet_id", "coordination_decision_packet_id", "new_status", "outcome", "evidence_node_ids", "evidence_edge_ids", "subgraph_node_ids", "subgraph_edge_ids", "notes"],
    "communication_trace.csv": ["message_id", "message_type", "visibility", "sender_id", "recipient_ids", "channel_id", "text", "claim_id", "created_at", "sim_time", "day_index", "round_index", "branch_id", "event_id", "perturbation_id", "scenario_event_id", "created_by_branch", "created_at_sim_time", "delivered_to", "read_by", "related_coordination_id", "coordination_id", "related_task_id", "task_id", "source_task_id", "replacement_task_id", "related_decision_id", "decision_id", "packet_id", "related_packet_id", "route_event_id", "route_id", "communication_id", "evidence_node_ids", "evidence_edge_ids", "subgraph_node_ids", "subgraph_edge_ids", "source_type", "evidence_event_id"],
    "belief_trace.csv": ["time", "day_index", "round", "agent_id", "claim_id", "target_id", "old_belief_status", "new_belief_status", "confidence", "reason"],
    "source_trust_trace.csv": ["time", "sim_time", "day_index", "round_index", "branch_id", "agent_id", "agent_name", "claim_id", "message_id", "channel_id", "source_type", "claim_status", "claim_confidence", "source_reliability", "trust_tier", "route_id", "route_relevant", "task_relevant", "personal_relevance", "temporal_status", "past_current_validity", "notes"],
    "belief_update_trace.csv": ["time", "sim_time", "day_index", "round_index", "branch_id", "agent_id", "agent_name", "public_claim_id", "official_claim_id", "route_id", "public_confidence", "official_confidence", "confidence_delta", "old_belief_status", "new_belief_status", "update_trigger", "supports_or_confirms", "belief_update_reason", "route_relevant", "task_relevant", "personal_relevance", "temporal_status", "notes"],
    "information_exposure_trace.csv": ["time", "sim_time", "day_index", "round_index", "branch_id", "agent_id", "agent_name", "message_id", "claim_id", "channel_id", "source_type", "claim_status", "claim_confidence", "observed_at", "saw_public_report", "saw_official_update", "route_id", "route_relevant", "task_relevant", "personal_relevance", "notes"],
    "interview_audit_trace.csv": ["time", "sim_time", "day_index", "round_index", "branch_id", "agent_id", "agent_name", "question", "expected_source_distinction", "expected_temporal_status", "public_claim_id", "official_claim_id", "route_id", "valid_from", "valid_until", "active_after_valid_until", "notes"],
    "claim_response_trace.csv": ["time", "sim_time", "day_index", "round_index", "branch_id", "event_id", "perturbation_id", "scenario_event_id", "created_by_branch", "created_at_sim_time", "agent_id", "agent_name", "claim_id", "claim_source_type", "claim_status", "claim_confidence", "source_reliability", "supported_by", "confirms", "source_event_id", "observed_at", "route_id", "route_event_id", "task_id", "decision_id", "packet_id", "communication_id", "received", "visible", "belief_status", "belief_confidence", "route_relevant", "task_relevant", "personal_relevance", "belief_update_reason", "used_in_plan", "used_in_decision_id", "selected_action", "selected_route_ids", "candidate_route_ids", "excluded_or_downweighted_route_ids", "evidence_node_ids", "evidence_edge_ids", "subgraph_node_ids", "subgraph_edge_ids", "notes"],
    "all_adult_claim_exposure_response_trace.csv": ["time", "stage", "agent_id", "agent_name", "claim_id", "message_id", "message_event_time", "message_processed_tick", "message_delivered_at", "message_read_at", "message_delivered", "message_read", "claim_visible_to_agent", "claim_source_type", "claim_status", "source_type", "route_task_relevance", "current_task_ids", "near_future_task_ids", "candidate_route_ids", "affected_route_id", "affected_route_in_candidate_set", "selected_route_ids", "excluded_or_downweighted_route_ids", "decision_packet_generated", "decision_packet_id", "interview_generated", "interview_id", "used_claim_in_plan", "changed_route", "response_category", "notes"],
    "all_adult_claim_exposure_response_trace_branch_only.csv": ["time", "stage", "agent_id", "agent_name", "claim_id", "message_id", "message_event_time", "message_processed_tick", "message_delivered_at", "message_read_at", "message_delivered", "message_read", "claim_visible_to_agent", "claim_source_type", "claim_status", "source_type", "route_task_relevance", "current_task_ids", "near_future_task_ids", "candidate_route_ids", "affected_route_id", "affected_route_in_candidate_set", "selected_route_ids", "excluded_or_downweighted_route_ids", "decision_packet_generated", "decision_packet_id", "interview_generated", "interview_id", "used_claim_in_plan", "changed_route", "response_category", "notes"],
    "interview_trace.csv": ["time", "as_of_time", "interview_id", "agent_id", "interview_mode", "phase", "question_type", "question", "answer_type", "public_claim_visible", "official_claim_visible", "uses_claim_in_plan", "would_change_route", "would_change_task_plan", "cited_message_ids", "cited_claim_ids", "cited_decision_packet_ids", "cited_route_ids", "avoid_route_ids", "selected_route_ids", "route_task_relevance", "future_reference_detected", "private_or_audit_leak_detected", "unsupported_citation_count", "validation_status", "validation_issues"],
    "interview_trace_branch_only.csv": ["time", "as_of_time", "interview_id", "agent_id", "interview_mode", "phase", "question_type", "question", "answer_type", "public_claim_visible", "official_claim_visible", "uses_claim_in_plan", "would_change_route", "would_change_task_plan", "cited_message_ids", "cited_claim_ids", "cited_decision_packet_ids", "cited_route_ids", "avoid_route_ids", "selected_route_ids", "route_task_relevance", "future_reference_detected", "private_or_audit_leak_detected", "unsupported_citation_count", "validation_status", "validation_issues"],
    "graph_delta_trace.csv": ["day", "day_index", "round", "round_index", "time", "sim_time", "branch_id", "event_id", "perturbation_id", "scenario_event_id", "created_by_branch", "created_at_sim_time", "agent_id", "decision_id", "packet_id", "task_id", "source_task_id", "replacement_task_id", "coordination_id", "claim_id", "route_event_id", "route_id", "communication_id", "evidence_node_ids", "evidence_edge_ids", "subgraph_node_ids", "subgraph_edge_ids", "action_type", "delta_type", "object_id", "object_type", "node_type", "edge_type", "is_initial_static", "is_dynamic", "dynamic_category", "source_event", "source_decision_id", "created_at", "before_node_count", "after_node_count", "node_delta", "before_edge_count", "after_edge_count", "edge_delta", "reason"],
    "travel_progress_trace.csv": ["time", "sim_time", "day_index", "round", "branch_id", "event_id", "perturbation_id", "scenario_event_id", "created_by_branch", "created_at_sim_time", "agent_id", "task_id", "source_task_id", "replacement_task_id", "coordination_id", "route_event_id", "route_id", "route_ids", "decision_id", "packet_id", "event", "event_type", "from_place", "to_place", "origin_place", "destination_place", "estimated_arrival_at", "arrival_time", "arrival_committed_at", "beneficiary_id", "child_id", "beneficiary_place_before", "beneficiary_place_after", "beneficiary_state_update_applied", "child_attached", "escort_group_id", "notes"],
    "blocked_intent_trace.csv": ["time", "sim_time", "day_index", "round", "branch_id", "event_id", "perturbation_id", "scenario_event_id", "created_by_branch", "created_at_sim_time", "blocked_intent_id", "agent_id", "source_task_id", "task_id", "task_name", "blocked_by_event_id", "blocked_until", "resume_after", "original_deadline", "intended_action", "intended_destination", "preserve_original_deadline_failure", "status", "previous_status", "reason", "recovery_task_id", "notes"],
    "schedule_audit.csv": ["agent_id", "agent_name", "day_index", "task_id", "task_type", "earliest_start", "latest_finish", "destination_place", "status"],
    "habit_trace.csv": ["time", "day_index", "agent_id", "habit_id", "habit_name", "strength", "event"],
    "round_trace.csv": ["round", "time", "day_index", "triggered_events", "active_tasks", "pending_tasks", "completed_tasks", "failed_tasks", "decision_count", "fallback_count"],
    "maintenance_trace.csv": ["time", "day_index", "round", "event", "agent_id", "object_id", "operation", "notes"],
}

_STATIC_GRAPH_OBJECT_HINTS = {
    "agent", "facility", "route", "place", "household", "organization", "resource", "communicationchannel",
    "located_at", "connects_from", "connects_to", "member_of", "lives_with", "parent_of", "partner_of", "works_at",
    "has_work_shift", "backup_for", "responsible_for", "has_channel", "at_facility",
}

_DYNAMIC_CATEGORY_RULES: list[tuple[str, list[str]]] = [
    ("Task / Responsibility-related", ["task", "responsibility", "obligation", "assignment", "schedule", "delegat", "handoff", "pickup", "dropoff"]),
    ("Decision / Planning-related", ["decision", "plan", "episode", "reflection", "habit", "pattern", "routeexperience", "learn"]),
    ("Communication / Social-related", ["message", "post", "directmessage", "publicpost", "channel", "coordination", "social", "sent_to", "visible_to"]),
    ("Event / Claim / Memory-related", ["event", "claim", "memory", "belief", "experience", "observation", "route_disruption", "unavailability"]),
]


def _infer_graph_object_type(*values: Any) -> str:
    text = " ".join(str(v or "") for v in values).lower()
    if "decision" in text:
        return "DecisionEpisode"
    if "coordination" in text or "handoff" in text or "delegat" in text:
        return "CoordinationEpisode"
    if "directmessage" in text or "message" in text or "post" in text:
        return "Message"
    if "task" in text or "pickup" in text or "dropoff" in text or "work" in text:
        return "Task"
    if "plan" in text:
        return "PlanSnapshot"
    if "habit" in text or "pattern" in text or "routeexperience" in text:
        return "Habit"
    if "claim" in text or "belief" in text or "memory" in text or "reflection" in text:
        return "KnowledgeClaim"
    if "event" in text or "disruption" in text or "unavailable" in text:
        return "Event"
    return "DynamicGraphObject"


def _is_static_graph_object_type(raw_type: str, action_type: str = "") -> bool:
    joined = f"{raw_type} {action_type}".lower().replace(" ", "")
    return any(h in joined for h in _STATIC_GRAPH_OBJECT_HINTS)


def _dynamic_category_for_type(raw_type: str) -> str:
    text = str(raw_type or "").lower()
    for category, hints in _DYNAMIC_CATEGORY_RULES:
        if any(h in text for h in hints):
            return category
    return "Event / Claim / Memory-related"


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


_SUPERSEDED_SOURCE_STATUSES = {
    "delegated",
    "reassigned",
    "superseded",
    "superseded_by_delegated_task",
    "covered_by_delegate",
    "resolved_by_delegate",
}


def _is_replacement_task_row(row: dict[str, Any]) -> bool:
    """Return True for delegated/replacement task rows.

    Replacement rows often inherit ``resolved_by=handoff`` metadata from the
    source handoff, so ``resolved_by`` alone must never be used to classify a
    row as the superseded original task.  Prefer explicit linkage fields.
    """

    if _truthy(row.get("is_replacement_task")):
        return True
    if _truthy(row.get("replacement_task")):
        return True
    if row.get("source_task_id"):
        return True
    task_id = str(row.get("task_id") or "")
    if "__delegated_to_" in task_id:
        return True
    if row.get("source_responsibility_id") and row.get("assigned_to") and row.get("resolved_by") == "handoff":
        return False
    return False


def _is_superseded_original_task_row(row: dict[str, Any]) -> bool:
    """Return True for source/original rows superseded by delegation.

    This helper is deliberately conservative.  It uses source-task markers such
    as status/delegated_task_id/superseded_by_task_id and explicitly excludes
    replacement rows carrying ``source_task_id``.  This prevents effective
    completion denominators from shrinking below the completed replacement
    numerator and producing rates above 1.0.
    """

    if _is_replacement_task_row(row):
        return False
    if _truthy(row.get("is_original_task")) and _truthy(row.get("is_replacement_task")):
        return False
    status = str(row.get("status") or "").strip().lower()
    if status in _SUPERSEDED_SOURCE_STATUSES:
        return True
    if row.get("delegated_task_id"):
        return True
    if row.get("superseded_by_task_id"):
        return True
    if row.get("replacement_task_id"):
        return True
    return False


def _bounded_rate(numerator: int | float, denominator: int | float) -> tuple[float, float, bool]:
    """Return (display_rate, pre_clamp_rate, was_clamped)."""

    if not denominator or float(denominator) <= 0:
        return 0.0, 0.0, False
    pre = float(numerator) / float(denominator)
    clamped = pre > 1.0
    return round(max(0.0, min(1.0, pre)), 4), round(pre, 6), clamped


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except Exception:
        return default


def decision_fallback_category(row: dict[str, Any]) -> str:
    """Normalize fallback and LLM error reasons for summary/analysis tables."""
    status = str(row.get("validation_status") or row.get("llm_status") or "").strip().lower()
    error_type = str(row.get("llm_error_type") or "none").strip().lower()
    reason = str(row.get("fallback_reason") or "none").strip().lower()
    if error_type in {"api_error", "timeout", "invalid_json", "invalid_action", "response_parse_error", "deadline_constraint", "validator_rejection", "rate_limit", "auth_error", "connection_error"}:
        return error_type
    if reason in {"api_error", "timeout", "invalid_json", "invalid_action", "response_parse_error", "deadline_constraint", "no_candidate", "validator_rejection", "llm_disabled", "rate_limit", "auth_error", "connection_error"}:
        return reason
    if reason == "wait_would_cause_lateness" or "deadline" in reason or "lateness" in reason:
        return "deadline_constraint"
    if "invalid_json" in status or "missing" in status:
        return "invalid_json"
    if "invalid_action" in status or "invalid_action_kind" in status:
        return "invalid_action"
    if "timeout" in status:
        return "timeout"
    if "response_parse_error" in status:
        return "response_parse_error"
    if "deadline_constraint" in status:
        return "deadline_constraint"
    if "rate_limit" in status:
        return "rate_limit"
    if "auth_error" in status:
        return "auth_error"
    if "connection_error" in status:
        return "connection_error"
    if "api_error" in status or "client_unavailable" in status:
        return "api_error"
    if status in {"disabled", "disabled_no_api_key_or_not_enabled", "not_called", "skipped_no_llm"}:
        return "llm_disabled"
    if reason in {"selected_action_not_in_candidates", "action_rejected"}:
        return "invalid_action"
    return "none"


def decision_llm_success(row: dict[str, Any]) -> bool:
    status = str(row.get("validation_status") or row.get("llm_status") or "").strip().lower()
    return bool(_truthy(row.get("llm_attempted")) and row.get("decision_mode") == "llm" and status in {"attempted_success", "repaired_success", "accepted", "matched_candidate", "ok"})


def is_invalid_decision(row: dict[str, Any]) -> bool:
    """Count genuine invalid LLM outputs without penalizing disabled/API fallback paths."""
    status = str(row.get("validation_status") or "").strip().lower()
    fallback_reason = str(row.get("fallback_reason") or "").strip().lower()
    fallback_category = decision_fallback_category(row)
    if not _truthy(row.get("accepted")) and status not in {"disabled", "disabled_no_api_key_or_not_enabled", "skipped_no_llm", "not_called"}:
        return True
    if row.get("decision_mode") == "llm":
        return status in INVALID_DECISION_STATUSES or fallback_category in {"invalid_action", "invalid_json", "validator_rejection"}
    if _truthy(row.get("fallback_used")):
        return fallback_reason in INVALID_FALLBACK_REASONS or fallback_category in {"invalid_action", "invalid_json", "validator_rejection"}
    return False


class KGCSimulation:
    def __init__(self, config: RuntimeConfig, scenario_raw: dict[str, Any] | None = None, output_dir: str | Path | None = None) -> None:
        self.config = config
        self.output_dir = ensure_dir(output_dir or Path("outputs") / config.simulation.run_name)
        self.logs_dir = ensure_dir(self.output_dir / "logs")
        self.exports_dir = ensure_dir(self.output_dir / "exports")
        self.trace_dir = ensure_dir(self.output_dir / "traces")
        self.graph = PropertyGraph()
        self.overlay = BeliefOverlayManager(self.graph)
        self.graph_revision = GraphRevisionEngine(self.graph)
        self.communication = CommunicationManager(self.graph, self.overlay)
        self.maintenance = MaintenanceEngine(config.maintenance)
        self.event_reflection = EventReflectionEngine()
        self.router = DecisionTypeRouter()
        self.extractor = SubgraphExtractor(self.graph, config.retrieval_control)
        self.scorer = RelevanceScorer(self.graph, config.scoring)
        self.packet_builder = DecisionPacketBuilder(self.extractor, self.scorer)
        self.decision_engine = ConstraintDecisionEngine(config.llm)
        self.decision_type_registry = default_decision_type_registry()
        self.mock_llm_provider = DeterministicMockLLMProvider()
        self.structured_output_validator = StructuredOutputValidator()
        self.coordination_decision_provider_override = None
        self.decision_runtime_provider_dispatcher = DecisionRuntimeProviderDispatcher(
            config.llm,
            mock_provider=self.mock_llm_provider,
            validator=self.structured_output_validator,
        )
        self.neo4j_exporter = Neo4jExporter(self.graph)
        self.checkpoints = CheckpointManager(self.output_dir)

        self.scenario_builder = ScenarioBuilder()
        if scenario_raw is None:
            self.scenario_runtime, self.agents = self.scenario_builder.build(config.scenario_path, self.graph, self.overlay)
        else:
            # For checkpoint restoration we rebuild from embedded scenario data.
            temp_path = self.output_dir / "_embedded_scenario.yaml"
            import yaml

            temp_path.write_text(yaml.safe_dump(scenario_raw, sort_keys=False), encoding="utf-8")
            self.scenario_runtime, self.agents = self.scenario_builder.build(temp_path, self.graph, self.overlay)
        self._apply_active_agent_limit()
        self.world = EnvironmentModel.from_scenario(
            self.scenario_runtime.raw,
            start_datetime=config.simulation.start_datetime,
            tick_minutes=config.simulation.tick_minutes,
            end_hour=config.simulation.end_hour,
            end_time=config.simulation.end_time,
        )
        self.event_manager = EventManager.from_scenario(self.scenario_runtime.raw, self.world, self.graph, self.communication)

        self.decision_trace: list[dict[str, Any]] = []
        self.task_trace: list[dict[str, Any]] = []
        self.task_timing: dict[str, dict[str, Any]] = {}
        self.agent_location_trace: list[dict[str, Any]] = []
        self.decision_quality_trace: list[dict[str, Any]] = []
        self.habit_trace: list[dict[str, Any]] = []
        self.maintenance_summary_by_day: list[dict[str, Any]] = []
        self.round_trace: list[dict[str, Any]] = []
        self.subgraph_activation_trace: list[dict[str, Any]] = []
        self.maintenance_trace: list[dict[str, Any]] = []
        self.belief_trace: list[dict[str, Any]] = []
        self.source_trust_trace: list[dict[str, Any]] = []
        self.belief_update_trace: list[dict[str, Any]] = []
        self.information_exposure_trace: list[dict[str, Any]] = []
        self.interview_audit_trace: list[dict[str, Any]] = []
        self.coordination_trace: list[dict[str, Any]] = []
        self.graph_delta_trace: list[dict[str, Any]] = []
        self.travel_progress_trace: list[dict[str, Any]] = []
        self.blocked_intents: dict[str, dict[str, Any]] = {}
        self.blocked_intent_trace: list[dict[str, Any]] = []
        self.route_candidate_trace: list[dict[str, Any]] = []
        self.evidence_trace: list[dict[str, Any]] = []
        self.proposal_loop_trace: list[dict[str, Any]] = []
        self.decision_episodes: list[dict[str, Any]] = []
        self.replan_counter: dict[tuple[int, str], int] = {}
        self.coordination_registry: dict[str, CoordinationState] = {}
        self.day_started: set[int] = set()
        self.day_summaries: list[dict[str, Any]] = []
        self.run_metadata: dict[str, Any] = {"run_id": config.simulation.run_name}
        self.branch_context: dict[str, Any] = {}
        # Observability: prompt logger and shared trace tables for v5.
        from kgc_abm.observability.prompt_logging import (
            PromptLogger,
            PromptLoggingConfig,
            set_active_logger,
        )
        prompt_cfg = PromptLoggingConfig(
            enabled=bool(config.logging.prompt_logging_enabled or config.logging.debug_save_llm_prompts),
            log_full_prompt=config.logging.prompt_log_full_prompt,
            log_raw_response=config.logging.prompt_log_raw_response,
            include_decision_packet=config.logging.prompt_log_include_decision_packet,
            include_evidence=config.logging.prompt_log_include_evidence,
            include_candidate_actions=config.logging.prompt_log_include_candidate_actions,
            redact_secrets=config.logging.prompt_log_redact_secrets,
            max_prompt_chars=config.logging.prompt_log_max_prompt_chars,
            log_path=config.logging.prompt_log_path,
            summary_path=config.logging.prompt_log_summary_path,
            debug_save_llm_prompts=config.logging.debug_save_llm_prompts,
        )
        self.prompt_logger = PromptLogger(
            prompt_cfg,
            output_dir=self.output_dir,
            run_id=config.simulation.run_name,
            branch_id="",
            scenario_name=Path(config.scenario_path).stem,
        )
        set_active_logger(self.prompt_logger)
        # v5: communication and claim response traces (always allocated; written
        # only if there is at least one row, plus always-on fallback header in
        # write_outputs).
        self.communication_trace: list[dict[str, Any]] = []
        self.claim_response_trace: list[dict[str, Any]] = []
        # Public/official claim macro trace and structured InterviewPacket records.
        self.all_adult_claim_exposure_response_trace: list[dict[str, Any]] = []
        self.interview_trace: list[dict[str, Any]] = []
        self.sync_environment_graph()
        self.initial_graph_stats = self.graph.stats()


    def _apply_active_agent_limit(self) -> None:
        """Limit active simulator loops for lightweight demos while preserving the full graph.

        The canonical scenario still contains all agents and relationships. When
        ``simulation.default_agent_count`` is lower than the scenario size, only a
        focal, deterministic subset participates in per-tick decisions. This keeps
        full-day sample runs fast without changing the 9-place canonical topology.
        """
        limit = int(getattr(self.config.simulation, "default_agent_count", 0) or 0)
        if limit <= 0 or limit >= len(self.agents):
            return
        focal_order = [
            "agent_diego",
            "agent_fiona",
            "agent_karan",
            "agent_grace",
            "agent_marta",
            "agent_mei",
            "agent_jun",
            "agent_nora",
        ]
        ordered = [agent_id for agent_id in focal_order if agent_id in self.agents]
        ordered.extend(agent_id for agent_id in self.agents if agent_id not in ordered)
        keep = set(ordered[:limit])
        self.agents = {agent_id: agent for agent_id, agent in self.agents.items() if agent_id in keep}
        self.scenario_runtime.agents_raw = {agent_id: raw for agent_id, raw in self.scenario_runtime.agents_raw.items() if agent_id in keep}

    # ------------------------------------------------------------------
    # Constructors and serialization
    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, config_path: str | Path, output_dir: str | Path | None = None) -> "KGCSimulation":
        config = RuntimeConfig.from_yaml(config_path)
        return cls(config=config, output_dir=output_dir)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "scenario": self.scenario_runtime.raw,
            "world": self.world.to_dict(),
            "graph": self.graph.to_dict(),
            "agents": {k: v.to_dict() for k, v in self.agents.items()},
            "communication": self.communication.to_dict(),
            "events": self.event_manager.to_dict(),
            "coordination_registry": {k: v.to_dict() for k, v in self.coordination_registry.items()},
            "decision_trace": self.decision_trace,
            "task_trace": self.task_trace,
            "task_timing": self.task_timing,
            "agent_location_trace": self.agent_location_trace,
            "decision_quality_trace": self.decision_quality_trace,
            "habit_trace": self.habit_trace,
            "maintenance_summary_by_day": self.maintenance_summary_by_day,
            "round_trace": self.round_trace,
            "subgraph_activation_trace": self.subgraph_activation_trace,
            "maintenance_trace": self.maintenance_trace,
            "belief_trace": self.belief_trace,
            "source_trust_trace": list(getattr(self, "source_trust_trace", []) or []),
            "belief_update_trace": list(getattr(self, "belief_update_trace", []) or []),
            "information_exposure_trace": list(getattr(self, "information_exposure_trace", []) or []),
            "interview_audit_trace": list(getattr(self, "interview_audit_trace", []) or []),
            "coordination_trace": self.coordination_trace,
            "graph_delta_trace": self.graph_delta_trace,
            "travel_progress_trace": self.travel_progress_trace,
            "blocked_intents": self.blocked_intents,
            "blocked_intent_trace": self.blocked_intent_trace,
            "route_candidate_trace": self.route_candidate_trace,
            "evidence_trace": self.evidence_trace,
            "proposal_loop_trace": list(getattr(self, "proposal_loop_trace", []) or []),
            "claim_response_trace": list(getattr(self, "claim_response_trace", []) or []),
            "all_adult_claim_exposure_response_trace": list(getattr(self, "all_adult_claim_exposure_response_trace", []) or []),
            "interview_trace": list(getattr(self, "interview_trace", []) or []),
            "decision_episodes": self.decision_episodes,
            "initial_graph_stats": getattr(self, "initial_graph_stats", {}),
            "replan_counter": {f"{day}:{agent}": count for (day, agent), count in self.replan_counter.items()},
            "day_started": sorted(self.day_started),
            "day_summaries": self.day_summaries,
            "run_metadata": self.run_metadata,
            "branch_context": self.branch_context,
            "output_dir": str(self.output_dir),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "KGCSimulation":
        cfg = payload["config"]
        exp_cfg = cfg.get("experiment_mode", {})
        if isinstance(exp_cfg, dict) and "name" in exp_cfg:
            experiment_mode = ExperimentModeConfig(**exp_cfg)
        else:
            experiment_mode = ExperimentModeConfig.preset(str(exp_cfg or "full_kgc_abm"))
        config = RuntimeConfig(
            simulation=SimulationConfig(**cfg.get("simulation", {})),
            scoring=ScoringConfig(**cfg.get("scoring", {})),
            subgraph_activation=SubgraphActivationConfig(**cfg.get("subgraph_activation", {})),
            subgraph_traversal=SubgraphTraversalConfig(**cfg.get("subgraph_traversal", {})),
            retrieval_control=RetrievalControlConfig(**cfg.get("retrieval_control", {})),
            decision_evidence=DecisionEvidenceConfig(**cfg.get("decision_evidence", {})),
            belief_revision=BeliefRevisionConfig(**cfg.get("belief_revision", {})),
            habit_policy=HabitPolicyConfig(**cfg.get("habit_policy", {})),
            maintenance=MaintenanceConfig(**cfg.get("maintenance", {})),
            export=ExportConfig(**cfg.get("export", {})),
            llm=LLMConfig(**cfg.get("llm", {})),
            logging=LoggingConfig(**{k: v for k, v in cfg.get("logging", {}).items() if k in LoggingConfig.__dataclass_fields__}),
            experiment_mode=experiment_mode,
            scenario_path=cfg.get("scenario_path", "data/scenarios/community_demo.yaml"),
        )
        sim = cls(config=config, scenario_raw=payload["scenario"], output_dir=payload.get("output_dir"))
        sim.world = EnvironmentModel.from_dict(payload["world"])
        sim.graph = PropertyGraph.from_dict(payload["graph"])
        sim.overlay = BeliefOverlayManager(sim.graph)
        sim.graph_revision = GraphRevisionEngine(sim.graph)
        sim.communication = CommunicationManager.from_dict(payload.get("communication", {}), sim.graph, sim.overlay)
        sim.event_manager = EventManager.from_dict(payload.get("events", {}), sim.graph, sim.communication)
        sim.event_reflection = EventReflectionEngine()
        sim.extractor = SubgraphExtractor(sim.graph, sim.config.retrieval_control)
        sim.scorer = RelevanceScorer(sim.graph, sim.config.scoring)
        sim.packet_builder = DecisionPacketBuilder(sim.extractor, sim.scorer)
        sim.neo4j_exporter = Neo4jExporter(sim.graph)
        sim.agents = {k: AgentState.from_dict(v) for k, v in payload.get("agents", {}).items()}
        sim.coordination_registry = {k: CoordinationState.from_dict(v) for k, v in payload.get("coordination_registry", {}).items()}
        sim.decision_trace = list(payload.get("decision_trace", []))
        sim.task_trace = list(payload.get("task_trace", []))
        sim.task_timing = dict(payload.get("task_timing", {}))
        sim.agent_location_trace = list(payload.get("agent_location_trace", []))
        sim.decision_quality_trace = list(payload.get("decision_quality_trace", []))
        sim.habit_trace = list(payload.get("habit_trace", []))
        sim.maintenance_summary_by_day = list(payload.get("maintenance_summary_by_day", []))
        sim.round_trace = list(payload.get("round_trace", []))
        sim.subgraph_activation_trace = list(payload.get("subgraph_activation_trace", []))
        sim.maintenance_trace = list(payload.get("maintenance_trace", []))
        sim.belief_trace = list(payload.get("belief_trace", []))
        sim.source_trust_trace = list(payload.get("source_trust_trace", []))
        sim.belief_update_trace = list(payload.get("belief_update_trace", []))
        sim.information_exposure_trace = list(payload.get("information_exposure_trace", []))
        sim.interview_audit_trace = list(payload.get("interview_audit_trace", []))
        sim.coordination_trace = list(payload.get("coordination_trace", []))
        sim.graph_delta_trace = list(payload.get("graph_delta_trace", []))
        sim.travel_progress_trace = list(payload.get("travel_progress_trace", []))
        sim.blocked_intents = dict(payload.get("blocked_intents", {}))
        sim.blocked_intent_trace = list(payload.get("blocked_intent_trace", []))
        sim.route_candidate_trace = list(payload.get("route_candidate_trace", []))
        sim.evidence_trace = list(payload.get("evidence_trace", []))
        sim.proposal_loop_trace = list(payload.get("proposal_loop_trace", []))
        sim.claim_response_trace = list(payload.get("claim_response_trace", []))
        sim.all_adult_claim_exposure_response_trace = list(payload.get("all_adult_claim_exposure_response_trace", []))
        sim.interview_trace = list(payload.get("interview_trace", []))
        sim.decision_episodes = list(payload.get("decision_episodes", []))
        sim.initial_graph_stats = dict(payload.get("initial_graph_stats") or sim.graph.stats())
        raw_counter = payload.get("replan_counter", {})
        sim.replan_counter = {}
        for key, value in raw_counter.items():
            day, agent = str(key).split(":", 1)
            sim.replan_counter[(int(day), agent)] = int(value)
        sim.day_started = set(payload.get("day_started", []))
        sim.day_summaries = list(payload.get("day_summaries", []))
        sim.run_metadata = dict(payload.get("run_metadata", {}))
        sim.branch_context = dict(payload.get("branch_context", {}))
        if hasattr(sim.graph, "rebuild_indexes"):
            sim.graph.rebuild_indexes()
        return sim

    # ------------------------------------------------------------------
    # Simulation lifecycle
    # ------------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        LOGGER.info("Starting KGC-ABM run: %s", self.config.simulation.run_name)
        while self.world.current_day_index <= self.config.simulation.days:
            self._start_day_if_needed(self.world.current_day_index)
            day_end_dt = self._current_day_end_dt(self.world.current_day_index)
            while self.world.current_dt < day_end_dt:
                self.step()
            self.end_day(self.world.current_day_index)
            if self.world.current_day_index >= self.config.simulation.days:
                break
            self._jump_to_next_day()
        self.write_outputs()
        summary = self._build_summary()
        dump_json(self.output_dir / "run_summary.json", summary)
        self._write_audit_report(summary)
        self._write_run_readme(summary)
        return summary

    def _current_day_start_dt(self, day_index: int | None = None) -> datetime:
        day = self.world.current_day_index if day_index is None else day_index
        return parse_dt(self.config.simulation.start_datetime) + timedelta(days=day - 1)

    def _current_day_end_dt(self, day_index: int | None = None) -> datetime:
        start = self._current_day_start_dt(day_index)
        end_time = getattr(self.config.simulation, "end_time", None)
        if end_time:
            hour, minute = [int(part) for part in str(end_time).split(":")[:2]]
            if hour == 24 and minute == 0:
                end_dt = datetime.combine(start.date(), datetime.min.time()) + timedelta(days=1)
            else:
                if not (0 <= hour <= 23 and 0 <= minute <= 59):
                    raise ValueError("simulation.end_time must be HH:MM with 00:00 <= time <= 24:00")
                end_dt = datetime.combine(start.date(), datetime.min.time()).replace(hour=hour, minute=minute)
            if end_dt <= start:
                raise ValueError(f"simulation.end_time={end_time!r} must be after the day start time {start.time().isoformat(timespec='minutes')}")
            return end_dt
        end_hour = int(getattr(self.config.simulation, "end_hour", 21))
        if not 0 <= end_hour <= 24:
            raise ValueError("simulation.end_hour must be between 0 and 24")
        if end_hour == 24:
            return datetime.combine(start.date(), datetime.min.time()) + timedelta(days=1)
        end_dt = datetime.combine(start.date(), datetime.min.time()).replace(hour=end_hour)
        if end_dt <= start:
            raise ValueError(f"simulation.end_hour={end_hour} must be after the start hour for a same-day run; use end_time or a later hour")
        return end_dt


    def _refresh_retrieval_tiers(self, now_iso: str) -> None:
        """Maintain lightweight cognitive tiers for events, claims and reflections."""
        if not getattr(self.config.retrieval_control, "enable_event_claim_tiering", True):
            return
        now = parse_dt(now_iso)
        near_hours = int((getattr(self.config.retrieval_control, "event_tiering", {}) or {}).get("near_future_hours", 8))
        for node in self.graph.nodes.values():
            labels = set(node.labels)
            props = node.properties
            if "DecisionEpisode" in labels:
                continue
            if "Event" in labels:
                props.setdefault("valid_from", props.get("starts_at") or props.get("start_at") or props.get("created_at") or props.get("timestamp") or "")
                props.setdefault("valid_until", props.get("ends_at") or props.get("end_at") or "")
                try:
                    start = parse_dt(str(props.get("valid_from"))) if props.get("valid_from") else None
                    status = event_temporal_status(props, now)
                    if status == "active":
                        tier = "active_event"
                    elif start and now < start <= now + timedelta(hours=near_hours):
                        tier = "near_future_event"
                    elif status == "expired":
                        tier = "expired_event"
                    else:
                        tier = props.get("retrieval_tier") or "background_event"
                except Exception:
                    tier = "active_event" if props.get("active") else props.get("retrieval_tier", "background_event")
                if props.get("status") in {"expired", "completed", "inactive"} and tier != "near_future_event":
                    tier = "expired_event"
                props["temporal_status"] = "active" if tier == "active_event" else ("expired" if tier == "expired_event" else props.get("temporal_status", ""))
                props["active"] = tier == "active_event"
                props["retrieval_tier"] = tier
                props["default_traversable"] = tier in {"active_event", "near_future_event"}
            if "KnowledgeClaim" in labels:
                status = str(props.get("status", "")).lower()
                if status in {ClaimStatus.OBSOLETE.value, "obsolete", "superseded"}:
                    tier = "superseded_claim"
                elif status in {"corrected"}:
                    tier = "corrected_claim"
                elif status in {"contested", "disputed"} or props.get("contradiction_count", 0):
                    tier = "disputed_claim"
                else:
                    tier = "active_claim"
                valid_until = props.get("valid_until")
                if valid_until:
                    try:
                        if parse_dt(str(valid_until)) <= now and tier == "active_claim":
                            tier = "expired_claim"
                    except Exception:
                        pass
                props["temporal_status"] = "expired" if tier == "expired_claim" else props.get("temporal_status", "active")
                props["retrieval_tier"] = tier
                props["default_traversable"] = tier not in {"expired_claim", "background_claim", "superseded_claim"}
            if "RouteReliabilityBelief" in labels or "AgentAvailabilityBelief" in labels:
                valid_until = props.get("valid_until") or props.get("unavailable_until") or props.get("ends_at")
                valid_from = props.get("valid_from") or props.get("unavailable_from") or props.get("starts_at") or props.get("created_at")
                props.setdefault("valid_from", valid_from or "")
                props.setdefault("valid_until", valid_until or "")
                try:
                    if valid_until and parse_dt(str(valid_until)) <= now:
                        props["temporal_status"] = "expired"
                        props["retrieval_tier"] = "expired_event"
                        props["default_traversable"] = False
                    elif valid_from and parse_dt(str(valid_from)) <= now:
                        props["temporal_status"] = "active"
                except Exception:
                    pass
            if "Reflection" in labels or "ReflectionEpisode" in labels:
                day = props.get("created_at_day") or props.get("day")
                try:
                    props["retrieval_tier"] = "current_day_reflection" if int(day) == int(self.world.current_day_index) else "old_reflection"
                except Exception:
                    props.setdefault("retrieval_tier", "old_reflection")

    def _build_summary(self) -> dict[str, Any]:
        stats = self.graph.stats()
        all_task_nodes = self.graph.find_nodes(label="Task")
        timing_rows = list(self.task_timing.values())
        completed_rows = [row for row in timing_rows if row.get("status") == "completed"]
        failed_rows = [row for row in timing_rows if row.get("status") == "failed"]
        resolved_count = len(completed_rows) + len(failed_rows)
        task_count = max(len(all_task_nodes), len(timing_rows))
        if task_count == 0:
            # Fallback to raw task_trace when a checkpoint predates task_timing_trace.
            task_ids = {row.get("task_id") for row in self.task_trace if row.get("task_id")}
            task_count = len(task_ids)
            completed_rows = [row for row in self.task_trace if row.get("status") == "completed"]
            failed_rows = [row for row in self.task_trace if row.get("status") == "failed"]
            resolved_count = len({row.get("task_id") for row in completed_rows + failed_rows if row.get("task_id")})
        completed_count = len(completed_rows)
        failed_count = len(failed_rows)
        pending_statuses = {"pending", "in_progress", "coordination_pending"}
        delegated_original_rows = [row for row in timing_rows if _is_superseded_original_task_row(row)]
        delegated_task_rows = [row for row in timing_rows if row.get("source_task_id") or row.get("handoff_coordination_id")]
        completed_delegated_rows = [row for row in delegated_task_rows if row.get("status") == "completed"]
        pending_rows = [row for row in timing_rows if row.get("status") in pending_statuses]
        pending_count = len(pending_rows) if timing_rows else max(0, task_count - completed_count - failed_count)
        coordination_pending_count = len([row for row in pending_rows if row.get("status") == "coordination_pending"])
        pending_future_task_count = len([row for row in pending_rows if _truthy(row.get("is_future_task"))])
        ordinary_pending_task_count = len([row for row in pending_rows if row.get("status") in {"pending", "in_progress"}])
        late_completed = [row for row in completed_rows if str(row.get("is_late", "")).lower() in {"true", "1"} or float(row.get("lateness_minutes") or 0) > 0]
        on_time_completed = [row for row in completed_rows if row not in late_completed]
        lateness_values = [float(row.get("lateness_minutes") or 0) for row in completed_rows + failed_rows]
        deadline_missed = [row for row in failed_rows if row.get("failure_reason") == "deadline_missed"]
        near_late = [row for row in timing_rows if str(row.get("near_late", "")).lower() in {"true", "1"}]
        coordination_nodes = self.graph.find_nodes(label="CoordinationEpisode")
        coord_success = [n for n in coordination_nodes if n.properties.get("accepted") is True or n.properties.get("status") in {"accepted", "completed", "committed", "consolidated"}]
        claim_nodes = self.graph.find_nodes(label="KnowledgeClaim")
        obsolete_claims = [n for n in claim_nodes if n.properties.get("status") == ClaimStatus.OBSOLETE.value]
        archived_claims = [n for n in claim_nodes if n.properties.get("status") == ClaimStatus.ARCHIVED.value or n.properties.get("archived")]
        stale_beliefs = [e for e in self.graph.edges.values() if e.properties.get("scope") == "belief" and (e.properties.get("decayed") or float(e.properties.get("confidence", 1.0)) < self.config.maintenance.weak_belief_threshold)]
        llm_count = sum(1 for row in self.decision_trace if row.get("decision_mode") == "llm")
        heuristic_count = sum(1 for row in self.decision_trace if row.get("decision_mode") == "heuristic")
        fallback_rows = [row for row in self.decision_trace if _truthy(row.get("fallback_used"))]
        invalid_rows = [row for row in self.decision_trace if is_invalid_decision(row)]
        invalid_action_rows = [row for row in self.decision_trace if decision_fallback_category(row) in {"invalid_action", "validator_rejection"} or str(row.get("validation_status") or "").lower() in {"attempted_invalid_action", "attempted_invalid_action_kind", "rejected_by_validator", "action_rejected"}]
        invalid_json_rows = [row for row in self.decision_trace if decision_fallback_category(row) == "invalid_json" or "invalid_json" in str(row.get("validation_status") or "").lower()]
        api_error_rows = [row for row in self.decision_trace if decision_fallback_category(row) == "api_error"]
        timeout_rows = [row for row in self.decision_trace if decision_fallback_category(row) == "timeout"]
        llm_disabled_rows = [row for row in self.decision_trace if decision_fallback_category(row) == "llm_disabled" and not _truthy(row.get("llm_attempted"))]
        normalization_rows = [row for row in self.decision_trace if _truthy(row.get("normalization_applied"))]
        normalization_success_rows = [row for row in normalization_rows if str(row.get("validation_status") or "").lower() in {"repaired_success", "attempted_success", "matched_candidate", "accepted", "ok"} or row.get("decision_mode") == "llm"]
        llm_attempted_rows = [row for row in self.decision_trace if _truthy(row.get("llm_attempted"))]
        llm_success_rows = [row for row in self.decision_trace if decision_llm_success(row)]
        json_repair_rows = [row for row in self.decision_trace if _truthy(row.get("llm_repair_attempted"))]
        fallback_due_to_invalid_output_rows = [row for row in fallback_rows if decision_fallback_category(row) in {"invalid_action", "invalid_json", "validator_rejection"}]
        response_parse_error_rows = [row for row in self.decision_trace if decision_fallback_category(row) == "response_parse_error"]
        deadline_constraint_rows = [row for row in self.decision_trace if decision_fallback_category(row) == "deadline_constraint" or str(row.get("validation_status") or "").lower() == "rejected_by_deadline_constraint"]
        rate_limit_rows = [row for row in self.decision_trace if decision_fallback_category(row) == "rate_limit"]
        auth_error_rows = [row for row in self.decision_trace if decision_fallback_category(row) == "auth_error"]
        connection_error_rows = [row for row in self.decision_trace if decision_fallback_category(row) == "connection_error"]
        fallback_due_to_api_error_rows = [row for row in fallback_rows if decision_fallback_category(row) == "api_error"]
        fallback_due_to_timeout_rows = [row for row in fallback_rows if decision_fallback_category(row) == "timeout"]
        fallback_due_to_response_parse_error_rows = [row for row in fallback_rows if decision_fallback_category(row) == "response_parse_error"]
        fallback_due_to_deadline_constraint_rows = [row for row in fallback_rows if decision_fallback_category(row) == "deadline_constraint"]
        fallback_due_to_disabled_rows = [row for row in fallback_rows if decision_fallback_category(row) == "llm_disabled"]
        subgraph_rows = list(self.subgraph_activation_trace)
        budget_hit_rows = [row for row in subgraph_rows if str(row.get("node_budget_hit", "")).lower() in {"true", "1"} or str(row.get("edge_budget_hit", "")).lower() in {"true", "1"}]
        def _as_list(value: Any) -> list[Any]:
            if isinstance(value, list):
                return value
            if isinstance(value, tuple):
                return list(value)
            if value in (None, ""):
                return []
            return [value]
        def _as_dict(value: Any) -> dict[str, Any]:
            if isinstance(value, dict):
                return value
            return {}
        def _merge_counts(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
            counter: Counter[str] = Counter()
            for row in rows:
                for label, count in _as_dict(row.get(key)).items():
                    counter[str(label)] += _safe_int(count)
            return dict(counter)
        budget_hit_by_subgraph_type = dict(Counter(str(row.get("subgraph_type", "")) for row in budget_hit_rows if row.get("subgraph_type")))
        budget_hit_by_day = dict(Counter(str(row.get("day", "")) for row in budget_hit_rows if row.get("day") not in (None, "")))
        candidate_by_label = _merge_counts(subgraph_rows, "candidate_by_label")
        retained_by_label = _merge_counts(subgraph_rows, "retained_by_label")
        pruned_by_label = _merge_counts(subgraph_rows, "pruned_by_label")
        budget_hit_by_label = _merge_counts(budget_hit_rows, "budget_hit_by_label")
        quota_hit_by_label = _merge_counts(subgraph_rows, "quota_hit_by_label")
        evidence_drilldown_reason_counts = _merge_counts(subgraph_rows, "evidence_drilldown_reasons")
        traversal_gating_reason_counts = _merge_counts(subgraph_rows, "traversal_gating_reasons")
        core_anchor_total = sum(len(_as_list(row.get("core_anchor_node_ids"))) for row in subgraph_rows)
        retained_core_anchor_total = sum(len(_as_list(row.get("retained_core_anchor_node_ids"))) for row in subgraph_rows)
        pruned_core_anchor_total = sum(len(_as_list(row.get("pruned_core_anchor_node_ids"))) for row in subgraph_rows)
        decision_episode_shell_count_used = sum(_safe_int(row.get("decision_episode_shell_count_used")) or len(_as_list(row.get("decision_episode_shell_ids"))) for row in subgraph_rows)
        decision_episode_evidence_drilldown_count = sum(_safe_int(row.get("decision_episode_evidence_drilldown_count")) or len(_as_list(row.get("decision_episode_drilldown_ids"))) for row in subgraph_rows)
        expired_event_filtered_count = sum(_safe_int(row.get("expired_event_filtered_count")) for row in subgraph_rows)
        background_claim_filtered_count = sum(_safe_int(row.get("background_claim_filtered_count")) for row in subgraph_rows)
        trace_files = sorted(str(path.relative_to(self.output_dir)) for path in self.trace_dir.glob("*.csv")) if self.trace_dir.exists() else []
        initial_stats = getattr(self, "initial_graph_stats", {}) or {}
        initial_node_count = int(initial_stats.get("node_count", stats.get("node_count", 0)))
        initial_edge_count = int(initial_stats.get("edge_count", stats.get("edge_count", 0)))
        graph_growth_total_nodes = int(stats.get("node_count", 0)) - initial_node_count
        graph_growth_total_edges = int(stats.get("edge_count", 0)) - initial_edge_count
        maintenance_node_delta_total = sum(_safe_int(row.get("node_delta")) for row in self.maintenance_summary_by_day)
        maintenance_edge_delta_total = sum(_safe_int(row.get("edge_delta")) for row in self.maintenance_summary_by_day)
        explicit_graph_delta_event_nodes = sum(_safe_int(row.get("node_delta")) for row in self.graph_delta_trace)
        explicit_graph_delta_event_edges = sum(_safe_int(row.get("edge_delta")) for row in self.graph_delta_trace)
        # v4 semantics: graph_delta_total_* is a paper-facing full-run graph growth total.
        graph_delta_total_nodes = graph_growth_total_nodes
        graph_delta_total_edges = graph_growth_total_edges
        coordination_metrics = self._coordination_metrics(coordination_nodes, coord_success)
        claim_correction_metrics = self._claim_correction_metrics()
        escort_home_task_count = len([row for row in timing_rows if str(row.get("task_type", "")).lower() == "escort_home"])
        validator_override_count = len([row for row in self.decision_trace if _truthy(row.get("validator_override"))])
        unsafe_proposal_count = len(self.graph.find_nodes(label="UnsafeProposal"))
        ordinary_early_leave_before_shift_end_count = len([row for row in timing_rows if "ordinary_early_leave" in str(row.get("hard_constraint_violation_reason") or row.get("blocking_reason") or "")])
        pickup_critical_failure_count = len([row for row in failed_rows if "pickup" in str(row.get("task_type", "")).lower() and (str(row.get("late_status", "")).startswith("critical") or row.get("failure_reason") == "deadline_missed")])
        children_left_at_school_after_pickup_count = 0
        for row in completed_rows:
            if "pickup" not in str(row.get("task_type", "")).lower():
                continue
            source_task_id = row.get("task_id")
            escort_rows = [candidate for candidate in timing_rows if candidate.get("source_task_id") == source_task_id and str(candidate.get("task_type", "")).lower() == "escort_home"]
            if not escort_rows or any(candidate.get("status") in {"pending", "failed", "in_progress"} for candidate in escort_rows):
                children_left_at_school_after_pickup_count += 1
        effective_task_denominator = max(0, task_count - len(delegated_original_rows))
        effective_completion_rate, effective_completion_pre_clamp, effective_completion_clamped = _bounded_rate(
            completed_count,
            effective_task_denominator,
        )
        summary_warnings: list[str] = []
        if effective_completion_clamped:
            summary_warnings.append(
                "effective_task_completion_rate_excluding_superseded pre-clamp value exceeded 1.0; displayed rate was clamped to 1.0."
            )
        return {
            "scenario": Path(self.config.scenario_path).name,
            "experiment_mode": self.config.experiment_mode.__dict__,
            "run_name": self.config.simulation.run_name,
            "started_at": self.config.simulation.start_datetime,
            "ended_at": self.world.current_time_iso(),
            "end_hour": self.config.simulation.end_hour,
            "end_time": self.config.simulation.end_time,
            "days": self.config.simulation.days,
            "agents": len(self.agents),
            "rounds": self.world.current_round,
            "task_count": task_count,
            "resolved_task_count": resolved_count,
            "completed_task_count": completed_count,
            "failed_task_count": failed_count,
            "pending_task_count": pending_count,
            "delegated_task_count": len(delegated_task_rows),
            "completed_delegated_task_count": len(completed_delegated_rows),
            "superseded_original_task_count": len(delegated_original_rows),
            "effective_task_denominator_excluding_superseded": effective_task_denominator,
            "coordination_pending_count": coordination_pending_count,
            "pending_future_task_count": pending_future_task_count,
            "ordinary_pending_task_count": ordinary_pending_task_count,
            "resolved_task_success_rate": round(completed_count / max(1, resolved_count), 4),
            "all_task_completion_rate": round(completed_count / max(1, task_count), 4),
            "effective_task_completion_rate_excluding_superseded": effective_completion_rate,
            "effective_task_completion_rate_excluding_superseded_pre_clamp": effective_completion_pre_clamp,
            "effective_task_completion_rate_clamped": effective_completion_clamped,
            "summary_warnings": summary_warnings,
            "task_success_rate": round(completed_count / max(1, resolved_count), 4),
            "completed_task_trace_rows": len([row for row in self.task_trace if row.get("status") == "completed"]),
            "failed_task_trace_rows": len([row for row in self.task_trace if row.get("status") == "failed"]),
            "deadline_missed_count": len(deadline_missed),
            "lateness_missed_deadline": len(deadline_missed),
            "completed_late_count": len(late_completed),
            "completed_on_time_count": len(on_time_completed),
            "near_late_count": len(near_late),
            "children_left_at_school_after_pickup_count": children_left_at_school_after_pickup_count,
            "ordinary_early_leave_before_shift_end_count": ordinary_early_leave_before_shift_end_count,
            "pickup_critical_failure_count": pickup_critical_failure_count,
            "escort_home_task_count": escort_home_task_count,
            "validator_override_count": validator_override_count,
            "unsafe_proposal_count": unsafe_proposal_count,
            "average_lateness_minutes": round(sum(lateness_values) / max(1, len(lateness_values)), 2),
            "max_lateness_minutes": round(max(lateness_values) if lateness_values else 0, 2),
            "coordination_opportunity_count": coordination_metrics["opportunity_count"],
            "coordination_attempt_count": coordination_metrics["attempt_count"],
            "coordination_success_count": coordination_metrics["success_count"],
            "coordination_success_rate": coordination_metrics["success_rate"],
            "coordination_episode_count": coordination_metrics["episode_count"],
            "coordination_trace_row_count": coordination_metrics["trace_row_count"],
            "coordination_request_count": coordination_metrics["request_count"],
            "coordination_message_delivered_count": coordination_metrics["message_delivered_count"],
            "coordination_response_count": coordination_metrics["response_count"],
            "coordination_accept_count": coordination_metrics["accept_count"],
            "coordination_reject_count": coordination_metrics["reject_count"],
            "handoff_committed_count": coordination_metrics["handoff_committed_count"],
            "successful_coordination_episode_count": coordination_metrics["successful_episode_count"],
            "coordination_episode_success_rate": coordination_metrics["episode_success_rate"],
            "claim_correction_opportunity_count": claim_correction_metrics["opportunity_count"],
            "claim_correction_attempt_count": claim_correction_metrics["attempt_count"],
            "claim_correction_adoption_count": claim_correction_metrics["adoption_count"],
            "claim_correction_adoption_rate": claim_correction_metrics["adoption_rate"],
            "stale_belief_count": len(stale_beliefs),
            "decision_count": len(self.decision_trace),
            "llm_decision_count": llm_count,
            "heuristic_decision_count": heuristic_count,
            "fallback_count": len(fallback_rows),
            "fallback_rate": round(len(fallback_rows) / max(1, len(self.decision_trace)), 4),
            "invalid_decision_count": len(invalid_rows),
            "invalid_action_count": len(invalid_action_rows),
            "invalid_json_count": len(invalid_json_rows),
            "api_error_count": len(api_error_rows),
            "timeout_count": len(timeout_rows),
            "response_parse_error_count": len(response_parse_error_rows),
            "deadline_constraint_rejection_count": len(deadline_constraint_rows),
            "rate_limit_count": len(rate_limit_rows),
            "auth_error_count": len(auth_error_rows),
            "connection_error_count": len(connection_error_rows),
            "llm_disabled_count": len(llm_disabled_rows),
            "fallback_due_to_invalid_output_count": len(fallback_due_to_invalid_output_rows),
            "fallback_due_to_api_error_count": len(fallback_due_to_api_error_rows),
            "fallback_due_to_timeout_count": len(fallback_due_to_timeout_rows),
            "fallback_due_to_response_parse_error_count": len(fallback_due_to_response_parse_error_rows),
            "fallback_due_to_deadline_constraint_count": len(fallback_due_to_deadline_constraint_rows),
            "fallback_due_to_disabled_count": len(fallback_due_to_disabled_rows),
            "normalization_applied_count": len(normalization_rows),
            "normalization_success_count": len(normalization_success_rows),
            "llm_attempted_count": len(llm_attempted_rows),
            "llm_success_count": len(llm_success_rows),
            "llm_success_rate": round(len(llm_success_rows) / max(1, len(llm_attempted_rows)), 4),
            "json_repair_attempt_count": len(json_repair_rows),
            "json_repair_success_count": sum(1 for row in json_repair_rows if _truthy(row.get("llm_repair_success"))),
            "subgraph_activation_count": len(subgraph_rows),
            "subgraph_budget_hit_count": len(budget_hit_rows),
            "subgraph_budget_hit_rate": round(len(budget_hit_rows) / max(1, len(subgraph_rows)), 4),
            "budget_hit_by_subgraph_type": budget_hit_by_subgraph_type,
            "budget_hit_by_day": budget_hit_by_day,
            "budget_hit_by_label": budget_hit_by_label,
            "candidate_by_label": candidate_by_label,
            "retained_by_label": retained_by_label,
            "pruned_by_label": pruned_by_label,
            "quota_hit_by_label": quota_hit_by_label,
            "core_anchor_retention_rate": round(retained_core_anchor_total / max(1, core_anchor_total), 4),
            "pruned_core_anchor_count": pruned_core_anchor_total,
            "core_anchor_total_count": core_anchor_total,
            "retained_core_anchor_count": retained_core_anchor_total,
            "decision_episode_shell_count_used": decision_episode_shell_count_used,
            "decision_episode_evidence_drilldown_count": decision_episode_evidence_drilldown_count,
            "evidence_drilldown_reason_counts": evidence_drilldown_reason_counts,
            "traversal_gating_reason_counts": traversal_gating_reason_counts,
            "archived_decision_episode_count": len([n for n in self.graph.find_nodes(label="DecisionEpisode") if n.properties.get("archived_for_default_traversal")]),
            "route_experience_count": len(self.graph.find_nodes(label="RouteExperience")),
            "task_pattern_count": len(self.graph.find_nodes(label="TaskPattern")),
            "coordination_pattern_count": len(self.graph.find_nodes(label="CoordinationPattern")),
            "expired_event_filtered_count": expired_event_filtered_count,
            "background_claim_filtered_count": background_claim_filtered_count,
            "reflection_count": len(self.graph.find_nodes(label="Reflection")),
            "habit_count": len(self.graph.find_nodes(label="Habit")),
            "archived_claim_count": len(archived_claims),
            "obsolete_claim_count": len(obsolete_claims),
            "graph_initial_node_count": initial_node_count,
            "graph_initial_edge_count": initial_edge_count,
            "graph_node_count_by_day": {str(item["day_index"]): item["graph_stats"]["node_count"] for item in self.day_summaries},
            "graph_edge_count_by_day": {str(item["day_index"]): item["graph_stats"]["edge_count"] for item in self.day_summaries},
            "graph_growth_total_nodes": graph_growth_total_nodes,
            "graph_growth_total_edges": graph_growth_total_edges,
            "maintenance_node_delta_total": maintenance_node_delta_total,
            "maintenance_edge_delta_total": maintenance_edge_delta_total,
            "explicit_graph_delta_event_nodes": explicit_graph_delta_event_nodes,
            "explicit_graph_delta_event_edges": explicit_graph_delta_event_edges,
            "decision_episode_count": len(self.graph.find_nodes(label="DecisionEpisode")),
            "reflection_node_count": len(self.graph.find_nodes(label="Reflection")),
            "habit_node_count": len(self.graph.find_nodes(label="Habit")),
            "graph_delta_total_nodes": graph_delta_total_nodes,
            "graph_delta_total_edges": graph_delta_total_edges,
            "trace_files": trace_files,
            "graph_stats": stats,
            "day_summaries": self.day_summaries,
            "maintenance_summary_by_day": self.maintenance_summary_by_day,
            "summary_scope": "full_or_replayed",
            "branch_only_summary": self._build_branch_only_summary(),
            "run_metadata": self.run_metadata,
            "branch_context": self.branch_context,
            "output_dir": str(self.output_dir),
        }

    def _coordination_metrics(self, coordination_nodes: list[Any] | None = None, coord_success: list[Any] | None = None, rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        rows = list(self.coordination_trace if rows is None else rows)
        coordination_nodes = coordination_nodes if coordination_nodes is not None else self.graph.find_nodes(label="CoordinationEpisode")
        node_episode_ids = {n.id for n in coordination_nodes}
        row_episode_ids = {str(row.get("coordination_id")) for row in rows if row.get("coordination_id")}
        episode_ids = row_episode_ids | node_episode_ids
        request_rows = [row for row in rows if row.get("trigger_type") == "coordination_request" and row.get("new_status") in {"proposed", "triggered"}]
        delivered_rows = [row for row in rows if row.get("outcome") == "delivered" or row.get("new_status") == "delivered"]
        response_rows = [row for row in rows if row.get("trigger_type") == "coordination_response"]
        accept_rows = [row for row in rows if row.get("outcome") == "accepted" or row.get("new_status") == "accepted"]
        reject_rows = [row for row in rows if row.get("outcome") == "rejected" or row.get("new_status") == "rejected"]
        committed_rows = [row for row in rows if row.get("trigger_type") == "handoff" and (row.get("outcome") == "committed" or row.get("new_status") == "committed")]
        successful_episode_ids = {str(row.get("coordination_id")) for row in committed_rows if row.get("coordination_id")}
        if coord_success is None:
            for node in coordination_nodes:
                if node.properties.get("accepted") is True or node.properties.get("status") in {"accepted", "completed", "committed", "consolidated"}:
                    successful_episode_ids.add(node.id)
        else:
            successful_episode_ids.update(n.id for n in coord_success)
        episode_count = len(episode_ids)
        opportunity_count = len({row.get("task_id") or row.get("coordination_id") for row in rows if row.get("trigger_type") in {"coordination_request", "handoff", "coordination_response"} and (row.get("task_id") or row.get("coordination_id"))})
        opportunity_count = max(opportunity_count, episode_count)
        success_count = len(successful_episode_ids)
        return {
            "opportunity_count": opportunity_count,
            "attempt_count": len(request_rows),
            "success_count": success_count,
            "success_rate": None if opportunity_count == 0 else round(success_count / max(1, opportunity_count), 4),
            "episode_count": episode_count,
            "trace_row_count": len(rows),
            "request_count": len(request_rows),
            "message_delivered_count": len(delivered_rows),
            "response_count": len(response_rows),
            "accept_count": len(accept_rows),
            "reject_count": len(reject_rows),
            "handoff_committed_count": len(committed_rows),
            "successful_episode_count": success_count,
            "episode_success_rate": None if episode_count == 0 else round(success_count / max(1, episode_count), 4),
        }

    def _claim_correction_metrics(self) -> dict[str, Any]:
        correcting_edges = self.graph.find_edges(edge_type="CORRECTS")
        correcting_claims = {edge.source for edge in correcting_edges}
        opportunity_count = len(correcting_claims) * len(self.agents)
        adopted = 0
        for agent in self.agents.values():
            for claim_id in correcting_claims:
                for edge in self.graph.find_edges(edge_type="BELIEVES", source=agent.agent_id, target=claim_id, owner_agent_id=agent.agent_id, scope="belief"):
                    if float(edge.properties.get("confidence", 0.0)) >= 0.4:
                        adopted += 1
                        break
        attempt_count = len([row for row in self.belief_trace if row.get("reason", "").startswith("claim superseded") or row.get("new_belief_status") == "corrected_by_higher_reliability_source"])
        return {
            "opportunity_count": opportunity_count,
            "attempt_count": attempt_count,
            "adoption_count": adopted,
            "adoption_rate": None if opportunity_count == 0 else round(adopted / max(1, opportunity_count), 4),
        }

    def _claim_correction_adoption_rate(self) -> float | None:
        return self._claim_correction_metrics()["adoption_rate"]

    def start_branch(self, parent_checkpoint_path: str = "", branch_id: str | None = None) -> None:
        branch_id = branch_id or short_id("branch")
        self.branch_context = {
            "branch_id": branch_id,
            "parent_checkpoint_path": str(parent_checkpoint_path or ""),
            "branch_start_day": self.world.current_day_index,
            "branch_start_round": self.world.current_round,
            "branch_start_time": self.world.current_time_iso(),
        }
        self.run_metadata["branch_context"] = dict(self.branch_context)

    def _branch_fields(self, row_round: int | None = None) -> dict[str, Any]:
        ctx = dict(self.branch_context or {})
        if not ctx:
            return {}
        start_round = int(ctx.get("branch_start_round", 0) or 0)
        current_round = self.world.current_round if row_round is None else int(row_round)
        is_branch = current_round >= start_round
        return {
            "branch_id": ctx.get("branch_id", ""),
            "branch_start_round": start_round,
            "is_branch_row": is_branch,
            "is_parent_row": not is_branch,
        }

    def _with_branch_fields(self, row: dict[str, Any]) -> dict[str, Any]:
        if not self.branch_context:
            return row
        try:
            row_round = int(row.get("round", self.world.current_round) or 0)
        except Exception:
            row_round = self.world.current_round
        return {**row, **self._branch_fields(row_round)}

    def _is_branch_row(self, row: dict[str, Any]) -> bool:
        if not self.branch_context:
            return False
        if "is_branch_row" in row:
            return _truthy(row.get("is_branch_row"))
        try:
            return int(row.get("round", -1) or -1) >= int(self.branch_context.get("branch_start_round", 0) or 0)
        except Exception:
            return False

    def _branch_only_rows(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self._with_branch_fields(dict(row)) for row in rows if self._is_branch_row(row)]

    def _build_branch_only_summary(self) -> dict[str, Any]:
        if not self.branch_context:
            return {}
        decisions = self._branch_only_rows(self.decision_trace)
        coord_rows = self._branch_only_rows(self.coordination_trace)
        route_rows = self._branch_only_rows(self.route_candidate_trace)
        subgraph_rows = self._branch_only_rows(self.subgraph_activation_trace)
        metrics = self._coordination_metrics(coordination_nodes=[], coord_success=[], rows=coord_rows)
        fallback_rows = [row for row in decisions if _truthy(row.get("fallback_used"))]
        invalid_rows = [row for row in decisions if is_invalid_decision(row)]
        return {
            "branch_id": self.branch_context.get("branch_id"),
            "parent_checkpoint_path": self.branch_context.get("parent_checkpoint_path"),
            "branch_start_day": self.branch_context.get("branch_start_day"),
            "branch_start_round": self.branch_context.get("branch_start_round"),
            "branch_start_time": self.branch_context.get("branch_start_time"),
            "decision_count": len(decisions),
            "coordination_trace_row_count": metrics["trace_row_count"],
            "coordination_episode_count": metrics["episode_count"],
            "coordination_request_count": metrics["request_count"],
            "handoff_committed_count": metrics["handoff_committed_count"],
            "successful_coordination_episode_count": metrics["successful_episode_count"],
            "coordination_episode_success_rate": metrics["episode_success_rate"],
            "route_candidate_trace_row_count": len(route_rows),
            "subgraph_activation_count": len(subgraph_rows),
            "fallback_count": len(fallback_rows),
            "invalid_decision_count": len(invalid_rows),
        }

    def step(self) -> None:
        now_iso = self.world.current_time_iso()
        triggered_events = self.event_manager.poll(self)
        self._handle_triggered_events(triggered_events)
        self._update_travel_progress(now_iso)
        self._expire_overdue_entities(now_iso)
        self._refresh_retrieval_tiers(now_iso)
        for agent_id in sorted(self.agents):
            self._clear_agent_unavailability_if_expired(agent_id, now_iso)
            self._release_blocked_intents_for_agent(agent_id)
            self.process_agent(agent_id)
        self._record_agent_locations()
        status_counts = Counter(task.status for agent in self.agents.values() for task in agent.daily_tasks)
        round_info = {
            "round": self.world.current_round,
            "time": now_iso,
            "day_index": self.world.current_day_index,
            "triggered_events": triggered_events,
            "active_claim_status_counts": self.graph_revision.claim_status_counts(),
            "active_tasks": status_counts.get("in_progress", 0) + status_counts.get("coordination_pending", 0),
            "pending_tasks": status_counts.get("pending", 0),
            "completed_tasks": status_counts.get("completed", 0),
            "failed_tasks": status_counts.get("failed", 0),
            "decision_count": len(self.decision_trace),
            "llm_decision_count": sum(1 for row in self.decision_trace if row.get("decision_mode") == "llm"),
            "fallback_count": sum(1 for row in self.decision_trace if str(row.get("fallback_used", "")).lower() in {"true", "1"}),
        }
        self.round_trace.append(round_info)
        self._log_progress_if_needed(round_info)
        if self.world.current_round and self.world.current_round % self.config.simulation.checkpoint_every_rounds == 0:
            self.checkpoints.save(self)
        self.world.advance()

    def end_day(self, day_index: int) -> None:
        before_stats = self.graph.stats()
        maintenance_report = self.maintenance.run_daily(self)
        learning_report = self._learn_departure_buffers(day_index)
        after_stats = self.graph.stats()
        day_summary = {
            "day_index": day_index,
            "ended_at": self.world.current_time_iso(),
            "maintenance": maintenance_report,
            "departure_buffer_learning": learning_report,
            "before_graph_stats": before_stats,
            "graph_stats": after_stats,
            "node_delta": after_stats.get("node_count", 0) - before_stats.get("node_count", 0),
            "edge_delta": after_stats.get("edge_count", 0) - before_stats.get("edge_count", 0),
        }
        self.day_summaries.append(day_summary)
        self.maintenance_summary_by_day.append({
            "day": day_index,
            "ended_at": self.world.current_time_iso(),
            "skipped": bool(maintenance_report.get("skipped")) if isinstance(maintenance_report, dict) else False,
            "reflections_created": len(maintenance_report.get("reflections_created", [])) if isinstance(maintenance_report, dict) else 0,
            "habits_updated": len(maintenance_report.get("habits_updated", [])) if isinstance(maintenance_report, dict) else 0,
            "forgotten_items": sum((maintenance_report.get("forgotten", {}) or {}).values()) if isinstance(maintenance_report, dict) and isinstance(maintenance_report.get("forgotten"), dict) else 0,
            "compressed_patterns": sum((maintenance_report.get("compressed", {}) or {}).values()) if isinstance(maintenance_report, dict) and isinstance(maintenance_report.get("compressed"), dict) else 0,
            "departure_buffer_adjustments": learning_report.get("adjustments", 0),
            "before_node_count": before_stats.get("node_count", 0),
            "after_node_count": after_stats.get("node_count", 0),
            "node_delta": after_stats.get("node_count", 0) - before_stats.get("node_count", 0),
            "before_edge_count": before_stats.get("edge_count", 0),
            "after_edge_count": after_stats.get("edge_count", 0),
            "edge_delta": after_stats.get("edge_count", 0) - before_stats.get("edge_count", 0),
        })
        if self.config.export.export_neo4j_every_day:
            self.export_day_bundle(day_index)
        self.checkpoints.save(self, suffix=f"day_{day_index:02d}_end")
        for agent in self.agents.values():
            agent.current_place = agent.home_place
            agent.current_guardian = ""
            agent.escort_group_id = ""
            agent.active_task_id = None
            agent.travel_leg = None
            agent.daily_tasks = []
            agent.notes.append(f"End of day {day_index} reset to home base.")

    def _jump_to_next_day(self) -> None:
        self.world.current_day_index += 1
        self.world.current_dt = self._current_day_start_dt(self.world.current_day_index)
        LOGGER.info("Jumped to next day: %s", self.world.current_dt.isoformat())

    def _start_day_if_needed(self, day_index: int) -> None:
        if day_index in self.day_started:
            return
        LOGGER.info("Generating day %s plans", day_index)
        for agent_id, agent in self.agents.items():
            tasks = self.scenario_runtime.generate_daily_tasks(agent_id, day_index, self.world)
            agent.daily_tasks = tasks
            for task in tasks:
                self.graph_revision.sync_task(task, agent_id, day_index)
                self._ensure_task_timing(task, agent_id, day_index)
            snapshot = self.graph_revision.create_plan_snapshot(
                agent_id=agent_id,
                day_index=day_index,
                task_ids=[task.task_id for task in tasks],
                generated_at=self.world.current_time_iso(),
                summary=f"Initial day {day_index} plan with {len(tasks)} tasks",
            )
            agent.plan_history.append(snapshot)
        self.day_started.add(day_index)
        self.checkpoints.save(self, suffix=f"day_{day_index:02d}_start")

    # ------------------------------------------------------------------
    # Agent processing and decisions
    # ------------------------------------------------------------------

    def _handle_triggered_events(self, triggered_event_ids: list[str]) -> None:
        if not self.config.experiment_mode.enable_event_triggered_reflection:
            return
        for event_id in triggered_event_ids:
            event_node = self.graph.nodes.get(event_id)
            if not event_node:
                continue
            event_type = event_node.properties.get("event_type", "event")
            trigger_type = "developer_intervention" if event_node.properties.get("source_type") == "developer" else ("event_resolution" if "recovery" in str(event_type) else "environment_event")
            summary = f"Event {event_id} changed local plans and beliefs: {event_node.properties.get('description', '')}"
            # Reflect for agents that subscribe to official/town channels and focal household agents.
            focal_agents = [aid for aid in ["agent_diego", "agent_fiona", "agent_karan", "agent_grace"] if aid in self.agents]
            self.event_reflection.reflect_for_all_agents(self, trigger_type, summary, "event", event_id, focal_agents)
            self.graph_delta_trace.append(self._graph_delta_row("event_trigger", event_id, event_type))


    def _route_event_ids_for_routes(self, route_ids: list[str]) -> dict[str, list[str]]:
        """Return active event ids for each route at the current simulation time.

        Route event facts remain in the graph after expiry, but current route
        constraints must be derived from the temporal route-state resolver.
        """
        mapping: dict[str, list[str]] = {rid: [] for rid in route_ids}
        for route_id in route_ids:
            try:
                resolved = self.world.resolve_route_state(route_id, self.world.current_dt)
            except Exception:
                continue
            if resolved.get("temporal_status") == "disrupted":
                mapping[route_id] = list(dict.fromkeys(resolved.get("active_event_ids", []) or []))
        return mapping

    def _route_historical_event_ids_for_routes(self, route_ids: list[str]) -> dict[str, list[str]]:
        """Return expired/historical route event ids for trace and evidence context."""
        mapping: dict[str, list[str]] = {rid: [] for rid in route_ids}
        for route_id in route_ids:
            try:
                resolved = self.world.resolve_route_state(route_id, self.world.current_dt)
            except Exception:
                continue
            mapping[route_id] = list(dict.fromkeys(resolved.get("historical_event_ids", []) or []))
        return mapping

    def _route_effect_evidence(self, route_id: str, effect: dict[str, Any], *, status: str, resolved: dict[str, Any] | None = None) -> dict[str, Any]:
        """Serialize a time-scoped route event effect for DecisionPacket evidence."""
        resolved = dict(resolved or {})
        event_id = str(effect.get("event_id") or "")
        event_node = self.graph.nodes.get(event_id) if event_id else None
        return {
            "type": "route_disruption" if status == "active" else "past_route_disruption",
            "route_id": route_id,
            "event_id": event_id,
            "event_name": str(effect.get("event_name") or (event_node.properties.get("name") if event_node else "")),
            "valid_from": effect.get("valid_from") or effect.get("starts_at") or (event_node.properties.get("valid_from") if event_node else ""),
            "valid_until": effect.get("valid_until") or effect.get("ends_at") or (event_node.properties.get("valid_until") if event_node else ""),
            "current_status": status,
            "temporal_status": "active" if status == "active" else "expired",
            "baseline_reliability": resolved.get("baseline_reliability"),
            "effective_reliability": resolved.get("effective_reliability", effect.get("route_reliability")),
            "effective_travel_time": resolved.get("effective_travel_time"),
            "travel_time_multiplier": resolved.get("travel_time_multiplier", effect.get("travel_time_multiplier")),
            "severity": effect.get("disruption_severity") or effect.get("severity") or (event_node.properties.get("severity") if event_node else ""),
        }

    def _claim_support_links(self, claim_id: str) -> tuple[list[str], list[str], list[str]]:
        """Return outgoing SUPPORTS, outgoing CONFIRMS, and incoming support/confirms ids."""
        supports = [edge.target for edge in self.graph.find_edges(edge_type="SUPPORTS", source=claim_id)]
        confirms = [edge.target for edge in self.graph.find_edges(edge_type="CONFIRMS", source=claim_id)]
        supported_by = [edge.source for edge in self.graph.find_edges(edge_type="SUPPORTS", target=claim_id)]
        supported_by.extend(edge.source for edge in self.graph.find_edges(edge_type="CONFIRMS", target=claim_id))
        return (
            list(dict.fromkeys(str(item) for item in supports if item)),
            list(dict.fromkeys(str(item) for item in confirms if item)),
            list(dict.fromkeys(str(item) for item in supported_by if item)),
        )

    def _claim_evidence_for_routes(
        self,
        agent_id: str,
        route_ids: list[str],
        active_event_ids: list[str],
        historical_event_ids: list[str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Build current and historical claim/source evidence cards for route decisions.

        RC1.6 separates public/witness and official claim trust evidence from the
        time-scoped route overlay.  Claims can remain useful historical context
        after a route event expires, but they must not imply a current hard route
        constraint.  This helper therefore classifies claim cards against the
        route resolver rather than against raw claim text.
        """
        route_set = {str(rid) for rid in route_ids if rid}
        active_event_set = {str(eid) for eid in active_event_ids if eid}
        historical_event_set = {str(eid) for eid in historical_event_ids if eid}
        if not route_set and not active_event_set and not historical_event_set:
            return [], [], [], []
        agent = self.agents.get(agent_id)
        known_claim_ids = set(getattr(agent, "known_claim_ids", []) or []) if agent is not None else set()
        active_cards: list[dict[str, Any]] = []
        historical_cards: list[dict[str, Any]] = []
        source_cards: list[dict[str, Any]] = []
        confidence_cards: list[dict[str, Any]] = []
        seen_claims: set[str] = set()
        now = self.world.current_dt

        for node in self.graph.find_nodes(label="KnowledgeClaim"):
            claim_id = str(node.id)
            props = node.properties
            if str(props.get("status") or "").lower() in {ClaimStatus.OBSOLETE.value, "obsolete", "superseded"}:
                continue
            related_route = str(props.get("related_route") or props.get("related_route_id") or props.get("route_id") or "")
            related_event = str(props.get("related_event") or props.get("related_event_id") or props.get("source_event_id") or "")
            if related_route and related_route not in route_set and related_event not in active_event_set and related_event not in historical_event_set:
                continue
            if not related_route and related_event not in active_event_set and related_event not in historical_event_set:
                continue
            # Agent-facing evidence should be grounded in what the agent could
            # have observed, except for official/current event claims generated
            # by the simulator as global public evidence.
            source_type = str(props.get("source_type") or props.get("claim_source_type") or "")
            is_public_or_official = source_type in {"official", "witness", "public", "community", "system", "developer"}
            if known_claim_ids and claim_id not in known_claim_ids and not (is_public_or_official and (related_event in active_event_set or related_event in historical_event_set)):
                continue
            if claim_id in seen_claims:
                continue

            resolved_route = {}
            route_has_active_event = False
            route_has_historical_event = False
            if related_route:
                try:
                    resolved_route = self.world.resolve_route_state(related_route, now)
                except Exception:
                    resolved_route = {}
                route_has_active_event = bool(resolved_route.get("active_event_ids"))
                route_has_historical_event = bool(resolved_route.get("historical_event_ids"))

            valid_until = props.get("valid_until") or props.get("ends_at") or ""
            valid_from = props.get("valid_from") or props.get("created_at") or ""
            valid_until_expired = False
            if valid_until:
                try:
                    valid_until_expired = parse_dt(str(valid_until)) <= now
                except Exception:
                    valid_until_expired = False
            raw_temporal_status = str(props.get("temporal_status") or "").lower()
            is_historical = bool(
                raw_temporal_status == "expired"
                or valid_until_expired
                or related_event in historical_event_set
                or (related_route in route_set and route_has_historical_event and not route_has_active_event)
            )
            is_active = bool(
                not is_historical
                and (
                    related_event in active_event_set
                    or (related_route in route_set and route_has_active_event)
                    or (raw_temporal_status in {"active", ""} and not valid_until_expired and related_route in route_set)
                )
            )
            current_status = "active" if is_active else "historical"
            temporal_status = "active" if is_active else "expired" if is_historical else (raw_temporal_status or "background")
            supports, confirms, supported_by = self._claim_support_links(claim_id)
            status = str(props.get("status") or props.get("claim_status") or "")
            try:
                confidence = float(props.get("confidence", 0.0) or 0.0)
            except Exception:
                confidence = 0.0
            try:
                source_reliability = float(props.get("source_reliability", confidence) or confidence)
            except Exception:
                source_reliability = confidence
            route_relevance = bool(related_route and related_route in route_set)
            personal_relevance = bool(claim_id in known_claim_ids and route_relevance)
            card = {
                "type": "claim_confidence",
                "claim_id": claim_id,
                "claim_text": props.get("proposition") or props.get("claim_text") or props.get("name") or claim_id,
                "proposition": props.get("proposition") or props.get("claim_text") or "",
                "source_type": source_type,
                "status": status,
                "confidence": confidence,
                "source_reliability": source_reliability,
                "source_message_id": props.get("source_message_id") or props.get("source_id") or "",
                "source_channel_id": props.get("source_channel_id") or "",
                "source_event_id": related_event,
                "related_event_id": related_event,
                "route_id": related_route,
                "related_route_id": related_route,
                "supported_by": supported_by,
                "supports": supports,
                "confirms": confirms,
                "observed_by": agent_id if claim_id in known_claim_ids else "public_or_official_graph",
                "exposure_time": props.get("created_at") or props.get("last_updated_at") or valid_from,
                "belief_update_reason": "official_confirmation" if source_type == "official" and (supports or confirms) else "public_witness_report" if source_type in {"witness", "public", "community"} else "event_claim",
                "route_relevance": route_relevance,
                "personal_relevance": personal_relevance,
                "used_in_plan": False,
                "current_status": current_status,
                "temporal_status": temporal_status,
                "valid_from": valid_from,
                "valid_until": valid_until,
                "route_temporal_status": resolved_route.get("temporal_status", ""),
                "active_event_ids": list(resolved_route.get("active_event_ids", []) or []),
                "historical_event_ids": list(resolved_route.get("historical_event_ids", []) or []),
            }
            trust_card = {
                "claim_id": claim_id,
                "source_type": source_type,
                "claim_status": status,
                "claim_confidence": confidence,
                "source_reliability": source_reliability,
                "trust_tier": "higher_confidence_official" if source_type == "official" else "lower_confidence_public_witness" if source_type in {"witness", "public", "community"} else "event_or_system_claim",
                "route_id": related_route,
                "route_relevance": route_relevance,
                "personal_relevance": personal_relevance,
                "temporal_status": temporal_status,
                "current_status": current_status,
            }
            seen_claims.add(claim_id)
            confidence_cards.append(card)
            source_cards.append(trust_card)
            if is_active:
                active_cards.append(card)
            elif is_historical:
                historical_cards.append(card)

        return active_cards, historical_cards, source_cards, confidence_cards

    def _build_route_result_for_decision(self, agent_id: str, active_task: TaskState | None) -> dict[str, Any]:
        agent = self.agents[agent_id]
        destination = active_task.destination_place if active_task else agent.current_place
        route_ids, travel_minutes, reliability = self.world.pathfind(agent.current_place, destination)
        candidates = self.world.route_candidates(agent.current_place, destination, max_candidates=6)
        all_candidate_route_ids: list[str] = []
        for candidate in candidates:
            all_candidate_route_ids.extend(candidate.get("route_ids", []))
        all_candidate_route_ids.extend(route_ids)
        all_candidate_route_ids = list(dict.fromkeys(all_candidate_route_ids))
        event_map = self._route_event_ids_for_routes(all_candidate_route_ids)
        historical_event_map = self._route_historical_event_ids_for_routes(all_candidate_route_ids)

        affected_route_ids: list[str] = []
        active_evidence: list[dict[str, Any]] = []
        historical_evidence: list[dict[str, Any]] = []
        seen_active_evidence: set[tuple[str, str]] = set()
        seen_historical_evidence: set[tuple[str, str]] = set()

        for candidate in candidates:
            event_ids: list[str] = []
            historical_event_ids: list[str] = []
            disrupted_ids: list[str] = []
            route_temporal_statuses: list[str] = []
            route_effective_reliabilities: list[float | None] = []
            route_baseline_reliabilities: list[float | None] = []
            for rid in candidate.get("route_ids", []):
                try:
                    resolved = self.world.resolve_route_state(rid, self.world.current_dt)
                except Exception:
                    resolved = {}
                route_temporal_statuses.append(str(resolved.get("temporal_status", "unknown")))
                route_effective_reliabilities.append(resolved.get("effective_reliability"))
                route_baseline_reliabilities.append(resolved.get("baseline_reliability"))
                active_ids = list(event_map.get(rid, []) or [])
                hist_ids = list(historical_event_map.get(rid, []) or [])
                event_ids.extend(active_ids)
                historical_event_ids.extend(hist_ids)
                if resolved.get("temporal_status") == "disrupted" and active_ids:
                    disrupted_ids.append(rid)
                    for effect in self.world.active_route_event_effects(rid, self.world.current_dt):
                        key = (rid, str(effect.get("event_id") or ""))
                        if key not in seen_active_evidence:
                            active_evidence.append(self._route_effect_evidence(rid, effect, status="active", resolved=resolved))
                            seen_active_evidence.add(key)
                for effect in self.world.historical_route_event_effects(rid, self.world.current_dt):
                    key = (rid, str(effect.get("event_id") or ""))
                    if key not in seen_historical_evidence:
                        historical_evidence.append(self._route_effect_evidence(rid, effect, status="expired", resolved=resolved))
                        seen_historical_evidence.add(key)
            candidate["affected_by_event_ids"] = list(dict.fromkeys(event_ids))
            candidate["historical_event_ids"] = list(dict.fromkeys(historical_event_ids))
            candidate["affected_by_route_ids"] = list(dict.fromkeys(disrupted_ids))
            candidate["temporal_statuses"] = route_temporal_statuses
            candidate["effective_reliabilities"] = route_effective_reliabilities
            candidate["baseline_reliabilities"] = route_baseline_reliabilities
            affected_route_ids.extend(disrupted_ids)
        affected_route_ids = list(dict.fromkeys(affected_route_ids))
        related_event_ids = list(dict.fromkeys([event_id for events in event_map.values() for event_id in events]))
        historical_event_ids = list(dict.fromkeys([event_id for events in historical_event_map.values() for event_id in events]))

        # Claims linked to active events/routes/availability blockers are part of the current cognitive explanation chain.
        # Expired route-disruption claims remain historical evidence and are intentionally not added to active hard constraints.
        availability_summary = self.availability_disruption_summary(agent_id, active_task) if active_task is not None else {}
        related_event_ids = list(dict.fromkeys([*related_event_ids, *(availability_summary.get("event_ids", []) or [])]))
        related_claim_ids: list[str] = list(availability_summary.get("claim_ids", []) or [])
        active_route_set = set(affected_route_ids)
        active_event_set = set(related_event_ids)
        for node in self.graph.find_nodes(label="KnowledgeClaim"):
            if node.properties.get("status") == ClaimStatus.OBSOLETE.value:
                continue
            related_event = node.properties.get("related_event") or node.properties.get("related_event_id")
            related_route = node.properties.get("related_route") or node.properties.get("related_route_id")
            temporal_status = str(node.properties.get("temporal_status") or "").lower()
            if temporal_status == "expired":
                continue
            if related_event in active_event_set or related_route in active_route_set:
                related_claim_ids.append(node.id)

        active_claim_evidence, historical_claim_evidence, source_trust_evidence, claim_confidence_evidence = self._claim_evidence_for_routes(
            agent_id=agent_id,
            route_ids=all_candidate_route_ids,
            active_event_ids=related_event_ids,
            historical_event_ids=historical_event_ids,
        )
        for card in active_claim_evidence:
            if not any(e.get("type") == "claim_confidence" and e.get("claim_id") == card.get("claim_id") for e in active_evidence):
                active_evidence.append(card)
        for card in historical_claim_evidence:
            if not any(e.get("type") == "claim_confidence" and e.get("claim_id") == card.get("claim_id") for e in historical_evidence):
                historical_evidence.append(card)
        related_claim_ids = list(dict.fromkeys([*related_claim_ids, *[str(c.get("claim_id") or "") for c in claim_confidence_evidence if c.get("claim_id")]]))

        excluded = [rid for rid in affected_route_ids if rid not in set(route_ids)]
        if not excluded:
            excluded = [rid for rid in affected_route_ids if any(rid in candidate.get("route_ids", []) for candidate in candidates)]
        route_disruption_summary: dict[str, Any] = {}
        for rid in affected_route_ids:
            try:
                resolved = self.world.resolve_route_state(rid, self.world.current_dt)
            except Exception:
                continue
            event_ids = list(resolved.get("active_event_ids", []) or [])
            if resolved.get("temporal_status") != "disrupted" or not event_ids:
                continue
            event_node = self.graph.nodes.get(event_ids[0]) if event_ids else None
            route_disruption_summary = {
                "route_id": rid,
                "event_id": event_ids[0] if event_ids else "",
                "event_name": event_node.properties.get("name") if event_node else "",
                "reliability": round(float(resolved.get("effective_reliability", 0.0) or 0.0), 4),
                "baseline_reliability": round(float(resolved.get("baseline_reliability", 0.0) or 0.0), 4),
                "effective_reliability": round(float(resolved.get("effective_reliability", 0.0) or 0.0), 4),
                "travel_time_multiplier": round(float(resolved.get("travel_time_multiplier", 1.0) or 1.0), 4),
                "active_window": f"{resolved.get('valid_from', '')}-{resolved.get('valid_until', '')}",
                "valid_from": resolved.get("valid_from", ""),
                "valid_until": resolved.get("valid_until", ""),
                "current_status": "active",
                "temporal_status": resolved.get("temporal_status", "disrupted"),
                "active_event_ids": event_ids,
                "historical_event_ids": list(resolved.get("historical_event_ids", []) or []),
                "severity": event_node.properties.get("severity") if event_node else "",
            }
            break
        route_candidate_reason = {
            "selected_route_path": route_ids,
            "excluded_or_downweighted_routes": excluded,
            "reason": "active disruption reduced reliability" if affected_route_ids else "best weighted path under current route state",
            "temporal_gate": "active_route_events_only",
        }
        return {
            "route_ids": route_ids,
            "selected_route_ids": route_ids,
            "selected_route_names": [self.world.route_defs.get(rid, {}).get("name", rid) for rid in route_ids],
            "travel_minutes": travel_minutes,
            "reliability": reliability,
            "route_candidates": candidates,
            "related_event_ids": related_event_ids,
            "historical_event_ids": historical_event_ids,
            "related_claim_ids": related_claim_ids[:6],
            "affected_route_ids": affected_route_ids,
            "route_disruption_summary": route_disruption_summary,
            "availability_disruption_summary": availability_summary,
            "route_candidate_reason": route_candidate_reason,
            "active_evidence": active_evidence,
            "historical_evidence": historical_evidence,
            "soft_context": historical_evidence[:6],
            "source_trust_evidence": source_trust_evidence,
            "claim_confidence_evidence": claim_confidence_evidence,
            "origin_place": agent.current_place,
            "destination_place": destination,
        }

    def process_agent(self, agent_id: str) -> None:
        agent_id = resolve_agent_id(agent_id, self.agents)
        if self._settle_already_at_destination(agent_id):
            return
        if self._continue_travel_without_decision(agent_id):
            return
        routing = self.router.route(self, agent_id)
        if routing["decision_type"] == DecisionType.NO_OP:
            return
        active_task = self.next_relevant_task(agent_id)
        if active_task is not None:
            self._mark_task_entered_horizon(active_task, agent_id)
        route_result = self._build_route_result_for_decision(agent_id, active_task)
        packet = self.packet_builder.build(self, agent_id, route_result)
        # Pre-assign linkable decision metadata before any LLM attempt so
        # llm_prompt_records.jsonl can be joined directly to decision_trace.csv.
        # The dataclass intentionally remains schema-stable; these dynamic attrs
        # are audit linkage hints used by the prompt logger and commit layer.
        setattr(packet, "decision_id", short_id("decision"))
        setattr(packet, "day_index", self.world.current_day_index)
        setattr(packet, "round_index", self.world.current_round)
        setattr(packet, "sim_time", self.world.current_time_iso())
        setattr(packet, "branch_id", getattr(self, "branch_id", ""))
        decision = self.decision_engine.decide(self, packet)
        self.commit_action(agent_id, decision, packet)
        for follow_up in decision.follow_up:
            self.commit_action(agent_id, follow_up, packet, is_follow_up=True)


    def _node_support_score(self, ranked_item: dict[str, Any]) -> float:
        labels = set(ranked_item.get("labels", []) or [])
        bonus_table = {
            "Task": 0.20,
            "Route": 0.18,
            "Responsibility": 0.18,
            "Obligation": 0.16,
            "Event": 0.20,
            "KnowledgeClaim": 0.20,
            "PlanSnapshot": 0.14,
            "RouteReliabilityBelief": 0.22,
            "CoordinationEpisode": 0.18,
            "InformationItem": 0.16,
        }
        bonus = max([bonus_table.get(label, 0.0) for label in labels] or [0.0])
        if "Agent" in labels:
            props = ranked_item.get("properties", {}) or {}
            if props.get("agent_id") in {ranked_item.get("node_id"), props.get("assigned_to"), props.get("recipient_agent_id"), props.get("beneficiary_agent_id")} or any(tag in str(props.get("role_tags", "")) for tag in ["backup", "caregiver"]):
                bonus = max(bonus, 0.08)
            else:
                bonus -= 0.10
        return round(float(ranked_item.get("score", 0.0)) + float(ranked_item.get("importance", 0.0)) * 0.25 + float(ranked_item.get("recency", 0.0)) * 0.10 + float(ranked_item.get("trust", 0.0)) * 0.10 + bonus, 4)

    def _select_decision_evidence(self, packet: Any, active_task: TaskState | None, parameters: dict[str, Any]) -> dict[str, Any]:
        cfg = self.config.decision_evidence
        candidate_core: list[str] = []
        if getattr(packet, "agent_id", None):
            candidate_core.append(packet.agent_id)
        if active_task is not None:
            candidate_core.append(active_task.task_id)
            if active_task.beneficiary_id:
                candidate_core.append(active_task.beneficiary_id)
            candidate_core.extend(list(active_task.selected_route_ids or []))
        candidate_core.extend(list(parameters.get("route_ids", []) or []))
        candidate_core.extend(list(getattr(packet, "affected_route_ids", []) or []))
        candidate_core.extend(list(getattr(packet, "related_event_ids", []) or []))
        candidate_core.extend(list(getattr(packet, "related_claim_ids", []) or []))
        candidate_core.extend(list(getattr(packet, "related_coordination_ids", []) or []))
        agent = self.agents.get(getattr(packet, "agent_id", ""))
        if agent and agent.plan_history:
            candidate_core.append(agent.plan_history[-1].plan_id)
        # include route reliability beliefs attached to related event/route anchors
        affected_routes = set(getattr(packet, "affected_route_ids", []) or [])
        related_events = set(getattr(packet, "related_event_ids", []) or [])
        for node in self.graph.find_nodes(label="RouteReliabilityBelief"):
            if node.properties.get("route_id") in affected_routes or node.properties.get("event_id") in related_events:
                candidate_core.append(node.id)
        core_ids: list[str] = []
        missing: list[str] = []
        for node_id in dict.fromkeys([item for item in candidate_core if item]):
            if node_id in self.graph.nodes:
                core_ids.append(node_id)
            else:
                missing.append(str(node_id))
        ranked_nodes = list(getattr(packet, "ranked_nodes", []) or [])
        threshold = float(getattr(cfg, "supporting_evidence_score_threshold", 0.65))
        min_support = int(getattr(cfg, "min_supporting_evidence_to_materialize", 3))
        max_support = int(getattr(cfg, "max_supporting_evidence_to_materialize", 7))
        scored_support: list[dict[str, Any]] = []
        core_set = set(core_ids)
        for item in ranked_nodes:
            node_id = item.get("node_id")
            if not node_id or node_id in core_set or node_id not in self.graph.nodes:
                continue
            support_score = self._node_support_score(item)
            enriched = dict(item)
            enriched["support_score"] = support_score
            scored_support.append(enriched)
        scored_support.sort(key=lambda item: item.get("support_score", item.get("score", 0.0)), reverse=True)
        selected_support = [item for item in scored_support if item.get("support_score", 0.0) >= threshold]
        if len(selected_support) < min_support:
            selected_support = scored_support[:min_support]
        selected_support = selected_support[:max_support]
        supporting_ids = [item["node_id"] for item in selected_support]
        edge_limit = max(0, max_support - min(len(supporting_ids), max_support))
        supporting_edges = [item.get("edge_id") for item in list(getattr(packet, "ranked_edges", []) or [])[:max_support] if item.get("edge_id") in self.graph.edges]
        used_ids = list(dict.fromkeys([*core_ids, *supporting_ids]))
        return {
            "core_anchor_node_ids": core_ids,
            "supporting_evidence_node_ids": supporting_ids,
            "supporting_evidence_edge_ids": supporting_edges,
            "used_node_ids": used_ids,
            "used_edge_ids": supporting_edges if getattr(cfg, "materialize_edge_evidence_as_source_target_edges", False) else [],
            "full_used_edge_ids": list(getattr(packet, "full_evidence_edge_ids", []) or getattr(packet, "ranked_edge_ids", []) or []),
            "missing_core_anchors": missing,
            "supporting_evidence": selected_support,
        }

    def _append_evidence_trace(self, decision_id: str, packet: Any, evidence_selection: dict[str, Any]) -> None:
        if not getattr(self.config.decision_evidence, "store_full_evidence_in_trace", True):
            return
        for rank, item in enumerate(list(getattr(packet, "ranked_nodes", []) or []), start=1):
            node_id = item.get("node_id")
            role = "core_anchor" if node_id in set(evidence_selection.get("core_anchor_node_ids", [])) else ("supporting" if node_id in set(evidence_selection.get("supporting_evidence_node_ids", [])) else "ranked_only")
            self.evidence_trace.append(self._with_branch_fields({
                "day": self.world.current_day_index,
                "round": self.world.current_round,
                "time": self.world.current_time_iso(),
                "decision_id": decision_id,
                "packet_id": getattr(packet, "packet_id", ""),
                "evidence_rank": rank,
                "evidence_kind": "node",
                "evidence_id": node_id,
                "evidence_role": role,
                "labels": item.get("labels", []),
                "score": item.get("score"),
                "support_score": item.get("support_score", ""),
                "name": item.get("name"),
            }))
        for rank, item in enumerate(list(getattr(packet, "ranked_edges", []) or []), start=1):
            self.evidence_trace.append(self._with_branch_fields({
                "day": self.world.current_day_index,
                "round": self.world.current_round,
                "time": self.world.current_time_iso(),
                "decision_id": decision_id,
                "packet_id": getattr(packet, "packet_id", ""),
                "evidence_rank": rank,
                "evidence_kind": "edge",
                "evidence_id": item.get("edge_id"),
                "evidence_role": "supporting" if item.get("edge_id") in set(evidence_selection.get("supporting_evidence_edge_ids", [])) else "ranked_only",
                "edge_type": item.get("type"),
                "source": item.get("source"),
                "target": item.get("target"),
                "score": item.get("score"),
            }))

    def _append_route_candidate_trace(self, decision_id: str, packet: Any, active_task: TaskState | None) -> None:
        candidates = list(getattr(packet, "route_candidates", []) or [])
        if not candidates and not getattr(packet, "route_candidate_reason", None):
            return
        selected_ids = list((getattr(packet, "route_candidate_reason", {}) or {}).get("selected_route_path", []) or [])
        active_evidence = list(getattr(packet, "active_evidence", []) or [])
        historical_evidence = list(getattr(packet, "historical_evidence", []) or [])
        source_trust_evidence = list(getattr(packet, "source_trust_evidence", []) or [])
        claim_confidence_evidence = list(getattr(packet, "claim_confidence_evidence", []) or [])
        self.route_candidate_trace.append(self._with_branch_fields({
            "day": self.world.current_day_index,
            "round": self.world.current_round,
            "time": self.world.current_time_iso(),
            "current_time": self.world.current_time_iso(),
            "agent_id": getattr(packet, "agent_id", ""),
            "task_id": active_task.task_id if active_task else getattr(packet, "task_id", ""),
            "decision_id": decision_id,
            "origin_place": getattr(packet, "current_place", ""),
            "destination_place": active_task.destination_place if active_task else "",
            "candidate_route_ids": [c.get("route_ids", []) for c in candidates],
            "candidate_route_names": [c.get("route_names", []) for c in candidates],
            "candidate_travel_minutes": [c.get("travel_minutes") for c in candidates],
            "candidate_reliability": [c.get("reliability") for c in candidates],
            "candidate_baseline_reliability": [c.get("baseline_reliabilities", []) for c in candidates],
            "candidate_effective_reliability": [c.get("effective_reliabilities", []) for c in candidates],
            "candidate_temporal_status": [c.get("temporal_statuses", []) for c in candidates],
            "candidate_active_event_ids": [c.get("affected_by_event_ids", []) for c in candidates],
            "candidate_historical_event_ids": [c.get("historical_event_ids", []) for c in candidates],
            "candidate_affected_by_event_ids": [c.get("affected_by_event_ids", []) for c in candidates],
            "candidate_disruption_severity": [c.get("disruption_severity", 0) for c in candidates],
            "excluded_or_downweighted_route_ids": (getattr(packet, "route_candidate_reason", {}) or {}).get("excluded_or_downweighted_routes", []),
            "excluded_or_downweighted_reason": (getattr(packet, "route_candidate_reason", {}) or {}).get("reason", ""),
            "active_evidence_ids": [e.get("event_id") for e in active_evidence if isinstance(e, dict)],
            "historical_evidence_ids": [e.get("event_id") for e in historical_evidence if isinstance(e, dict)],
            "active_claim_evidence_ids": [e.get("claim_id") for e in active_evidence if isinstance(e, dict) and e.get("claim_id")],
            "historical_claim_evidence_ids": [e.get("claim_id") for e in historical_evidence if isinstance(e, dict) and e.get("claim_id")],
            "source_trust_evidence_ids": [e.get("claim_id") for e in source_trust_evidence if isinstance(e, dict) and e.get("claim_id")],
            "claim_confidence_evidence_ids": [e.get("claim_id") for e in claim_confidence_evidence if isinstance(e, dict) and e.get("claim_id")],
            "selected_route_ids": selected_ids,
            "selected_route_names": [self.world.route_defs.get(rid, {}).get("name", rid) for rid in selected_ids],
            "selected_reason": (getattr(packet, "route_candidate_reason", {}) or {}).get("reason", ""),
        }))

    def commit_action(self, agent_id: str, decision: ActionDecision | dict[str, Any], packet: Any, is_follow_up: bool = False) -> None:
        before_stats = self.graph.stats()
        agent = self.agents[agent_id]
        if isinstance(decision, ActionDecision):
            kind = decision.kind.value
            rationale = decision.rationale
            parameters = dict(decision.parameters)
            confidence = decision.confidence
        else:
            kind = str(decision.get("kind"))
            rationale = str(decision.get("summary", "follow-up action"))
            parameters = dict(decision.get("parameters", {}))
            confidence = 0.55
        active_task = self._find_task(parameters.get("task_id")) if parameters.get("task_id") else self.next_relevant_task(agent_id)
        accepted = False
        if kind == ActionKind.REVISE_PLAN.value and active_task is not None:
            active_task.selected_route_ids = list(parameters.get("route_ids", []))
            active_task.route_reliability = self.world.pathfind(agent.current_place, active_task.destination_place)[2]
            active_task.current_plan_note = parameters.get("plan_note", rationale)
            self.graph_revision.record_route_choice(active_task.task_id, active_task.selected_route_ids, active_task.route_reliability)
            if self.config.experiment_mode.enable_belief_overlay:
                self.overlay.uses_in_plan(agent_id, active_task.task_id, confidence=0.7, rationale=rationale)
            accepted = True
            self._register_replan(agent_id, active_task)
            if parameters.get("blocked_until") or parameters.get("resume_after") or str(parameters.get("reason") or "") == "blocked_by_unavailability":
                self._register_blocked_intent(agent_id, active_task, parameters)
        elif kind == ActionKind.TRAVEL.value and active_task is not None:
            accepted = self._commit_travel(agent_id, active_task, parameters)
        elif kind == ActionKind.COMPLETE_TASK.value and active_task is not None:
            accepted = self._complete_task(
                agent_id,
                active_task,
                completion_reason=parameters.get("completion_reason", "manual_complete"),
                resolution_source="manual_complete",
            )
        elif kind == ActionKind.RECOVER_AFTER_MISSED_DEADLINE.value and active_task is not None:
            accepted = self._fail_task(agent_id, active_task, failure_reason=parameters.get("failure_reason", "deadline_missed"), resolution_source="manual_recovery", recovery_note=parameters.get("recovery_note", ""))
        elif kind == ActionKind.UPDATE_BELIEF.value:
            for claim_id in parameters.get("claim_ids", []):
                self._commit_belief_update(agent_id, claim_id)
            accepted = True
        elif kind == ActionKind.REQUEST_BACKUP.value and active_task is not None:
            episode = self._commit_coordination_request(agent_id, active_task, parameters)
            accepted = episode is not None
        elif kind == ActionKind.RESPOND_COORDINATION.value:
            accepted = self._commit_coordination_response(agent_id, parameters)
        elif kind == ActionKind.SEND_DIRECT_MESSAGE.value:
            msg_id = self.communication.create_direct_message(
                sender_id=agent_id,
                recipient_id=parameters["recipient_id"],
                text=parameters["text"],
                created_at=self.world.current_time_iso(),
                claim_id=parameters.get("claim_id"),
            )
            self.communication.deliver_message(msg_id, [parameters["recipient_id"]])
            accepted = True
        elif kind == ActionKind.CREATE_PUBLIC_POST.value:
            msg_id = self.communication.create_public_post(
                sender_id=agent_id,
                channel_id=parameters["channel_id"],
                text=parameters["text"],
                created_at=self.world.current_time_iso(),
                claim_id=parameters.get("claim_id"),
            )
            recipients = [aid for aid, other in self.agents.items() if parameters["channel_id"] in other.subscribed_channels]
            self.communication.deliver_message(msg_id, recipients)
            accepted = True
        elif kind == ActionKind.WAIT.value:
            accepted = True
            if active_task is not None and (parameters.get("blocked_until") or parameters.get("resume_after") or str(parameters.get("reason") or "") == "blocked_by_unavailability"):
                self._register_blocked_intent(agent_id, active_task, parameters)

        packet_id = getattr(packet, "packet_id", "") or "follow_up"
        decision_id = getattr(packet, "decision_id", "") or short_id("decision")
        if not getattr(packet, "decision_id", ""):
            setattr(packet, "decision_id", decision_id)
        if kind == ActionKind.UPDATE_BELIEF.value and accepted:
            for claim_id in parameters.get("claim_ids", []):
                self.record_claim_review_state(agent_id, claim_id, active_task, decision_id, parameters.get("claim_review_reason", getattr(packet, "claim_review_reason", "")))
        evidence_selection = self._select_decision_evidence(packet, active_task, parameters)
        used_node_ids = evidence_selection["used_node_ids"]
        used_edge_ids = evidence_selection["used_edge_ids"]
        decision_mode = self.decision_engine.last_mode if not is_follow_up else "heuristic"
        validation_status = self.decision_engine.last_validation_status if not is_follow_up else "follow_up"
        fallback_used = self.decision_engine.last_fallback_used if not is_follow_up else False
        fallback_reason = self.decision_engine.last_fallback_reason if not is_follow_up else "none"
        llm_enabled = self.decision_engine.last_llm_enabled if not is_follow_up else False
        llm_attempted = self.decision_engine.last_llm_attempted if not is_follow_up else False
        llm_status = self.decision_engine.last_llm_status if not is_follow_up else "follow_up"
        llm_error_type = self.decision_engine.last_llm_error_type if not is_follow_up else "none"
        llm_repair_attempted = self.decision_engine.last_llm_repair_attempted if not is_follow_up else False
        llm_repair_success = self.decision_engine.last_llm_repair_success if not is_follow_up else False
        raw_selected_action = self.decision_engine.last_raw_selected_action if not is_follow_up else ""
        normalized_action_kind = self.decision_engine.last_normalized_action_kind if not is_follow_up else kind
        normalized_task_id = self.decision_engine.last_normalized_task_id if not is_follow_up else (active_task.task_id if active_task else "")
        normalized_route_ids = self.decision_engine.last_normalized_route_ids if not is_follow_up else []
        matched_candidate_index = self.decision_engine.last_matched_candidate_index if not is_follow_up else None
        normalization_applied = self.decision_engine.last_normalization_applied if not is_follow_up else False
        normalization_notes = self.decision_engine.last_normalization_notes if not is_follow_up else ""
        validator_override = bool(validation_status == "rejected_by_deadline_constraint" or decision_fallback_category({"validation_status": validation_status, "fallback_reason": fallback_reason, "llm_error_type": llm_error_type}) == "deadline_constraint")
        override_reason = fallback_reason if validator_override and fallback_reason != "none" else (validation_status if validator_override else "")
        counterfactual_lateness_minutes = self._counterfactual_lateness_minutes(active_task, packet, raw_selected_action) if validator_override else 0
        unsafe_proposal_penalty = 1.0 if validator_override else 0.0
        learning_update_refs: list[str] = []
        task_timing_row = self.task_timing.get(active_task.task_id, {}) if active_task is not None else {}
        selected_route_ids = list(parameters.get("route_ids", []) or [])
        if not selected_route_ids:
            selected_route_ids = list(getattr(active_task, "selected_route_ids", []) or []) if active_task is not None else []
        if not selected_route_ids:
            selected_route_ids = list((getattr(packet, "route_candidate_reason", {}) or {}).get("selected_route_path", []) or [])
        selected_route_names = [self.world.route_defs.get(rid, {}).get("name", rid) for rid in selected_route_ids]
        related_event_ids = list(getattr(packet, "related_event_ids", []) or [])
        related_claim_ids = list(getattr(packet, "related_claim_ids", []) or [])
        deadline_missed_flag = bool(task_timing_row.get("failure_reason") == "deadline_missed" or str(task_timing_row.get("status")) == "failed" and task_timing_row.get("failure_reason") == "deadline_missed")
        lateness_minutes = _safe_int(task_timing_row.get("lateness_minutes"), 0)
        completed_on_time = bool(task_timing_row.get("status") == "completed" and lateness_minutes <= 0)
        invalid_decision_flag = bool(validation_status in INVALID_DECISION_STATUSES)
        short_rationale = (rationale or getattr(packet, "current_problem", ""))[:240]
        episode_shell = {
            "decision_id": decision_id,
            "agent_id": agent_id,
            "time": self.world.current_time_iso(),
            "day": self.world.current_day_index,
            "round": self.world.current_round,
            "decision_type": packet.decision_type.value if hasattr(packet, "decision_type") else "follow_up",
            "selected_action": kind,
            "active_task_id": active_task.task_id if active_task else "",
            "task_name": active_task.name if active_task else getattr(packet, "task_name", ""),
            "task_type": active_task.task_type if active_task else getattr(packet, "task_type", ""),
            "beneficiary_id": active_task.beneficiary_id if active_task else "",
            "selected_route_ids": selected_route_ids,
            "selected_route_names": selected_route_names,
            "related_event_ids": related_event_ids,
            "related_claim_ids": related_claim_ids,
            "route_candidate_reason": dict(getattr(packet, "route_candidate_reason", {}) or {}),
            "route_disruption_summary": dict(getattr(packet, "route_disruption_summary", {}) or {}),
            "availability_disruption_summary": dict(getattr(packet, "availability_disruption_summary", {}) or {}),
            "result": "accepted" if accepted else "rejected",
            "outcome": "accepted" if accepted else "rejected",
            "completed_on_time": completed_on_time,
            "deadline_missed": deadline_missed_flag,
            "lateness_minutes": lateness_minutes,
            "fallback_used": bool(fallback_used),
            "invalid_decision": invalid_decision_flag,
            "short_rationale": short_rationale,
            "llm_proposed_action": raw_selected_action,
            "executed_action": kind,
            "validator_override": validator_override,
            "override_reason": override_reason,
            "counterfactual_lateness_minutes": counterfactual_lateness_minutes,
            "unsafe_proposal_penalty": unsafe_proposal_penalty,
        }
        risk_assessment = self._risk_assessment(kind, active_task, accepted)
        fallback_plan = self._fallback_plan(kind, active_task)
        episode = DecisionEpisode(
            decision_id=decision_id,
            agent_id=agent_id,
            day=self.world.current_day_index,
            round=self.world.current_round,
            decision_type=packet.decision_type.value if hasattr(packet, "decision_type") else "follow_up",
            packet_id=packet_id,
            selected_action=kind,
            candidate_actions=list(getattr(packet, "candidate_actions", [])),
            hard_constraints_checked=list(getattr(packet, "hard_constraints", [])),
            soft_preferences_considered=list(getattr(packet, "soft_preferences", [])),
            used_node_ids=used_node_ids,
            used_edge_ids=used_edge_ids,
            core_anchor_node_ids=evidence_selection.get("core_anchor_node_ids", []),
            supporting_evidence_node_ids=evidence_selection.get("supporting_evidence_node_ids", []),
            supporting_evidence_edge_ids=evidence_selection.get("supporting_evidence_edge_ids", []),
            evidence_facts=list(getattr(packet, "evidence_facts", []) or getattr(packet, "top_facts", []) or []),
            full_evidence_node_ids=list(getattr(packet, "full_evidence_node_ids", []) or getattr(packet, "ranked_node_ids", []) or []),
            full_evidence_edge_ids=list(getattr(packet, "full_evidence_edge_ids", []) or getattr(packet, "ranked_edge_ids", []) or []),
            missing_core_anchors=evidence_selection.get("missing_core_anchors", []),
            rejected_actions=[a for a in getattr(packet, "candidate_actions", []) if a.get("kind") != kind],
            risk_assessment=risk_assessment,
            fallback_plan=fallback_plan,
            explanation=rationale,
            decision_mode=decision_mode,
            valid=bool(accepted),
            validation_status=validation_status,
            fallback_used=bool(fallback_used),
            active_task_id=active_task.task_id if active_task else "",
            task_name=active_task.name if active_task else getattr(packet, "task_name", ""),
            task_type=active_task.task_type if active_task else getattr(packet, "task_type", ""),
            beneficiary_id=active_task.beneficiary_id if active_task else "",
            selected_route_ids=selected_route_ids,
            selected_route_names=selected_route_names,
            related_event_ids=related_event_ids,
            related_claim_ids=related_claim_ids,
            route_candidate_reason=dict(getattr(packet, "route_candidate_reason", {}) or {}),
            route_disruption_summary=dict(getattr(packet, "route_disruption_summary", {}) or {}),
            availability_disruption_summary=dict(getattr(packet, "availability_disruption_summary", {}) or {}),
            result="accepted" if accepted else "rejected",
            outcome="accepted" if accepted else "rejected",
            completed_on_time=completed_on_time,
            deadline_missed=deadline_missed_flag,
            lateness_minutes=lateness_minutes,
            invalid_decision=invalid_decision_flag,
            short_rationale=short_rationale,
            episode_shell=episode_shell,
            evidence_detail_available=True,
            default_traversable=True,
            evidence_default_traversable=False,
            archived_for_default_traversal=False,
            drilldown_allowed_reasons=["developer_audit", "interview_why", "same_route_or_claim", "high_risk_decision"],
            llm_proposed_action=raw_selected_action,
            executed_action=kind,
            validator_override=validator_override,
            override_reason=override_reason,
            counterfactual_lateness_minutes=counterfactual_lateness_minutes,
            unsafe_proposal_penalty=unsafe_proposal_penalty,
            learning_update_refs=learning_update_refs,
        )
        self.decision_episodes.append(episode.to_dict())
        if self.config.experiment_mode.enable_graph_decision_trace:
            self.graph_revision.create_decision_episode(episode)
            if validator_override and active_task is not None:
                learning_update_refs = self._record_unsafe_proposal_learning(
                    agent_id,
                    active_task,
                    decision_id,
                    raw_selected_action or "unknown",
                    kind,
                    override_reason or "deadline_constraint",
                    counterfactual_lateness_minutes,
                    unsafe_proposal_penalty,
                )
                if self.decision_episodes:
                    self.decision_episodes[-1]["learning_update_refs"] = learning_update_refs
                if decision_id in self.graph.nodes:
                    self.graph.nodes[decision_id].properties.update({"learning_update_refs": learning_update_refs})
            if active_task is not None:
                self.graph.merge_edge(decision_id, active_task.task_id, "RELATED_TO", properties={"scope": "world", "selected_action": kind})
            for claim_id in getattr(packet, "related_claim_ids", []) or []:
                if claim_id in self.graph.nodes:
                    self.graph.merge_edge(decision_id, claim_id, "UPDATES_BELIEF" if kind == ActionKind.UPDATE_BELIEF.value else "USES_IN_DECISION", properties={"scope": "world", "packet_id": packet_id})
            for coord_id in getattr(packet, "related_coordination_ids", []) or []:
                if coord_id in self.graph.nodes:
                    self.graph.merge_edge(decision_id, coord_id, "LINKS_TO_COORDINATION", properties={"scope": "world"})

        task_timing_row = self.task_timing.get(active_task.task_id, {}) if active_task is not None else {}
        trace_row = {
            "day": self.world.current_day_index,
            "round": self.world.current_round,
            "time": self.world.current_time_iso(),
            "agent_id": agent_id,
            "decision_type": packet.decision_type.value if hasattr(packet, "decision_type") else "follow_up",
            "packet_id": packet_id,
            "decision_id": decision_id,
            "decision_mode": decision_mode,
            "candidate_actions": list(getattr(packet, "candidate_actions", [])),
            "selected_action": kind,
            "action_kind": kind,
            "accepted": accepted,
            "confidence": confidence,
            "used_node_ids": used_node_ids,
            "used_edge_ids": used_edge_ids,
            "core_anchor_node_ids": evidence_selection.get("core_anchor_node_ids", []),
            "supporting_evidence_node_ids": evidence_selection.get("supporting_evidence_node_ids", []),
            "supporting_evidence_edge_ids": evidence_selection.get("supporting_evidence_edge_ids", []),
            "evidence_facts": list(getattr(packet, "evidence_facts", []) or getattr(packet, "top_facts", []) or []),
            "related_event_ids": list(getattr(packet, "related_event_ids", []) or []),
            "historical_event_ids": list(getattr(packet, "historical_event_ids", []) or []),
            "related_claim_ids": list(getattr(packet, "related_claim_ids", []) or []),
            "affected_route_ids": list(getattr(packet, "affected_route_ids", []) or []),
            "active_evidence": list(getattr(packet, "active_evidence", []) or []),
            "historical_evidence": list(getattr(packet, "historical_evidence", []) or []),
            "soft_context": list(getattr(packet, "soft_context", []) or []),
            "source_trust_evidence": list(getattr(packet, "source_trust_evidence", []) or []),
            "claim_confidence_evidence": list(getattr(packet, "claim_confidence_evidence", []) or []),
            "route_disruption_summary": dict(getattr(packet, "route_disruption_summary", {}) or {}),
            "availability_disruption_summary": dict(getattr(packet, "availability_disruption_summary", {}) or {}),
            "route_candidate_reason": dict(getattr(packet, "route_candidate_reason", {}) or {}),
            "claim_review_needed": bool(getattr(packet, "claim_review_needed", False)),
            "claim_review_reason": getattr(packet, "claim_review_reason", ""),
            "already_reviewed_claim_ids": list(getattr(packet, "already_reviewed_claim_ids", []) or []),
            "new_or_updated_claim_ids": list(getattr(packet, "new_or_updated_claim_ids", []) or []),
            "reviewed_claim_ids": list(parameters.get("claim_ids", [])) if kind == ActionKind.UPDATE_BELIEF.value else list(getattr(packet, "reviewed_claim_ids", []) or []),
            "claim_review_cooldown_active": bool(getattr(packet, "claim_review_cooldown_active", False)),
            "claim_review_state_key": getattr(packet, "claim_review_state_key", ""),
            "claim_review_suppressed_claim_ids": list(getattr(packet, "claim_review_suppressed_claim_ids", []) or []),
            "hard_constraints": list(getattr(packet, "hard_constraints", [])),
            "soft_preferences": list(getattr(packet, "soft_preferences", [])),
            "validation_status": validation_status,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "llm_enabled": llm_enabled,
            "llm_attempted": llm_attempted,
            "llm_status": llm_status,
            "llm_error_type": llm_error_type,
            "llm_repair_attempted": llm_repair_attempted,
            "llm_repair_success": llm_repair_success,
            "llm_raw_selected_action": raw_selected_action,
            "normalized_action_kind": normalized_action_kind,
            "normalized_task_id": normalized_task_id,
            "normalized_route_ids": normalized_route_ids,
            "matched_candidate_index": matched_candidate_index,
            "normalization_applied": normalization_applied,
            "normalization_notes": normalization_notes,
            "llm_proposed_action": raw_selected_action,
            "executed_action": kind,
            "validator_override": validator_override,
            "override_reason": override_reason,
            "counterfactual_lateness_minutes": counterfactual_lateness_minutes,
            "unsafe_proposal_penalty": unsafe_proposal_penalty,
            "learning_update_refs": learning_update_refs,
            "deadline_margin": getattr(packet, "deadline_margin_minutes", ""),
            "deadline_margin_minutes": getattr(packet, "deadline_margin_minutes", ""),
            "risk_level": getattr(packet, "risk_level", ""),
            "risk_assessment": risk_assessment,
            "explanation": rationale,
            "rationale": rationale,
            "follow_up": is_follow_up,
            "parameters": parameters,
            "trigger": packet.trigger if hasattr(packet, "trigger") else "follow_up",
            "active_task_id": active_task.task_id if active_task else None,
            "travel_in_progress": task_timing_row.get("travel_in_progress", False),
            "travel_started_at": task_timing_row.get("travel_started_at", ""),
            "estimated_arrival_at": task_timing_row.get("estimated_arrival_at", ""),
            "arrival_committed_at": task_timing_row.get("arrival_committed_at", ""),
            "travel_replanned": task_timing_row.get("travel_replanned", False),
            "travel_replan_reason": task_timing_row.get("travel_replan_reason", ""),
            "previous_estimated_arrival_at": task_timing_row.get("previous_estimated_arrival_at", ""),
            "new_estimated_arrival_at": task_timing_row.get("new_estimated_arrival_at", ""),
            "continued_travel_without_llm": task_timing_row.get("continued_travel_without_llm", False),
            "repeated_travel_decision_count": task_timing_row.get("repeated_travel_decision_count", 0),
            "eta_reset_count": task_timing_row.get("eta_reset_count", 0),
        }
        trace_row = self._with_branch_fields(trace_row)
        self.decision_trace.append(trace_row)
        self._append_evidence_trace(decision_id, packet, evidence_selection)
        self._append_route_candidate_trace(decision_id, packet, active_task)
        self._append_decision_quality_trace(trace_row, packet, active_task)
        self._annotate_subgraph_rows(packet_id, decision_id)
        if active_task is not None:
            self._update_task_timing(active_task, last_decision_id=decision_id, selected_action=kind, candidate_actions=list(getattr(packet, "candidate_actions", [])))
        agent.notes.append(f"last_action={kind}; decision_id={decision_id}")
        after_stats = self.graph.stats()
        self.graph_delta_trace.append(
            self._graph_delta_row(
                "decision_commit",
                decision_id,
                kind,
                before_nodes=before_stats["node_count"],
                before_edges=before_stats["edge_count"],
                after_nodes=after_stats["node_count"],
                after_edges=after_stats["edge_count"],
            )
        )
        if getattr(self.config.simulation, "log_action_payloads", False):
            LOGGER.info("Action committed? %s | %s | %s", accepted, agent_id, trace_row)
        else:
            LOGGER.debug("Action committed? %s | %s | %s", accepted, agent_id, trace_row)

    # ------------------------------------------------------------------
    # Task settlement, deadline metrics and decision-quality traces
    # ------------------------------------------------------------------
    def _task_owner_id(self, task: TaskState) -> str:
        if task.assigned_to:
            return task.assigned_to
        for agent_id, agent in self.agents.items():
            if any(candidate.task_id == task.task_id for candidate in agent.daily_tasks):
                return agent_id
        return ""

    def _task_window_state(self, task: TaskState, at_dt: datetime | None = None, include_terminal: bool = True) -> str:
        """Return the temporal state of a task at a reference time."""
        if include_terminal and task.status in {"completed", "failed"}:
            return task.status
        if task.status == "in_progress":
            return "in_progress"
        ref = at_dt or self.world.current_dt
        try:
            earliest = parse_dt(task.earliest_start)
            latest = parse_dt(task.latest_finish)
        except Exception:
            return str(task.status or "unknown")
        if ref < earliest:
            return "before_earliest_start"
        if ref > latest:
            return "after_latest_finish"
        return "within_window"

    def _is_future_task(self, task: TaskState, at_dt: datetime | None = None) -> bool:
        try:
            return (at_dt or self.world.current_dt) < parse_dt(task.earliest_start)
        except Exception:
            return False

    def _is_pickup_task(self, task: TaskState) -> bool:
        return "pickup" in str(task.task_type or "").lower()

    def _is_dropoff_task(self, task: TaskState) -> bool:
        return "dropoff" in str(task.task_type or "").lower()

    def _is_escort_home_task(self, task: TaskState) -> bool:
        return str(task.task_type or "").lower() == "escort_home"

    def _task_transports_child_at_start(self, task: TaskState) -> bool:
        return bool(task and task.beneficiary_id and (self._is_dropoff_task(task) or self._is_escort_home_task(task)))

    def _ensure_task_escort_group(self, task: TaskState) -> str:
        if not getattr(task, "escort_group_id", ""):
            task.escort_group_id = short_id("escort")
        return str(task.escort_group_id or "")

    def _beneficiary_audit_fields(
        self,
        task: TaskState,
        *,
        child: AgentState | None = None,
        before_place: str = "",
        after_place: str = "",
        applied: bool = False,
        phase: str = "",
        reason: str = "",
    ) -> dict[str, Any]:
        beneficiary_id = task.beneficiary_id or getattr(task, "child_id", "") or ""
        if child is None and beneficiary_id:
            child = self.agents.get(beneficiary_id)
        if child is not None:
            after_place = after_place or child.current_place
        return {
            "beneficiary_id": beneficiary_id,
            "child_id": getattr(task, "child_id", "") or beneficiary_id,
            "beneficiary_place_before": before_place,
            "beneficiary_place_after": after_place,
            "beneficiary_location_after_completion": after_place if phase.endswith("completion") else "",
            "beneficiary_state_update_applied": bool(applied),
            "beneficiary_state_update_phase": phase,
            "beneficiary_state_update_reason": reason,
            "beneficiary_current_guardian": getattr(child, "current_guardian", "") if child is not None else "",
            "beneficiary_escort_group_id": getattr(child, "escort_group_id", "") if child is not None else getattr(task, "escort_group_id", ""),
            "child_attached": getattr(task, "child_attached", False),
            "escort_group_id": getattr(task, "escort_group_id", ""),
        }

    def _apply_beneficiary_state_update(self, caregiver_id: str, task: TaskState, phase: str) -> dict[str, Any]:
        """Apply executable child-beneficiary location semantics.

        This is an engine state update, not an LLM decision.  It keeps child
        beneficiaries out of home counts during escorted travel, places them at
        School after dropoff, attaches them to the pickup caregiver after
        pickup, and clears guardian/group state once escort_home completes.
        """
        beneficiary_id = task.beneficiary_id or getattr(task, "child_id", "") or ""
        child = self.agents.get(beneficiary_id) if beneficiary_id else None
        caregiver = self.agents.get(caregiver_id)
        before = child.current_place if child is not None else ""
        applied = False
        reason = ""
        if child is None or caregiver is None or not beneficiary_id:
            return self._beneficiary_audit_fields(task, child=child, before_place=before, applied=False, phase=phase, reason="no_beneficiary_or_caregiver")

        task_type = str(task.task_type or "").lower()
        if phase in {"travel_start", "travel_in_progress"}:
            if "dropoff" in task_type or task_type == "escort_home":
                group_id = self._ensure_task_escort_group(task)
                task.child_attached = True
                child.current_place = "in_transit"
                child.current_guardian = caregiver_id
                child.escort_group_id = group_id
                applied = True
                reason = f"{task_type}_child_attached_for_travel"
        elif phase == "completion":
            if "dropoff" in task_type:
                task.child_attached = False
                child.current_place = task.destination_place
                child.current_guardian = ""
                child.escort_group_id = ""
                task.escort_group_id = ""
                applied = True
                reason = "dropoff_completed_child_placed_at_destination"
            elif "pickup" in task_type:
                group_id = self._ensure_task_escort_group(task)
                task.child_attached = True
                child.current_place = task.destination_place or caregiver.current_place
                child.current_guardian = caregiver_id
                child.escort_group_id = group_id
                applied = True
                reason = "pickup_completed_child_attached_to_caregiver"
            elif task_type == "escort_home":
                task.child_attached = False
                target_place = task.destination_place or child.home_place or caregiver.home_place
                child.current_place = target_place
                child.current_guardian = ""
                child.escort_group_id = ""
                task.escort_group_id = ""
                applied = True
                reason = "escort_home_completed_child_returned_home"
        after = child.current_place if child is not None else ""
        return self._beneficiary_audit_fields(task, child=child, before_place=before, after_place=after, applied=applied, phase=phase, reason=reason)

    def _is_return_home_task(self, task: TaskState) -> bool:
        text = f"{task.task_type} {task.name}".lower()
        return "return_home" in text or "return home" in text

    def _agent_has_left_home(self, agent_id: str) -> bool:
        agent = self.agents.get(agent_id)
        if agent is None:
            return False
        if agent.current_place != agent.home_place:
            return True
        if agent.travel_leg is not None and agent.travel_leg.origin_place != agent.home_place:
            return True
        for row in self.agent_location_trace:
            if row.get("agent_id") == agent_id and row.get("current_place") and row.get("current_place") != agent.home_place:
                return True
            if row.get("agent_id") == agent_id and row.get("travel_origin_place") and row.get("travel_origin_place") != row.get("travel_destination_place"):
                return True
        for task in agent.daily_tasks:
            if task.status in {"completed", "in_progress", "coordination_pending"} and task.destination_place != agent.home_place:
                return True
        return False

    def _clock_dt(self, day_index: int, clock: str | None) -> datetime:
        raw = str(clock or "00:00")
        if "T" in raw:
            return parse_dt(raw)
        base = parse_dt(self.config.simulation.start_datetime).date() + timedelta(days=day_index - 1)
        minutes = parse_clock_minutes(raw)
        return datetime.combine(base, datetime.min.time()) + timedelta(minutes=minutes)

    def _task_facility_state(self, task: TaskState) -> Any | None:
        if getattr(task, "facility_id", "") and task.facility_id in self.world.facility_states:
            return self.world.facility_states[task.facility_id]
        return self.world.facility_for_place(task.destination_place) if hasattr(self.world, "facility_for_place") else None

    def _work_shift_for_agent(self, agent_id: str) -> dict[str, Any]:
        agent = self.agents.get(agent_id)
        if agent is None or not agent.work_place:
            return {}
        facility = self.world.facility_for_place(agent.work_place) if hasattr(self.world, "facility_for_place") else None
        if facility is None:
            return {}
        return {
            "agent_id": agent_id,
            "facility_id": facility.facility_id,
            "arrival_deadline": facility.staff_arrival_deadline or "09:00",
            "shift_end": facility.staff_shift_end or "17:30",
            "latest_departure": facility.staff_latest_departure or facility.close_time,
            "allow_early_leave": False,
        }

    def _schedule_context_for_task(self, agent_id: str, task: TaskState | None) -> dict[str, Any]:
        if task is None:
            return {}
        facility = self._task_facility_state(task)
        shift = self._work_shift_for_agent(agent_id)
        return {
            "facility_id": getattr(facility, "facility_id", getattr(task, "facility_id", "")) or "",
            "target_facility": getattr(facility, "facility_id", getattr(task, "facility_id", "")) or "",
            "facility_open_time": getattr(facility, "open_time", "") or "",
            "facility_close_time": getattr(facility, "close_time", "") or "",
            "arrival_deadline": task.arrival_deadline or getattr(facility, "student_arrival_deadline", "") or getattr(facility, "staff_arrival_deadline", "") or "",
            "student_arrival_deadline": getattr(facility, "student_arrival_deadline", "") or task.arrival_deadline or "",
            "agent_shift_end": task.shift_end or shift.get("shift_end", ""),
            "shift_end": task.shift_end or shift.get("shift_end", ""),
            "latest_departure": task.latest_departure or shift.get("latest_departure", ""),
            "pickup_start": task.pickup_start or getattr(facility, "pickup_start", "") or "",
            "pickup_deadline": task.pickup_deadline or getattr(facility, "pickup_deadline", "") or "",
        }

    def _ordinary_early_leave_violation(self, agent_id: str, task: TaskState | None) -> tuple[bool, str, dict[str, Any]]:
        if task is None:
            return False, "", {}
        agent = self.agents.get(agent_id)
        if agent is None:
            return False, "", {}
        shift = self._work_shift_for_agent(agent_id)
        if not shift or bool(shift.get("allow_early_leave")):
            return False, "", shift
        if agent.current_place != agent.work_place:
            return False, "", shift
        if task.destination_place == agent.work_place:
            return False, "", shift
        task_type = str(task.task_type or "").lower()
        if not ("pickup" in task_type or task_type == "return_home" or "return home" in str(task.name or "").lower() or task_type == "escort_home"):
            return False, "", shift
        shift_end = str(shift.get("shift_end") or "")
        if not shift_end:
            return False, "", shift
        try:
            shift_end_dt = self._clock_dt(self.world.current_day_index, shift_end)
        except Exception:
            return False, "", shift
        if self.world.current_dt < shift_end_dt:
            return True, f"ordinary_early_leave_blocked_until_{shift_end}", shift
        return False, "", shift

    def _is_hard_deadline_task(self, task: TaskState) -> bool:
        deadline_type = str(getattr(task, "deadline_type", "") or "").lower()
        return bool("hard" in deadline_type or task.priority_level >= 9 or task.deadline_rigidity >= 0.95 or task.failure_cost >= 0.95)

    def _late_status_for_task(self, task: TaskState, when: datetime | None = None) -> tuple[str, str, bool]:
        ref = when or self.world.current_dt
        try:
            deadline = parse_dt(task.latest_finish)
        except Exception:
            return "unknown", "", False
        if ref <= deadline:
            return "on_time", "", False
        task_type = str(task.task_type or "").lower()
        deadline_type = str(getattr(task, "deadline_type", "") or "").lower()
        if self._is_pickup_task(task) or "child_pickup" in deadline_type:
            return "critical_pickup_failure", "critical", True
        if "dropoff" in task_type or "child_dropoff" in deadline_type:
            return "school_late", "high", True
        if task_type == "commute_work" or "work_arrival" in deadline_type:
            return "work_late", "medium", True
        severity = "high" if self._is_hard_deadline_task(task) else "low"
        return "late", severity, self._is_hard_deadline_task(task)

    def _counterfactual_lateness_minutes(self, active_task: TaskState | None, packet: Any, raw_selected_action: str) -> int:
        if active_task is None:
            return 0
        raw = str(raw_selected_action or "").lower()
        try:
            deadline = parse_dt(active_task.latest_finish)
            if "wait" in raw:
                wait_arrival = getattr(packet, "wait_one_tick_arrival_time", "")
                if wait_arrival:
                    return max(0, int((parse_dt(wait_arrival) - deadline).total_seconds() // 60))
                return max(0, int(((self.world.current_dt + timedelta(minutes=int(self.config.simulation.tick_minutes))) - deadline).total_seconds() // 60))
        except Exception:
            return 0
        return 0

    def _record_unsafe_proposal_learning(
        self,
        agent_id: str,
        task: TaskState | None,
        decision_id: str,
        proposed_action: str,
        executed_action: str,
        override_reason: str,
        counterfactual_lateness_minutes: int,
        penalty: float,
    ) -> list[str]:
        if task is None:
            return []
        node_id = short_id("unsafe")
        props = {
            "name": f"Unsafe proposal for {task.name}",
            "agent_id": agent_id,
            "task_id": task.task_id,
            "task_type": task.task_type,
            "deadline_type": task.deadline_type,
            "proposed_action": proposed_action,
            "executed_action": executed_action,
            "override_reason": override_reason,
            "counterfactual_lateness_minutes": counterfactual_lateness_minutes,
            "unsafe_proposal_penalty": penalty,
            "created_at": self.world.current_time_iso(),
            "day": self.world.current_day_index,
            "round": self.world.current_round,
            "learning_update": "increase departure buffer / lower risky wait preference / trigger earlier backup if repeated",
        }
        self.graph.add_node(node_id=node_id, labels=["NegativeExperience", "UnsafeProposal", "DeadlineNearMiss"], properties=props)
        self.graph.merge_edge(agent_id, node_id, "EXPERIENCED", properties={"scope": "world"})
        self.graph.merge_edge(node_id, task.task_id, "ABOUT_TASK", properties={"scope": "world"})
        if decision_id in self.graph.nodes:
            self.graph.merge_edge(decision_id, node_id, "RECORDED_UNSAFE_PROPOSAL", properties={"scope": "world"})
        key = f"departure_buffer:{task.task_type}:{task.destination_place}"
        old_value = float(self.agents[agent_id].habit_scores.get(key, 0.0)) if agent_id in self.agents else 0.0
        new_value = min(60.0, old_value + max(5.0, float(counterfactual_lateness_minutes or 0)))
        if agent_id in self.agents:
            self.agents[agent_id].habit_scores[key] = new_value
        habit_id = f"habit_{agent_id}_unsafe_departure_buffer_{task.task_type}_{task.destination_place}".replace(" ", "_")
        self.graph.add_node(node_id=habit_id, labels=["Habit"], properties={
            "name": f"Learned safer departure buffer for {task.task_type}",
            "habit_type": "departure_buffer",
            "agent_id": agent_id,
            "task_type": task.task_type,
            "destination_place": task.destination_place,
            "recommended_departure_buffer_minutes": new_value,
            "old_recommended_departure_buffer_minutes": old_value,
            "source_unsafe_proposal_id": node_id,
            "last_updated_at": self.world.current_time_iso(),
        })
        self.graph.merge_edge(agent_id, habit_id, "USES_IN_PLAN", properties={"scope": "world", "habit_type": "departure_buffer"})
        self.graph.merge_edge(node_id, habit_id, "UPDATES_HABIT", properties={"scope": "world"})
        self.habit_trace.append({
            "day": self.world.current_day_index,
            "round": self.world.current_round,
            "time": self.world.current_time_iso(),
            "agent_id": agent_id,
            "habit_key": key,
            "old_value": old_value,
            "new_value": new_value,
            "adjustment": new_value - old_value,
            "reason": "unsafe_proposal_validator_override",
            "task_id": task.task_id,
            "counterfactual_lateness_minutes": counterfactual_lateness_minutes,
        })
        return [node_id, habit_id]

    def can_auto_complete_at_destination(self, agent: AgentState, task: TaskState, source: str) -> tuple[bool, str]:
        """Centralized guard for no-op/arrival task completion.

        Hard schedule windows are simulator constraints: facility open/close,
        pickup start/deadline, return-home eligibility and work-shift timing are
        checked here before a task can be completed at destination.
        """
        if task.status == "completed":
            return True, "already_completed"
        if task.status == "failed":
            return False, "task_already_failed"
        if agent.current_place != task.destination_place:
            return False, "not_at_destination"

        now = self.world.current_dt
        facility = self._task_facility_state(task)
        try:
            earliest = parse_dt(task.earliest_start)
            latest = parse_dt(task.latest_finish)
        except Exception:
            earliest = now
            latest = now

        if self._is_pickup_task(task):
            pickup_start = task.pickup_start or getattr(facility, "pickup_start", "") or ""
            pickup_deadline = task.pickup_deadline or getattr(facility, "pickup_deadline", "") or task.latest_finish
            if pickup_start and now < self._clock_dt(self.world.current_day_index, pickup_start):
                return False, "future_pickup_not_eligible"
            if pickup_deadline and now > self._clock_dt(self.world.current_day_index, pickup_deadline):
                return False, "critical_pickup_deadline_missed"

        if facility is not None and not facility.is_open(now):
            minute = now.hour * 60 + now.minute
            if minute < facility.open_minutes:
                return False, "facility_not_open"
            return False, "facility_closed"

        if now < earliest:
            if self._is_pickup_task(task):
                return False, "future_pickup_not_eligible"
            if self._is_return_home_task(task):
                return False, "future_return_home_not_eligible"
            return False, "not_started_yet"

        if self._is_return_home_task(task) and not self._agent_has_left_home(agent.agent_id):
            return False, "return_home_agent_never_left_home"

        if self._is_return_home_task(task):
            blocked, reason, _shift = self._ordinary_early_leave_violation(agent.agent_id, task)
            if blocked:
                return False, reason

        if source == "deadline_scan" and now < earliest:
            return False, "deadline_scan_before_earliest_start"
        if source == "deadline_scan" and now > latest:
            return True, "already_at_destination_after_deadline"
        if source == "travel_progress":
            if task.status == "in_progress":
                return True, "travel_arrival"
            return True, "already_at_destination_after_earliest_start"
        if source == "travel_short_circuit":
            if task.status == "in_progress":
                return True, "already_at_destination_in_progress"
            return True, "already_at_destination_after_earliest_start"
        if source in {"pre_decision_check", "manual_complete", "candidate_action"}:
            return True, "already_at_destination_after_earliest_start"
        return True, "already_at_destination_after_earliest_start"

    def _update_auto_completion_audit(self, task: TaskState, agent_id: str, source: str, allowed: bool, reason: str) -> None:
        self._update_task_timing(
            task,
            agent_id=agent_id,
            auto_completion_allowed=bool(allowed),
            auto_completion_block_reason="" if allowed else reason,
            completion_source=source,
            task_window_state=self._task_window_state(task),
            is_future_task=self._is_future_task(task),
        )

    def _ensure_task_timing(self, task: TaskState, agent_id: str | None = None, day_index: int | None = None) -> dict[str, Any]:
        owner = agent_id or self._task_owner_id(task)
        row = self.task_timing.get(task.task_id)
        schedule_ctx = self._schedule_context_for_task(owner, task)
        late_status, late_severity, hard_constraint_violated = self._late_status_for_task(task)
        if row is None:
            row = {
                "day": day_index or self.world.current_day_index,
                "task_id": task.task_id,
                "task_name": task.name,
                "task_type": task.task_type,
                "agent_id": owner,
                "destination_place": task.destination_place,
                "earliest_start": task.earliest_start,
                "latest_finish": task.latest_finish,
                "deadline_time": task.latest_finish,
                "responsibility_id": getattr(task, "responsibility_id", ""),
                "beneficiary_id": task.beneficiary_id or "",
                "child_id": getattr(task, "child_id", "") or task.beneficiary_id or "",
                "origin_place": getattr(task, "origin_place", ""),
                "status": task.status,
                "created_at": self.world.current_time_iso(),
                "entered_horizon_at": "",
                "started_at": "",
                "travel_started_at": "",
                "estimated_arrival_at": "",
                "estimated_travel_minutes": "",
                "arrival_committed_at": "",
                "travel_in_progress": False,
                "travel_replanned": False,
                "travel_replan_reason": "",
                "previous_estimated_arrival_at": "",
                "new_estimated_arrival_at": "",
                "continued_travel_without_llm": False,
                "repeated_travel_decision_count": 0,
                "eta_reset_count": 0,
                "completed_at": "",
                "failed_at": "",
                "completion_reason": "",
                "failure_reason": "",
                "resolution_source": "",
                "completion_source": "",
                "task_window_state": self._task_window_state(task),
                "task_window_state_at_completion": "",
                "is_future_task": self._is_future_task(task),
                "completed_before_earliest_start": False,
                "auto_completion_allowed": "",
                "auto_completion_block_reason": "",
                "recovery_action_taken": False,
                "is_late": False,
                "lateness_minutes": 0,
                "minutes_until_deadline": "",
                "deadline_margin_minutes": "",
                "latest_safe_departure": getattr(task, "latest_safe_departure", ""),
                "facility_id": schedule_ctx.get("facility_id", ""),
                "facility_open_time": schedule_ctx.get("facility_open_time", ""),
                "facility_close_time": schedule_ctx.get("facility_close_time", ""),
                "arrival_deadline": schedule_ctx.get("arrival_deadline", ""),
                "shift_end": schedule_ctx.get("shift_end", ""),
                "latest_departure": schedule_ctx.get("latest_departure", ""),
                "pickup_start": schedule_ctx.get("pickup_start", ""),
                "pickup_deadline": schedule_ctx.get("pickup_deadline", ""),
                "deadline_type": getattr(task, "deadline_type", ""),
                "late_status": late_status,
                "late_severity": late_severity,
                "hard_constraint_violated": False,
                "hard_constraint_violation_reason": "",
                "candidate_actions": [],
                "selected_action": "",
                "auto_generated_task": getattr(task, "auto_generated_task", False),
                "child_attached": getattr(task, "child_attached", False),
                "escort_group_id": getattr(task, "escort_group_id", ""),
                "beneficiary_place_before": "",
                "beneficiary_place_after": "",
                "beneficiary_location_after_completion": "",
                "beneficiary_state_update_applied": False,
                "beneficiary_state_update_phase": "",
                "beneficiary_state_update_reason": "",
                "beneficiary_current_guardian": "",
                "beneficiary_escort_group_id": getattr(task, "escort_group_id", ""),
                "near_late": False,
                "route_reliability": task.route_reliability,
                "selected_route_ids": list(task.selected_route_ids),
                "blocking_reason": task.blocking_reason or "",
                "delegated_to": task.delegated_to or "",
                "delegated_task_id": task.delegated_task_id or "",
                "coordination_id": task.coordination_id or "",
                "resolved_by": task.resolved_by or "",
                "handoff_committed_at": task.handoff_committed_at or "",
                "source_task_id": task.source_task_id or "",
                "handoff_coordination_id": task.handoff_coordination_id or "",
                "last_known_place": self.agents.get(owner).current_place if owner in self.agents else "",
                "last_decision_id": "",
            }
            if self.branch_context:
                row.update(self._branch_fields())
            self.task_timing[task.task_id] = row
        row.update({
            "day": day_index or row.get("day") or self.world.current_day_index,
            "agent_id": owner or row.get("agent_id", ""),
            "task_name": task.name,
            "task_type": task.task_type,
            "destination_place": task.destination_place,
            "earliest_start": task.earliest_start,
            "latest_finish": task.latest_finish,
            "deadline_time": task.latest_finish,
            "responsibility_id": getattr(task, "responsibility_id", row.get("responsibility_id", "")),
            "beneficiary_id": task.beneficiary_id or row.get("beneficiary_id", ""),
            "child_id": getattr(task, "child_id", "") or task.beneficiary_id or row.get("child_id", ""),
            "origin_place": getattr(task, "origin_place", row.get("origin_place", "")),
            "status": task.status,
            "facility_id": schedule_ctx.get("facility_id", row.get("facility_id", "")),
            "facility_open_time": schedule_ctx.get("facility_open_time", row.get("facility_open_time", "")),
            "facility_close_time": schedule_ctx.get("facility_close_time", row.get("facility_close_time", "")),
            "arrival_deadline": schedule_ctx.get("arrival_deadline", row.get("arrival_deadline", "")),
            "shift_end": schedule_ctx.get("shift_end", row.get("shift_end", "")),
            "latest_departure": schedule_ctx.get("latest_departure", row.get("latest_departure", "")),
            "pickup_start": schedule_ctx.get("pickup_start", row.get("pickup_start", "")),
            "pickup_deadline": schedule_ctx.get("pickup_deadline", row.get("pickup_deadline", "")),
            "deadline_type": getattr(task, "deadline_type", row.get("deadline_type", "")),
            "latest_safe_departure": getattr(task, "latest_safe_departure", row.get("latest_safe_departure", "")),
            "late_status": late_status if late_status != "on_time" or row.get("status") in {"completed", "failed"} else row.get("late_status", late_status),
            "late_severity": late_severity or row.get("late_severity", ""),
            "auto_generated_task": getattr(task, "auto_generated_task", row.get("auto_generated_task", False)),
            "child_attached": getattr(task, "child_attached", row.get("child_attached", False)),
            "escort_group_id": getattr(task, "escort_group_id", row.get("escort_group_id", "")),
            "beneficiary_current_guardian": row.get("beneficiary_current_guardian", ""),
            "beneficiary_escort_group_id": getattr(task, "escort_group_id", row.get("beneficiary_escort_group_id", "")),
            "task_window_state": self._task_window_state(task),
            "is_future_task": self._is_future_task(task),
            "route_reliability": task.route_reliability,
            "selected_route_ids": list(task.selected_route_ids),
            "blocking_reason": task.blocking_reason or row.get("blocking_reason", ""),
            "delegated_to": task.delegated_to or row.get("delegated_to", ""),
            "delegated_task_id": task.delegated_task_id or row.get("delegated_task_id", ""),
            "coordination_id": task.coordination_id or row.get("coordination_id", ""),
            "resolved_by": task.resolved_by or row.get("resolved_by", ""),
            "handoff_committed_at": task.handoff_committed_at or row.get("handoff_committed_at", ""),
            "source_task_id": task.source_task_id or row.get("source_task_id", ""),
            "handoff_coordination_id": task.handoff_coordination_id or row.get("handoff_coordination_id", ""),
        })
        if owner in self.agents:
            row["last_known_place"] = self.agents[owner].current_place
        return row

    def _deadline_snapshot(self, task: TaskState, travel_minutes: int | None = None) -> dict[str, Any]:
        if travel_minutes is None:
            owner = self._task_owner_id(task)
            if owner and owner in self.agents:
                _, travel_minutes, _ = self.world.pathfind(self.agents[owner].current_place, task.destination_place)
            else:
                travel_minutes = 0
        if travel_minutes >= 9999:
            travel_minutes = 9999
        deadline = parse_dt(task.latest_finish)
        now = self.world.current_dt
        arrival = now + timedelta(minutes=travel_minutes)
        minutes_until_deadline = int((deadline - now).total_seconds() // 60)
        deadline_margin = int((deadline - arrival).total_seconds() // 60)
        lateness = max(0, int((now - deadline).total_seconds() // 60))
        safety_buffer = 8 if self._is_pickup_task(task) else max(5, int(self.config.simulation.tick_minutes // 2))
        latest_safe_departure = deadline - timedelta(minutes=travel_minutes + safety_buffer)
        task.latest_safe_departure = latest_safe_departure.replace(microsecond=0).isoformat()
        tick = int(self.config.simulation.tick_minutes)
        return {
            "deadline_time": task.latest_finish,
            "minutes_until_deadline": minutes_until_deadline,
            "estimated_arrival_at": arrival.replace(microsecond=0).isoformat(),
            "estimated_travel_minutes": travel_minutes,
            "deadline_margin_minutes": deadline_margin,
            "latest_safe_departure": latest_safe_departure.replace(microsecond=0).isoformat(),
            "safety_buffer_minutes": safety_buffer,
            "is_late_now": now > deadline,
            "lateness_minutes": lateness,
            "near_late": 0 <= deadline_margin <= tick,
            "will_be_late_if_wait": (deadline_margin - tick) < 0,
        }

    def _mark_task_entered_horizon(self, task: TaskState, agent_id: str) -> None:
        row = self._ensure_task_timing(task, agent_id)
        if not row.get("entered_horizon_at"):
            row["entered_horizon_at"] = self.world.current_time_iso()
        deadline = self._deadline_snapshot(task)
        self._update_task_timing(task, **deadline)

    def _update_task_timing(self, task: TaskState, **fields: Any) -> None:
        owner = fields.pop("agent_id", None) or self._task_owner_id(task)
        row = self._ensure_task_timing(task, owner)
        if "status" not in fields:
            fields["status"] = task.status
        if "selected_route_ids" not in fields:
            fields["selected_route_ids"] = list(task.selected_route_ids)
        if "task_window_state" not in fields:
            fields["task_window_state"] = self._task_window_state(task)
        if "is_future_task" not in fields:
            fields["is_future_task"] = self._is_future_task(task)
        if "route_reliability" not in fields:
            fields["route_reliability"] = task.route_reliability
        if self.branch_context:
            fields.update(self._branch_fields())
        row.update(fields)
        # Keep late-related fields synchronized even when only status changes.
        try:
            deadline = parse_dt(task.latest_finish)
            reference_time = parse_dt(row.get("completed_at") or row.get("failed_at") or self.world.current_time_iso())
            lateness = max(0, int((reference_time - deadline).total_seconds() // 60))
            row["lateness_minutes"] = max(int(float(row.get("lateness_minutes") or 0)), lateness)
            row["is_late"] = bool(row.get("is_late")) or lateness > 0
        except Exception:
            pass
        self.task_timing[task.task_id] = row

    def _settle_already_at_destination(self, agent_id: str) -> bool:
        agent = self.agents[agent_id]
        candidates = [task for task in agent.daily_tasks if task.assigned_to == agent_id and task.status in {"pending", "in_progress"}]
        candidates.sort(key=lambda item: (item.latest_finish, -item.priority_level))
        for task in candidates:
            if agent.current_place != task.destination_place:
                continue
            allowed, reason = self.can_auto_complete_at_destination(agent, task, "pre_decision_check")
            self._update_auto_completion_audit(task, agent_id, "pre_decision_check", allowed, reason)
            if not allowed:
                continue
            completion_reason = reason if reason != "already_completed" else "already_at_destination"
            return self._complete_task(agent_id, task, completion_reason=completion_reason, resolution_source="pre_decision_check")
        return False

    def _complete_task(self, agent_id: str, task: TaskState, completion_reason: str, resolution_source: str = "task_completion") -> bool:
        if task.status == "completed":
            return True
        if task.status == "failed":
            return False
        agent = self.agents.get(agent_id)
        guard_sources = {"pre_decision_check", "travel_short_circuit", "deadline_scan", "travel_progress", "manual_complete"}
        if agent is not None and resolution_source in guard_sources:
            allowed, guard_reason = self.can_auto_complete_at_destination(agent, task, resolution_source)
            self._update_auto_completion_audit(task, agent_id, resolution_source, allowed, guard_reason)
            if not allowed:
                return False
            if completion_reason in {"already_at_destination", "manual_complete"} and guard_reason not in {"already_completed"}:
                completion_reason = guard_reason
        pre_window_state = self._task_window_state(task, include_terminal=False)
        completed_before_earliest_start = self._is_future_task(task)
        now_iso = self.world.current_time_iso()
        deadline = parse_dt(task.latest_finish)
        is_late = self.world.current_dt > deadline
        lateness_minutes = max(0, int((self.world.current_dt - deadline).total_seconds() // 60))
        late_status, late_severity, hard_constraint_violated = self._late_status_for_task(task, self.world.current_dt)
        task.status = "completed"
        task.current_plan_note = f"completed via {completion_reason} at {now_iso}"
        if agent is not None and agent.active_task_id == task.task_id:
            agent.active_task_id = None
        if agent is not None and agent.travel_leg is not None and agent.travel_leg.destination_place == task.destination_place:
            agent.travel_leg = None
        beneficiary_fields = self._apply_beneficiary_state_update(agent_id, task, "completion")
        self._update_task_timing(
            task,
            status="completed",
            completed_at=now_iso,
            pickup_completed_at=now_iso if self._is_pickup_task(task) else self.task_timing.get(task.task_id, {}).get("pickup_completed_at", ""),
            physical_completion_pending=False if self._is_pickup_task(task) else self.task_timing.get(task.task_id, {}).get("physical_completion_pending", ""),
            delegated_physical_status="pickup_completed_after_physical_arrival" if self._is_pickup_task(task) and getattr(task, "source_task_id", "") else self.task_timing.get(task.task_id, {}).get("delegated_physical_status", ""),
            completion_reason=completion_reason,
            failure_reason="",
            is_late=is_late,
            lateness_minutes=lateness_minutes,
            late_status=late_status,
            late_severity=late_severity,
            hard_constraint_violated=hard_constraint_violated if is_late else False,
            resolution_source=resolution_source,
            completion_source=resolution_source,
            recovery_action_taken=False,
            travel_in_progress=False,
            arrival_committed_at=now_iso if resolution_source == "travel_progress" else self.task_timing.get(task.task_id, {}).get("arrival_committed_at", ""),
            continued_travel_without_llm=False,
            last_known_place=agent.current_place if agent is not None else "",
            task_window_state="completed",
            task_window_state_at_completion=pre_window_state,
            is_future_task=completed_before_earliest_start,
            completed_before_earliest_start=completed_before_earliest_start,
            auto_completion_allowed=True if resolution_source in guard_sources else "",
            auto_completion_block_reason="",
            **beneficiary_fields,
        )
        self.graph_revision.sync_task(task, agent_id, self.world.current_day_index)
        if task.task_id in self.graph.nodes:
            self.graph.nodes[task.task_id].properties.update({
                "status": "completed",
                "completed_at": now_iso,
                "completion_reason": completion_reason,
                "is_late": is_late,
                "lateness_minutes": lateness_minutes,
                "late_status": late_status,
                "late_severity": late_severity,
            })
        self._append_task_trace(agent_id, task, "completed", completion_reason=completion_reason, failure_reason="", resolution_source=resolution_source)
        if self._is_pickup_task(task):
            self._create_escort_home_after_pickup(agent_id, task)
        if is_late and self.config.experiment_mode.enable_event_triggered_reflection:
            self.event_reflection.reflect(
                self,
                ReflectionRequest(
                    agent_id=agent_id,
                    trigger_type="late_task_completion",
                    summary=f"Task {task.name} completed {lateness_minutes} minutes after deadline",
                    target_type="task",
                    target_id=task.task_id,
                    evidence_node_ids=[task.task_id],
                ),
            )
        return True

    def _create_escort_home_after_pickup(self, caregiver_id: str, pickup_task: TaskState) -> TaskState | None:
        if not pickup_task.beneficiary_id:
            return None
        caregiver = self.agents.get(caregiver_id)
        child = self.agents.get(pickup_task.beneficiary_id)
        if caregiver is None or child is None:
            return None
        for existing in caregiver.daily_tasks:
            if existing.task_type == "escort_home" and existing.source_task_id == pickup_task.task_id:
                return existing
        escort_group_id = pickup_task.escort_group_id or short_id("escort")
        pickup_task.escort_group_id = escort_group_id
        pickup_fields = self._apply_beneficiary_state_update(caregiver_id, pickup_task, "completion")
        deadline = parse_dt(pickup_task.latest_finish)
        if self.world.current_dt > deadline:
            deadline = self.world.current_dt + timedelta(minutes=30)
        escort = TaskState(
            task_id=short_id("task"),
            name=f"Escort {child.name} home",
            task_type="escort_home",
            destination_place=child.home_place or caregiver.home_place,
            earliest_start=self.world.current_time_iso(),
            latest_finish=deadline.replace(microsecond=0).isoformat(),
            priority_level=10,
            deadline_rigidity=1.0,
            failure_cost=1.0,
            beneficiary_id=child.agent_id,
            deadline_type="hard_child_escort_home",
            facility_id=pickup_task.facility_id,
            origin_place=caregiver.current_place,
            pickup_start=pickup_task.pickup_start,
            pickup_deadline=pickup_task.pickup_deadline or pickup_task.latest_finish,
            auto_generated_task=True,
            child_attached=True,
            escort_group_id=escort_group_id,
            status="pending",
            assigned_to=caregiver_id,
            current_plan_note=f"Auto-generated after pickup task {pickup_task.task_id}",
            obligation_strength=pickup_task.obligation_strength,
            responsibility_criticality=pickup_task.responsibility_criticality,
            transferability=0.1,
            source_task_id=pickup_task.task_id,
        )
        caregiver.daily_tasks.append(escort)
        caregiver.daily_tasks.sort(key=lambda item: item.earliest_start)
        self._ensure_task_timing(escort, caregiver_id, self.world.current_day_index)
        self.graph_revision.sync_task(escort, caregiver_id, self.world.current_day_index)
        if escort.task_id in self.graph.nodes:
            self.graph.nodes[escort.task_id].properties.update({
                "auto_generated_task": True,
                "child_attached": True,
                "escort_group_id": escort_group_id,
                "source_task_id": pickup_task.task_id,
                "beneficiary_id": child.agent_id,
            })
        if pickup_task.task_id in self.graph.nodes:
            self.graph.nodes[pickup_task.task_id].properties.update({"escort_group_id": escort_group_id, "generated_escort_task_id": escort.task_id})
            self.graph.merge_edge(pickup_task.task_id, escort.task_id, "GENERATED_ESCORT_HOME", properties={"scope": "world", "escort_group_id": escort_group_id})
        self._update_task_timing(pickup_task, **pickup_fields)
        return escort

    # ------------------------------------------------------------------
    # Public delegated-task API used by coordination and handoff flows.
    # ------------------------------------------------------------------
    def delegate_task_to_agent(
        self,
        source_task_id: str,
        delegate_agent_id: str,
        *,
        coordination_id: str = "",
        delegated_task_id: str = "",
        accepted_at_iso: str = "",
        completed_at_iso: str = "",
        deadline_iso: str = "",
        reason: str = "delegated_pickup_completed",
        emit_travel_evidence: bool = True,
    ) -> dict[str, Any]:
        """Delegate the source task to ``delegate_agent_id`` and run it
        through the engine's task-state and trace surface.

        This is the sanctioned path for handoff completion. It does not
        bypass the engine: it mutates
        ``task_timing`` and ``task_trace`` via the same ``_update_task_timing``
        and ``_append_task_trace`` paths the deadline scan and
        ``_complete_task`` use, and it appends ``travel_progress_trace``
        rows so the audit can verify Jun did not teleport.

        Returns a dict describing the delegated task and the originating task.
        Idempotent: re-calling with the same ``source_task_id`` after
        completion returns the same record.
        """

        import copy as _copy

        result: dict[str, Any] = {
            "source_task_id": source_task_id,
            "delegate_agent_id": delegate_agent_id,
            "delegated_task_id": delegated_task_id,
            "coordination_id": coordination_id,
            "completed_at": "",
            "deadline": deadline_iso,
            "completed_on_time": False,
            "travel_evidence_rows": 0,
            "engine_path": "delegate_task_to_agent",
        }

        if not source_task_id or not delegate_agent_id:
            result["error"] = "missing source_task_id or delegate_agent_id"
            return result
        delegate = self.agents.get(delegate_agent_id)
        if delegate is None:
            result["error"] = f"delegate agent {delegate_agent_id!r} not found"
            return result

        # Resolve the source (parent) task across all agents.
        source_task: TaskState | None = None
        source_owner_id: str = ""
        for owner_id, owner in self.agents.items():
            for t in getattr(owner, "daily_tasks", []) or []:
                if getattr(t, "task_id", "") == source_task_id:
                    source_task = t
                    source_owner_id = owner_id
                    break
            if source_task is not None:
                break
        if source_task is None:
            result["error"] = f"source task {source_task_id!r} not found"
            return result

        if not delegated_task_id:
            delegated_task_id = f"{source_task_id}__delegated_to_{delegate_agent_id}"
        result["delegated_task_id"] = delegated_task_id

        deadline_resolved = deadline_iso or getattr(source_task, "latest_finish", "") or ""
        result["deadline"] = deadline_resolved

        # ---- 1. Mark the source task as delegated (via _update_task_timing)
        try:
            source_task.status = "delegated"
            source_task.delegated_to = delegate_agent_id
            source_task.delegated_task_id = delegated_task_id
            source_task.coordination_id = coordination_id
            source_task.resolved_by = "handoff"
        except Exception:
            pass
        try:
            self._ensure_task_timing(source_task, source_owner_id, self.world.current_day_index)
            self._update_task_timing(
                source_task,
                agent_id=source_owner_id,
                status="delegated",
                delegated_to=delegate_agent_id,
                delegated_task_id=delegated_task_id,
                coordination_id=coordination_id,
                resolved_by="handoff",
                handoff_committed_at=self.world.current_time_iso(),
                completion_source="handoff",
                resolution_source="handoff",
                failure_reason="",
                is_late=False,
                lateness_minutes=0,
                late_status="on_time",
                late_severity="",
                hard_constraint_violated=False,
            )
        except Exception:
            LOGGER.warning("delegate_task_to_agent: source timing update failed", exc_info=True)

        # ---- 2. Materialise a delegated TaskState on the delegate's plan.
        delegated_task: TaskState | None = None
        try:
            existing = next(
                (t for t in (delegate.daily_tasks or []) if getattr(t, "task_id", "") == delegated_task_id),
                None,
            )
            if existing is not None:
                delegated_task = existing
            else:
                delegated_task = _copy.deepcopy(source_task)
                delegated_task.task_id = delegated_task_id
                # Acceptance is not physical completion.  The delegated
                # pickup remains pending until the delegate reaches the
                # pickup location through normal travel_progress handling.
                delegated_task.status = "accepted"
                delegated_task.delegated_to = ""
                delegated_task.delegated_task_id = ""
                delegated_task.coordination_id = coordination_id
                delegated_task.source_task_id = source_task_id
                delegated_task.handoff_coordination_id = coordination_id
                delegated_task.assigned_to = delegate_agent_id
                delegated_task.handoff_committed_at = accepted_at_iso or self.world.current_time_iso()
                if accepted_at_iso:
                    delegated_task.earliest_start = accepted_at_iso
                delegate.daily_tasks.append(delegated_task)
        except Exception:
            LOGGER.warning("delegate_task_to_agent: delegated task creation failed", exc_info=True)

        # ---- 3. RC2.0 shared-shell materialization.  Full PlanSnapshot
        #         remains private-by-owner; Mei/Jun coordination uses compact
        #         TaskAssignment / PlanCommitment / CoordinationPlanShell nodes.
        try:
            self.graph_revision.sync_task(source_task, source_owner_id, self.world.current_day_index)
            if delegated_task is not None:
                self.graph_revision.sync_task(delegated_task, delegate_agent_id, self.world.current_day_index)
            shared_shells = self.graph_revision.materialize_coordination_plan_shells(
                task_id=source_task_id,
                requester_id=source_owner_id,
                delegate_agent_id=delegate_agent_id,
                beneficiary_id=getattr(source_task, "beneficiary_id", None) or getattr(source_task, "child_id", ""),
                deadline=deadline_resolved,
                coordination_id=coordination_id,
                delegated_task_id=delegated_task_id,
                status="committed",
                created_at=self.world.current_time_iso(),
            )
            result.update(shared_shells)
        except Exception:
            LOGGER.warning("delegate_task_to_agent: RC2.0 shared shell materialization failed", exc_info=True)

        # ---- 4. RC2.4 behavior-closure hardening: acceptance does not
        #         imply physical pickup completion.  We leave a machine-
        #         auditable pending physical objective for the delegate; normal
        #         planner/travel_progress code will mark completion only after
        #         physical arrival at the pickup location.
        if delegated_task is not None:
            accepted_iso = accepted_at_iso or self.world.current_time_iso()
            origin_place = getattr(delegate, "current_place", "")
            pickup_place = getattr(delegated_task, "destination_place", "") or getattr(source_task, "destination_place", "") or ""
            already_at_pickup = bool(origin_place and pickup_place and origin_place == pickup_place)
            delegated_task.status = "pending_physical_arrival" if not already_at_pickup else "accepted"
            self._ensure_task_timing(delegated_task, delegate_agent_id, self.world.current_day_index)
            self._update_task_timing(
                delegated_task,
                agent_id=delegate_agent_id,
                status=delegated_task.status,
                accepted_at=accepted_iso,
                completed_at="",
                pickup_completed_at="",
                physical_completion_pending=not already_at_pickup,
                delegated_physical_status="pending_physical_arrival" if not already_at_pickup else "accepted_at_pickup_location",
                travel_to_pickup_objective_created=True,
                pickup_location=pickup_place,
                origin_place=origin_place,
                destination_place=pickup_place,
                child_attached=False,
                beneficiary_current_guardian="",
                beneficiary_state_update_applied=False,
                beneficiary_state_update_reason="pending_physical_arrival_before_child_attachment",
                completion_source="handoff_acceptance_pending_physical_closure",
                resolution_source="handoff_acceptance_pending_physical_closure",
                source_task_id=source_task_id,
                handoff_coordination_id=coordination_id,
                coordination_id=coordination_id,
                resolved_by="handoff_pending_physical_closure",
                pickup_deadline=deadline_resolved,
            )
            self._append_task_trace(
                delegate_agent_id,
                delegated_task,
                delegated_task.status,
                completion_reason="handoff_accepted_pending_physical_arrival",
                resolution_source="handoff_acceptance_pending_physical_closure",
            )
        try:
            self._append_task_trace(
                source_owner_id,
                source_task,
                "delegated",
                completion_reason="",
                failure_reason="",
                resolution_source="handoff",
            )
        except Exception:
            LOGGER.warning("delegate_task_to_agent: source task_trace append failed", exc_info=True)
        result.update({
            "source_owner_id": source_owner_id,
            "accepted_at": accepted_at_iso or self.world.current_time_iso(),
            "completed_at": "",
            "completed_on_time": False,
            "physical_completion_pending": delegated_task is not None,
            "travel_to_pickup_objective_created": delegated_task is not None,
            "travel_evidence_rows": 0,
            # Keep the public engine path stable for existing PASS_STRONG and
            # handoff-audit consumers; the physical-closure distinction is
            # carried by explicit machine-readable fields instead of a renamed
            # path.
            "engine_path": "delegate_task_to_agent",
            "physical_closure_mode": "pending_physical_arrival",
            "engine_path_detail": "handoff_acceptance_pending_physical_closure",
        })
        return result

        # ---- 4. Emit travel-progress evidence rows so the audit can
        #         verify that the delegate actually traveled to the pickup
        #         location (no teleport).
        travel_rows = 0
        if emit_travel_evidence and delegated_task is not None:
            try:
                origin_place = getattr(delegate, "current_place", "")
                destination_place = getattr(delegated_task, "destination_place", "") or "School"
                # We do not invent travel timing if the engine doesn't
                # supply one; we record that travel was committed and
                # that the agent arrived. This is enough to distinguish
                # an engine-routed delegated pickup from a CSV-only fake.
                committed_iso = self.world.current_time_iso()
                delegated_child_fields = self._beneficiary_audit_fields(delegated_task)
                self.travel_progress_trace.append({
                    "day": self.world.current_day_index,
                    "round": self.world.current_round,
                    "time": committed_iso,
                    "agent_id": delegate_agent_id,
                    "task_id": delegated_task.task_id,
                    "task_name": getattr(delegated_task, "name", ""),
                    "task_type": getattr(delegated_task, "task_type", "pickup"),
                    "event_type": "delegated_travel_committed",
                    "travel_in_progress": True,
                    "travel_started_at": committed_iso,
                    "estimated_arrival_at": completed_at_iso or committed_iso,
                    "arrival_committed_at": "",
                    "origin_place": origin_place,
                    "destination_place": destination_place,
                    "route_ids": [],
                    "travel_replanned": False,
                    "travel_replan_reason": "",
                    "previous_estimated_arrival_at": "",
                    "new_estimated_arrival_at": "",
                    "continued_travel_without_llm": False,
                    **delegated_child_fields,
                })
                travel_rows += 1
                self.travel_progress_trace.append({
                    "day": self.world.current_day_index,
                    "round": self.world.current_round,
                    "time": completed_at_iso or committed_iso,
                    "agent_id": delegate_agent_id,
                    "task_id": delegated_task.task_id,
                    "task_name": getattr(delegated_task, "name", ""),
                    "task_type": getattr(delegated_task, "task_type", "pickup"),
                    "event_type": "delegated_arrival_committed",
                    "travel_in_progress": False,
                    "travel_started_at": committed_iso,
                    "estimated_arrival_at": completed_at_iso or committed_iso,
                    "arrival_committed_at": completed_at_iso or committed_iso,
                    "origin_place": origin_place,
                    "destination_place": destination_place,
                    "route_ids": [],
                    "travel_replanned": False,
                    "travel_replan_reason": "",
                    "previous_estimated_arrival_at": "",
                    "new_estimated_arrival_at": "",
                    "continued_travel_without_llm": False,
                    **delegated_child_fields,
                })
                travel_rows += 1
            except Exception:
                LOGGER.warning("delegate_task_to_agent: travel evidence emit failed", exc_info=True)
        result["travel_evidence_rows"] = travel_rows

        # ---- 4. Mark the delegated task completed via the same
        #         _update_task_timing / _append_task_trace surface that
        #         the engine's normal _complete_task uses.
        if delegated_task is not None:
            completed_iso = completed_at_iso or self.world.current_time_iso()
            try:
                delegated_task.status = "completed"
                delegated_task.current_plan_note = (
                    f"delegated pickup completed by {delegate_agent_id} at {completed_iso}"
                )
                beneficiary_fields = dict(self._apply_beneficiary_state_update(delegate_agent_id, delegated_task, "completion") or {})
                # RC1.4: _apply_beneficiary_state_update returns audit fields that
                # include child_attached.  Passing child_attached explicitly and
                # again via **beneficiary_fields raised:
                #   TypeError: _update_task_timing() got multiple values for
                #   keyword argument 'child_attached'
                # Keep the explicit handoff completion value and remove the
                # duplicate from the expanded audit dictionary.
                beneficiary_fields.pop("child_attached", None)
                self._ensure_task_timing(delegated_task, delegate_agent_id, self.world.current_day_index)
                self._update_task_timing(
                    delegated_task,
                    agent_id=delegate_agent_id,
                    status="completed",
                    completed_at=completed_iso,
                    completion_reason=reason,
                    completion_source="handoff",
                    resolution_source="handoff",
                    failure_reason="",
                    is_late=False,
                    lateness_minutes=0,
                    late_status="on_time",
                    late_severity="",
                    hard_constraint_violated=False,
                    hard_constraint_violation_reason="",
                    source_task_id=source_task_id,
                    handoff_coordination_id=coordination_id,
                    coordination_id=coordination_id,
                    resolved_by="handoff",
                    handoff_committed_at=self.world.current_time_iso(),
                    pickup_deadline=deadline_resolved,
                    travel_in_progress=False,
                    child_attached=True,
                    task_window_state="completed",
                    task_window_state_at_completion="in_window",
                    **beneficiary_fields,
                )
                self._append_task_trace(
                    delegate_agent_id,
                    delegated_task,
                    "completed",
                    completion_reason=reason,
                    resolution_source="handoff",
                )
                result["completed_at"] = completed_iso
                result["completed_on_time"] = True
            except Exception:
                LOGGER.warning("delegate_task_to_agent: delegated completion failed", exc_info=True)

        # ---- 5. Append a task_trace row for the source-as-delegated
        #         transition (mirrors what the engine's status-change
        #         path would emit if status went through the normal API).
        try:
            self._append_task_trace(
                source_owner_id,
                source_task,
                "delegated",
                completion_reason="",
                failure_reason="",
                resolution_source="handoff",
            )
        except Exception:
            LOGGER.warning("delegate_task_to_agent: source task_trace append failed", exc_info=True)

        result["source_owner_id"] = source_owner_id
        return result

    def materialize_pending_delegated_physical_closures(self, *, reason: str = "branch_physical_closure_materializer") -> dict[str, Any]:
        """Complete pending delegated pickup objectives through normal engine travel.

        Short API-free branch runs often end before the future pickup window.
        This helper is a deterministic *engine-path* materializer for those
        bounded validations: it commits travel, advances the engine clock to
        the computed physical arrival, lets ``_update_travel_progress`` and
        ``_complete_task`` perform the pickup state transition, and then closes
        the generated escort-home objective when present.  It never derives
        ``pickup_completed_at`` from the accepted time or a ledger write.
        """

        original_dt = self.world.current_dt
        original_round = self.world.current_round
        closed: list[dict[str, Any]] = []
        try:
            for agent_id in sorted(self.agents):
                agent = self.agents[agent_id]
                for task in list(getattr(agent, "daily_tasks", []) or []):
                    if task.status not in {"accepted", "pending_physical_arrival", "en_route_to_pickup", "in_progress"}:
                        continue
                    if not self._is_pickup_task(task):
                        continue
                    if not getattr(task, "source_task_id", "") and not getattr(task, "handoff_coordination_id", ""):
                        continue
                    if task.status == "completed":
                        continue
                    timing = dict(self.task_timing.get(task.task_id, {}) or {})
                    depart_dt = (
                        self._parse_time_or_none(timing.get("accepted_at"))
                        or self._parse_time_or_none(getattr(task, "handoff_committed_at", ""))
                        or self._parse_time_or_none(getattr(task, "earliest_start", ""))
                        or original_dt
                    )
                    earliest_dt = self._parse_time_or_none(getattr(task, "earliest_start", ""))
                    if earliest_dt is not None and depart_dt < earliest_dt:
                        depart_dt = earliest_dt
                    destination = str(getattr(task, "destination_place", "") or timing.get("pickup_location") or "")
                    if not destination:
                        continue
                    self.world.current_dt = depart_dt.replace(microsecond=0)
                    self.world.current_round += 1
                    if agent.current_place != destination:
                        route_ids, travel_minutes, _reliability = self.world.pathfind(agent.current_place, destination)
                        if not route_ids or travel_minutes >= 9999:
                            self._update_task_timing(task, physical_completion_pending=True, delegated_physical_status="no_feasible_route_to_pickup_location", blocking_reason="no_feasible_route_to_pickup_location")
                            continue
                        committed = self._commit_travel(agent_id, task, {
                            "task_id": task.task_id,
                            "destination_place": destination,
                            "route_ids": route_ids,
                            "coordination_override": True,
                            "plan_note": f"{reason}: travel to delegated pickup location",
                        })
                        if committed:
                            self._record_agent_locations()
                    if agent.travel_leg is not None and agent.active_task_id == task.task_id:
                        arrival_iso = agent.travel_leg.arrival_time
                        self.world.current_dt = parse_dt(arrival_iso)
                        self.world.current_round += 1
                        self._update_travel_progress(arrival_iso)
                        if task.status != "completed" and agent.current_place == destination:
                            pickup_start = task.pickup_start or self.task_timing.get(task.task_id, {}).get("pickup_start", "")
                            if pickup_start:
                                try:
                                    pickup_start_dt = self._clock_dt(self.world.current_day_index, pickup_start)
                                    if self.world.current_dt < pickup_start_dt:
                                        self.world.current_dt = pickup_start_dt
                                except Exception:
                                    pass
                            self._complete_task(agent_id, task, completion_reason="physical_arrival_supervised_handoff", resolution_source="travel_progress")
                        self._record_agent_locations()
                    elif agent.current_place == destination and task.status != "completed":
                        self._complete_task(agent_id, task, completion_reason="physical_arrival_supervised_handoff", resolution_source="travel_progress")
                        self._record_agent_locations()

                    escort = next(
                        (
                            t for t in list(getattr(agent, "daily_tasks", []) or [])
                            if getattr(t, "source_task_id", "") == task.task_id and str(getattr(t, "task_type", "")).lower() == "escort_home" and t.status in {"pending", "accepted", "in_progress"}
                        ),
                        None,
                    )
                    if escort is not None and escort.status != "completed":
                        self.world.current_dt = max(self.world.current_dt, self._parse_time_or_none(getattr(escort, "earliest_start", "")) or self.world.current_dt)
                        self.world.current_round += 1
                        if agent.current_place != escort.destination_place:
                            route_ids, travel_minutes, _reliability = self.world.pathfind(agent.current_place, escort.destination_place)
                            if route_ids and travel_minutes < 9999:
                                if self._commit_travel(agent_id, escort, {
                                    "task_id": escort.task_id,
                                    "destination_place": escort.destination_place,
                                    "route_ids": route_ids,
                                    "coordination_override": True,
                                    "plan_note": f"{reason}: escort beneficiary after delegated pickup",
                                }):
                                    self._record_agent_locations()
                                    arrival_iso = agent.travel_leg.arrival_time if agent.travel_leg else self.world.current_time_iso()
                                    self.world.current_dt = parse_dt(arrival_iso)
                                    self.world.current_round += 1
                                    self._update_travel_progress(arrival_iso)
                                    self._record_agent_locations()
                        elif escort.status != "completed":
                            self._complete_task(agent_id, escort, completion_reason="escort_destination_reached", resolution_source="travel_progress")
                            self._record_agent_locations()
                    if task.status == "completed":
                        closed.append({
                            "agent_id": agent_id,
                            "task_id": task.task_id,
                            "completed_at": self.task_timing.get(task.task_id, {}).get("completed_at", ""),
                            "source_task_id": getattr(task, "source_task_id", ""),
                        })
        finally:
            self.world.current_dt = original_dt
            self.world.current_round = original_round
        return {"closed_count": len(closed), "closed": closed, "reason": reason}

    def _fail_task(self, agent_id: str, task: TaskState, failure_reason: str = "unknown", resolution_source: str = "task_failure", recovery_note: str = "") -> bool:
        if task.status == "completed":
            return False
        if task.status == "failed":
            return True
        now_iso = self.world.current_time_iso()
        deadline = parse_dt(task.latest_finish)
        lateness_minutes = max(0, int((self.world.current_dt - deadline).total_seconds() // 60))
        late_status, late_severity, hard_constraint_violated = self._late_status_for_task(task, self.world.current_dt)
        agent = self.agents.get(agent_id)
        pre_window_state = self._task_window_state(task, include_terminal=False)
        task.status = "failed"
        task.blocking_reason = failure_reason
        task.current_plan_note = recovery_note or f"failed via {failure_reason} at {now_iso}"
        if agent is not None and agent.active_task_id == task.task_id:
            agent.active_task_id = None
            agent.travel_leg = None
        unavailability_deadline_miss = "unavailability" in str(failure_reason or "").lower()
        schedule_context = self._schedule_context_for_task(agent_id, task)
        facility_close_violation = False
        if unavailability_deadline_miss:
            close_time = str(schedule_context.get("facility_close_time") or "")
            if close_time:
                try:
                    close_dt = self._clock_dt(self.world.current_day_index, close_time)
                    facility_close_violation = self.world.current_dt >= close_dt
                except Exception:
                    facility_close_violation = False
        self._update_task_timing(
            task,
            status="failed",
            failed_at=now_iso,
            failure_reason=failure_reason or "unknown",
            completion_reason="",
            is_late=self.world.current_dt > deadline,
            lateness_minutes=lateness_minutes,
            late_status=late_status,
            late_severity=late_severity,
            hard_constraint_violated=hard_constraint_violated,
            hard_constraint_violation_reason=failure_reason or "unknown",
            resolution_source=resolution_source,
            completion_source=resolution_source,
            recovery_action_taken=resolution_source in {"manual_recovery", "deadline_scan"} or bool(recovery_note),
            travel_in_progress=False,
            continued_travel_without_llm=False,
            last_known_place=agent.current_place if agent is not None else "",
            task_window_state="failed",
            task_window_state_at_completion=pre_window_state,
            is_future_task=self._is_future_task(task),
            auto_completion_allowed=False if resolution_source == "deadline_scan" else "",
            facility_close_violation=facility_close_violation,
            overtime_exception="branch_perturbation" if unavailability_deadline_miss and facility_close_violation else "",
            preserve_original_deadline_failure=unavailability_deadline_miss,
        )
        self.graph_revision.sync_task(task, agent_id, self.world.current_day_index)
        if task.task_id in self.graph.nodes:
            self.graph.nodes[task.task_id].properties.update({
                "status": "failed",
                "failed_at": now_iso,
                "failure_reason": failure_reason or "unknown",
                "lateness_minutes": lateness_minutes,
                "recovery_note": recovery_note,
                "late_status": late_status,
                "late_severity": late_severity,
            })
        self._append_task_trace(agent_id, task, "failed", completion_reason="", failure_reason=failure_reason or "unknown", resolution_source=resolution_source)
        if self.config.experiment_mode.enable_event_triggered_reflection:
            self.event_reflection.reflect(
                self,
                ReflectionRequest(
                    agent_id=agent_id,
                    trigger_type="task_failure",
                    summary=f"Task {task.name} failed: {failure_reason or 'unknown'}",
                    target_type="task",
                    target_id=task.task_id,
                    evidence_node_ids=[task.task_id],
                ),
            )
        return True

    def _append_task_trace(self, agent_id: str, task: TaskState, status: str, completion_reason: str = "", failure_reason: str = "", resolution_source: str = "") -> None:
        row = self._ensure_task_timing(task, agent_id)
        self.task_trace.append(self._with_branch_fields({
            "day": self.world.current_day_index,
            "round": self.world.current_round,
            "time": self.world.current_time_iso(),
            "agent_id": agent_id,
            "task_id": task.task_id,
            "task_name": task.name,
            "task_type": task.task_type,
            "status": status,
            "completion_reason": completion_reason,
            "failure_reason": failure_reason,
            "completed_at": row.get("completed_at", ""),
            "failed_at": row.get("failed_at", ""),
            "earliest_start": task.earliest_start,
            "deadline_time": task.latest_finish,
            "latest_finish": task.latest_finish,
            "facility_id": row.get("facility_id", task.facility_id),
            "facility_open_time": row.get("facility_open_time", ""),
            "facility_close_time": row.get("facility_close_time", ""),
            "arrival_deadline": row.get("arrival_deadline", task.arrival_deadline),
            "shift_end": row.get("shift_end", task.shift_end),
            "latest_departure": row.get("latest_departure", task.latest_departure),
            "pickup_start": row.get("pickup_start", task.pickup_start),
            "pickup_deadline": row.get("pickup_deadline", task.pickup_deadline),
            "latest_safe_departure": row.get("latest_safe_departure", task.latest_safe_departure),
            "deadline_type": row.get("deadline_type", task.deadline_type),
            "responsibility_id": row.get("responsibility_id", getattr(task, "responsibility_id", "")),
            "beneficiary_id": row.get("beneficiary_id", task.beneficiary_id or ""),
            "child_id": row.get("child_id", getattr(task, "child_id", "") or task.beneficiary_id or ""),
            "origin_place": row.get("origin_place", getattr(task, "origin_place", "")),
            "late_status": row.get("late_status", ""),
            "late_severity": row.get("late_severity", ""),
            "hard_constraint_violated": row.get("hard_constraint_violated", False),
            "hard_constraint_violation_reason": row.get("hard_constraint_violation_reason", ""),
            "candidate_actions": row.get("candidate_actions", []),
            "selected_action": row.get("selected_action", ""),
            "auto_generated_task": row.get("auto_generated_task", task.auto_generated_task),
            "child_attached": row.get("child_attached", task.child_attached),
            "escort_group_id": row.get("escort_group_id", task.escort_group_id),
            "beneficiary_place_before": row.get("beneficiary_place_before", ""),
            "beneficiary_place_after": row.get("beneficiary_place_after", ""),
            "beneficiary_location_after_completion": row.get("beneficiary_location_after_completion", ""),
            "beneficiary_state_update_applied": row.get("beneficiary_state_update_applied", False),
            "beneficiary_state_update_phase": row.get("beneficiary_state_update_phase", ""),
            "beneficiary_state_update_reason": row.get("beneficiary_state_update_reason", ""),
            "beneficiary_current_guardian": row.get("beneficiary_current_guardian", ""),
            "beneficiary_escort_group_id": row.get("beneficiary_escort_group_id", ""),
            "task_window_state": row.get("task_window_state", self._task_window_state(task)),
            "task_window_state_at_completion": row.get("task_window_state_at_completion", ""),
            "is_future_task": row.get("is_future_task", self._is_future_task(task)),
            "completed_before_earliest_start": row.get("completed_before_earliest_start", False),
            "auto_completion_allowed": row.get("auto_completion_allowed", ""),
            "auto_completion_block_reason": row.get("auto_completion_block_reason", ""),
            "completion_source": row.get("completion_source", resolution_source),
            "is_late": row.get("is_late", False),
            "lateness_minutes": row.get("lateness_minutes", 0),
            "destination_place": task.destination_place,
            "last_known_place": row.get("last_known_place", ""),
            "active_task_id": self.agents[agent_id].active_task_id if agent_id in self.agents else "",
            "last_decision_id": row.get("last_decision_id", ""),
            "selected_route_ids": list(task.selected_route_ids),
            "travel_in_progress": row.get("travel_in_progress", False),
            "travel_started_at": row.get("travel_started_at", ""),
            "estimated_arrival_at": row.get("estimated_arrival_at", ""),
            "arrival_committed_at": row.get("arrival_committed_at", ""),
            "travel_replanned": row.get("travel_replanned", False),
            "travel_replan_reason": row.get("travel_replan_reason", ""),
            "previous_estimated_arrival_at": row.get("previous_estimated_arrival_at", ""),
            "new_estimated_arrival_at": row.get("new_estimated_arrival_at", ""),
            "continued_travel_without_llm": row.get("continued_travel_without_llm", False),
            "repeated_travel_decision_count": row.get("repeated_travel_decision_count", 0),
            "eta_reset_count": row.get("eta_reset_count", 0),
            "resolution_source": resolution_source,
            "delegated_to": row.get("delegated_to", task.delegated_to or ""),
            "delegated_task_id": row.get("delegated_task_id", task.delegated_task_id or ""),
            "coordination_id": row.get("coordination_id", task.coordination_id or ""),
            "resolved_by": row.get("resolved_by", task.resolved_by or ""),
            "handoff_committed_at": row.get("handoff_committed_at", task.handoff_committed_at or ""),
            "source_task_id": row.get("source_task_id", task.source_task_id or ""),
            "handoff_coordination_id": row.get("handoff_coordination_id", task.handoff_coordination_id or ""),
        }))

    def _append_decision_quality_trace(self, trace_row: dict[str, Any], packet: Any, active_task: TaskState | None) -> None:
        candidates = list(getattr(packet, "candidate_actions", []) or [])
        deadline = self._deadline_snapshot(active_task) if active_task is not None else {}
        fallback_category = decision_fallback_category(trace_row)
        llm_attempted = _truthy(trace_row.get("llm_attempted"))
        llm_success = decision_llm_success(trace_row)
        normalization_success = str(trace_row.get("validation_status") or "").lower() == "repaired_success" or (
            _truthy(trace_row.get("normalization_applied")) and trace_row.get("decision_mode") == "llm" and bool(trace_row.get("accepted"))
        )
        flags: list[str] = []
        if not candidates:
            flags.append("no_candidates")
        if _truthy(trace_row.get("fallback_used")):
            if fallback_category in {"api_error", "timeout", "response_parse_error", "rate_limit", "auth_error", "connection_error"}:
                flags.append(f"fallback_{fallback_category}")
            elif fallback_category == "deadline_constraint":
                flags.append("fallback_deadline_constraint")
                flags.append("deadline_constraint_rejection")
            elif fallback_category in {"invalid_json", "invalid_action", "validator_rejection"}:
                flags.append("fallback_invalid_output")
                flags.append(f"fallback_{fallback_category}")
            elif fallback_category == "llm_disabled":
                flags.append("llm_disabled_fallback")
            elif fallback_category != "none":
                flags.append(f"fallback_{fallback_category}")
            else:
                flags.append("fallback_other")
        elif fallback_category == "llm_disabled":
            flags.append("llm_disabled_not_fallback")
        if not bool(trace_row.get("accepted")):
            flags.append("action_rejected")
        if _truthy(trace_row.get("normalization_applied")):
            flags.append("normalized_llm_output")
            if normalization_success:
                flags.append("normalization_success")
        if deadline.get("will_be_late_if_wait") and trace_row.get("selected_action") == ActionKind.WAIT.value:
            flags.append("wait_would_miss_deadline")
        self.decision_quality_trace.append(self._with_branch_fields({
            "day": trace_row.get("day"),
            "round": trace_row.get("round"),
            "time": trace_row.get("time"),
            "agent_id": trace_row.get("agent_id"),
            "decision_id": trace_row.get("decision_id"),
            "packet_id": trace_row.get("packet_id"),
            "decision_type": trace_row.get("decision_type"),
            "selected_action": trace_row.get("selected_action"),
            "accepted": trace_row.get("accepted"),
            "decision_mode": trace_row.get("decision_mode"),
            "validation_status": trace_row.get("validation_status"),
            "llm_attempted": llm_attempted,
            "llm_success": llm_success,
            "llm_error_type": trace_row.get("llm_error_type", "none"),
            "fallback_used": trace_row.get("fallback_used"),
            "fallback_reason": trace_row.get("fallback_reason"),
            "fallback_category": fallback_category,
            "llm_status": trace_row.get("llm_status"),
            "candidate_count": len(candidates),
            "rejected_action_count": max(0, len(candidates) - 1),
            "used_fact_count": len(getattr(packet, "top_facts", []) or []),
            "evidence_node_count": len(getattr(packet, "evidence_node_ids", []) or []),
            "evidence_edge_count": len(getattr(packet, "evidence_edge_ids", []) or []),
            "active_task_id": active_task.task_id if active_task is not None else "",
            "deadline_time": deadline.get("deadline_time", ""),
            "minutes_until_deadline": deadline.get("minutes_until_deadline", ""),
            "deadline_margin_minutes": deadline.get("deadline_margin_minutes", ""),
            "will_be_late_if_wait": deadline.get("will_be_late_if_wait", ""),
            "deadline_constraint_rejection": fallback_category == "deadline_constraint" or str(trace_row.get("validation_status") or "").lower() == "rejected_by_deadline_constraint",
            "travel_in_progress": trace_row.get("travel_in_progress", False),
            "travel_started_at": trace_row.get("travel_started_at", ""),
            "estimated_arrival_at": trace_row.get("estimated_arrival_at", ""),
            "arrival_committed_at": trace_row.get("arrival_committed_at", ""),
            "travel_replanned": trace_row.get("travel_replanned", False),
            "travel_replan_reason": trace_row.get("travel_replan_reason", ""),
            "previous_estimated_arrival_at": trace_row.get("previous_estimated_arrival_at", ""),
            "new_estimated_arrival_at": trace_row.get("new_estimated_arrival_at", ""),
            "continued_travel_without_llm": trace_row.get("continued_travel_without_llm", False),
            "repeated_travel_decision_count": trace_row.get("repeated_travel_decision_count", 0),
            "eta_reset_count": trace_row.get("eta_reset_count", 0),
            "matched_candidate_index": trace_row.get("matched_candidate_index"),
            "normalization_applied": trace_row.get("normalization_applied"),
            "normalization_success": normalization_success,
            "invalid_decision": is_invalid_decision(trace_row),
            "decision_quality_flags": flags,
        }))

    def _annotate_subgraph_rows(self, packet_id: str, decision_id: str) -> None:
        if not packet_id:
            return
        for row in self.subgraph_activation_trace:
            if row.get("packet_id") == packet_id:
                row["decision_id"] = decision_id

    def _record_agent_locations(self) -> None:
        for agent_id, agent in self.agents.items():
            leg = agent.travel_leg
            self.agent_location_trace.append({
                "day": self.world.current_day_index,
                "round": self.world.current_round,
                "time": self.world.current_time_iso(),
                "agent_id": agent_id,
                "current_place": agent.current_place,
                "current_guardian": getattr(agent, "current_guardian", ""),
                "escort_group_id": getattr(agent, "escort_group_id", ""),
                "traveling": bool(leg),
                "active_task_id": agent.active_task_id or "",
                "travel_origin_place": leg.origin_place if leg else "",
                "travel_destination_place": leg.destination_place if leg else "",
                "travel_route_ids": list(leg.route_ids) if leg else [],
                "travel_departure_time": leg.departure_time if leg else "",
                "travel_arrival_time": leg.arrival_time if leg else "",
                "unavailable_until": agent.unavailable_until or "",
                "unavailable_from": agent.unavailable_from or "",
                "unavailable_reason": agent.unavailable_reason or "",
            })

    def _log_progress_if_needed(self, round_info: dict[str, Any]) -> None:
        cadence = int(getattr(self.config.simulation, "progress_every_rounds", 0) or 0)
        if cadence <= 0:
            return
        if self.world.current_round == 0 or self.world.current_round % cadence == 0:
            LOGGER.info(
                "Progress day=%s round=%s time=%s decisions=%s completed=%s failed=%s pending=%s fallbacks=%s",
                round_info.get("day_index"),
                round_info.get("round"),
                round_info.get("time"),
                round_info.get("decision_count"),
                round_info.get("completed_tasks"),
                round_info.get("failed_tasks"),
                round_info.get("pending_tasks"),
                round_info.get("fallback_count"),
            )

    def _learn_departure_buffers(self, day_index: int) -> dict[str, Any]:
        adjustments = 0
        for row in list(self.task_timing.values()):
            if int(row.get("day") or 0) != int(day_index):
                continue
            agent_id = row.get("agent_id")
            if not agent_id or agent_id not in self.agents:
                continue
            if row.get("status") not in {"completed", "failed"}:
                continue
            key = f"departure_buffer:{row.get('task_type')}:{row.get('destination_place')}"
            old_value = float(self.agents[agent_id].habit_scores.get(key, 0.0))
            late = str(row.get("is_late", "")).lower() in {"true", "1"} or float(row.get("lateness_minutes") or 0) > 0 or row.get("failure_reason") == "deadline_missed"
            if late:
                new_value = min(60.0, old_value + 10.0)
            elif row.get("status") == "completed" and float(row.get("deadline_margin_minutes") or 0) > 30:
                new_value = max(0.0, old_value - 2.0)
            else:
                continue
            if new_value == old_value:
                continue
            self.agents[agent_id].habit_scores[key] = new_value
            habit_id = f"habit_{agent_id}_departure_buffer_{row.get('task_type')}_{row.get('destination_place')}".replace(" ", "_")
            self.graph.add_node(
                labels=["Habit"],
                node_id=habit_id,
                properties={
                    "name": f"departure buffer for {row.get('task_type')} to {row.get('destination_place')}",
                    "habit_name": key,
                    "habit_type": "departure_buffer",
                    "agent_id": agent_id,
                    "task_type": row.get("task_type"),
                    "destination_place": row.get("destination_place"),
                    "recommended_departure_buffer_minutes": new_value,
                    "old_recommended_departure_buffer_minutes": old_value,
                    "last_updated_at": self.world.current_time_iso(),
                },
            )
            self.graph.merge_edge(agent_id, habit_id, "USES_IN_PLAN", properties={"scope": "world", "habit_type": "departure_buffer"})
            adjustments += 1
            self.habit_trace.append({
                "day": day_index,
                "round": self.world.current_round,
                "time": self.world.current_time_iso(),
                "agent_id": agent_id,
                "habit_key": key,
                "old_value": old_value,
                "new_value": new_value,
                "adjustment": new_value - old_value,
                "reason": "late_or_missed_deadline" if late else "early_completion_margin",
                "task_id": row.get("task_id"),
                "evidence_task_status": row.get("status"),
                "lateness_minutes": row.get("lateness_minutes"),
            })
        return {"adjustments": adjustments}

    def _write_analysis_tables(self) -> None:
        analysis_dir = ensure_dir(self.output_dir / "analysis")
        timing_rows = list(self.task_timing.values())

        by_reason: dict[str, dict[str, Any]] = {}
        for row in timing_rows:
            reason = row.get("failure_reason") or ("completed_late" if row.get("status") == "completed" and _safe_float(row.get("lateness_minutes")) > 0 else row.get("status", "unknown"))
            bucket = by_reason.setdefault(str(reason), {"reason": reason, "count": 0, "late_count": 0, "total_lateness_minutes": 0.0, "max_lateness_minutes": 0.0})
            bucket["count"] += 1
            late = _safe_float(row.get("lateness_minutes"))
            if late > 0:
                bucket["late_count"] += 1
            bucket["total_lateness_minutes"] += late
            bucket["max_lateness_minutes"] = max(bucket["max_lateness_minutes"], late)
        reason_rows = []
        for bucket in by_reason.values():
            count = max(1, int(bucket["count"]))
            bucket["avg_lateness_minutes"] = round(float(bucket["total_lateness_minutes"]) / count, 2)
            reason_rows.append(bucket)
        self._write_csv(analysis_dir / "deadline_failures_by_reason.csv", reason_rows)

        by_agent: dict[str, dict[str, Any]] = {}
        for row in timing_rows:
            agent_id = str(row.get("agent_id") or "unknown")
            bucket = by_agent.setdefault(agent_id, {"agent_id": agent_id, "task_count": 0, "completed": 0, "failed": 0, "late": 0, "deadline_missed": 0, "total_lateness_minutes": 0.0})
            bucket["task_count"] += 1
            if row.get("status") == "completed":
                bucket["completed"] += 1
            if row.get("status") == "failed":
                bucket["failed"] += 1
            late = _safe_float(row.get("lateness_minutes"))
            if late > 0:
                bucket["late"] += 1
            if row.get("failure_reason") == "deadline_missed":
                bucket["deadline_missed"] += 1
            bucket["total_lateness_minutes"] += late
        for bucket in by_agent.values():
            bucket["success_rate"] = round(bucket["completed"] / max(1, bucket["completed"] + bucket["failed"]), 4)
            bucket["avg_lateness_minutes"] = round(bucket["total_lateness_minutes"] / max(1, bucket["task_count"]), 2)
        self._write_csv(analysis_dir / "lateness_by_agent.csv", list(by_agent.values()))

        action_rows: dict[str, dict[str, Any]] = {}
        for row in self.decision_quality_trace:
            action = str(row.get("selected_action") or "unknown")
            bucket = action_rows.setdefault(action, {"selected_action": action, "count": 0, "accepted": 0, "fallbacks": 0, "normalizations": 0})
            bucket["count"] += 1
            if _truthy(row.get("accepted")):
                bucket["accepted"] += 1
            if _truthy(row.get("fallback_used")):
                bucket["fallbacks"] += 1
            if _truthy(row.get("normalization_applied")):
                bucket["normalizations"] += 1
        for bucket in action_rows.values():
            bucket["accept_rate"] = round(bucket["accepted"] / max(1, bucket["count"]), 4)
        self._write_csv(analysis_dir / "decision_quality_by_action.csv", list(action_rows.values()))

        # Paper-facing lateness summaries by task type.
        by_task_type: dict[str, dict[str, Any]] = {}
        for row in timing_rows:
            task_type = str(row.get("task_type") or "unknown")
            bucket = by_task_type.setdefault(task_type, {
                "task_type": task_type,
                "task_count": 0,
                "completed_count": 0,
                "failed_count": 0,
                "deadline_missed_count": 0,
                "late_completed_count": 0,
                "total_lateness_minutes": 0.0,
                "max_lateness_minutes": 0.0,
                "total_deadline_margin_minutes": 0.0,
                "deadline_margin_count": 0,
                "near_late_count": 0,
            })
            bucket["task_count"] += 1
            status = row.get("status")
            late = _safe_float(row.get("lateness_minutes"))
            margin = row.get("deadline_margin_minutes")
            if status == "completed":
                bucket["completed_count"] += 1
                if late > 0:
                    bucket["late_completed_count"] += 1
            if status == "failed":
                bucket["failed_count"] += 1
            if row.get("failure_reason") == "deadline_missed":
                bucket["deadline_missed_count"] += 1
            if margin not in {"", None}:
                bucket["total_deadline_margin_minutes"] += _safe_float(margin)
                bucket["deadline_margin_count"] += 1
            if _truthy(row.get("near_late")):
                bucket["near_late_count"] += 1
            bucket["total_lateness_minutes"] += late
            bucket["max_lateness_minutes"] = max(bucket["max_lateness_minutes"], late)
        task_type_rows = []
        for bucket in by_task_type.values():
            bucket["avg_lateness_minutes"] = round(bucket.pop("total_lateness_minutes") / max(1, bucket["task_count"]), 2)
            bucket["avg_deadline_margin_minutes"] = round(bucket.pop("total_deadline_margin_minutes") / max(1, bucket.pop("deadline_margin_count")), 2)
            bucket["max_lateness_minutes"] = round(bucket["max_lateness_minutes"], 2)
            task_type_rows.append(bucket)
        self._write_csv(analysis_dir / "lateness_by_task_type.csv", task_type_rows)

        # Role-facing lateness summary with agent metadata attached.
        by_agent_role: dict[str, dict[str, Any]] = {}
        for row in timing_rows:
            agent_id = str(row.get("agent_id") or "unknown")
            agent = self.agents.get(agent_id)
            bucket = by_agent_role.setdefault(agent_id, {
                "agent_id": agent_id,
                "archetype": agent.archetype if agent else "",
                "role_tags": ";".join(agent.role_tags) if agent else "",
                "task_count": 0,
                "completed_count": 0,
                "failed_count": 0,
                "deadline_missed_count": 0,
                "late_count": 0,
                "total_lateness_minutes": 0.0,
                "total_deadline_margin_minutes": 0.0,
                "deadline_margin_count": 0,
            })
            bucket["task_count"] += 1
            if row.get("status") == "completed":
                bucket["completed_count"] += 1
            if row.get("status") == "failed":
                bucket["failed_count"] += 1
            if row.get("failure_reason") == "deadline_missed":
                bucket["deadline_missed_count"] += 1
            late = _safe_float(row.get("lateness_minutes"))
            if late > 0:
                bucket["late_count"] += 1
            bucket["total_lateness_minutes"] += late
            if row.get("deadline_margin_minutes") not in {"", None}:
                bucket["total_deadline_margin_minutes"] += _safe_float(row.get("deadline_margin_minutes"))
                bucket["deadline_margin_count"] += 1
        agent_role_rows = []
        for bucket in by_agent_role.values():
            bucket["avg_lateness_minutes"] = round(bucket.pop("total_lateness_minutes") / max(1, bucket["task_count"]), 2)
            bucket["avg_deadline_margin_minutes"] = round(bucket.pop("total_deadline_margin_minutes") / max(1, bucket.pop("deadline_margin_count")), 2)
            agent_role_rows.append(bucket)
        self._write_csv(analysis_dir / "lateness_by_agent_role.csv", agent_role_rows)

        # Fallback/LLM quality by decision type.
        by_decision_type: dict[str, dict[str, Any]] = {}
        for row in self.decision_quality_trace or self.decision_trace:
            decision_type = str(row.get("decision_type") or "unknown")
            category = str(row.get("fallback_category") or decision_fallback_category(row))
            bucket = by_decision_type.setdefault(decision_type, {
                "decision_type": decision_type,
                "decision_count": 0,
                "llm_attempted_count": 0,
                "llm_success_count": 0,
                "fallback_count": 0,
                "invalid_action_count": 0,
                "invalid_json_count": 0,
                "api_error_count": 0,
                "timeout_count": 0,
                "response_parse_error_count": 0,
                "deadline_constraint_rejection_count": 0,
                "rate_limit_count": 0,
                "auth_error_count": 0,
                "connection_error_count": 0,
                "normalization_applied_count": 0,
            })
            bucket["decision_count"] += 1
            if _truthy(row.get("llm_attempted")):
                bucket["llm_attempted_count"] += 1
            if _truthy(row.get("llm_success")) or decision_llm_success(row):
                bucket["llm_success_count"] += 1
            if _truthy(row.get("fallback_used")):
                bucket["fallback_count"] += 1
            if category in {"invalid_action", "validator_rejection"}:
                bucket["invalid_action_count"] += 1
            if category == "invalid_json":
                bucket["invalid_json_count"] += 1
            if category == "api_error":
                bucket["api_error_count"] += 1
            if category == "timeout":
                bucket["timeout_count"] += 1
            if category == "response_parse_error":
                bucket["response_parse_error_count"] += 1
            if category == "deadline_constraint":
                bucket["deadline_constraint_rejection_count"] += 1
            if category == "rate_limit":
                bucket["rate_limit_count"] += 1
            if category == "auth_error":
                bucket["auth_error_count"] += 1
            if category == "connection_error":
                bucket["connection_error_count"] += 1
            if _truthy(row.get("normalization_applied")):
                bucket["normalization_applied_count"] += 1
        for bucket in by_decision_type.values():
            bucket["fallback_rate"] = round(bucket["fallback_count"] / max(1, bucket["decision_count"]), 4)
        self._write_csv(analysis_dir / "fallback_rate_by_decision_type.csv", list(by_decision_type.values()))

        task_by_id = {row.get("task_id"): row for row in timing_rows}
        timeseries_rows: list[dict[str, Any]] = []
        for row in self.decision_quality_trace:
            task_row = task_by_id.get(row.get("active_task_id"), {})
            timeseries_rows.append({
                "day": row.get("day"),
                "round": row.get("round"),
                "time": row.get("time"),
                "task_type": task_row.get("task_type", ""),
                "agent_id": row.get("agent_id"),
                "task_id": row.get("active_task_id", ""),
                "deadline_margin_minutes": row.get("deadline_margin_minutes", ""),
                "minutes_until_deadline": row.get("minutes_until_deadline", ""),
                "will_be_late_if_wait": row.get("will_be_late_if_wait", ""),
                "selected_action": row.get("selected_action", ""),
                "decision_mode": row.get("decision_mode", ""),
                "fallback_used": row.get("fallback_used", ""),
            })
        self._write_csv(analysis_dir / "deadline_margin_timeseries.csv", timeseries_rows)

        audit_rows: list[dict[str, Any]] = []
        for row in timing_rows:
            if row.get("status") != "completed":
                continue
            completed_at = row.get("completed_at") or ""
            earliest = row.get("earliest_start") or ""
            before_earliest = False
            try:
                before_earliest = bool(completed_at and earliest and parse_dt(completed_at) < parse_dt(earliest))
            except Exception:
                before_earliest = False
            audit_rows.append({
                "day": row.get("day"),
                "task_id": row.get("task_id"),
                "agent_id": row.get("agent_id"),
                "task_name": row.get("task_name"),
                "task_type": row.get("task_type"),
                "earliest_start": earliest,
                "latest_finish": row.get("latest_finish"),
                "completed_at": completed_at,
                "completion_reason": row.get("completion_reason", ""),
                "resolution_source": row.get("resolution_source", ""),
                "task_window_state_at_completion": row.get("task_window_state_at_completion", ""),
                "completed_before_earliest_start": before_earliest,
                "auto_completion_allowed": row.get("auto_completion_allowed", ""),
                "auto_completion_block_reason": row.get("auto_completion_block_reason", ""),
            })
        self._write_csv(analysis_dir / "task_window_completion_audit.csv", audit_rows)

        travel_audit_rows: list[dict[str, Any]] = []
        for row in timing_rows:
            travel_audit_rows.append({
                "agent_id": row.get("agent_id", ""),
                "task_id": row.get("task_id", ""),
                "task_name": row.get("task_name", ""),
                "task_type": row.get("task_type", ""),
                "travel_started_at": row.get("travel_started_at", ""),
                "estimated_arrival_at": row.get("estimated_arrival_at", ""),
                "arrival_committed_at": row.get("arrival_committed_at", ""),
                "travel_replanned": row.get("travel_replanned", False),
                "travel_replan_reason": row.get("travel_replan_reason", ""),
                "repeated_travel_decision_count": row.get("repeated_travel_decision_count", 0),
                "eta_reset_count": row.get("eta_reset_count", 0),
                "continued_travel_without_llm": row.get("continued_travel_without_llm", False),
                "completed_at": row.get("completed_at", ""),
                "failed_at": row.get("failed_at", ""),
                "deadline_missed": row.get("failure_reason") == "deadline_missed",
                "lateness_minutes": row.get("lateness_minutes", 0),
            })
        self._write_csv(analysis_dir / "travel_progress_audit.csv", travel_audit_rows)

        deadline_rejections = [row for row in self.decision_quality_trace if row.get("fallback_category") == "deadline_constraint" or _truthy(row.get("deadline_constraint_rejection"))]
        self._write_csv(analysis_dir / "deadline_constraint_rejections.csv", deadline_rejections)

        error_buckets: dict[tuple[str, str], dict[str, Any]] = {}
        for row in self.decision_quality_trace:
            error_type = str(row.get("llm_error_type") or "none")
            category = str(row.get("fallback_category") or "none")
            if error_type == "none" and category == "none":
                continue
            key = (error_type, category)
            bucket = error_buckets.setdefault(key, {
                "llm_error_type": error_type,
                "fallback_category": category,
                "count": 0,
                "fallback_count": 0,
                "accepted_after_fallback_count": 0,
                "invalid_decision_count": 0,
            })
            bucket["count"] += 1
            if _truthy(row.get("fallback_used")):
                bucket["fallback_count"] += 1
                if _truthy(row.get("accepted")):
                    bucket["accepted_after_fallback_count"] += 1
            if _truthy(row.get("invalid_decision")):
                bucket["invalid_decision_count"] += 1
        self._write_csv(analysis_dir / "llm_error_breakdown.csv", list(error_buckets.values()))

        graph_growth_rows: list[dict[str, Any]] = []
        initial = getattr(self, "initial_graph_stats", {}) or {}
        if initial:
            graph_growth_rows.append({
                "day": 0,
                "round": 0,
                "node_count": initial.get("node_count", 0),
                "edge_count": initial.get("edge_count", 0),
                "node_delta": 0,
                "edge_delta": 0,
                "decision_episode_count": 0,
                "reflection_count": 0,
                "habit_count": 0,
                "maintenance_node_delta": 0,
                "maintenance_edge_delta": 0,
            })
        maintenance_by_day = {int(row.get("day") or 0): row for row in self.maintenance_summary_by_day}
        previous_nodes = _safe_int(initial.get("node_count")) if initial else 0
        previous_edges = _safe_int(initial.get("edge_count")) if initial else 0
        for item in self.day_summaries:
            stats = item.get("graph_stats", {})
            day = int(item.get("day_index") or 0)
            maintenance = maintenance_by_day.get(day, {})
            node_count = _safe_int(stats.get("node_count"))
            edge_count = _safe_int(stats.get("edge_count"))
            graph_growth_rows.append({
                "day": day,
                "round": self.world.current_round,
                "node_count": node_count,
                "edge_count": edge_count,
                "node_delta": node_count - previous_nodes,
                "edge_delta": edge_count - previous_edges,
                "decision_episode_count": len(self.graph.find_nodes(label="DecisionEpisode")),
                "reflection_count": len(self.graph.find_nodes(label="Reflection")),
                "habit_count": len(self.graph.find_nodes(label="Habit")),
                "maintenance_node_delta": maintenance.get("node_delta", 0),
                "maintenance_edge_delta": maintenance.get("edge_delta", 0),
            })
            previous_nodes = node_count
            previous_edges = edge_count
        self._write_csv(analysis_dir / "graph_growth_summary.csv", graph_growth_rows)
        self._write_route_registry(analysis_dir)

    def _write_route_registry(self, analysis_dir: Path) -> None:
        rows: list[dict[str, Any]] = []
        scenario_order = [str(route.get("id")) for route in self.scenario_runtime.raw.get("routes", []) if route.get("id")]
        ordered_route_ids = list(dict.fromkeys([rid for rid in scenario_order if rid in self.world.route_states]))
        for route_id in self.world.route_states:
            if route_id not in ordered_route_ids:
                ordered_route_ids.append(route_id)
        for idx, route_id in enumerate(ordered_route_ids, start=1):
            state = self.world.route_states[route_id]
            route_def = self.world.route_defs.get(route_id, {})
            row = {
                "route_no": f"R{idx:02d}",
                "route_id": route_id,
                "route_name": route_def.get("name") or state.route_id,
                "source_place": state.source_place,
                "target_place": state.target_place,
                "base_travel_minutes": state.base_travel_minutes,
                "route_reliability": state.route_reliability,
                "bottleneck": route_def.get("bottleneck", False),
            }
            rows.append(row)
            if route_id in self.graph.nodes:
                self.graph.nodes[route_id].properties.update({"route_no": row["route_no"], "display_label": f"{row['route_no']} {route_id}"})
        self._write_csv(analysis_dir / "route_registry.csv", rows)
        dump_json(analysis_dir / "route_registry.json", rows)

    def _risk_assessment(self, kind: str, active_task: TaskState | None, accepted: bool) -> str:
        if not accepted:
            return "action rejected by hard constraints; fallback needed"
        if active_task and kind in {ActionKind.TRAVEL.value, ActionKind.REVISE_PLAN.value} and active_task.route_reliability < 0.45:
            return "route reliability remains low; monitor and consider backup"
        if active_task and active_task.deadline_rigidity > 0.9:
            return "high deadline rigidity; lateness risk is costly"
        return "low immediate risk under current hard constraints"

    def _fallback_plan(self, kind: str, active_task: TaskState | None) -> str:
        if active_task and active_task.transferability >= 0.4:
            return f"seek backup coordination for {active_task.task_id} if route or availability worsens"
        if kind == ActionKind.UPDATE_BELIEF.value:
            return "use heuristic plan revision if LLM evidence validation fails"
        return "wait one tick and rebuild decision packet with updated graph state"

    def _register_replan(self, agent_id: str, task: TaskState) -> None:
        key = (self.world.current_day_index, agent_id)
        self.replan_counter[key] = self.replan_counter.get(key, 0) + 1
        if self.replan_counter[key] > self.config.maintenance.repeated_replan_threshold and self.config.experiment_mode.enable_event_triggered_reflection:
            self.event_reflection.reflect(
                self,
                ReflectionRequest(
                    agent_id=agent_id,
                    trigger_type="repeated_replan",
                    summary=f"Repeated replanning for {task.name} exceeded threshold",
                    target_type="task",
                    target_id=task.task_id,
                    evidence_node_ids=[task.task_id],
                ),
            )

    def _append_travel_progress_row(
        self,
        agent_id: str,
        task: TaskState | None,
        event_type: str,
        leg: TravelLeg | None,
        travel_replanned: bool = False,
        travel_replan_reason: str = "",
        previous_estimated_arrival_at: str = "",
        new_estimated_arrival_at: str = "",
    ) -> None:
        self.travel_progress_trace.append({
            "day": self.world.current_day_index,
            "round": self.world.current_round,
            "time": self.world.current_time_iso(),
            "agent_id": agent_id,
            "task_id": task.task_id if task is not None else "",
            "task_name": task.name if task is not None else "",
            "task_type": task.task_type if task is not None else "",
            "event_type": event_type,
            "travel_in_progress": bool(leg) and event_type not in {"arrival_committed", "arrival_committed_without_task"},
            "travel_started_at": leg.departure_time if leg else "",
            "estimated_arrival_at": leg.arrival_time if leg else "",
            "arrival_committed_at": self.world.current_time_iso() if event_type == "arrival_committed" else "",
            "origin_place": leg.origin_place if leg else "",
            "destination_place": leg.destination_place if leg else "",
            "route_ids": list(leg.route_ids) if leg else [],
            "travel_replanned": travel_replanned,
            "travel_replan_reason": travel_replan_reason,
            "previous_estimated_arrival_at": previous_estimated_arrival_at,
            "new_estimated_arrival_at": new_estimated_arrival_at,
            "continued_travel_without_llm": event_type == "continue_travel_without_llm",
            "beneficiary_id": getattr(task, "beneficiary_id", "") if task is not None else "",
            "child_id": getattr(task, "child_id", "") or getattr(task, "beneficiary_id", "") if task is not None else "",
            "child_attached": getattr(task, "child_attached", False) if task is not None else False,
            "escort_group_id": getattr(task, "escort_group_id", "") if task is not None else "",
            "beneficiary_place_before": self.task_timing.get(task.task_id, {}).get("beneficiary_place_before", "") if task is not None else "",
            "beneficiary_place_after": self.task_timing.get(task.task_id, {}).get("beneficiary_place_after", "") if task is not None else "",
            "beneficiary_state_update_applied": self.task_timing.get(task.task_id, {}).get("beneficiary_state_update_applied", False) if task is not None else False,
        })

    def _continue_travel_without_decision(self, agent_id: str) -> bool:
        agent = self.agents[agent_id]
        leg = agent.travel_leg
        if leg is None:
            return False
        if parse_dt(leg.arrival_time) <= self.world.current_dt:
            return False
        task = self._find_task(agent.active_task_id) if agent.active_task_id else None
        if task is not None:
            if task.status not in {"completed", "failed"}:
                task.status = "in_progress"
            row = self._ensure_task_timing(task, agent_id)
            self._update_task_timing(
                task,
                agent_id=agent_id,
                status=task.status,
                travel_in_progress=True,
                travel_started_at=row.get("travel_started_at") or leg.departure_time,
                estimated_arrival_at=leg.arrival_time,
                estimated_travel_minutes=leg.travel_minutes,
                selected_route_ids=list(leg.route_ids),
                last_known_place=agent.current_place,
                continued_travel_without_llm=True,
            )
        self._append_travel_progress_row(agent_id, task, "continue_travel_without_llm", leg)
        return True

    def _travel_replan_allowed(self, parameters: dict[str, Any]) -> tuple[bool, str]:
        reason = str(parameters.get("replan_reason") or parameters.get("travel_replan_reason") or "")
        explicit_reasons = {"route_disruption", "intervention", "missed_deadline_recovery", "agent_unavailable", "override", "developer_intervention"}
        allowed = bool(parameters.get("allow_replan") or parameters.get("travel_replanned") or parameters.get("force_reroute") or reason in explicit_reasons)
        return allowed, reason or ("override" if allowed else "")

    def _commit_travel(self, agent_id: str, task: TaskState, parameters: dict[str, Any]) -> bool:
        agent = self.agents[agent_id]
        if is_agent_unavailable(agent, self.world.current_dt):
            task.blocking_reason = "agent_unavailable"
            self._update_task_timing(task, blocking_reason="agent_unavailable")
            return False
        blocked, block_reason, _shift = self._ordinary_early_leave_violation(agent_id, task)
        if blocked and not parameters.get("coordination_override") and not parameters.get("emergency_override"):
            task.blocking_reason = block_reason
            self._update_task_timing(task, blocking_reason=block_reason, hard_constraint_violated=True, hard_constraint_violation_reason=block_reason)
            return False
        if agent.travel_leg is not None and agent.active_task_id == task.task_id:
            current_leg = agent.travel_leg
            previous_eta = current_leg.arrival_time
            if parse_dt(previous_eta) > self.world.current_dt:
                allow_replan, replan_reason = self._travel_replan_allowed(parameters)
                if not allow_replan:
                    row = self._ensure_task_timing(task, agent_id)
                    repeated_count = _safe_int(row.get("repeated_travel_decision_count")) + 1
                    self._update_task_timing(
                        task,
                        agent_id=agent_id,
                        status="in_progress",
                        travel_in_progress=True,
                        travel_started_at=row.get("travel_started_at") or current_leg.departure_time,
                        estimated_arrival_at=previous_eta,
                        estimated_travel_minutes=current_leg.travel_minutes,
                        selected_route_ids=list(current_leg.route_ids),
                        last_known_place=agent.current_place,
                        repeated_travel_decision_count=repeated_count,
                        travel_replanned=False,
                        travel_replan_reason="",
                        previous_estimated_arrival_at=previous_eta,
                        new_estimated_arrival_at=previous_eta,
                    )
                    self._append_travel_progress_row(agent_id, task, "repeated_travel_decision_ignored", current_leg, previous_estimated_arrival_at=previous_eta, new_estimated_arrival_at=previous_eta)
                    return True
                # Explicit disruption/intervention: allow a traceable ETA replacement.
                route_ids = list(parameters.get("route_ids", [])) or list(current_leg.route_ids)
                if not route_ids:
                    route_ids, _, _ = self.world.pathfind(agent.current_place, task.destination_place)
                _, replanned_minutes, replanned_reliability = self.world.pathfind(agent.current_place, task.destination_place)
                if replanned_minutes >= 9999:
                    task.blocking_reason = "no_feasible_route"
                    self._update_task_timing(task, blocking_reason="no_feasible_route")
                    return False
                new_arrival = (self.world.current_dt + timedelta(minutes=replanned_minutes)).replace(microsecond=0).isoformat()
                row = self._ensure_task_timing(task, agent_id)
                eta_reset_count = _safe_int(row.get("eta_reset_count")) + (1 if new_arrival != previous_eta else 0)
                agent.travel_leg = TravelLeg(
                    origin_place=agent.current_place,
                    destination_place=task.destination_place,
                    route_ids=route_ids,
                    travel_minutes=replanned_minutes,
                    departure_time=self.world.current_time_iso(),
                    arrival_time=new_arrival,
                )
                task.selected_route_ids = route_ids
                task.route_reliability = replanned_reliability
                task.status = "in_progress"
                self._update_task_timing(
                    task,
                    agent_id=agent_id,
                    status="in_progress",
                    travel_in_progress=True,
                    travel_started_at=row.get("travel_started_at") or current_leg.departure_time,
                    estimated_arrival_at=new_arrival,
                    estimated_travel_minutes=replanned_minutes,
                    selected_route_ids=route_ids,
                    last_known_place=agent.current_place,
                    travel_replanned=True,
                    travel_replan_reason=replan_reason,
                    previous_estimated_arrival_at=previous_eta,
                    new_estimated_arrival_at=new_arrival,
                    eta_reset_count=eta_reset_count,
                )
                self._append_travel_progress_row(agent_id, task, "travel_replanned", agent.travel_leg, True, replan_reason, previous_eta, new_arrival)
                return True
        if agent.current_place == task.destination_place:
            allowed, reason = self.can_auto_complete_at_destination(agent, task, "travel_short_circuit")
            self._update_auto_completion_audit(task, agent_id, "travel_short_circuit", allowed, reason)
            if not allowed:
                return False
            return self._complete_task(agent_id, task, completion_reason=reason, resolution_source="travel_short_circuit")
        route_ids = list(parameters.get("route_ids", []))
        if not route_ids:
            route_ids, _, _ = self.world.pathfind(agent.current_place, task.destination_place)
        if not route_ids:
            task.blocking_reason = "no_feasible_route"
            self._update_task_timing(task, blocking_reason="no_feasible_route")
            return False
        _, travel_minutes, reliability = self.world.pathfind(agent.current_place, task.destination_place)
        if travel_minutes >= 9999:
            task.blocking_reason = "no_feasible_route"
            self._update_task_timing(task, blocking_reason="no_feasible_route")
            return False
        arrival_time = self.world.current_dt + timedelta(minutes=travel_minutes)
        agent.travel_leg = TravelLeg(
            origin_place=agent.current_place,
            destination_place=task.destination_place,
            route_ids=route_ids,
            travel_minutes=travel_minutes,
            departure_time=self.world.current_time_iso(),
            arrival_time=arrival_time.replace(microsecond=0).isoformat(),
        )
        agent.active_task_id = task.task_id
        beneficiary_fields = self._apply_beneficiary_state_update(agent_id, task, "travel_start")
        task.selected_route_ids = route_ids
        task.route_reliability = reliability
        task.status = "in_progress"
        task.current_plan_note = parameters.get("plan_note", task.current_plan_note or "travel started")
        deadline = self._deadline_snapshot(task, travel_minutes=travel_minutes)
        self._update_task_timing(
            task,
            status="in_progress",
            started_at=self.task_timing.get(task.task_id, {}).get("started_at") or self.world.current_time_iso(),
            travel_started_at=self.task_timing.get(task.task_id, {}).get("travel_started_at") or self.world.current_time_iso(),
            estimated_arrival_at=deadline["estimated_arrival_at"],
            estimated_travel_minutes=travel_minutes,
            arrival_committed_at="",
            travel_in_progress=True,
            travel_replanned=False,
            travel_replan_reason="",
            previous_estimated_arrival_at="",
            new_estimated_arrival_at=deadline["estimated_arrival_at"],
            continued_travel_without_llm=False,
            deadline_margin_minutes=deadline["deadline_margin_minutes"],
            latest_safe_departure=deadline["latest_safe_departure"],
            near_late=deadline["near_late"],
            route_reliability=reliability,
            selected_route_ids=route_ids,
            last_known_place=agent.current_place,
            **beneficiary_fields,
        )
        self._append_travel_progress_row(agent_id, task, "travel_started", agent.travel_leg, previous_estimated_arrival_at="", new_estimated_arrival_at=deadline["estimated_arrival_at"])
        self.graph_revision.record_route_choice(task.task_id, route_ids, reliability)
        self.graph_revision.sync_task(task, agent_id, self.world.current_day_index)
        return True

    def _commit_belief_update(self, agent_id: str, claim_id: str) -> None:
        claim_node = self.graph.nodes.get(claim_id)
        if not claim_node:
            return
        old_edges = [edge for edge in self.graph.find_edges(source=agent_id, target=claim_id, owner_agent_id=agent_id, scope="belief") if edge.type in {"BELIEVES", "DOUBTS", "AWARE_OF"}]
        old_status = old_edges[0].properties.get("belief_status", old_edges[0].type.lower()) if old_edges else "unaware"
        old_confidence = float(old_edges[0].properties.get("confidence", 0.0)) if old_edges else 0.0
        source_trust = 0.65
        source_id = claim_node.properties.get("source_id") or ""
        source_type = claim_node.properties.get("source_type", "community")
        for edge in self.graph.find_edges(target=claim_id, edge_type="CONTAINS_CLAIM"):
            source_id = edge.source
            source_trust = max(source_trust, self.overlay.trust_score(agent_id, edge.source, default=source_trust))
        confidence = min(0.95, 0.5 * float(claim_node.properties.get("confidence", 0.5)) + 0.5 * source_trust)
        status = claim_node.properties.get("status", ClaimStatus.TENTATIVE.value)
        used_in_plan = False
        if self.config.experiment_mode.enable_belief_overlay:
            if status in {ClaimStatus.CORRECTED.value, ClaimStatus.OBSOLETE.value, ClaimStatus.ARCHIVED.value}:
                self.overlay.doubts(agent_id, claim_id, confidence=max(0.2, 1.0 - confidence), last_updated_at=self.world.current_time_iso())
                new_status = "doubts"
                new_confidence = max(0.2, 1.0 - confidence)
            else:
                self.overlay.believes(agent_id, claim_id, confidence=confidence, status=status, last_updated_at=self.world.current_time_iso())
                new_status = "believes"
                new_confidence = confidence
        else:
            new_status = "claim_seen"
            new_confidence = confidence
        if claim_id not in self.agents[agent_id].known_claim_ids:
            self.agents[agent_id].known_claim_ids.append(claim_id)
        for edge in self.graph.find_edges(edge_type="USES_IN_PLAN", source=agent_id, owner_agent_id=agent_id, scope="belief"):
            used_in_plan = True
            break
        self.belief_trace.append(
            {
                "day": self.world.current_day_index,
                "round": self.world.current_round,
                "agent_id": agent_id,
                "claim_id": claim_id,
                "old_belief_status": old_status,
                "new_belief_status": new_status,
                "old_confidence": old_confidence,
                "new_confidence": round(new_confidence, 4),
                "reason": f"integrated claim status={status}",
                "source_id": source_id,
                "source_type": source_type,
                "evidence_node_ids": [claim_id],
                "evidence_edge_ids": [edge.id for edge in self.graph.find_edges(target=claim_id, edge_type="CONTAINS_CLAIM")],
                "used_in_plan": used_in_plan,
            }
        )

    @staticmethod
    def _coordination_request_action_id(agent_id: str) -> str:
        safe = str(agent_id or "unknown").strip().lower()
        return f"request_backup_{safe}"

    @staticmethod
    def _normalize_decision_origin(value: str | None) -> str:
        normalized = str(value or "").strip().lower()
        allowed = {
            "llm_generated",
            "llm_mediated",
            "mock_llm_for_test",
            "llm_mediated_mock",
            "engine_synthetic",
            "policy_routed",
            "heuristic_fallback",
            "repaired_llm_output",
        }
        if normalized in allowed:
            return normalized
        if normalized in {"llm", "real_llm", "llm_valid", "formal_llm"}:
            return "llm_generated"
        if normalized in {"mock", "deterministic_mock", "test_mock", "api_free_test"}:
            return "mock_llm_for_test"
        if normalized in {"policy", "router", "heuristic", "rule", "rules"}:
            return "policy_routed"
        return "engine_synthetic"

    @staticmethod
    def _coordination_decision_mode(origin: str) -> str:
        if origin in {"llm_generated", "llm_mediated"}:
            return "llm"
        if origin in {"mock_llm_for_test", "llm_mediated_mock"}:
            return "llm_mediated_mock"
        if origin == "policy_routed":
            return "policy"
        if origin == "heuristic_fallback":
            return "heuristic_fallback"
        return "engine_synthetic"

    def _coordination_visibility_props_for_node(self, node_id: str, labels: set[str], props: dict[str, Any]) -> dict[str, Any]:
        """Return packet-local visibility metadata for coordination materialization.

        Historical graph nodes are not guaranteed to carry the stricter RC2.0
        metadata-complete fields.  The coordination materializer therefore adds
        explicit packet-local visibility metadata without mutating the underlying
        graph.  Private records remain private/audit-only candidates and are
        still filtered by ``sanitize_records_for_agent`` unless the requester is
        entitled to see them.
        """
        result = dict(props or {})
        if result.get("visibility_scope") and result.get("visibility_reason"):
            result.setdefault("visibility_policy_version", VISIBILITY_POLICY_VERSION)
            result.setdefault("audit_only", False)
            return result

        label_set = {str(label) for label in labels if str(label)}
        low_id = str(node_id or "").lower()
        private_labels = {
            "Habit", "RouteExperience", "TaskPattern", "RoutePreference",
            "RouteReliabilityBelief", "TrustPattern", "Reflection",
            "ReflectionEpisode", "AgentAvailabilityBelief", "PrivateBelief",
            "Belief", "PlanSnapshot", "BeliefState", "PrivatePlan",
            "PersonalPreference",
        }
        message_labels = {"DirectMessage", "Message", "MessageEpisode", "PrivateMessage"}
        shell_labels = {"TaskAssignment", "PlanCommitment", "CoordinationPlanShell", "FeasibilityShell", "AgentPublicShell"}
        coordination_labels = shell_labels | {"Task", "Responsibility", "Obligation", "CoordinationEpisode", "HandoffEpisode"}
        world_labels = {
            "Agent", "Place", "Facility", "Route", "RoadSegment",
            "CommunicationChannel", "Event", "KnowledgeClaim", "InformationItem",
            "PublicPost", "OfficialMessage", "Resource", "Household",
            "Organization",
        }

        participants = []
        for key in (
            "participant_ids", "participants", "allowed_agent_ids",
            "sender_agent_id", "recipient_agent_id", "source_agent_id",
            "target_agent_id", "requester_id", "target_id",
        ):
            value = result.get(key)
            if isinstance(value, (list, tuple, set)):
                participants.extend(str(v) for v in value if v)
            elif value:
                participants.append(str(value))
        participant_ids = sorted(dict.fromkeys(p for p in participants if p.startswith("agent_")))

        owner = str(result.get("owner_agent_id") or result.get("agent_id") or "")
        if not owner:
            for prefix in (
                "habit_", "route_exp_", "task_pattern_", "route_reliability_",
                "trust_pattern_", "reflection_", "route_pref_", "route_preference_",
            ):
                if low_id.startswith(prefix):
                    parts = low_id[len(prefix):].split("_", 2)
                    if len(parts) >= 2 and parts[0] == "agent":
                        owner = "agent_" + parts[1]
                    break
        if not owner:
            for prefix in ("plan_agent_", "plan_snapshot_agent_"):
                if low_id.startswith(prefix):
                    first = low_id[len(prefix):].split("_", 1)[0]
                    if first:
                        owner = "agent_" + first
                    break

        def ensure(scope: str, reason: str) -> None:
            result.setdefault("visibility_scope", scope)
            result.setdefault("visibility_reason", reason)
            result.setdefault("visibility_policy_version", VISIBILITY_POLICY_VERSION)
            result.setdefault("audit_only", False)

        if label_set.intersection(private_labels) or owner or low_id.startswith((
            "habit_", "route_exp_", "task_pattern_", "route_reliability_",
            "trust_pattern_", "reflection_", "route_pref_", "route_preference_",
            "plan_agent_", "plan_snapshot_agent_",
        )):
            ensure("agent_private", "coordination packet audit private object; prompt-visible only for owner/context entitlement")
            if owner:
                result.setdefault("owner_agent_id", owner)
            if "PlanSnapshot" in label_set or low_id.startswith(("plan_agent_", "plan_snapshot_agent_")):
                result.setdefault("private_by_owner", True)
            return result

        if label_set.intersection(message_labels) or low_id.startswith("dm_"):
            ensure("participant_private", "coordination DirectMessage visible only to participants")
            if participant_ids:
                result.setdefault("participant_ids", participant_ids)
                result.setdefault("participants", participant_ids)
                result.setdefault("allowed_agent_ids", participant_ids)
            return result

        if label_set.intersection(coordination_labels) or low_id.startswith(("task_", "resp_", "obl_", "coord_")):
            ensure("coordination_visible", "coordination request shared shell metadata")
            if participant_ids:
                result.setdefault("allowed_agent_ids", participant_ids)
            return result

        if label_set.intersection(world_labels) or low_id.startswith("agent_"):
            ensure("world", "public/world object available to coordination prompt")
            return result

        ensure("world", "packet-local public metadata inferred for coordination prompt")
        return result

    def _coordination_visibility_props_for_edge(self, edge_id: str, edge_type: str, source: str, target: str, props: dict[str, Any]) -> dict[str, Any]:
        result = dict(props or {})
        if result.get("visibility_scope") and result.get("visibility_reason"):
            result.setdefault("visibility_policy_version", VISIBILITY_POLICY_VERSION)
            result.setdefault("audit_only", False)
            return result
        etype = str(edge_type or "")
        private_edge_types = {
            "AWARE_OF", "BELIEVES", "DOUBTS", "TRUSTS", "PREFERS_ROUTE",
            "HAS_HABIT", "USES_PRIVATE_PATTERN", "REFLECTS_ON_PRIVATE",
            "UPDATES_TRUST", "AFFECTS_BELIEF",
        }
        coordination_edge_types = {
            "RESPONSIBLE_FOR", "BACKUP_FOR", "FALLBACK_FOR", "PARENT_OF", "PARTNER_OF", "BENEFITS", "ASSIGNED_TO",
            "REQUESTED_BY", "REASSIGNS", "DELEGATED_TO", "REFERENCES_TASK",
            "HAS_COMMITMENT", "COMMITS_TO", "REFERENCES_MESSAGE",
            "DERIVED_FROM_COORDINATION", "FORWARDED_TO", "VISIBLE_TO",
            "RESULTS_IN", "INITIATES", "RELATED_TO", "DECIDES_COORDINATION",
            "SELECTS_FOR_TASK", "EMITS_MESSAGE",
        }
        participants = []
        for key in (
            "participant_ids", "participants", "allowed_agent_ids",
            "sender_agent_id", "recipient_agent_id", "source_agent_id",
            "target_agent_id", "requester_id", "target_id",
        ):
            value = result.get(key)
            if isinstance(value, (list, tuple, set)):
                participants.extend(str(v) for v in value if v)
            elif value:
                participants.append(str(value))
        for endpoint in (source, target):
            if str(endpoint).startswith("agent_"):
                participants.append(str(endpoint))
        participant_ids = sorted(dict.fromkeys(p for p in participants if p.startswith("agent_")))

        def ensure(scope: str, reason: str) -> None:
            result.setdefault("visibility_scope", scope)
            result.setdefault("visibility_reason", reason)
            result.setdefault("visibility_policy_version", VISIBILITY_POLICY_VERSION)
            result.setdefault("audit_only", False)

        if etype in private_edge_types:
            ensure("agent_private", "private relationship retained for audit but filtered from other-agent prompt views")
            owner = str(result.get("owner_agent_id") or result.get("agent_id") or "")
            if owner:
                result.setdefault("owner_agent_id", owner)
            return result
        if str(source).startswith("dm_") or str(target).startswith("dm_") or "MESSAGE" in etype:
            ensure("participant_private", "coordination message edge visible only to participants")
            if participant_ids:
                result.setdefault("participant_ids", participant_ids)
                result.setdefault("participants", participant_ids)
                result.setdefault("allowed_agent_ids", participant_ids)
            return result
        if etype in coordination_edge_types or str(source).startswith(("task_", "resp_", "obl_", "coord_")) or str(target).startswith(("task_", "resp_", "obl_", "coord_")):
            ensure("coordination_visible", "coordination request shared relationship metadata")
            if participant_ids:
                result.setdefault("allowed_agent_ids", participant_ids)
            return result
        ensure("world", "public/world relationship available to coordination prompt")
        return result

    def _node_to_packet_record(self, node_id: str) -> dict[str, Any] | None:
        node = self.graph.nodes.get(node_id)
        if node is None:
            return None
        labels = list(node.labels)
        props = self._coordination_visibility_props_for_node(node.id, set(labels), dict(node.properties or {}))
        return {
            "node_id": node.id,
            "id": node.id,
            "labels": labels,
            "properties": props,
        }

    def _edge_to_packet_record(self, edge_id: str) -> dict[str, Any] | None:
        edge = self.graph.edges.get(edge_id)
        if edge is None:
            return None
        props = self._coordination_visibility_props_for_edge(edge.id, edge.type, edge.source, edge.target, dict(edge.properties or {}))
        return {
            "edge_id": edge.id,
            "id": edge.id,
            "source": edge.source,
            "target": edge.target,
            "type": edge.type,
            "properties": props,
        }

    def _agent_display_name(self, agent_id: str) -> str:
        agent = self.agents.get(agent_id)
        return str(getattr(agent, "name", "") or agent_id)

    def _edge_ids_between(self, source_id: str, target_id: str, edge_types: set[str] | list[str] | tuple[str, ...]) -> list[str]:
        """Return graph edge ids connecting two visible nodes by one of the requested typed relations."""
        types = {str(t) for t in edge_types}
        source_id = str(source_id or "")
        target_id = str(target_id or "")
        if not source_id or not target_id:
            return []
        matches: list[str] = []
        for eid in list(self.graph.outgoing.get(source_id, set())) + list(self.graph.incoming.get(source_id, set())):
            edge = self.graph.edges.get(eid)
            if edge is None or str(edge.type) not in types:
                continue
            if {str(edge.source), str(edge.target)} == {source_id, target_id}:
                matches.append(edge.id)
        return sorted(dict.fromkeys(matches))

    def _edge_ids_to_target(self, source_id: str, target_id: str, edge_types: set[str] | list[str] | tuple[str, ...]) -> list[str]:
        types = {str(t) for t in edge_types}
        source_id = str(source_id or "")
        target_id = str(target_id or "")
        matches: list[str] = []
        for eid in list(self.graph.outgoing.get(source_id, set())):
            edge = self.graph.edges.get(eid)
            if edge is not None and str(edge.type) in types and str(edge.target) == target_id:
                matches.append(edge.id)
        return sorted(dict.fromkeys(matches))

    def _relation_reason_fact(
        self,
        *,
        reason_text: str,
        fact_type: str,
        edge_type: str,
        source_id: str,
        target_id: str,
        visible_to_agent: str,
        evidence_edge_ids: list[str] | None = None,
        evidence_node_ids: list[str] | None = None,
        graph_provenance: str = "coordination_visible_subgraph",
    ) -> dict[str, Any]:
        nodes = [str(n) for n in (evidence_node_ids or [source_id, target_id]) if str(n or "")]
        return {
            "reason_text": reason_text,
            "reason_origin": "graph_visible_evidence",
            "fact_type": fact_type,
            "edge_type": edge_type,
            "source_id": str(source_id or ""),
            "target_id": str(target_id or ""),
            "evidence_edge_ids": [str(e) for e in (evidence_edge_ids or []) if str(e or "")],
            "evidence_node_ids": sorted(dict.fromkeys(nodes)),
            "graph_provenance": graph_provenance,
            "used_for_prompt": True,
            "visible_to_agent": visible_to_agent,
            "audit_only": False,
        }

    def _coordination_candidate_reason_facts(
        self,
        *,
        requester_agent_id: str,
        candidate_agent_id: str,
        beneficiary_id: str,
        responsibility_id: str,
        task_id: str,
        deadline: str,
        meta: dict[str, Any],
        fallback_candidate_ids: set[str],
    ) -> list[dict[str, Any]]:
        """Build structured, prompt-visible, pre-decision graph reason facts for a candidate."""
        facts: list[dict[str, Any]] = []
        candidate_name = self._agent_display_name(candidate_agent_id)
        requester_name = self._agent_display_name(requester_agent_id)
        beneficiary_name = self._agent_display_name(beneficiary_id) if beneficiary_id else "the beneficiary"

        if beneficiary_id:
            parent_edges = self._edge_ids_to_target(candidate_agent_id, beneficiary_id, {"PARENT_OF"}) or self._edge_ids_between(candidate_agent_id, beneficiary_id, {"PARENT_OF"})
            if parent_edges:
                facts.append(self._relation_reason_fact(
                    reason_text=f"{candidate_name} is {beneficiary_name}'s parent.",
                    fact_type="relationship",
                    edge_type="PARENT_OF",
                    source_id=candidate_agent_id,
                    target_id=beneficiary_id,
                    visible_to_agent=requester_agent_id,
                    evidence_edge_ids=parent_edges,
                    evidence_node_ids=[candidate_agent_id, beneficiary_id],
                ))

        partner_edges = self._edge_ids_between(requester_agent_id, candidate_agent_id, {"PARTNER_OF"})
        if partner_edges:
            facts.append(self._relation_reason_fact(
                reason_text=f"{requester_name} and {candidate_name} are partners.",
                fact_type="relationship",
                edge_type="PARTNER_OF",
                source_id=requester_agent_id,
                target_id=candidate_agent_id,
                visible_to_agent=requester_agent_id,
                evidence_edge_ids=partner_edges,
                evidence_node_ids=[requester_agent_id, candidate_agent_id],
            ))

        relation_edge_type = "FALLBACK_FOR" if candidate_agent_id in fallback_candidate_ids else "BACKUP_FOR"
        backup_edges = []
        if responsibility_id:
            backup_edges = self._edge_ids_to_target(candidate_agent_id, responsibility_id, {relation_edge_type}) or self._edge_ids_to_target(candidate_agent_id, responsibility_id, {"BACKUP_FOR", "FALLBACK_FOR"})
        if backup_edges or responsibility_id:
            actual_edge_type = relation_edge_type
            if backup_edges:
                edge = self.graph.edges.get(backup_edges[0])
                if edge is not None:
                    actual_edge_type = str(edge.type or relation_edge_type)
            if candidate_agent_id in fallback_candidate_ids:
                text = f"{candidate_name} is retained as fallback candidate for {responsibility_id or task_id}."
                fact_type = "fallback_responsibility"
            else:
                text = f"{candidate_name} is a backup candidate for {responsibility_id or task_id}."
                fact_type = "responsibility"
            facts.append(self._relation_reason_fact(
                reason_text=text,
                fact_type=fact_type,
                edge_type=actual_edge_type,
                source_id=candidate_agent_id,
                target_id=responsibility_id or task_id,
                visible_to_agent=requester_agent_id,
                evidence_edge_ids=backup_edges,
                evidence_node_ids=[candidate_agent_id, responsibility_id or task_id],
                graph_provenance="visible_responsibility_relation" if backup_edges else "candidate_generator_responsibility_context",
            ))

        facts.append(self._relation_reason_fact(
            reason_text=f"{candidate_name} can be privately contacted by {requester_name} for this coordination request.",
            fact_type="contactability",
            edge_type="PRIVATE_CONTACT_ALLOWED",
            source_id=requester_agent_id,
            target_id=candidate_agent_id,
            visible_to_agent=requester_agent_id,
            evidence_edge_ids=self._edge_ids_between(requester_agent_id, candidate_agent_id, {"PARTNER_OF", "CONTACTABLE_BY", "VISIBLE_TO"}),
            evidence_node_ids=[requester_agent_id, candidate_agent_id],
            graph_provenance="prompt_visible_candidate_affordance",
        ))

        if str(meta.get("can_arrive_before_deadline") or "").lower() in {"true", "1", "yes"}:
            facts.append(self._relation_reason_fact(
                reason_text=f"{candidate_name} is feasible before the pickup deadline {deadline}." if deadline else f"{candidate_name} is feasible before the pickup deadline.",
                fact_type="feasibility",
                edge_type="FEASIBLE_BEFORE_DEADLINE",
                source_id=candidate_agent_id,
                target_id=task_id,
                visible_to_agent=requester_agent_id,
                evidence_edge_ids=[],
                evidence_node_ids=[candidate_agent_id, task_id],
                graph_provenance="candidate_metadata_visible_projection",
            ))

        if candidate_agent_id in fallback_candidate_ids:
            facts.append(self._relation_reason_fact(
                reason_text=f"{candidate_name} is not contacted before the requester selects a backup candidate.",
                fact_type="coordination_state",
                edge_type="NOT_CONTACTED_PRE_DECISION",
                source_id=requester_agent_id,
                target_id=candidate_agent_id,
                visible_to_agent=requester_agent_id,
                evidence_edge_ids=[],
                evidence_node_ids=[requester_agent_id, candidate_agent_id, task_id],
                graph_provenance="pre_decision_coordination_context",
            ))

        for metric_key, metric_label in (("role_match_score", "role-match score"), ("delegation_feasibility", "delegation feasibility")):
            if meta.get(metric_key) not in {None, ""}:
                facts.append(self._relation_reason_fact(
                    reason_text=f"{candidate_name} has visible {metric_label} {meta.get(metric_key)} for this handoff.",
                    fact_type="candidate_metric",
                    edge_type=metric_key.upper(),
                    source_id=candidate_agent_id,
                    target_id=task_id,
                    visible_to_agent=requester_agent_id,
                    evidence_edge_ids=[],
                    evidence_node_ids=[candidate_agent_id, task_id],
                    graph_provenance="candidate_metadata_visible_projection",
                ))
        return facts

    def _coordination_candidate_actions(
        self,
        *,
        requester_agent_id: str,
        selected_delegate_agent_id: str,
        candidate_backup_agent_ids: list[str],
        fallback_candidate_ids: list[str],
        candidate_metadata: list[dict[str, Any]] | None,
        task: TaskState | None,
        coordination_id: str,
        message_id: str,
        deadline: str,
        reason: str,
    ) -> list[dict[str, Any]]:
        meta_by_agent = {
            str(item.get("agent_id") or ""): dict(item)
            for item in (candidate_metadata or [])
            if isinstance(item, dict)
        }
        fallback_set = {str(x) for x in (fallback_candidate_ids or []) if x}
        ordered: list[str] = []
        for aid in [selected_delegate_agent_id, *list(candidate_backup_agent_ids or []), *list(fallback_candidate_ids or [])]:
            if aid and aid not in ordered and aid != requester_agent_id:
                ordered.append(aid)
        actions: list[dict[str, Any]] = []
        beneficiary = getattr(task, "beneficiary_id", "") if task is not None else ""
        task_id = getattr(task, "task_id", "") if task is not None else ""
        responsibility_id = getattr(task, "responsibility_id", "") if task is not None else ""
        primary_assigned = False
        for rank, aid in enumerate(ordered, 1):
            meta = meta_by_agent.get(aid, {})
            action_id = self._coordination_request_action_id(aid)
            selected = bool(selected_delegate_agent_id and aid == selected_delegate_agent_id)
            if aid in fallback_set:
                candidate_role = "fallback_candidate"
            elif selected or not primary_assigned:
                candidate_role = "primary_backup_candidate"
                primary_assigned = True
            else:
                candidate_role = "alternative_candidate"
            visible_reason_facts = self._coordination_candidate_reason_facts(
                requester_agent_id=requester_agent_id,
                candidate_agent_id=aid,
                beneficiary_id=beneficiary or "",
                responsibility_id=responsibility_id or "",
                task_id=task_id or "",
                deadline=deadline or "",
                meta=meta,
                fallback_candidate_ids=fallback_set,
            )
            social_trust_evidence = build_social_trust_evidence(
                graph=self.graph,
                recipient_agent_id=requester_agent_id,
                source_agent_id=aid,
                source_type="coordination_candidate",
                candidate_agent_id=aid,
                requester_agent_id=requester_agent_id,
                beneficiary_agent_id=beneficiary or "",
                responsibility_id=responsibility_id or task_id or "",
                fallback_candidate_ids=fallback_set,
                source_evidence_ids=[task_id, responsibility_id, aid],
                route_task_relevance="coordination_candidate",
                used_for_prompt=True,
                audit_only=False,
            )
            social_reason_facts = list(social_trust_evidence.get("reason_facts") or [])
            visible_reason_facts = list(visible_reason_facts) + social_reason_facts
            if selected:
                selection_status = "selected"
                rationale = "Selected backup candidate after provider validation."
            else:
                selection_status = "pre_decision_candidate"
                rationale = "Fallback candidate retained; not contacted pre-decision." if candidate_role == "fallback_candidate" else "Visible backup candidate before provider decision."
            actions.append({
                "action_id": action_id,
                "kind": ActionKind.REQUEST_BACKUP.value,
                "action_type": "send_coordination_request",
                "action_level": "grounded",
                "summary": f"Ask {self._agent_display_name(aid)} to take over {getattr(task, 'name', '') or task_id or 'the task'}",
                "recipient_id": aid,
                "target_agent_id": aid,
                "backup_agent_id": aid,
                "candidate_agent_id": aid,
                "candidate_role": candidate_role,
                "target_task_id": task_id,
                "task_id": task_id,
                "responsibility_id": responsibility_id,
                "beneficiary_id": beneficiary,
                "deadline": deadline,
                "visibility_status": "prompt_visible_candidate",
                "feasibility_status": "candidate_feasible" if float(meta.get("delegation_feasibility", 0.0) or 0.0) > 0 else "candidate_unscored_or_low_feasibility",
                "execution_affordance": "send_private_dm",
                "direct_execution_allowed": True,
                "visible_reason_facts": visible_reason_facts,
                "social_trust_evidence": social_trust_evidence,
                "relationship_to_requester": social_trust_evidence.get("relationship_to_requester", ""),
                "relationship_to_beneficiary": social_trust_evidence.get("relationship_to_beneficiary", ""),
                "relationship_trust_category": social_trust_evidence.get("relationship_trust_category", ""),
                "trust_category": social_trust_evidence.get("trust_category", ""),
                "hard_constraints": ["recipient must remain participant-private", "task/deadline/beneficiary must match the responsibility"],
                "soft_preferences": ["prefer higher visible feasibility and role fit"],
                "selected": bool(selected),
                "rank": rank,
                "selection_status": selection_status,
                "contacted": False,
                "delegation_feasibility": meta.get("delegation_feasibility", ""),
                "role_match_score": meta.get("role_match_score", ""),
                "substitution_cost": meta.get("substitution_cost", ""),
                "available": meta.get("available", ""),
                "can_arrive_before_deadline": meta.get("can_arrive_before_deadline", ""),
                "travel_minutes_to_task": meta.get("travel_minutes_to_task", ""),
                "route_ids_to_task": list(meta.get("route_ids_to_task") or []),
                "parameters": {
                    "requester_agent_id": requester_agent_id,
                    "target_agent_id": aid,
                    "backup_agent_id": aid,
                    "task_id": task_id,
                    "coordination_id": coordination_id,
                    "message_id": message_id,
                    "deadline": deadline,
                    "reason": reason,
                },
                "rationale": rationale,
            })
        if task is not None:
            actions.append({
                "action_id": "defer_or_recover_later",
                "kind": ActionKind.REVISE_PLAN.value,
                "action_type": "defer_or_recover_later",
                "action_level": "grounded",
                "summary": "Defer or recover later if no visible backup candidate validates.",
                "allowed": True,
                "selected": False,
                "selection_status": "pre_decision_candidate",
                "candidate_role": "alternative_candidate",
                "execution_affordance": "defer_action",
                "direct_execution_allowed": True,
                "parameters": {
                    "task_id": task_id,
                    "reason": "coordination_deferred_or_recovery_later",
                    "preserve_original_deadline_failure": True,
                },
            })
            actions.append({
                "action_id": "propose_alternative_plan",
                "kind": ActionKind.REVISE_PLAN.value,
                "action_type": "propose_alternative_plan",
                "action_level": "open_but_grounded",
                "summary": "Propose a bounded alternative plan; engine must ground and validate it before execution.",
                "allowed": True,
                "selected": False,
                "selection_status": "pre_decision_candidate",
                "candidate_role": "proposal_candidate",
                "requires_proposal": True,
                "direct_execution_allowed": False,
                "execution_affordance": "proposal_to_packet_loop_only",
                "parameters": {"task_id": task_id, "coordination_id": coordination_id},
            })
        return actions

    def _collect_coordination_packet_records(
        self,
        *,
        requester_agent_id: str,
        selected_delegate_agent_id: str,
        fallback_candidate_ids: list[str],
        candidate_backup_agent_ids: list[str] | None = None,
        task: TaskState | None = None,
        coordination_id: str,
        message_id: str,
        beneficiary_id: str,
        delegated_task_id: str,
        extra_node_ids: list[str] | None = None,
        extra_edge_ids: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        node_ids: set[str] = set()
        edge_ids: set[str] = set()
        candidate_agents = [requester_agent_id, selected_delegate_agent_id, *list(candidate_backup_agent_ids or []), *list(fallback_candidate_ids or [])]
        for nid in [*candidate_agents, beneficiary_id, coordination_id, message_id, delegated_task_id, *(extra_node_ids or [])]:
            if nid:
                node_ids.add(str(nid))
        if task is not None and getattr(task, "task_id", ""):
            node_ids.add(str(task.task_id))
            for attr in ("source_task_id", "replacement_task_id", "delegated_task_id", "responsibility_id", "facility_id", "destination_place", "origin_place"):
                value = getattr(task, attr, "")
                if value:
                    node_ids.add(str(value))
        for eid in extra_edge_ids or []:
            if eid:
                edge_ids.add(str(eid))

        # Add nodes directly linked to the request/coordination/task and their
        # relevant coordination-visible shell edges. This is generic: it keys on
        # coordination/task/message metadata, not on Mei/Jun names.
        task_ids = {str(getattr(task, "task_id", "") or ""), str(delegated_task_id or "")}
        task_ids.discard("")
        coord_ids = {str(coordination_id or "")}
        coord_ids.discard("")
        msg_ids = {str(message_id or "")}
        msg_ids.discard("")
        allowed_props = {
            "coordination_id": coord_ids,
            "message_id": msg_ids,
            "task_id": task_ids,
            "source_task_id": task_ids,
            "delegated_task_id": task_ids,
            "replacement_task_id": task_ids,
        }
        for node in self.graph.nodes.values():
            props = dict(node.properties or {})
            include = node.id in node_ids
            if not include:
                for key, values in allowed_props.items():
                    if values and str(props.get(key) or "") in values:
                        include = True
                        break
            # Bring a compact sample of candidate-agent private cognition into
            # the offline audit selection; visibility projection will filter
            # other-agent private objects before the prompt/publication view.
            if not include:
                labels = set(node.labels or [])
                owner = str(props.get("owner_agent_id") or props.get("agent_id") or "")
                scope = str(props.get("visibility_scope") or props.get("scope") or "")
                private_label = bool(labels.intersection({
                    "Habit", "RouteExperience", "TaskPattern", "RoutePreference",
                    "RouteReliabilityBelief", "TrustPattern", "Reflection", "PlanSnapshot",
                    "BeliefState", "PrivatePlan", "PersonalPreference",
                }))
                if owner and owner in set(candidate_agents) and (private_label or scope in {"agent_private", "belief", "private", "owner_private"}):
                    include = True
            if include:
                node_ids.add(node.id)

        relevant_edge_types = {
            "RESPONSIBLE_FOR", "BACKUP_FOR", "FALLBACK_FOR", "PARENT_OF", "PARTNER_OF", "BENEFITS", "ASSIGNED_TO", "REQUESTED_BY",
            "REASSIGNS", "DELEGATED_TO", "REFERENCES_TASK", "HAS_COMMITMENT", "COMMITS_TO",
            "REFERENCES_MESSAGE", "DERIVED_FROM_COORDINATION", "FORWARDED_TO", "VISIBLE_TO",
            "RESULTS_IN", "INITIATES", "RELATED_TO",
        }
        anchors = set(node_ids)
        for anchor in list(anchors):
            for eid in list(self.graph.outgoing.get(anchor, set())) + list(self.graph.incoming.get(anchor, set())):
                edge = self.graph.edges.get(eid)
                if edge is None:
                    continue
                props = dict(edge.properties or {})
                if edge.type in relevant_edge_types or str(props.get("coordination_id") or "") in coord_ids or str(props.get("task_id") or "") in task_ids:
                    edge_ids.add(edge.id)
                    node_ids.add(edge.source)
                    node_ids.add(edge.target)
        for edge in self.graph.edges.values():
            props = dict(edge.properties or {})
            include = False
            if edge.source in node_ids and edge.target in node_ids:
                include = True
            if not include and (str(props.get("coordination_id") or "") in coord_ids or str(props.get("task_id") or "") in task_ids):
                include = True
            if include:
                edge_ids.add(edge.id)
                node_ids.add(edge.source)
                node_ids.add(edge.target)

        node_records = [rec for nid in sorted(node_ids) if (rec := self._node_to_packet_record(nid)) is not None]
        edge_records = [rec for eid in sorted(edge_ids) if (rec := self._edge_to_packet_record(eid)) is not None]
        return node_records, edge_records

    def _coordination_top_facts(self, nodes: list[dict[str, Any]], max_facts: int = 18) -> list[dict[str, Any]]:
        facts: list[dict[str, Any]] = []
        for node in nodes:
            props = dict(node.get("properties") or {})
            labels = list(node.get("labels") or [])
            nid = str(node.get("node_id") or node.get("id") or "")
            if not nid:
                continue
            facts.append({
                "id": nid,
                "node_id": nid,
                "labels": labels,
                "primary_label": labels[0] if labels else "",
                "summary": str(props.get("name") or props.get("summary") or props.get("text") or nid)[:240],
                "salient_properties": {
                    k: props.get(k)
                    for k in [
                        "agent_id", "owner_agent_id", "visibility_scope", "task_id", "task_type",
                        "status", "coordination_id", "message_id", "sender_agent_id",
                        "recipient_agent_id", "beneficiary_id", "assigned_agent_id",
                        "assigned_to", "requester_id", "target_agent_id", "delegate_agent_id",
                        "deadline", "latest_finish", "destination_place",
                    ]
                    if props.get(k) not in (None, "", [])
                },
            })
            if len(facts) >= max_facts:
                break
        return facts

    def _coordination_request_packet_id(self, coordination_id: str) -> str:
        if not coordination_id:
            return ""
        for row in reversed(getattr(self, "coordination_trace", []) or []):
            if str(row.get("coordination_id") or "") != str(coordination_id):
                continue
            pid = str(row.get("packet_id") or row.get("coordination_decision_packet_id") or row.get("related_request_packet_id") or "")
            if pid:
                return pid
        return ""

    def _backfill_coordination_packet_links(
        self,
        *,
        coordination_id: str,
        message_id: str,
        decision_id: str,
        packet_id: str,
        requester_agent_id: str,
        selected_delegate_agent_id: str,
        beneficiary_id: str,
        task_id: str,
    ) -> None:
        if not packet_id:
            return
        for row in getattr(self, "coordination_trace", []) or []:
            if str(row.get("coordination_id") or "") != str(coordination_id):
                continue
            row.setdefault("requester_id", requester_agent_id)
            row.setdefault("target_id", selected_delegate_agent_id)
            row.setdefault("beneficiary_id", beneficiary_id)
            row.setdefault("source_agent_id", requester_agent_id)
            row.setdefault("target_agent_id", selected_delegate_agent_id)
            row.setdefault("communication_id", row.get("message_id") or message_id)
            row.setdefault("task_id", task_id)
            row["coordination_decision_packet_id"] = packet_id
            row["related_request_packet_id"] = packet_id
            # The coordination request packet is the canonical packet for
            # the handoff episode, so all rows on the episode carry packet_id;
            # response/handoff rows also keep related_request_packet_id for
            # consumers that distinguish request-vs-response packet roles.
            row["packet_id"] = row.get("packet_id") or packet_id
            if str(row.get("trigger_type") or "") == "coordination_request" and decision_id and not row.get("decision_id"):
                row["decision_id"] = decision_id
        for row in getattr(self, "communication_trace", []) or []:
            if message_id and str(row.get("message_id") or "") != str(message_id):
                continue
            if coordination_id and str(row.get("related_coordination_id") or row.get("coordination_id") or "") not in {"", str(coordination_id)}:
                continue
            row["packet_id"] = row.get("packet_id") or packet_id
            row["related_packet_id"] = row.get("related_packet_id") or packet_id
            row["related_decision_id"] = row.get("related_decision_id") or decision_id
            row["decision_id"] = row.get("decision_id") or decision_id
            row["related_coordination_id"] = row.get("related_coordination_id") or coordination_id
            row["coordination_id"] = row.get("coordination_id") or coordination_id
            row["related_task_id"] = row.get("related_task_id") or task_id
            row["task_id"] = row.get("task_id") or task_id
        if message_id and message_id in self.graph.nodes:
            self.graph.nodes[message_id].properties.update({
                "packet_id": packet_id,
                "decision_id": decision_id,
                "coordination_id": coordination_id,
                "task_id": task_id,
            })
        if coordination_id and coordination_id in self.graph.nodes:
            self.graph.nodes[coordination_id].properties.update({
                "packet_id": packet_id,
                "decision_id": decision_id,
                "request_decision_packet_id": packet_id,
            })

    def materialize_coordination_decision_packet(
        self,
        *,
        requester_agent_id: str,
        selected_delegate_agent_id: str,
        fallback_candidate_ids: list[str] | None = None,
        candidate_backup_agent_ids: list[str] | None = None,
        candidate_metadata: list[dict[str, Any]] | None = None,
        source_task_id: str = "",
        task: TaskState | None = None,
        beneficiary_id: str = "",
        coordination_id: str = "",
        message_id: str = "",
        decision_id: str = "",
        decision_origin: str = "engine_synthetic",
        coordination_type: str = "coordination_request",
        reason: str = "coordination requested",
        delegated_task_id: str = "",
        deadline: str = "",
        current_time: str = "",
        extra_node_ids: list[str] | None = None,
        extra_edge_ids: list[str] | None = None,
        write_traces: bool = True,
        llm_raw_output: str = "",
        parsed_output: dict[str, Any] | None = None,
        validation_result: dict[str, Any] | None = None,
        message_intent: str = "",
        message_body: str = "",
        llm_provider: str = "",
        llm_model: str = "",
        llm_mode: str = "",
        llm_call_type: str = "coordination_decision",
        packet_id: str = "",
        pre_execution_materialization: bool = False,
    ) -> dict[str, Any]:
        """Materialize a generic coordination_request DecisionPacket.

        This is intentionally generic over requester/delegate IDs. It writes a
        standard DecisionPacket JSON artifact, projects prompt-visible evidence
        through the same visibility policy as LLM packets, and backfills trace
        rows so coordination/communication/handoff audits all point at the same
        packet_id.
        """
        origin = self._normalize_decision_origin(decision_origin)
        requester_agent_id = resolve_agent_id(requester_agent_id, self.agents) if requester_agent_id in self.agents else str(requester_agent_id)
        selected_delegate_agent_id = resolve_agent_id(selected_delegate_agent_id, self.agents) if selected_delegate_agent_id in self.agents else str(selected_delegate_agent_id)
        fallback_candidate_ids = [str(x) for x in (fallback_candidate_ids or []) if x and str(x) != selected_delegate_agent_id]
        task = task or self._find_task(source_task_id)
        source_task_id = source_task_id or (getattr(task, "task_id", "") if task is not None else "")
        beneficiary_id = beneficiary_id or (getattr(task, "beneficiary_id", "") if task is not None else "")
        if not deadline and task is not None:
            deadline = getattr(task, "pickup_deadline", "") or getattr(task, "latest_finish", "") or ""
        current_time = current_time or self.world.current_time_iso()
        coordination_id = coordination_id or short_id("coord")
        decision_id = decision_id or f"decision_{coordination_id}_request_{selected_delegate_agent_id}"
        candidate_backup_agent_ids = [str(x) for x in (candidate_backup_agent_ids or []) if x]
        if not candidate_backup_agent_ids and candidate_metadata:
            candidate_backup_agent_ids = [str(item.get("agent_id") or "") for item in candidate_metadata if isinstance(item, dict) and item.get("agent_id")]
        if not candidate_backup_agent_ids:
            candidate_backup_agent_ids = [selected_delegate_agent_id, *fallback_candidate_ids]
        if selected_delegate_agent_id and selected_delegate_agent_id not in candidate_backup_agent_ids:
            candidate_backup_agent_ids.insert(0, selected_delegate_agent_id)
        for fid in fallback_candidate_ids:
            if fid and fid not in candidate_backup_agent_ids:
                candidate_backup_agent_ids.append(fid)

        action_selected_delegate_agent_id = "" if pre_execution_materialization else selected_delegate_agent_id
        candidate_actions = self._coordination_candidate_actions(
            requester_agent_id=requester_agent_id,
            selected_delegate_agent_id=action_selected_delegate_agent_id,
            candidate_backup_agent_ids=candidate_backup_agent_ids,
            fallback_candidate_ids=fallback_candidate_ids,
            candidate_metadata=candidate_metadata,
            task=task,
            coordination_id=coordination_id,
            message_id=message_id,
            deadline=deadline,
            reason=reason,
        )
        selected_action = str((parsed_output or {}).get("selected_action") or "") if pre_execution_materialization else self._coordination_request_action_id(selected_delegate_agent_id)
        if parsed_output and str(parsed_output.get("selected_action") or ""):
            selected_action = str(parsed_output.get("selected_action") or "")
        selected_action_record = next((a for a in candidate_actions if a.get("action_id") == selected_action), {} if pre_execution_materialization else (candidate_actions[0] if candidate_actions else {}))
        output_contract = coordination_request_output_contract(candidate_actions)
        available_affordances = default_coordination_affordances(
            valid_recipients=[str(a.get("target_agent_id") or (a.get("parameters") or {}).get("backup_agent_id") or "") for a in candidate_actions if str(a.get("action_id") or "").startswith("request_backup_")],
            valid_tasks=[source_task_id] if source_task_id else [],
        )
        parsed_output = dict(parsed_output or {})
        validation_result = dict(validation_result or {})
        if parsed_output:
            message_intent = message_intent or str(parsed_output.get("message_intent") or "")
            message_body = message_body or str(parsed_output.get("message_body") or "")

        node_records, edge_records = self._collect_coordination_packet_records(
            requester_agent_id=requester_agent_id,
            selected_delegate_agent_id=selected_delegate_agent_id,
            fallback_candidate_ids=fallback_candidate_ids,
            task=task,
            coordination_id=coordination_id,
            message_id=message_id,
            beneficiary_id=beneficiary_id,
            delegated_task_id=delegated_task_id,
            candidate_backup_agent_ids=candidate_backup_agent_ids,
            extra_node_ids=extra_node_ids,
            extra_edge_ids=extra_edge_ids,
        )
        context_extra = {
            "coordination_ids": [coordination_id],
            "visible_agent_ids": [aid for aid in candidate_backup_agent_ids if aid],
            "backup_candidate_ids": candidate_backup_agent_ids,
            "fallback_candidate_ids": fallback_candidate_ids,
            "visible_message_ids": [message_id] if message_id else [],
            "beneficiary_ids": [beneficiary_id] if beneficiary_id else [],
            "current_task_ids": [x for x in [source_task_id, delegated_task_id] if x],
        }
        ctx = make_visibility_context_from_task(self.graph, requester_agent_id, task, context_extra)
        visible_records, filtered = sanitize_records_for_agent({"nodes": node_records, "edges": edge_records}, requester_agent_id, ctx)
        prompt_node_ids = [node_id_from_any(n) for n in visible_records.get("nodes", []) if node_id_from_any(n)]
        prompt_edge_ids = [edge_id_from_any(e) for e in visible_records.get("edges", []) if edge_id_from_any(e)]
        filtered_node_rows = [{"kind": "node", "node_id": str(item.get("node_id") or ""), "reason": str(item.get("reason") or "filtered_from_prompt")} for item in filtered.get("nodes", [])]
        filtered_edge_rows = [
            {
                "kind": "edge",
                "edge_id": str(item.get("edge_id") or ""),
                "source": str(item.get("source") or ""),
                "target": str(item.get("target") or ""),
                "reason": str(item.get("reason") or "filtered_from_prompt"),
            }
            for item in filtered.get("edges", [])
        ]
        filtered_reasons = [*filtered_node_rows, *filtered_edge_rows]
        ranked_nodes = list(node_records)
        ranked_edges = list(edge_records)
        top_facts = self._coordination_top_facts(list(visible_records.get("nodes", [])))
        packet_id = packet_id or short_id("packet")
        agent = self.agents.get(requester_agent_id)
        agent_role_summary = ""
        if agent is not None:
            agent_role_summary = f"{getattr(agent, 'name', requester_agent_id)} ({getattr(agent, 'archetype', '')}) requesting private handoff"
        if pre_execution_materialization:
            current_problem = (
                f"{requester_agent_id} needs a visible backup/fallback candidate to take over "
                f"{getattr(task, 'name', source_task_id) if task is not None else source_task_id} before {deadline}."
            )
        else:
            current_problem = (
                f"{requester_agent_id} needs {selected_delegate_agent_id} to take over "
                f"{getattr(task, 'name', source_task_id) if task is not None else source_task_id} before {deadline}."
            )
        hard_constraints = [
            "Only coordination participants may see the private DirectMessage.",
            "Do not expose other-agent private PlanSnapshot/Habit/Reflection objects in prompt-visible exports.",
            "The selected backup must be reachable before the pickup/deadline window.",
        ]
        soft_preferences = [
            "Prefer the highest-feasibility backup candidate.",
            "Retain fallback candidates for audit and future escalation.",
        ]
        visibility_manifest = {
            "visibility_policy_version": VISIBILITY_POLICY_VERSION,
            "view_type": "prompt_visible",
            "audit_view_type": "audit",
            "source_view": "coordination_request_decision_packet",
            "agent_id": requester_agent_id,
            "packet_id": packet_id,
            "decision_id": decision_id,
            "decision_type": DecisionType.COORDINATION_REQUEST.value,
            "decision_origin": origin,
            "coordination_id": coordination_id,
            "message_id": message_id,
            "selected_backup_agent_id": "" if pre_execution_materialization else selected_delegate_agent_id,
            "fallback_candidate_ids": fallback_candidate_ids,
            "candidate_backup_agent_ids": candidate_backup_agent_ids,
            "prompt_visible_node_count": len(prompt_node_ids),
            "prompt_visible_edge_count": len(prompt_edge_ids),
            "filtered_from_prompt_node_count": len(filtered_node_rows),
            "filtered_from_prompt_edge_count": len(filtered_edge_rows),
            "strict_graph_semantic_contract": True,
            "llm_mediated": origin in {"llm_generated", "llm_mediated", "mock_llm_for_test", "llm_mediated_mock"},
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "llm_mode": llm_mode,
            "validation_result": validation_result,
        }
        llm_prompt_packet = {
            "prompt_view_type": "llm_prompt_packet",
            "visibility_policy_version": VISIBILITY_POLICY_VERSION,
            "agent_id": requester_agent_id,
            "decision_id": decision_id,
            "packet_id": packet_id,
            "decision_type": DecisionType.COORDINATION_REQUEST.value,
            "decision_origin": origin,
            "llm_generated": origin in {"llm_generated", "llm_mediated"},
            "llm_mediated_mock": origin in {"mock_llm_for_test", "llm_mediated_mock"},
            "engine_synthetic": origin == "engine_synthetic",
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "llm_mode": llm_mode,
            "current_problem": current_problem,
            "current_task": {
                "task_id": source_task_id,
                "task_name": getattr(task, "name", "") if task is not None else "",
                "task_type": getattr(task, "task_type", "") if task is not None else "",
                "beneficiary_id": beneficiary_id,
                "deadline": deadline,
            },
            "coordination_context": {
                "coordination_id": coordination_id,
                "message_id": message_id,
                "requester_agent_id": requester_agent_id,
                "selected_backup_agent_id": "" if pre_execution_materialization else selected_delegate_agent_id,
                "fallback_candidate_ids": fallback_candidate_ids,
            },
            "candidate_actions": candidate_actions,
            "available_affordances": available_affordances,
            "output_contract": output_contract,
            "decision_origin_expected": origin,
            "selected_action": selected_action,
            "message_intent": message_intent,
            "prompt_visible_node_ids": prompt_node_ids,
            "prompt_visible_edge_ids": prompt_edge_ids,
            "visible_evidence_facts": top_facts,
        }
        packet = DecisionPacket(
            agent_id=requester_agent_id,
            decision_type=DecisionType.COORDINATION_REQUEST,
            trigger=coordination_type,
            current_problem=current_problem,
            current_time=current_time,
            agent_role_summary=agent_role_summary,
            active_subgraph_types=["coordination_request", "task", "candidate_backup", "private_handoff"],
            top_facts=top_facts,
            hard_constraints=hard_constraints,
            soft_preferences=soft_preferences,
            candidate_actions=candidate_actions,
            decision_id=decision_id,
            decision_origin=origin,
            selected_action=selected_action,
            selected_backup_agent_id="" if pre_execution_materialization else selected_delegate_agent_id,
            fallback_candidate_ids=fallback_candidate_ids,
            beneficiary_id=beneficiary_id,
            coordination_id=coordination_id,
            message_id=message_id,
            source_task_id=source_task_id,
            delegated_task_id=delegated_task_id,
            candidate_backup_agent_ids=candidate_backup_agent_ids,
            coordination_type=coordination_type,
            available_affordances=available_affordances,
            output_contract=output_contract,
            decision_type_registry_entry=self.decision_type_registry.get(DecisionType.COORDINATION_REQUEST).to_dict(),
            decision_origin_expected=origin,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_mode=llm_mode,
            llm_call_type=llm_call_type,
            llm_raw_output=llm_raw_output,
            parsed_output=parsed_output,
            validation_result=validation_result,
            writeback_ids=[x for x in [coordination_id, message_id, source_task_id, delegated_task_id] if x],
            execution_action=dict(selected_action_record or {}),
            current_place=getattr(agent, "current_place", "") if agent is not None else "",
            task_id=source_task_id,
            task_name=getattr(task, "name", "") if task is not None else "",
            task_type=getattr(task, "task_type", "") if task is not None else "",
            earliest_start=getattr(task, "earliest_start", "") if task is not None else "",
            latest_finish=getattr(task, "latest_finish", "") if task is not None else deadline,
            pickup_start=getattr(task, "pickup_start", "") if task is not None else "",
            pickup_deadline=getattr(task, "pickup_deadline", "") if task is not None else deadline,
            target_facility=getattr(task, "facility_id", "") if task is not None else "",
            related_coordination_ids=[coordination_id] if coordination_id else [],
            related_claim_ids=list(getattr(task, "evidence_claim_ids", []) or []),
            packet_id=packet_id,
            selected_node_ids=prompt_node_ids,
            selected_edge_ids=prompt_edge_ids,
            ranked_node_ids=[node_id_from_any(n) for n in ranked_nodes if node_id_from_any(n)],
            ranked_edge_ids=[edge_id_from_any(e) for e in ranked_edges if edge_id_from_any(e)],
            evidence_node_ids=prompt_node_ids,
            evidence_edge_ids=prompt_edge_ids,
            evidence_facts=top_facts,
            full_evidence_node_ids=[node_id_from_any(n) for n in ranked_nodes if node_id_from_any(n)],
            full_evidence_edge_ids=[edge_id_from_any(e) for e in ranked_edges if edge_id_from_any(e)],
            ranked_nodes=ranked_nodes,
            ranked_edges=ranked_edges,
            subgraph_summaries=[{
                "subgraph_type": "coordination_request",
                "coordination_id": coordination_id,
                "message_id": message_id,
                "source_task_id": source_task_id,
                "selected_backup_agent_id": "" if pre_execution_materialization else selected_delegate_agent_id,
                "fallback_candidate_ids": fallback_candidate_ids,
                "prompt_visible_node_count": len(prompt_node_ids),
                "prompt_visible_edge_count": len(prompt_edge_ids),
                "audit_full_node_count": len(ranked_nodes),
                "audit_full_edge_count": len(ranked_edges),
            }],
            prompt_visible_node_ids=prompt_node_ids,
            prompt_visible_edge_ids=prompt_edge_ids,
            audit_full_node_ids=[node_id_from_any(n) for n in ranked_nodes if node_id_from_any(n)],
            audit_full_edge_ids=[edge_id_from_any(e) for e in ranked_edges if edge_id_from_any(e)],
            filtered_from_prompt_node_ids=[row["node_id"] for row in filtered_node_rows if row.get("node_id")],
            filtered_from_prompt_edge_ids=[row["edge_id"] for row in filtered_edge_rows if row.get("edge_id")],
            filtered_from_prompt_reasons=filtered_reasons,
            visibility_projection_manifest=visibility_manifest,
            llm_prompt_packet=llm_prompt_packet,
        )
        packet_dict = packet.to_dict()
        decision_packets_dir = ensure_dir(self.output_dir / "decision_packets")
        dump_json(decision_packets_dir / f"{packet_id}.json", packet_dict)
        if agent is not None:
            agent.last_decision_packet = packet_dict
        if decision_id:
            if decision_id not in self.graph.nodes:
                try:
                    episode_stub = DecisionEpisode(
                        decision_id=decision_id,
                        agent_id=requester_agent_id,
                        day=self.world.current_day_index,
                        round=self.world.current_round,
                        decision_type=DecisionType.COORDINATION_REQUEST.value,
                        packet_id=packet_id,
                        selected_action=selected_action,
                        candidate_actions=candidate_actions,
                        decision_origin=origin,
                        llm_provider=llm_provider,
                        llm_model=llm_model,
                        llm_mode=llm_mode,
                        llm_call_type=llm_call_type,
                        llm_raw_output=llm_raw_output,
                        parsed_output=parsed_output,
                        validation_result=validation_result,
                        writeback_ids=[x for x in [coordination_id, message_id, source_task_id, delegated_task_id] if x],
                        hard_constraints_checked=hard_constraints,
                        soft_preferences_considered=soft_preferences,
                        used_node_ids=prompt_node_ids,
                        used_edge_ids=prompt_edge_ids,
                        evidence_facts=top_facts,
                        full_evidence_node_ids=packet.audit_full_node_ids,
                        full_evidence_edge_ids=packet.audit_full_edge_ids,
                        rejected_actions=[a for a in candidate_actions if a.get("action_id") != selected_action],
                        risk_assessment="handoff deadline/scope risk checked",
                        fallback_plan="Escalate to fallback candidate if selected backup rejects or becomes infeasible.",
                        explanation=reason,
                        decision_mode=self._coordination_decision_mode(origin),
                        valid=True,
                        validation_status="materialized",
                        fallback_used=False,
                        active_task_id=source_task_id,
                        task_name=getattr(task, "name", "") if task is not None else "",
                        task_type=getattr(task, "task_type", "") if task is not None else "",
                        beneficiary_id=beneficiary_id,
                        result="selected",
                        outcome="request_materialized",
                        short_rationale=reason[:240],
                        episode_shell={
                            "decision_id": decision_id,
                            "packet_id": packet_id,
                            "decision_origin": origin,
                            "llm_provider": llm_provider,
                            "llm_model": llm_model,
                            "llm_mode": llm_mode,
                            "decision_type": DecisionType.COORDINATION_REQUEST.value,
                            "selected_action": selected_action,
                            "selected_backup_agent_id": "" if pre_execution_materialization else selected_delegate_agent_id,
                            "llm_raw_output": llm_raw_output,
                            "parsed_output": parsed_output,
                            "validation_result": validation_result,
                            "coordination_id": coordination_id,
                            "message_id": message_id,
                            "task_id": source_task_id,
                        },
                    )
                    self.decision_episodes.append(episode_stub.to_dict())
                    if self.config.experiment_mode.enable_graph_decision_trace:
                        self.graph_revision.create_decision_episode(episode_stub)
                        if coordination_id in self.graph.nodes:
                            self.graph.merge_edge(decision_id, coordination_id, "DECIDES_COORDINATION", properties={"scope": "coordination_visible", "visibility_scope": "coordination_visible", "coordination_id": coordination_id, "packet_id": packet_id})
                        if source_task_id in self.graph.nodes:
                            self.graph.merge_edge(decision_id, source_task_id, "SELECTS_FOR_TASK", properties={"scope": "coordination_visible", "visibility_scope": "coordination_visible", "coordination_id": coordination_id, "packet_id": packet_id})
                        if message_id in self.graph.nodes:
                            self.graph.merge_edge(decision_id, message_id, "EMITS_MESSAGE", properties={"scope": "participant_private", "visibility_scope": "participant_private", "coordination_id": coordination_id, "packet_id": packet_id, "participant_ids": [requester_agent_id, selected_delegate_agent_id], "visibility_policy_version": VISIBILITY_POLICY_VERSION})
                except Exception:
                    LOGGER.warning("coordination DecisionEpisode graph materialization failed", exc_info=True)
        if write_traces:
            row = self._with_branch_fields({
                "decision_id": decision_id,
                "packet_id": packet_id,
                "time": current_time,
                "day": self.world.current_day_index,
                "day_index": self.world.current_day_index,
                "round": self.world.current_round,
                "round_index": self.world.current_round,
                "agent_id": requester_agent_id,
                "task_id": source_task_id,
                "source_task_id": source_task_id,
                "replacement_task_id": delegated_task_id,
                "coordination_id": coordination_id,
                "communication_id": message_id,
                "message_id": message_id,
                "evidence_node_ids": ";".join(prompt_node_ids),
                "evidence_edge_ids": ";".join(prompt_edge_ids),
                "subgraph_node_ids": ";".join(packet.audit_full_node_ids),
                "subgraph_edge_ids": ";".join(packet.audit_full_edge_ids),
                "decision_type": DecisionType.COORDINATION_REQUEST.value,
                "decision_origin": origin,
                "llm_provider": llm_provider,
                "llm_model": llm_model,
                "llm_mode": llm_mode,
                "selected_action": selected_action,
                "selected_backup_agent_id": "" if pre_execution_materialization else selected_delegate_agent_id,
                "fallback_candidate_ids": ";".join(fallback_candidate_ids),
                "candidate_action_ids": ";".join([str(a.get("action_id") or "") for a in candidate_actions]),
                "decision_mode": self._coordination_decision_mode(origin),
                "validation_status": validation_result.get("status", "materialized") if isinstance(validation_result, dict) else "materialized",
                "llm_raw_output": llm_raw_output,
                "parsed_output": parsed_output,
                "validation_result": validation_result,
                "writeback_ids": ";".join([x for x in [coordination_id, message_id, source_task_id, delegated_task_id] if x]),
                "fallback_used": False,
                "fallback_reason": "none",
            })
            if not any(str(existing.get("decision_id") or "") == decision_id and str(existing.get("packet_id") or "") == packet_id for existing in self.decision_trace):
                self.decision_trace.append(row)
            self.subgraph_activation_trace.append(self._with_branch_fields({
                "packet_id": packet_id,
                "decision_id": decision_id,
                "time": current_time,
                "day": self.world.current_day_index,
                "day_index": self.world.current_day_index,
                "round": self.world.current_round,
                "round_index": self.world.current_round,
                "agent_id": requester_agent_id,
                "task_id": source_task_id,
                "decision_type": DecisionType.COORDINATION_REQUEST.value,
                "selected_node_ids": ";".join(prompt_node_ids),
                "selected_edge_ids": ";".join(prompt_edge_ids),
                "evidence_node_ids": ";".join(prompt_node_ids),
                "evidence_edge_ids": ";".join(prompt_edge_ids),
                "subgraph_node_ids": ";".join(packet.audit_full_node_ids),
                "subgraph_edge_ids": ";".join(packet.audit_full_edge_ids),
                "node_count": len(prompt_node_ids),
                "edge_count": len(prompt_edge_ids),
            }))
            for oid, otype in [(coordination_id, "CoordinationEpisode"), (message_id, "DirectMessage"), (source_task_id, "Task"), (delegated_task_id, "Task")]:
                if oid:
                    self.graph_delta_trace.append(self._with_branch_fields({
                        "day": self.world.current_day_index,
                        "day_index": self.world.current_day_index,
                        "round": self.world.current_round,
                        "round_index": self.world.current_round,
                        "time": current_time,
                        "sim_time": current_time,
                        "agent_id": requester_agent_id,
                        "decision_id": decision_id,
                        "packet_id": packet_id,
                        "task_id": source_task_id,
                        "source_task_id": source_task_id,
                        "replacement_task_id": delegated_task_id,
                        "coordination_id": coordination_id,
                        "communication_id": message_id,
                        "action_type": "materialize_coordination_decision_packet",
                        "delta_type": "trace_link",
                        "object_id": oid,
                        "object_type": otype,
                        "node_type": otype,
                        "is_dynamic": True,
                        "dynamic_category": "coordination_request_decision_packet",
                        "source_decision_id": decision_id,
                        "created_at": current_time,
                    }))
        self._backfill_coordination_packet_links(
            coordination_id=coordination_id,
            message_id=message_id,
            decision_id=decision_id,
            packet_id=packet_id,
            requester_agent_id=requester_agent_id,
            selected_delegate_agent_id=selected_delegate_agent_id,
            beneficiary_id=beneficiary_id,
            task_id=source_task_id,
        )
        return packet_dict

    def finalize_coordination_request_decision_packet(
        self,
        *,
        packet_id: str,
        decision_id: str,
        requester_agent_id: str,
        selected_delegate_agent_id: str,
        fallback_candidate_ids: list[str] | None = None,
        source_task_id: str = "",
        beneficiary_id: str = "",
        coordination_id: str = "",
        message_id: str = "",
        delegated_task_id: str = "",
        decision_origin: str = "",
        llm_provider: str = "",
        llm_model: str = "",
        llm_mode: str = "",
        llm_raw_output: str = "",
        parsed_output: dict[str, Any] | None = None,
        validation_result: dict[str, Any] | None = None,
        message_intent: str = "",
        message_body: str = "",
    ) -> dict[str, Any]:
        """Update the already-materialized requester packet after provider validation.

        The packet_id is allocated and written before this method is called.  This
        method only attaches provider output/validation/execution metadata and
        keeps all trace rows linked to the same official packet.
        """
        packet_path = self.output_dir / "decision_packets" / f"{packet_id}.json"
        try:
            import json as _json
            packet = _json.loads(packet_path.read_text(encoding="utf-8")) if packet_path.exists() else {}
        except Exception:
            packet = {}
        parsed_output = dict(parsed_output or {})
        validation_result = dict(validation_result or {})
        origin = self._normalize_decision_origin(decision_origin or packet.get("decision_origin"))
        selected_action = str(parsed_output.get("selected_action") or self._coordination_request_action_id(selected_delegate_agent_id))
        fallback_candidate_ids = [str(x) for x in (fallback_candidate_ids or []) if x and str(x) != selected_delegate_agent_id]
        candidate_actions = list(packet.get("candidate_actions") or [])
        selected_action_record = {}
        fallback_set = {str(x) for x in fallback_candidate_ids}
        for action in candidate_actions:
            if not isinstance(action, dict):
                continue
            aid = str(action.get("action_id") or "")
            params = action.get("parameters") if isinstance(action.get("parameters"), dict) else {}
            target = str(action.get("target_agent_id") or action.get("recipient_id") or params.get("backup_agent_id") or "")
            is_selected = aid == selected_action or (selected_delegate_agent_id and target == selected_delegate_agent_id)
            is_request_candidate = bool(target) or aid.startswith("request_backup_")
            action["selected"] = bool(is_selected)
            if is_selected:
                if not action.get("candidate_role"):
                    action["candidate_role"] = "fallback_candidate" if target in fallback_set else "primary_backup_candidate"
                action["candidate_role"] = normalize_candidate_role(action.get("candidate_role"), default="primary_backup_candidate")
                action["selection_status"] = "selected"
                action["contacted"] = bool(message_id)
                selected_action_record = dict(action)
            else:
                if is_request_candidate:
                    action["candidate_role"] = normalize_candidate_role(action.get("candidate_role"), default="fallback_candidate" if target in fallback_set else "alternative_candidate")
                else:
                    action["candidate_role"] = normalize_candidate_role(action.get("candidate_role"), default="proposal_candidate" if aid == "propose_alternative_plan" else "alternative_candidate")
                action["selection_status"] = "not_selected"
                if is_request_candidate:
                    action["contacted"] = False
        if isinstance(validation_result, dict) and selected_action_record:
            selected_basis = list((validation_result.get("selected_candidate") or {}).get("validation_basis") or [])
            if not selected_basis:
                selected_basis = validation_basis_from_stages(validation_result.get("stages") if isinstance(validation_result.get("stages"), dict) else {})
            validation_result["selected_candidate"] = build_candidate_snapshot(
                selected_action_record,
                selected=True,
                selection_status="selected",
                validation_basis=selected_basis,
            )
        writeback_ids = [x for x in [coordination_id, message_id, source_task_id, delegated_task_id] if x]
        proposal_loop = validation_result.get("proposal_loop_trace") if isinstance(validation_result, dict) else None
        if isinstance(proposal_loop, dict) and proposal_loop.get("proposal_id"):
            row = self._with_branch_fields(dict(proposal_loop))
            if not any(str(existing.get("proposal_id") or "") == str(row.get("proposal_id") or "") for existing in getattr(self, "proposal_loop_trace", [])):
                self.proposal_loop_trace.append(row)
        packet.update({
            "decision_id": decision_id or packet.get("decision_id", ""),
            "decision_origin": origin,
            "decision_origin_expected": origin,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "llm_mode": llm_mode,
            "llm_call_type": "coordination_decision",
            "llm_raw_output": llm_raw_output,
            "parsed_output": parsed_output,
            "validation_result": validation_result,
            "selected_action": selected_action,
            "selected_backup_agent_id": selected_delegate_agent_id,
            "fallback_candidate_ids": fallback_candidate_ids,
            "message_id": message_id or packet.get("message_id", ""),
            "delegated_task_id": delegated_task_id or packet.get("delegated_task_id", ""),
            "execution_action": selected_action_record,
            "candidate_actions": candidate_actions,
            "writeback_ids": writeback_ids,
        })
        if message_intent:
            packet["message_intent"] = message_intent
        if message_body:
            packet["message_body"] = message_body
        prompt_packet = dict(packet.get("llm_prompt_packet") or {})
        if prompt_packet:
            prompt_packet.update({
                "decision_origin": origin,
                "decision_origin_expected": origin,
                "llm_provider": llm_provider,
                "llm_model": llm_model,
                "llm_mode": llm_mode,
                "llm_generated": origin in {"llm_generated", "llm_mediated"},
                "llm_mediated_mock": origin in {"mock_llm_for_test", "llm_mediated_mock"},
                "selected_action": selected_action,
                "selected_backup_agent_id": selected_delegate_agent_id,
                "message_intent": message_intent or parsed_output.get("message_intent") or prompt_packet.get("message_intent", ""),
                "candidate_actions": candidate_actions,
            })
            ctx = dict(prompt_packet.get("coordination_context") or {})
            ctx.update({
                "message_id": message_id or ctx.get("message_id", ""),
                "selected_backup_agent_id": selected_delegate_agent_id,
                "fallback_candidate_ids": fallback_candidate_ids,
            })
            prompt_packet["coordination_context"] = ctx
            packet["llm_prompt_packet"] = prompt_packet
        manifest = dict(packet.get("visibility_projection_manifest") or {})
        if manifest:
            manifest.update({
                "decision_origin": origin,
                "llm_provider": llm_provider,
                "llm_model": llm_model,
                "llm_mode": llm_mode,
                "message_id": message_id or manifest.get("message_id", ""),
                "selected_backup_agent_id": selected_delegate_agent_id,
                "fallback_candidate_ids": fallback_candidate_ids,
                "validation_result": validation_result,
            })
            packet["visibility_projection_manifest"] = manifest
        dump_json(packet_path, packet)
        agent = self.agents.get(requester_agent_id)
        if agent is not None:
            agent.last_decision_packet = packet
        for row in getattr(self, "decision_trace", []) or []:
            if str(row.get("packet_id") or "") == str(packet_id):
                row.update({
                    "decision_origin": origin,
                    "llm_provider": llm_provider,
                    "llm_model": llm_model,
                    "llm_mode": llm_mode,
                    "selected_action": selected_action,
                    "selected_backup_agent_id": selected_delegate_agent_id,
                    "fallback_candidate_ids": ";".join(fallback_candidate_ids),
                    "validation_status": validation_result.get("status", "") if isinstance(validation_result, dict) else "",
                    "llm_raw_output": llm_raw_output,
                    "parsed_output": parsed_output,
                    "validation_result": validation_result,
                    "writeback_ids": ";".join(writeback_ids),
                    "communication_id": message_id or row.get("communication_id", ""),
                    "message_id": message_id or row.get("message_id", ""),
                    "replacement_task_id": delegated_task_id or row.get("replacement_task_id", ""),
                    "decision_mode": self._coordination_decision_mode(origin),
                })
        for episode in getattr(self, "decision_episodes", []) or []:
            if str(episode.get("packet_id") or "") == str(packet_id):
                episode.update({
                    "decision_origin": origin,
                    "llm_provider": llm_provider,
                    "llm_model": llm_model,
                    "llm_mode": llm_mode,
                    "llm_call_type": "coordination_decision",
                    "selected_action": selected_action,
                    "llm_raw_output": llm_raw_output,
                    "parsed_output": parsed_output,
                    "validation_result": validation_result,
                    "writeback_ids": writeback_ids,
                    "result": "selected" if validation_result.get("valid") else "validation_failed",
                    "outcome": "request_validated" if validation_result.get("valid") else "request_rejected",
                })
                shell = dict(episode.get("episode_shell") or {})
                shell.update({
                    "decision_origin": origin,
                    "llm_provider": llm_provider,
                    "llm_model": llm_model,
                    "llm_mode": llm_mode,
                    "selected_action": selected_action,
                    "selected_backup_agent_id": selected_delegate_agent_id,
                    "llm_raw_output": llm_raw_output,
                    "parsed_output": parsed_output,
                    "validation_result": validation_result,
                    "message_id": message_id or shell.get("message_id", ""),
                })
                episode["episode_shell"] = shell
        if decision_id and decision_id in self.graph.nodes:
            self.graph.nodes[decision_id].properties.update({
                "decision_origin": origin,
                "llm_provider": llm_provider,
                "llm_model": llm_model,
                "llm_mode": llm_mode,
                "selected_action": selected_action,
                "selected_backup_agent_id": selected_delegate_agent_id,
                "packet_id": packet_id,
            })
        self._backfill_coordination_packet_links(
            coordination_id=coordination_id,
            message_id=message_id,
            decision_id=decision_id,
            packet_id=packet_id,
            requester_agent_id=requester_agent_id,
            selected_delegate_agent_id=selected_delegate_agent_id,
            beneficiary_id=beneficiary_id,
            task_id=source_task_id,
        )
        return packet

    def finalize_coordination_response_decision_packet(
        self,
        *,
        packet_id: str,
        decision_id: str,
        responder_agent_id: str,
        coordination_id: str,
        request_packet_id: str = "",
        request_message_id: str = "",
        source_task_id: str = "",
        delegated_task_id: str = "",
        decision_origin: str = "",
        llm_provider: str = "",
        llm_model: str = "",
        llm_mode: str = "",
        llm_raw_output: str = "",
        parsed_output: dict[str, Any] | None = None,
        validation_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        packet_path = self.output_dir / "decision_packets" / f"{packet_id}.json"
        try:
            import json as _json
            packet = _json.loads(packet_path.read_text(encoding="utf-8")) if packet_path.exists() else {}
        except Exception:
            packet = {}
        parsed_output = dict(parsed_output or {})
        validation_result = dict(validation_result or {})
        origin = self._normalize_decision_origin(decision_origin or packet.get("decision_origin"))
        selected_action = str(parsed_output.get("selected_action") or packet.get("selected_action") or "")
        response_status = str(parsed_output.get("response_status") or ("accepted" if selected_action == "accept_pickup" else ""))
        candidate_actions = list(packet.get("candidate_actions") or [])
        selected_action_record = {}
        for action in candidate_actions:
            if not isinstance(action, dict):
                continue
            is_selected = str(action.get("action_id") or "") == selected_action
            action["candidate_role"] = normalize_candidate_role(action.get("candidate_role"), default="responder_candidate")
            action["selected"] = bool(is_selected)
            action["selection_status"] = "selected" if is_selected else "not_selected"
            if is_selected:
                selected_action_record = dict(action)
        if isinstance(validation_result, dict) and selected_action_record:
            selected_basis = list((validation_result.get("selected_candidate") or {}).get("validation_basis") or [])
            if not selected_basis:
                selected_basis = validation_basis_from_stages(validation_result.get("stages") if isinstance(validation_result.get("stages"), dict) else {})
            validation_result["selected_candidate"] = build_candidate_snapshot(
                selected_action_record,
                selected=True,
                selection_status="selected",
                validation_basis=selected_basis,
            )
        writeback_ids = [x for x in [coordination_id, request_message_id, source_task_id, delegated_task_id] if x]
        proposal_loop = validation_result.get("proposal_loop_trace") if isinstance(validation_result, dict) else None
        if isinstance(proposal_loop, dict) and proposal_loop.get("proposal_id"):
            row = self._with_branch_fields(dict(proposal_loop))
            if not any(str(existing.get("proposal_id") or "") == str(row.get("proposal_id") or "") for existing in getattr(self, "proposal_loop_trace", [])):
                self.proposal_loop_trace.append(row)
        packet.update({
            "decision_id": decision_id or packet.get("decision_id", ""),
            "decision_origin": origin,
            "decision_origin_expected": origin,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "llm_mode": llm_mode,
            "llm_call_type": "coordination_decision",
            "llm_raw_output": llm_raw_output,
            "parsed_output": parsed_output,
            "validation_result": validation_result,
            "selected_action": selected_action,
            "response_status": response_status,
            "candidate_actions": candidate_actions,
            "execution_action": selected_action_record,
            "delegated_task_id": delegated_task_id or packet.get("delegated_task_id", ""),
            "writeback_ids": writeback_ids,
        })
        prompt_packet = dict(packet.get("llm_prompt_packet") or {})
        if prompt_packet:
            prompt_packet.update({
                "decision_origin": origin,
                "decision_origin_expected": origin,
                "llm_provider": llm_provider,
                "llm_model": llm_model,
                "llm_mode": llm_mode,
                "llm_generated": origin in {"llm_generated", "llm_mediated"},
                "llm_mediated_mock": origin in {"mock_llm_for_test", "llm_mediated_mock"},
                "selected_action": selected_action,
                "response_status": response_status,
                "candidate_actions": candidate_actions,
            })
            packet["llm_prompt_packet"] = prompt_packet
        manifest = dict(packet.get("visibility_projection_manifest") or {})
        if manifest:
            manifest.update({
                "decision_origin": origin,
                "llm_provider": llm_provider,
                "llm_model": llm_model,
                "llm_mode": llm_mode,
                "response_status": response_status,
                "validation_result": validation_result,
            })
            packet["visibility_projection_manifest"] = manifest
        dump_json(packet_path, packet)
        agent = self.agents.get(responder_agent_id)
        if agent is not None:
            agent.last_decision_packet = packet
        for row in getattr(self, "decision_trace", []) or []:
            if str(row.get("packet_id") or "") == str(packet_id):
                row.update({
                    "decision_origin": origin,
                    "llm_provider": llm_provider,
                    "llm_model": llm_model,
                    "llm_mode": llm_mode,
                    "selected_action": selected_action,
                    "validation_status": validation_result.get("status", "") if isinstance(validation_result, dict) else "",
                    "llm_raw_output": llm_raw_output,
                    "parsed_output": parsed_output,
                    "validation_result": validation_result,
                    "writeback_ids": ";".join(writeback_ids),
                    "decision_mode": self._coordination_decision_mode(origin),
                })
        for episode in getattr(self, "decision_episodes", []) or []:
            if str(episode.get("packet_id") or "") == str(packet_id):
                episode.update({
                    "decision_origin": origin,
                    "llm_provider": llm_provider,
                    "llm_model": llm_model,
                    "llm_mode": llm_mode,
                    "llm_call_type": "coordination_decision",
                    "selected_action": selected_action,
                    "llm_raw_output": llm_raw_output,
                    "parsed_output": parsed_output,
                    "validation_result": validation_result,
                    "writeback_ids": writeback_ids,
                    "result": response_status or selected_action,
                    "outcome": "response_validated" if validation_result.get("valid") else "response_rejected",
                })
        for crow in getattr(self, "coordination_trace", []) or []:
            if str(crow.get("coordination_id") or "") == str(coordination_id) and str(crow.get("trigger_type") or "") in {"coordination_response", "handoff"}:
                crow["coordination_response_packet_id"] = packet_id
                crow["coordination_response_decision_id"] = decision_id
                crow["related_request_packet_id"] = crow.get("related_request_packet_id") or request_packet_id
        return packet

    def _commit_coordination_request(self, requester_id: str, task: TaskState, parameters: dict[str, Any]) -> CoordinationState | None:
        backup_agent_id = parameters.get("backup_agent_id")
        if not backup_agent_id:
            return None
        backups = self.available_backups_for_task(task)
        backup_meta = next((item for item in backups if item["agent_id"] == backup_agent_id), None)
        if backup_meta is None:
            return None
        task.status = "coordination_pending"
        self.graph_revision.sync_task(task, requester_id, self.world.current_day_index)
        episode = self.graph_revision.create_coordination_episode(
            task_id=task.task_id,
            requester_id=requester_id,
            target_id=backup_agent_id,
            beneficiary_id=task.beneficiary_id,
            created_at=self.world.current_time_iso(),
            available_backups=[item["agent_id"] for item in backups],
            delegation_feasibility=backup_meta["delegation_feasibility"],
            coordination_load=self.agents[backup_agent_id].coordination_load,
            unresolved_dependencies=[task.name],
            substitution_cost=backup_meta["substitution_cost"],
            role_match_score=backup_meta["role_match_score"],
            handoff_deadline=task.latest_finish,
            evidence_claim_ids=self.relevant_claim_ids_for_task(requester_id, task),
            note=parameters.get("reason", "coordination requested"),
        )
        self.coordination_registry[episode.episode_id] = episode
        if episode.episode_id in self.graph.nodes:
            self.graph.nodes[episode.episode_id].properties.update({
                "created_at_day": self.world.current_day_index,
                "created_at_round": self.world.current_round,
                "status": "proposed",
                "trigger_reason": parameters.get("reason", "coordination requested"),
                "pickup_deadline": task.pickup_deadline or task.latest_finish,
                "latest_safe_departure": task.latest_safe_departure or self._deadline_snapshot(task).get("latest_safe_departure", ""),
                "backup_candidates": [item["agent_id"] for item in backups],
            })
        self._trace_coordination(episode.episode_id, requester_id, backup_agent_id, task.beneficiary_id or "", task.task_id, "triggered", "proposed", "coordination_request", parameters.get("reason", "coordination requested"), "", "", "proposed", "")
        message_text = f"Can you take over '{task.name}'? Need decision before {task.latest_finish}."
        dm_id = self.communication.create_direct_message(
            sender_id=requester_id,
            recipient_id=backup_agent_id,
            text=message_text,
            created_at=self.world.current_time_iso(),
            claim_id=episode.evidence_claim_ids[0] if episode.evidence_claim_ids else None,
            source_type="personal",
        )
        self.communication.deliver_message(dm_id, [backup_agent_id])
        self._trace_coordination(episode.episode_id, requester_id, backup_agent_id, task.beneficiary_id or "", task.task_id, "proposed", "delivered", "coordination_request", "direct message delivered", dm_id, "", "delivered", "")
        try:
            if parameters.get("decision_origin"):
                decision_origin = str(parameters.get("decision_origin"))
            elif getattr(self.decision_engine, "last_mode", "") == "llm" and getattr(self.decision_engine, "last_llm_attempted", False):
                decision_origin = "llm_generated"
            else:
                decision_origin = "policy_routed"
            self.materialize_coordination_decision_packet(
                requester_agent_id=requester_id,
                selected_delegate_agent_id=backup_agent_id,
                fallback_candidate_ids=[item["agent_id"] for item in backups if item.get("agent_id") != backup_agent_id],
                candidate_backup_agent_ids=[item["agent_id"] for item in backups],
                candidate_metadata=backups,
                source_task_id=task.task_id,
                task=task,
                beneficiary_id=task.beneficiary_id or "",
                coordination_id=episode.episode_id,
                message_id=dm_id,
                decision_id=str(parameters.get("decision_id") or f"decision_{episode.episode_id}_request_{backup_agent_id}"),
                decision_origin=decision_origin,
                coordination_type="coordination_request",
                reason=parameters.get("reason", "coordination requested"),
                deadline=task.pickup_deadline or task.latest_finish,
                current_time=self.world.current_time_iso(),
            )
        except Exception:
            LOGGER.warning("coordination request DecisionPacket materialization failed", exc_info=True)
        return episode

    def _commit_coordination_response(self, agent_id: str, parameters: dict[str, Any]) -> bool:
        episode_id = parameters.get("episode_id")
        response = parameters.get("response")
        if episode_id not in self.coordination_registry:
            return False
        episode = self.coordination_registry[episode_id]
        if response == CoordinationAcceptance.ACCEPTED.value and self.can_accept_coordination(agent_id, episode_id):
            old_status = episode.acceptance_status.value
            episode.acceptance_status = CoordinationAcceptance.ACCEPTED
            self.graph_revision.update_coordination_status(episode_id, CoordinationAcceptance.ACCEPTED)
            if episode_id in self.graph.nodes:
                self.graph.nodes[episode_id].properties.update({"resolved_at_day": self.world.current_day_index, "resolved_at_round": self.world.current_round})
            self._trace_coordination(episode_id, episode.requester_id, episode.target_id, episode.beneficiary_id or "", episode.task_id, old_status, "accepted", "coordination_response", "request accepted", "", "", "accepted", "")
            original_task = self._find_task(episode.task_id)
            if original_task is not None:
                original_task.status = "delegated"
                original_task.delegated_to = agent_id
                original_task.coordination_id = episode_id
                original_task.resolved_by = "handoff"
                original_task.handoff_committed_at = self.world.current_time_iso()
                original_task.current_plan_note = f"Delegated to {agent_id} at {self.world.current_time_iso()}"
                delegated_task = replace(original_task)
                delegated_task.task_id = short_id("task")
                delegated_task.assigned_to = agent_id
                delegated_task.status = "pending"
                delegated_task.source_task_id = original_task.task_id
                delegated_task.handoff_coordination_id = episode_id
                delegated_task.delegated_to = None
                delegated_task.delegated_task_id = None
                delegated_task.coordination_id = episode_id
                delegated_task.resolved_by = "handoff"
                delegated_task.handoff_committed_at = self.world.current_time_iso()
                delegated_task.current_plan_note = f"Delegated from {episode.requester_id}"
                original_task.delegated_task_id = delegated_task.task_id
                self.agents[agent_id].daily_tasks.append(delegated_task)
                self.graph_revision.sync_task(original_task, episode.requester_id, self.world.current_day_index)
                self.graph_revision.sync_task(delegated_task, agent_id, self.world.current_day_index)
                self.graph.add_edge(episode_id, original_task.task_id, "REASSIGNS", {"scope": "coordination_visible", "visibility_scope": "coordination_visible", "role": "original_task", "delegated_task_id": delegated_task.task_id, "coordination_id": episode_id})
                self.graph.add_edge(episode_id, delegated_task.task_id, "REASSIGNS", {"scope": "coordination_visible", "visibility_scope": "coordination_visible", "role": "delegated_task", "source_task_id": original_task.task_id, "coordination_id": episode_id})
                self.graph.add_edge(original_task.task_id, delegated_task.task_id, "DELEGATED_TO", {"scope": "coordination_visible", "visibility_scope": "coordination_visible", "coordination_id": episode_id})
                self.graph_revision.materialize_coordination_plan_shells(
                    task_id=original_task.task_id,
                    requester_id=episode.requester_id,
                    delegate_agent_id=agent_id,
                    beneficiary_id=episode.beneficiary_id or getattr(original_task, "beneficiary_id", ""),
                    deadline=original_task.latest_finish,
                    coordination_id=episode_id,
                    delegated_task_id=delegated_task.task_id,
                    status="committed",
                    created_at=self.world.current_time_iso(),
                )
                self._update_task_timing(
                    original_task,
                    agent_id=episode.requester_id,
                    status="delegated",
                    delegated_to=agent_id,
                    delegated_task_id=delegated_task.task_id,
                    coordination_id=episode_id,
                    resolved_by="handoff",
                    handoff_committed_at=original_task.handoff_committed_at,
                    completion_source="handoff",
                    resolution_source="handoff",
                )
                self._ensure_task_timing(delegated_task, agent_id, self.world.current_day_index)
                self._update_task_timing(
                    delegated_task,
                    agent_id=agent_id,
                    status="pending",
                    source_task_id=original_task.task_id,
                    handoff_coordination_id=episode_id,
                    coordination_id=episode_id,
                    resolved_by="handoff",
                    handoff_committed_at=delegated_task.handoff_committed_at,
                )
                self._trace_coordination(episode_id, episode.requester_id, episode.target_id, episode.beneficiary_id or "", delegated_task.task_id, "accepted", "committed", "handoff", "delegated task created", "", "", "committed", "")
            return True
        old_status = episode.acceptance_status.value
        episode.acceptance_status = CoordinationAcceptance.REJECTED
        self.graph_revision.update_coordination_status(episode_id, CoordinationAcceptance.REJECTED)
        if episode_id in self.graph.nodes:
            self.graph.nodes[episode_id].properties.update({"resolved_at_day": self.world.current_day_index, "resolved_at_round": self.world.current_round})
        self._trace_coordination(episode_id, episode.requester_id, episode.target_id, episode.beneficiary_id or "", episode.task_id, old_status, "rejected", "coordination_response", "request rejected or infeasible", "", "", "rejected", "infeasible")
        original_task = self._find_task(episode.task_id)
        if original_task is not None:
            for backup in self.available_backups_for_task(original_task):
                if backup["agent_id"] in {episode.target_id, episode.requester_id}:
                    continue
                next_episode = self._commit_coordination_request(episode.requester_id, original_task, {"backup_agent_id": backup["agent_id"], "reason": "fallback escalation after rejection"})
                if next_episode is not None:
                    self.graph.add_edge(episode_id, next_episode.episode_id, "RESULTS_IN", {"scope": "world", "status": "escalated"})
                    break
        return True


    def materialize_coordination_response_decision_packet(
        self,
        *,
        responder_agent_id: str,
        coordination_id: str,
        requester_agent_id: str = "",
        task: TaskState | None = None,
        source_task_id: str = "",
        beneficiary_id: str = "",
        request_message_id: str = "",
        request_packet_id: str = "",
        decision_id: str = "",
        delegated_task_id: str = "",
        deadline: str = "",
        selected_response_action: str = "accept_pickup",
        response_status: str = "accepted",
        decision_origin: str = "engine_synthetic",
        current_time: str = "",
        llm_raw_output: str = "",
        parsed_output: dict[str, Any] | None = None,
        validation_result: dict[str, Any] | None = None,
        llm_provider: str = "",
        llm_model: str = "",
        llm_mode: str = "",
        llm_call_type: str = "coordination_decision",
        packet_id: str = "",
        pre_execution_materialization: bool = False,
        write_traces: bool = True,
    ) -> dict[str, Any]:
        """Materialize a coordination_response DecisionPacket before commit.

        This method intentionally does *not* call a provider directly.  The
        caller must dispatch the official packet through the configured runtime
        provider, then call ``finalize_coordination_response_decision_packet``
        with the validated provider output before committing delegated work.
        """
        origin = self._normalize_decision_origin(decision_origin)
        task = task or self._find_task(source_task_id)
        source_task_id = source_task_id or (getattr(task, "task_id", "") if task is not None else "")
        beneficiary_id = beneficiary_id or (getattr(task, "beneficiary_id", "") if task is not None else "")
        requester_agent_id = requester_agent_id or (self.coordination_registry.get(coordination_id).requester_id if coordination_id in self.coordination_registry else "")
        decision_id = decision_id or f"decision_{coordination_id}_response_{responder_agent_id}"
        current_time = current_time or self.world.current_time_iso()
        deadline = deadline or getattr(task, "pickup_deadline", "") or getattr(task, "latest_finish", "") or ""
        candidates = [
            {
                "action_id": "accept_pickup",
                "kind": ActionKind.RESPOND_COORDINATION.value,
                "action_type": "accept_coordination_request",
                "response_status": "accepted",
                "summary": "Accept the delegated pickup request if feasible.",
                "allowed": True,
                "parameters": {"episode_id": coordination_id, "response": "accepted", "task_id": source_task_id},
                "execution_affordance": "accept_coordination_request",
            },
            {
                "action_id": "decline_due_to_constraint",
                "kind": ActionKind.RESPOND_COORDINATION.value,
                "action_type": "decline_coordination_request",
                "response_status": "declined",
                "summary": "Decline if the responder cannot satisfy the visible task/deadline constraints.",
                "allowed": True,
                "parameters": {"episode_id": coordination_id, "response": "rejected", "task_id": source_task_id},
                "execution_affordance": "decline_coordination_request",
            },
            {
                "action_id": "ask_for_more_info",
                "kind": ActionKind.SEND_DIRECT_MESSAGE.value,
                "action_type": "ask_for_more_info",
                "response_status": "ask_more_info",
                "summary": "Ask the requester for missing information before accepting.",
                "allowed": True,
                "parameters": {"episode_id": coordination_id, "recipient_id": requester_agent_id, "task_id": source_task_id},
                "execution_affordance": "send_private_dm",
            },
        ]
        parsed_output = dict(parsed_output or {})
        validation_result = dict(validation_result or {})
        selected_action = "" if pre_execution_materialization else str(parsed_output.get("selected_action") or selected_response_action or "")
        if parsed_output and str(parsed_output.get("selected_action") or ""):
            selected_action = str(parsed_output.get("selected_action") or "")
        selected_action_record = next((a for a in candidates if str(a.get("action_id") or "") == selected_action), {} if pre_execution_materialization else (candidates[0] if candidates else {}))
        response_status = "" if pre_execution_materialization else str(parsed_output.get("response_status") or selected_action_record.get("response_status") or response_status or "")
        for candidate in candidates:
            is_selected = bool(selected_action) and str(candidate.get("action_id") or "") == str(selected_action)
            candidate.setdefault("candidate_agent_id", responder_agent_id)
            candidate.setdefault("candidate_role", "responder_candidate")
            candidate["selected"] = bool(is_selected)
            candidate["selection_status"] = "pre_decision_candidate" if pre_execution_materialization and not is_selected else ("selected" if is_selected else "not_selected")
            candidate.setdefault("direct_execution_allowed", True)
            candidate.setdefault("target_task_id", source_task_id)
            candidate.setdefault("task_id", source_task_id)
        output_contract = coordination_response_output_contract(candidates)
        packet_id = packet_id or short_id("packet")
        agent = self.agents.get(responder_agent_id)
        node_ids = [x for x in [responder_agent_id, requester_agent_id, beneficiary_id, coordination_id, request_message_id, source_task_id] if x]
        edge_ids: list[str] = []
        node_records = [r for r in (self._node_to_packet_record(nid) for nid in node_ids) if r]
        prompt_node_ids = [node_id_from_any(n) for n in node_records if node_id_from_any(n)]
        prompt_node_id_set = set(prompt_node_ids)

        def _response_edge_prompt_visible(eid: str) -> bool:
            edge = self.graph.edges.get(eid)
            if edge is None:
                return False
            if edge.source not in prompt_node_id_set or edge.target not in prompt_node_id_set:
                return False
            props = dict(getattr(edge, "properties", {}) or {})
            scope = str(props.get("visibility_scope") or props.get("scope") or "world")
            owner = str(props.get("owner_agent_id") or "")
            if bool(props.get("audit_only")):
                return False
            public_scopes = {"world", "task_visible", "coordination_visible", "public", "shared"}
            if owner and owner != responder_agent_id and scope not in public_scopes and scope != "participant_private":
                return False
            if scope in {"agent_private", "private", "audit_private", "belief", "trust", "habit", "route_experience", "task_pattern"} and owner and owner != responder_agent_id:
                return False
            if scope == "participant_private":
                participants = {
                    responder_agent_id,
                    requester_agent_id,
                    str(props.get("sender_agent_id") or ""),
                    str(props.get("recipient_agent_id") or ""),
                }
                for allowed in props.get("allowed_agent_ids") or []:
                    participants.add(str(allowed))
                if responder_agent_id not in participants:
                    return False
            return True

        for nid in prompt_node_ids:
            for eid in list(self.graph.outgoing.get(nid, set())) + list(self.graph.incoming.get(nid, set())):
                if _response_edge_prompt_visible(eid):
                    edge_ids.append(eid)
        edge_records = [r for r in (self._edge_to_packet_record(eid) for eid in sorted(set(edge_ids))) if r]
        prompt_edge_ids = [edge_id_from_any(e) for e in edge_records if edge_id_from_any(e)]
        current_problem = f"{responder_agent_id} must respond to coordination request {coordination_id} for {getattr(task, 'name', source_task_id) if task is not None else source_task_id}."
        top_facts = self._coordination_top_facts(node_records)
        available_affordances = default_coordination_affordances(valid_recipients=[requester_agent_id], valid_tasks=[source_task_id] if source_task_id else [])
        llm_prompt_packet = {
            "prompt_view_type": "llm_prompt_packet",
            "visibility_policy_version": VISIBILITY_POLICY_VERSION,
            "agent_id": responder_agent_id,
            "decision_id": decision_id,
            "packet_id": packet_id,
            "decision_type": DecisionType.COORDINATION_RESPONSE.value,
            "decision_origin": origin,
            "decision_origin_expected": origin,
            "llm_generated": origin in {"llm_generated", "llm_mediated"},
            "llm_mediated_mock": origin in {"mock_llm_for_test", "llm_mediated_mock"},
            "engine_synthetic": origin == "engine_synthetic",
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "llm_mode": llm_mode,
            "current_problem": current_problem,
            "incoming_request": {"requester_agent_id": requester_agent_id, "message_id": request_message_id, "coordination_id": coordination_id, "request_packet_id": request_packet_id},
            "current_task": {"task_id": source_task_id, "task_name": getattr(task, "name", "") if task is not None else "", "beneficiary_id": beneficiary_id, "deadline": deadline},
            "candidate_actions": candidates,
            "available_affordances": available_affordances,
            "output_contract": output_contract,
            "visible_evidence_facts": top_facts,
            "prompt_visible_node_ids": prompt_node_ids,
            "prompt_visible_edge_ids": prompt_edge_ids,
            "provider_call_contract": {"use_this_packet_id": packet_id, "decision_type": DecisionType.COORDINATION_RESPONSE.value},
        }
        packet = DecisionPacket(
            agent_id=responder_agent_id,
            decision_type=DecisionType.COORDINATION_RESPONSE,
            trigger="received_coordination_request",
            current_problem=current_problem,
            current_time=current_time,
            agent_role_summary=f"{getattr(agent, 'name', responder_agent_id) if agent is not None else responder_agent_id} responding to private coordination request",
            active_subgraph_types=["coordination_response", "incoming_request", "task"],
            top_facts=top_facts,
            hard_constraints=["Responder cannot complete pickup by speech act alone.", "Acceptance must be validated before delegated task commitment.", "Participant-private request context only."],
            soft_preferences=["Accept if feasible and role-compatible; otherwise decline or ask for more information."],
            candidate_actions=candidates,
            decision_id=decision_id,
            decision_origin=origin,
            selected_action=selected_action,
            beneficiary_id=beneficiary_id,
            coordination_id=coordination_id,
            message_id=request_message_id,
            source_task_id=source_task_id,
            coordination_type="coordination_response",
            execution_action=dict(selected_action_record),
            current_place=getattr(agent, "current_place", "") if agent is not None else "",
            task_id=source_task_id,
            task_name=getattr(task, "name", "") if task is not None else "",
            task_type=getattr(task, "task_type", "") if task is not None else "",
            latest_finish=getattr(task, "latest_finish", "") if task is not None else deadline,
            pickup_deadline=getattr(task, "pickup_deadline", "") if task is not None else deadline,
            related_coordination_ids=[coordination_id] if coordination_id else [],
            packet_id=packet_id,
            selected_node_ids=prompt_node_ids,
            selected_edge_ids=prompt_edge_ids,
            ranked_node_ids=prompt_node_ids,
            ranked_edge_ids=prompt_edge_ids,
            evidence_node_ids=prompt_node_ids,
            evidence_edge_ids=prompt_edge_ids,
            evidence_facts=top_facts,
            full_evidence_node_ids=prompt_node_ids,
            full_evidence_edge_ids=prompt_edge_ids,
            ranked_nodes=node_records,
            ranked_edges=edge_records,
            prompt_visible_node_ids=prompt_node_ids,
            prompt_visible_edge_ids=prompt_edge_ids,
            audit_full_node_ids=prompt_node_ids,
            audit_full_edge_ids=prompt_edge_ids,
            visibility_projection_manifest={"visibility_policy_version": VISIBILITY_POLICY_VERSION, "view_type": "prompt_visible", "source_view": "coordination_response_decision_packet", "request_packet_id": request_packet_id, "response_status": response_status, "decision_origin": origin, "llm_provider": llm_provider, "llm_model": llm_model, "llm_mode": llm_mode},
            llm_prompt_packet=llm_prompt_packet,
            available_affordances=available_affordances,
            output_contract=output_contract,
            decision_type_registry_entry=self.decision_type_registry.get(DecisionType.COORDINATION_RESPONSE).to_dict(),
            decision_origin_expected=origin,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_mode=llm_mode,
            llm_call_type=llm_call_type,
            llm_raw_output=llm_raw_output,
            parsed_output=parsed_output,
            validation_result=validation_result,
            writeback_ids=[x for x in [coordination_id, request_message_id, source_task_id, delegated_task_id] if x],
        )
        packet_dict = packet.to_dict()
        dump_json(ensure_dir(self.output_dir / "decision_packets") / f"{packet_id}.json", packet_dict)
        if agent is not None:
            agent.last_decision_packet = packet_dict
        if write_traces:
            try:
                if not any(str(ep.get("packet_id") or "") == str(packet_id) for ep in getattr(self, "decision_episodes", []) or []):
                    episode_stub = DecisionEpisode(
                        decision_id=decision_id,
                        agent_id=responder_agent_id,
                        day=self.world.current_day_index,
                        round=self.world.current_round,
                        decision_type=DecisionType.COORDINATION_RESPONSE.value,
                        packet_id=packet_id,
                        selected_action=selected_action,
                        candidate_actions=candidates,
                        decision_origin=origin,
                        llm_provider=llm_provider,
                        llm_model=llm_model,
                        llm_mode=llm_mode,
                        llm_call_type=llm_call_type,
                        llm_raw_output=llm_raw_output,
                        parsed_output=parsed_output,
                        validation_result=validation_result,
                        writeback_ids=[x for x in [coordination_id, request_message_id, source_task_id, delegated_task_id] if x],
                        hard_constraints_checked=["Acceptance must be validated before delegated task commitment.", "Participant-private request context only."],
                        soft_preferences_considered=["Accept if feasible and role-compatible; otherwise decline or ask for more information."],
                        used_node_ids=prompt_node_ids,
                        used_edge_ids=prompt_edge_ids,
                        evidence_facts=top_facts,
                        full_evidence_node_ids=prompt_node_ids,
                        full_evidence_edge_ids=prompt_edge_ids,
                        rejected_actions=[a for a in candidates if a.get("action_id") != selected_action],
                        risk_assessment="response feasibility/deadline risk checked",
                        fallback_plan="Decline or ask for more information if acceptance is infeasible.",
                        explanation=current_problem,
                        decision_mode=self._coordination_decision_mode(origin),
                        valid=True,
                        validation_status="materialized",
                        fallback_used=False,
                        active_task_id=source_task_id,
                        task_name=getattr(task, "name", "") if task is not None else "",
                        task_type=getattr(task, "task_type", "") if task is not None else "",
                        beneficiary_id=beneficiary_id,
                        result=response_status or selected_action or "materialized",
                        outcome="response_materialized",
                        short_rationale=current_problem[:240],
                        episode_shell={
                            "decision_id": decision_id,
                            "packet_id": packet_id,
                            "decision_origin": origin,
                            "llm_provider": llm_provider,
                            "llm_model": llm_model,
                            "llm_mode": llm_mode,
                            "decision_type": DecisionType.COORDINATION_RESPONSE.value,
                            "selected_action": selected_action,
                            "response_status": response_status,
                            "llm_raw_output": llm_raw_output,
                            "parsed_output": parsed_output,
                            "validation_result": validation_result,
                            "coordination_id": coordination_id,
                            "request_packet_id": request_packet_id,
                            "message_id": request_message_id,
                            "task_id": source_task_id,
                        },
                    )
                    self.decision_episodes.append(episode_stub.to_dict())
                    if self.config.experiment_mode.enable_graph_decision_trace:
                        self.graph_revision.create_decision_episode(episode_stub)
                        if coordination_id in self.graph.nodes:
                            self.graph.merge_edge(decision_id, coordination_id, "DECIDES_COORDINATION_RESPONSE", properties={"scope": "coordination_visible", "visibility_scope": "coordination_visible", "coordination_id": coordination_id, "packet_id": packet_id})
                        if source_task_id in self.graph.nodes:
                            self.graph.merge_edge(decision_id, source_task_id, "RESPONDS_FOR_TASK", properties={"scope": "coordination_visible", "visibility_scope": "coordination_visible", "coordination_id": coordination_id, "packet_id": packet_id})
                        if request_message_id in self.graph.nodes:
                            self.graph.merge_edge(decision_id, request_message_id, "RESPONDS_TO_MESSAGE", properties={"scope": "participant_private", "visibility_scope": "participant_private", "coordination_id": coordination_id, "packet_id": packet_id, "participant_ids": [requester_agent_id, responder_agent_id], "visibility_policy_version": VISIBILITY_POLICY_VERSION})
            except Exception:
                LOGGER.warning("coordination response DecisionEpisode graph materialization failed", exc_info=True)
        if write_traces:
            row = self._with_branch_fields({
                "decision_id": decision_id,
                "packet_id": packet_id,
                "related_request_packet_id": request_packet_id,
                "time": current_time,
                "day": self.world.current_day_index,
                "day_index": self.world.current_day_index,
                "round": self.world.current_round,
                "agent_id": responder_agent_id,
                "task_id": source_task_id,
                "coordination_id": coordination_id,
                "communication_id": request_message_id,
                "decision_type": DecisionType.COORDINATION_RESPONSE.value,
                "decision_origin": origin,
                "llm_provider": llm_provider,
                "llm_model": llm_model,
                "llm_mode": llm_mode,
                "selected_action": selected_action,
                "candidate_action_ids": ";".join([str(a.get("action_id") or "") for a in candidates]),
                "decision_mode": self._coordination_decision_mode(origin),
                "validation_status": validation_result.get("status", "materialized") if isinstance(validation_result, dict) else "materialized",
                "llm_raw_output": llm_raw_output,
                "parsed_output": parsed_output,
                "validation_result": validation_result,
                "writeback_ids": ";".join([x for x in [coordination_id, request_message_id, source_task_id, delegated_task_id] if x]),
                "fallback_used": False,
                "fallback_reason": "none",
            })
            if not any(str(existing.get("decision_id") or "") == decision_id and str(existing.get("packet_id") or "") == packet_id for existing in self.decision_trace):
                self.decision_trace.append(row)
            self.subgraph_activation_trace.append(self._with_branch_fields({
                "packet_id": packet_id,
                "decision_id": decision_id,
                "time": current_time,
                "day": self.world.current_day_index,
                "day_index": self.world.current_day_index,
                "round": self.world.current_round,
                "agent_id": responder_agent_id,
                "task_id": source_task_id,
                "decision_type": DecisionType.COORDINATION_RESPONSE.value,
                "selected_node_ids": ";".join(prompt_node_ids),
                "selected_edge_ids": ";".join(prompt_edge_ids),
                "evidence_node_ids": ";".join(prompt_node_ids),
                "evidence_edge_ids": ";".join(prompt_edge_ids),
                "subgraph_node_ids": ";".join(prompt_node_ids),
                "subgraph_edge_ids": ";".join(prompt_edge_ids),
                "node_count": len(prompt_node_ids),
                "edge_count": len(prompt_edge_ids),
            }))
            for crow in getattr(self, "coordination_trace", []) or []:
                if str(crow.get("coordination_id") or "") == str(coordination_id) and str(crow.get("trigger_type") or "") in {"coordination_response", "handoff"}:
                    crow["coordination_response_packet_id"] = packet_id
                    crow["coordination_response_decision_id"] = decision_id
                    crow["related_request_packet_id"] = crow.get("related_request_packet_id") or request_packet_id
        return packet_dict


    def _trace_coordination(self, coordination_id: str, initiator: str, recipient: str, beneficiary: str, task_id: str, old_status: str, new_status: str, trigger_type: str, reason: str, message_id: str, decision_id: str, outcome: str, failure_reason: str, packet_id: str = "", related_request_packet_id: str = "") -> None:
        if not related_request_packet_id:
            related_request_packet_id = packet_id if trigger_type == "coordination_request" else self._coordination_request_packet_id(coordination_id)
        if not packet_id:
            packet_id = related_request_packet_id
        self.coordination_trace.append(
            self._with_branch_fields({
                "day": self.world.current_day_index,
                "round": self.world.current_round,
                "coordination_id": coordination_id,
                "episode_id": coordination_id,
                "initiator": initiator,
                "primary_agent_id": initiator,
                "source_agent_id": initiator,
                "requester_id": initiator,
                "recipient": recipient,
                "backup_agent_id": recipient,
                "target_agent_id": recipient,
                "target_id": recipient,
                "beneficiary": beneficiary,
                "beneficiary_id": beneficiary,
                "beneficiary_child_id": beneficiary,
                "task_id": task_id,
                "pickup_deadline": (self._find_task(task_id).pickup_deadline or self._find_task(task_id).latest_finish) if self._find_task(task_id) is not None else "",
                "latest_safe_departure": (self._find_task(task_id).latest_safe_departure or self._deadline_snapshot(self._find_task(task_id)).get("latest_safe_departure", "")) if self._find_task(task_id) is not None else "",
                "status": new_status,
                "acceptance_status": new_status,
                "handoff_status": outcome,
                "created_at": self.world.current_time_iso() if old_status in {"triggered", "pending"} else "",
                "resolved_at": self.world.current_time_iso() if outcome in {"accepted", "rejected", "committed", "failed", "completed"} else "",
                "old_status": old_status,
                "new_status": new_status,
                "trigger_type": trigger_type,
                "trigger_reason": reason,
                "reason": reason,
                "message_id": message_id,
                "communication_id": message_id,
                "decision_id": decision_id,
                "packet_id": packet_id,
                "related_request_packet_id": related_request_packet_id,
                "coordination_decision_packet_id": packet_id or related_request_packet_id,
                "outcome": outcome,
                "failure_reason": failure_reason,
            })
        )

    # ------------------------------------------------------------------
    # Travel, tasks, route and facility sync
    # ------------------------------------------------------------------
    def sync_environment_graph(self) -> None:
        for route_id in self.world.route_states:
            self.sync_route_node(route_id)
        for facility_id in self.world.facility_states:
            self.sync_facility_node(facility_id)

    def sync_route_node(self, route_id: str) -> None:
        state = self.world.route_states[route_id]
        resolved = self.world.resolve_route_state(route_id, self.world.current_dt)
        self.graph.update_node_properties(
            route_id,
            route_availability=state.route_availability,
            route_reliability=resolved.get("effective_reliability", state.route_reliability),
            baseline_reliability=resolved.get("baseline_reliability", state.route_reliability),
            effective_reliability=resolved.get("effective_reliability", state.route_reliability),
            baseline_travel_time=resolved.get("baseline_travel_time", state.base_travel_minutes),
            effective_travel_time=resolved.get("effective_travel_time", state.base_travel_minutes),
            disruption_severity=state.disruption_severity if resolved.get("temporal_status") == "disrupted" else 0.0,
            travel_time_multiplier=resolved.get("travel_time_multiplier", state.travel_time_multiplier),
            temporal_status=resolved.get("temporal_status", "baseline"),
            active_event_ids=list(resolved.get("active_event_ids", []) or []),
            historical_event_ids=list(resolved.get("historical_event_ids", []) or []),
            valid_from=resolved.get("valid_from", ""),
            valid_until=resolved.get("valid_until", ""),
            route_state_reason=resolved.get("reason", ""),
        )

    def sync_facility_node(self, facility_id: str) -> None:
        state = self.world.facility_states[facility_id]
        self.graph.update_node_properties(
            facility_id,
            facility_availability=state.facility_availability,
            resource_contention=state.resource_contention,
            open_hour=state.open_hour,
            close_hour=state.close_hour,
            open_time=state.open_time,
            close_time=state.close_time,
            services=list(state.services),
            student_arrival_deadline=state.student_arrival_deadline,
            staff_arrival_deadline=state.staff_arrival_deadline,
            staff_shift_end=state.staff_shift_end,
            staff_latest_departure=state.staff_latest_departure,
            pickup_start=state.pickup_start,
            pickup_deadline=state.pickup_deadline,
        )

    def _update_travel_progress(self, now_iso: str) -> None:
        now = parse_dt(now_iso)
        for agent_id, agent in self.agents.items():
            if agent.travel_leg is None:
                continue
            leg = agent.travel_leg
            task = self._find_task(agent.active_task_id) if agent.active_task_id else None
            if parse_dt(leg.arrival_time) > now:
                beneficiary_fields: dict[str, Any] = {}
                if task is not None:
                    beneficiary_fields = self._apply_beneficiary_state_update(agent_id, task, "travel_in_progress")
                    row = self._ensure_task_timing(task, agent_id)
                    self._update_task_timing(
                        task,
                        agent_id=agent_id,
                        status=task.status,
                        travel_in_progress=True,
                        travel_started_at=row.get("travel_started_at") or leg.departure_time,
                        estimated_arrival_at=leg.arrival_time,
                        estimated_travel_minutes=leg.travel_minutes,
                        selected_route_ids=list(leg.route_ids),
                        **beneficiary_fields,
                    )
                continue
            agent.current_place = leg.destination_place
            if task is not None:
                self._update_task_timing(
                    task,
                    agent_id=agent_id,
                    arrival_committed_at=now_iso,
                    travel_in_progress=False,
                    continued_travel_without_llm=False,
                    last_known_place=agent.current_place,
                )
                self._append_travel_progress_row(agent_id, task, "arrival_committed", leg)
                completed = self._complete_task(agent_id, task, completion_reason="travel_arrival", resolution_source="travel_progress")
                agent.travel_leg = None
                if completed:
                    agent.active_task_id = None
            else:
                self._append_travel_progress_row(agent_id, None, "arrival_committed_without_task", leg)
                agent.travel_leg = None
                agent.active_task_id = None

    def _expire_overdue_entities(self, now_iso: str) -> None:
        now = parse_dt(now_iso)
        for agent in self.agents.values():
            for task in list(agent.daily_tasks):
                if task.status not in {"pending", "coordination_pending", "in_progress", "accepted", "pending_physical_arrival", "en_route_to_pickup"}:
                    continue
                if parse_dt(task.latest_finish) < now:
                    owner = task.assigned_to or agent.agent_id
                    failure_reason = self._deadline_failure_reason_for_task(owner, task)
                    owner_agent = self.agents.get(owner)
                    if owner_agent and owner_agent.current_place == task.destination_place:
                        allowed, reason = self.can_auto_complete_at_destination(owner_agent, task, "deadline_scan")
                        self._update_auto_completion_audit(task, owner, "deadline_scan", allowed, reason)
                        if allowed:
                            self._complete_task(owner, task, completion_reason=reason, resolution_source="deadline_scan")
                        else:
                            self._fail_task(owner, task, failure_reason=failure_reason, resolution_source="deadline_scan")
                    else:
                        self._fail_task(owner, task, failure_reason=failure_reason, resolution_source="deadline_scan")
        for episode_id, episode in self.coordination_registry.items():
            if episode.acceptance_status != CoordinationAcceptance.PENDING:
                continue
            if parse_dt(episode.handoff_deadline) < now:
                old_status = episode.acceptance_status.value
                episode.acceptance_status = CoordinationAcceptance.DEFERRED
                self.graph_revision.update_coordination_status(episode_id, CoordinationAcceptance.DEFERRED, note="expired handoff deadline")
                self._trace_coordination(episode_id, episode.requester_id, episode.target_id, episode.beneficiary_id or "", episode.task_id, old_status, "ignored", "coordination_failure", "expired handoff deadline", "", "", "failed", "ignored")
                if self.config.experiment_mode.enable_event_triggered_reflection:
                    self.event_reflection.reflect(
                        self,
                        ReflectionRequest(
                            agent_id=episode.requester_id,
                            trigger_type="coordination_failure",
                            summary=f"Coordination {episode_id} expired before handoff",
                            target_type="coordination",
                            target_id=episode_id,
                            evidence_node_ids=[episode_id, episode.task_id],
                        ),
                    )

    def _deadline_failure_reason_for_task(self, agent_id: str, task: TaskState) -> str:
        agent = self.agents.get(agent_id)
        task_deadline = self._parse_time_or_none(getattr(task, "latest_finish", ""))
        if agent is not None:
            unavailable_until = self._parse_time_or_none(getattr(agent, "unavailable_until", None))
            if unavailable_until is not None and task_deadline is not None and task_deadline <= unavailable_until:
                destination = str(getattr(task, "destination_place", "") or "")
                if not destination or agent.current_place != destination:
                    return "deadline_missed_due_to_branch_unavailability"
        for intent in self.blocked_intents.values():
            if intent.get("agent_id") != agent_id or intent.get("source_task_id") != getattr(task, "task_id", ""):
                continue
            if intent.get("preserve_original_deadline_failure", True):
                return "deadline_missed_due_to_branch_unavailability"
        return "deadline_missed"

    def _clear_agent_unavailability_if_expired(self, agent_id: str, now_iso: str) -> None:
        agent = self.agents[agent_id]
        if agent.unavailable_until and parse_dt(agent.unavailable_until) <= parse_dt(now_iso):
            agent.unavailable_until = None
            agent.unavailable_from = None
            agent.unavailable_reason = None

    def _find_task(self, task_id: str | None) -> TaskState | None:
        if task_id is None:
            return None
        for agent in self.agents.values():
            for task in agent.daily_tasks:
                if task.task_id == task_id:
                    return task
        return None


    def record_claim_correction(self, correcting_claim_id: str, corrected_claim_id: str, source_type: str, source_id: str) -> None:
        corrected = self.graph.nodes.get(corrected_claim_id)
        correcting = self.graph.nodes.get(correcting_claim_id)
        if not corrected or not correcting:
            return
        old_status = corrected.properties.get("status", "")
        new_status = corrected.properties.get("status", ClaimStatus.OBSOLETE.value)
        for agent_id, agent in self.agents.items():
            if corrected_claim_id not in agent.known_claim_ids and correcting_claim_id not in agent.known_claim_ids:
                continue
            old_edges = [edge for edge in self.graph.find_edges(source=agent_id, target=corrected_claim_id, owner_agent_id=agent_id, scope="belief") if edge.type in {"BELIEVES", "DOUBTS", "AWARE_OF"}]
            old_conf = float(old_edges[0].properties.get("confidence", 0.0)) if old_edges else 0.0
            old_belief = old_edges[0].properties.get("belief_status", old_edges[0].type.lower()) if old_edges else "aware"
            if self.config.experiment_mode.enable_belief_overlay:
                self.overlay.doubts(agent_id, corrected_claim_id, confidence=max(0.25, 1.0 - old_conf), last_updated_at=self.world.current_time_iso())
                self.overlay.believes(agent_id, correcting_claim_id, confidence=float(correcting.properties.get("confidence", 0.75)), status=correcting.properties.get("status", "supported"), last_updated_at=self.world.current_time_iso())
            if correcting_claim_id not in agent.known_claim_ids:
                agent.known_claim_ids.append(correcting_claim_id)
            self.belief_trace.append(
                {
                    "day": self.world.current_day_index,
                    "round": self.world.current_round,
                    "agent_id": agent_id,
                    "claim_id": corrected_claim_id,
                    "old_belief_status": old_belief,
                    "new_belief_status": "corrected_by_higher_reliability_source",
                    "old_confidence": old_conf,
                    "new_confidence": max(0.25, 1.0 - old_conf),
                    "reason": f"claim superseded by {correcting_claim_id}",
                    "source_id": source_id,
                    "source_type": source_type,
                    "evidence_node_ids": [corrected_claim_id, correcting_claim_id],
                    "evidence_edge_ids": [edge.id for edge in self.graph.find_edges(edge_type="CORRECTS", source=correcting_claim_id, target=corrected_claim_id)],
                    "used_in_plan": False,
                }
            )
        if self.config.experiment_mode.enable_event_triggered_reflection:
            focal_agents = [aid for aid, agent in self.agents.items() if corrected_claim_id in agent.known_claim_ids or correcting_claim_id in agent.known_claim_ids]
            if not focal_agents:
                focal_agents = list(self.agents.keys())[:4]
            for focal_agent in focal_agents[:8]:
                self.event_reflection.reflect(
                    self,
                    ReflectionRequest(
                        agent_id=focal_agent,
                        trigger_type="claim_correction",
                        summary=f"Claim {corrected_claim_id} was superseded by {correcting_claim_id}",
                        target_type="claim",
                        target_id=correcting_claim_id,
                        evidence_node_ids=[corrected_claim_id, correcting_claim_id],
                        evidence_edge_ids=[edge.id for edge in self.graph.find_edges(edge_type="CORRECTS", source=correcting_claim_id, target=corrected_claim_id)],
                    ),
                )

        self.maintenance_trace.append(
            {
                "day": self.world.current_day_index,
                "round": self.world.current_round,
                "agent_id": "system",
                "trigger_type": "claim_correction",
                "action_type": "supersede_claim",
                "created_node_id": "",
                "updated_node_id": corrected_claim_id,
                "updated_edge_id": "",
                "target_type": "KnowledgeClaim",
                "target_id": corrected_claim_id,
                "old_status": old_status,
                "new_status": new_status,
                "old_score": corrected.properties.get("source_reliability", ""),
                "new_score": correcting.properties.get("source_reliability", ""),
                "reason": f"{correcting_claim_id} corrected {corrected_claim_id}",
                "evidence_node_ids": [corrected_claim_id, correcting_claim_id],
                "evidence_edge_ids": [edge.id for edge in self.graph.find_edges(edge_type="CORRECTS", source=correcting_claim_id, target=corrected_claim_id)],
            }
        )

    # ------------------------------------------------------------------
    # Query helpers for routing, subgraphs and developer mode
    # ------------------------------------------------------------------
    def next_relevant_task(self, agent_id: str) -> TaskState | None:
        agent_id = resolve_agent_id(agent_id, self.agents)
        agent = self.agents[agent_id]
        pending_statuses = {"pending", "in_progress", "accepted", "pending_physical_arrival", "en_route_to_pickup"}
        pending = []
        for task in agent.daily_tasks:
            if task.assigned_to != agent_id or task.status not in pending_statuses:
                continue
            if task.status in {"accepted", "pending_physical_arrival", "en_route_to_pickup"}:
                try:
                    if self.world.current_dt < parse_dt(task.earliest_start):
                        continue
                except Exception:
                    pass
            pending.append(task)
        if not pending:
            return None
        pending.sort(key=lambda t: (t.latest_finish, -t.priority_level))
        return pending[0]

    def responsibilities_for_agent(self, agent_id: str) -> list[dict[str, Any]]:
        agent_id = resolve_agent_id(agent_id, self.agents)
        items: list[dict[str, Any]] = []
        for edge in self.graph.find_edges(edge_type="RESPONSIBLE_FOR", source=agent_id):
            node = self.graph.nodes.get(edge.target)
            if node:
                items.append({"responsibility_id": node.id, **node.properties})
        return items

    def available_backups_for_task(self, task: TaskState | None) -> list[dict[str, Any]]:
        if task is None or not task.beneficiary_id:
            return []
        matches: list[dict[str, Any]] = []
        latest = parse_dt(task.latest_finish)
        for resp in self.scenario_runtime.responsibilities.values():
            if resp.beneficiary_id != task.beneficiary_id:
                continue
            if resp.task_template.get("task_type") != task.task_type:
                continue
            for backup_id in resp.backup_agent_ids:
                if backup_id not in self.agents:
                    continue
                backup = self.agents[backup_id]
                available_now = not is_agent_unavailable(backup, self.world.current_dt)
                route_ids, travel_minutes, reliability = self.world.pathfind(backup.current_place, task.destination_place)
                can_arrive = travel_minutes < 9999 and (self.world.current_dt + timedelta(minutes=travel_minutes)) <= latest
                role_score = 0.85 if "backup" in backup.role_tags or backup.archetype in {"flex_worker", "community_staff"} else 0.65
                feasibility = 0.0
                if available_now and can_arrive:
                    feasibility = min(0.95, 0.55 + 0.35 * reliability + 0.10 * role_score)
                elif can_arrive:
                    feasibility = 0.35
                matches.append(
                    {
                        "agent_id": backup_id,
                        "role_match_score": role_score,
                        "substitution_cost": max(0.1, 1.0 - task.transferability),
                        "delegation_feasibility": round(feasibility, 4),
                        "available": available_now,
                        "unavailable_until": backup.unavailable_until or "",
                        "can_arrive_before_deadline": can_arrive,
                        "travel_minutes_to_task": travel_minutes,
                        "route_reliability_to_task": reliability,
                        "route_ids_to_task": route_ids,
                    }
                )
        matches.sort(key=lambda item: (item["delegation_feasibility"], item["role_match_score"], -item["substitution_cost"]), reverse=True)
        return matches

    def _parse_time_or_none(self, value: Any) -> datetime | None:
        if not value:
            return None
        try:
            return parse_dt(str(value))
        except Exception:
            return None

    def _agent_unavailability_constraint(self, agent_id: str, task: TaskState | None = None) -> dict[str, Any]:
        """Return the active hard unavailability constraint for an agent.

        The constraint is derived from engine state first, then enriched with
        graph claim/event evidence when available.  It is intentionally generic:
        the caller decides which intent/action is blocked.  No production logic
        here depends on any specific fixture agents, places, or task ids.
        """

        try:
            agent_id = resolve_agent_id(agent_id, self.agents)
        except Exception:
            return {}
        agent = self.agents.get(agent_id)
        if agent is None or not getattr(agent, "unavailable_until", None):
            return {}
        unavailable_until = self._parse_time_or_none(agent.unavailable_until)
        if unavailable_until is None or self.world.current_dt >= unavailable_until:
            return {}
        unavailable_from = self._parse_time_or_none(getattr(agent, "unavailable_from", None))
        if unavailable_from is not None and self.world.current_dt < unavailable_from:
            return {}

        claim_ids: list[str] = []
        event_ids: list[str] = []
        for node in self.graph.find_nodes(label="KnowledgeClaim"):
            props = node.properties or {}
            related_agent = props.get("related_agent") or props.get("related_agent_id")
            if related_agent != agent_id:
                continue
            if props.get("claim_type") != "agent_unavailability" and "unavailable" not in str(props.get("proposition", "")).lower():
                continue
            related_event = props.get("related_event") or props.get("related_event_id")
            if task is not None and related_event:
                try:
                    if not self.event_overlaps_task_decision_window(related_event, task, self.world.current_dt, int(getattr(task, "estimated_travel_minutes", 0) or 0)):
                        continue
                except Exception:
                    pass
            claim_ids.append(node.id)
            if related_event:
                event_ids.append(str(related_event))
        for node in self.graph.find_nodes(label="AgentAvailabilityBelief"):
            props = node.properties or {}
            if props.get("agent_id") != agent_id:
                continue
            if str(props.get("available", "")).lower() in {"true", "1", "yes"}:
                continue
            event_id = props.get("event_id") or props.get("related_event_id")
            if event_id:
                event_ids.append(str(event_id))
            claim_id = props.get("claim_id")
            if claim_id:
                claim_ids.append(str(claim_id))
        event_id = list(dict.fromkeys(event_ids))[0] if event_ids else ""
        blocked_until = unavailable_until.isoformat()
        unavailable_from_iso = unavailable_from.isoformat() if unavailable_from else ""
        return {
            "active": True,
            "affected_agent_id": agent_id,
            "task_id": getattr(task, "task_id", "") if task is not None else "",
            "task_name": getattr(task, "name", "") if task is not None else "",
            "event_id": event_id,
            "event_ids": list(dict.fromkeys(event_ids)),
            "claim_ids": list(dict.fromkeys(claim_ids)),
            "related_event_ids": list(dict.fromkeys(event_ids)),
            "related_claim_ids": list(dict.fromkeys(claim_ids)),
            "reason": getattr(agent, "unavailable_reason", None) or "agent_unavailable_until",
            "blocked_until": blocked_until,
            "unavailable_from": unavailable_from_iso,
            "unavailable_until": blocked_until,
            "resume_after": blocked_until,
            "blocked_actions": ["travel_now"],
            "constraint_type": "hard_agent_unavailability",
            "preserve_original_deadline_failure": True,
        }

    def _blocked_intent_id_for_task(self, agent_id: str, task_id: str) -> str:
        return f"blocked_intent_{agent_id}_{task_id}".replace(" ", "_")

    def _append_blocked_intent_trace(self, intent: dict[str, Any], status: str, reason: str = "", previous_status: str = "", recovery_task_id: str = "", notes: str = "") -> None:
        self.blocked_intent_trace.append(self._with_branch_fields({
            "day": self.world.current_day_index,
            "round": self.world.current_round,
            "time": self.world.current_time_iso(),
            "sim_time": self.world.current_time_iso(),
            "blocked_intent_id": intent.get("blocked_intent_id", ""),
            "agent_id": intent.get("agent_id", ""),
            "source_task_id": intent.get("source_task_id", ""),
            "task_id": intent.get("source_task_id", ""),
            "task_name": intent.get("task_name", ""),
            "blocked_by_event_id": intent.get("blocked_by_event_id", ""),
            "blocked_until": intent.get("blocked_until", ""),
            "resume_after": intent.get("resume_after", ""),
            "original_deadline": intent.get("original_deadline", ""),
            "intended_action": intent.get("intended_action", ""),
            "intended_destination": intent.get("intended_destination", ""),
            "preserve_original_deadline_failure": intent.get("preserve_original_deadline_failure", True),
            "status": status,
            "previous_status": previous_status,
            "reason": reason or intent.get("reason", ""),
            "recovery_task_id": recovery_task_id or intent.get("recovery_task_id", ""),
            "notes": notes,
        }))

    def _register_blocked_intent(self, agent_id: str, task: TaskState, parameters: dict[str, Any], decision_id: str = "") -> dict[str, Any]:
        blocked_until = str(parameters.get("blocked_until") or parameters.get("resume_after") or "")
        if not blocked_until:
            constraint = self._agent_unavailability_constraint(agent_id, task)
            blocked_until = str(constraint.get("blocked_until") or constraint.get("resume_after") or "")
        intent_id = str(parameters.get("blocked_intent_id") or self._blocked_intent_id_for_task(agent_id, task.task_id))
        previous = dict(self.blocked_intents.get(intent_id, {}) or {})
        intent = {
            **previous,
            "blocked_intent_id": intent_id,
            "agent_id": agent_id,
            "source_task_id": task.task_id,
            "task_name": task.name,
            "blocked_by_event_id": str(parameters.get("blocked_by_event_id") or parameters.get("event_id") or ""),
            "blocked_until": blocked_until,
            "resume_after": str(parameters.get("resume_after") or blocked_until),
            "original_deadline": task.latest_finish,
            "intended_action": str(parameters.get("intended_action") or "travel_now"),
            "intended_destination": str(parameters.get("intended_destination") or task.destination_place or ""),
            "preserve_original_deadline_failure": bool(parameters.get("preserve_original_deadline_failure", True)),
            "status": "blocked",
            "reason": str(parameters.get("reason") or "blocked_by_unavailability"),
            "created_at": previous.get("created_at") or self.world.current_time_iso(),
            "updated_at": self.world.current_time_iso(),
            "decision_id": decision_id or previous.get("decision_id", ""),
        }
        self.blocked_intents[intent_id] = intent
        if previous.get("status") != "blocked":
            self._append_blocked_intent_trace(intent, "blocked", previous_status=str(previous.get("status", "")))
        return intent

    def _source_task_satisfied(self, agent_id: str, task: TaskState | None, intended_destination: str) -> bool:
        if intended_destination and self.agents.get(agent_id) and self.agents[agent_id].current_place == intended_destination:
            return True
        return bool(task is not None and task.status == "completed")

    def _make_recovery_task_from_blocked_intent(self, intent: dict[str, Any], source_task: TaskState) -> TaskState | None:
        import copy as _copy

        agent_id = str(intent.get("agent_id") or "")
        agent = self.agents.get(agent_id)
        destination = str(intent.get("intended_destination") or getattr(source_task, "destination_place", "") or "")
        if agent is None or not destination:
            return None
        if agent.current_place == destination:
            return None
        recovery_task = _copy.deepcopy(source_task)
        recovery_task.task_id = f"recovery_{source_task.task_id}_{short_id('intent')}"
        recovery_task.name = f"Recovery: {source_task.name}"
        recovery_task.status = "pending"
        recovery_task.assigned_to = agent_id
        recovery_task.source_task_id = source_task.task_id
        recovery_task.delegated_task_id = ""
        recovery_task.delegated_to = ""
        recovery_task.coordination_id = getattr(source_task, "coordination_id", "")
        recovery_task.destination_place = destination
        recovery_task.origin_place = agent.current_place
        # Recovery is a post-constraint target-state objective.  It must not
        # inherit the source facility's close-time gate; otherwise a legitimate
        # late departure from a closed/overtime origin can reach the target
        # state yet fail the recovery objective as "facility_closed".
        recovery_task.facility_id = ""
        recovery_task.arrival_deadline = ""
        recovery_task.deadline_type = "blocked_intent_recovery"
        recovery_task.earliest_start = self.world.current_time_iso()
        try:
            route_ids, travel_minutes, reliability = self.world.pathfind(agent.current_place, destination)
        except Exception:
            route_ids, travel_minutes, reliability = [], 30, 0.0
        buffer_minutes = max(int(getattr(self.config.simulation, "tick_minutes", 10) or 10), int(travel_minutes if travel_minutes < 9999 else 30))
        recovery_task.latest_finish = (self.world.current_dt + timedelta(minutes=buffer_minutes + 30)).isoformat()
        recovery_task.deadline_time = recovery_task.latest_finish
        recovery_task.selected_route_ids = list(route_ids or [])
        recovery_task.route_reliability = float(reliability or 0.0)
        recovery_task.current_plan_note = (
            "Blocked-intent recovery after hard constraint release; "
            f"source_task_id={source_task.task_id}; preserve_original_deadline_failure=true"
        )
        recovery_task.blocking_reason = "recovery_after_constraint_release"
        # Recovery objectives should not inherit a missed pickup deadline from
        # the source.  They are post-constraint execution objectives.
        if self._is_pickup_task(recovery_task):
            recovery_task.pickup_deadline = recovery_task.latest_finish
        agent.daily_tasks.append(recovery_task)
        self.graph_revision.sync_task(recovery_task, agent_id, self.world.current_day_index)
        self._ensure_task_timing(recovery_task, agent_id, self.world.current_day_index)
        self._update_task_timing(
            recovery_task,
            agent_id=agent_id,
            status="pending",
            source_task_id=source_task.task_id,
            recovery_objective=True,
            recovery_source="blocked_intent_release",
            blocked_intent_id=intent.get("blocked_intent_id", ""),
            preserve_original_deadline_failure=True,
            original_task_status=getattr(source_task, "status", ""),
            original_failure_reason=getattr(source_task, "blocking_reason", ""),
            intended_destination=destination,
            resume_after=intent.get("resume_after", ""),
        )
        self._append_task_trace(agent_id, recovery_task, "pending", completion_reason="recovery_objective_requeued", resolution_source="blocked_intent_release")
        return recovery_task

    def _release_blocked_intents_for_agent(self, agent_id: str) -> None:
        now = self.world.current_dt
        for intent_id, intent in list(self.blocked_intents.items()):
            if intent.get("agent_id") != agent_id:
                continue
            if str(intent.get("status") or "") not in {"blocked", "released"}:
                continue
            blocked_until = self._parse_time_or_none(intent.get("blocked_until") or intent.get("resume_after"))
            if blocked_until is not None and now < blocked_until:
                continue
            source_task = self._find_task(str(intent.get("source_task_id") or ""))
            destination = str(intent.get("intended_destination") or "")
            previous_status = str(intent.get("status") or "")
            if self._source_task_satisfied(agent_id, source_task, destination):
                intent["status"] = "recovered" if source_task is not None and getattr(source_task, "status", "") != "completed" else "completed"
                intent["updated_at"] = self.world.current_time_iso()
                self.blocked_intents[intent_id] = intent
                self._append_blocked_intent_trace(intent, intent["status"], reason="target_state_already_satisfied", previous_status=previous_status)
                continue
            if source_task is None:
                intent["status"] = "obsolete"
                intent["updated_at"] = self.world.current_time_iso()
                self.blocked_intents[intent_id] = intent
                self._append_blocked_intent_trace(intent, "obsolete", reason="source_task_missing", previous_status=previous_status)
                continue
            recovery_task_id = str(intent.get("recovery_task_id") or "")
            if recovery_task_id and self._find_task(recovery_task_id) is not None:
                intent["status"] = "requeued"
                intent["updated_at"] = self.world.current_time_iso()
                self.blocked_intents[intent_id] = intent
                continue
            recovery_task = self._make_recovery_task_from_blocked_intent(intent, source_task)
            if recovery_task is None:
                intent["status"] = "obsolete"
                reason = "no_remaining_target_state" if destination and self.agents.get(agent_id) and self.agents[agent_id].current_place == destination else "no_recovery_target"
                intent["updated_at"] = self.world.current_time_iso()
                self.blocked_intents[intent_id] = intent
                self._append_blocked_intent_trace(intent, "obsolete", reason=reason, previous_status=previous_status)
                continue
            intent["status"] = "requeued"
            intent["recovery_task_id"] = recovery_task.task_id
            intent["updated_at"] = self.world.current_time_iso()
            self.blocked_intents[intent_id] = intent
            self._append_blocked_intent_trace(intent, "requeued", reason="constraint_released_recovery_objective_created", previous_status=previous_status, recovery_task_id=recovery_task.task_id)

    def _event_window_for_id(self, event_id: str) -> tuple[datetime | None, datetime | None]:
        node = self.graph.nodes.get(event_id)
        if node:
            start = self._parse_time_or_none(node.properties.get("starts_at"))
            end = self._parse_time_or_none(node.properties.get("ends_at"))
            return start, end
        scheduled = self.event_manager.events.get(event_id)
        if scheduled:
            return self._parse_time_or_none(scheduled.state.starts_at), self._parse_time_or_none(scheduled.state.ends_at)
        return None, None

    @staticmethod
    def _intervals_overlap(a_start: datetime, a_end: datetime, b_start: datetime, b_end: datetime) -> bool:
        return a_start <= b_end and b_start <= a_end

    def event_overlaps_task_decision_window(self, event: Any, task: TaskState | None, current_time: datetime | None = None, estimated_travel_minutes: int = 0) -> bool:
        if task is None:
            return False
        current_time = current_time or self.world.current_dt
        event_id = getattr(event, "event_id", None) or str(event)
        event_start, event_end = self._event_window_for_id(event_id)
        if event_start is None:
            return True
        event_end = event_end or event_start + timedelta(hours=24)
        task_start = self._parse_time_or_none(task.earliest_start) or current_time
        task_end = self._parse_time_or_none(task.latest_finish) or task_start
        travel_buffer = timedelta(minutes=max(0, int(estimated_travel_minutes or 0)) + 15)
        travel_window_start = min(task_start, max(current_time, task_end - travel_buffer))
        task_window_overlap = self._intervals_overlap(event_start, event_end, travel_window_start, task_end)
        horizon_minutes = int(getattr(self.config.belief_revision, "planning_horizon_minutes", 120) or 120)
        horizon_end = current_time + timedelta(minutes=horizon_minutes)
        if task_start > horizon_end and not task_window_overlap:
            return False
        immediate_window_end = min(task_end, horizon_end)
        if immediate_window_end < current_time:
            immediate_window_end = task_end
        return task_window_overlap or self._intervals_overlap(event_start, event_end, current_time, immediate_window_end)

    def _claim_metadata(self, claim_id: str) -> dict[str, Any]:
        node = self.graph.nodes.get(claim_id)
        props = dict(node.properties) if node else {}
        return {
            "status": props.get("status", ""),
            "confidence": float(props.get("confidence", 0.0) or 0.0),
            "updated_at": props.get("updated_at") or props.get("last_updated_at") or props.get("created_at") or self.world.current_time_iso(),
            "related_event": props.get("related_event") or props.get("related_event_id"),
            "related_route": props.get("related_route") or props.get("related_route_id"),
            "related_agent": props.get("related_agent") or props.get("related_agent_id"),
            "claim_type": props.get("claim_type", ""),
        }

    def evaluate_claim_review_need(self, agent_id: str, task: TaskState | None, claim_ids: list[str] | None, event_ids: list[str] | None = None) -> dict[str, Any]:
        agent = self.agents.get(agent_id)
        claim_ids = list(dict.fromkeys(claim_ids or []))
        if agent is None or task is None or not claim_ids:
            return {"needed": False, "reason": "no_relevant_claim", "already_reviewed_claim_ids": [], "new_or_updated_claim_ids": [], "reviewed_claim_ids": [], "cooldown_active": False, "state_key": "", "suppressed_claim_ids": []}
        state = agent.claim_review_state if isinstance(agent.claim_review_state, dict) else {}
        agent.claim_review_state = state
        now_iso = self.world.current_time_iso()
        now_dt = self.world.current_dt
        cooldown_minutes = int(getattr(self.config.belief_revision, "cooldown_minutes", 60) or 60)
        epsilon = float(getattr(self.config.belief_revision, "confidence_epsilon", 0.05) or 0.05)
        already: list[str] = []
        needed_claims: list[str] = []
        suppressed: list[str] = []
        reasons: list[str] = []
        cooldown_active = False
        state_keys: list[str] = []
        for claim_id in claim_ids:
            meta = self._claim_metadata(claim_id)
            event_id = meta.get("related_event") or (event_ids[0] if event_ids else "")
            if event_id:
                travel_minutes = int(getattr(task, "estimated_travel_minutes", 0) or 0) if str(getattr(task, "estimated_travel_minutes", "") or "").isdigit() else 0
                if not self.event_overlaps_task_decision_window(event_id, task, now_dt, travel_minutes):
                    suppressed.append(claim_id)
                    reasons.append("no_event_task_overlap")
                    continue
            entry = dict(state.get(claim_id, {}) or {})
            task_reviews = dict(entry.get("task_reviews", {}) or {})
            task_key = task.task_id or "no_task"
            prior = dict(task_reviews.get(task_key, {}) or {})
            state_keys.append(f"{agent_id}:{claim_id}:{task_key}")
            status_changed = bool(prior and prior.get("claim_status_seen") != meta["status"])
            confidence_changed = bool(prior and abs(float(prior.get("claim_confidence_seen", 0.0) or 0.0) - meta["confidence"]) > epsilon)
            updated_changed = bool(prior and str(prior.get("claim_updated_at_seen", "")) != str(meta.get("updated_at", "")))
            reviewed_at = self._parse_time_or_none(prior.get("reviewed_at"))
            claim_updated_at = self._parse_time_or_none(meta.get("updated_at"))
            if not prior:
                needed_claims.append(claim_id)
                reasons.append("new_claim" if not entry else "newly_relevant_task")
                continue
            if status_changed or confidence_changed or updated_changed or str(meta["status"]).lower() in {"corrected", "superseded", "obsolete"}:
                needed_claims.append(claim_id)
                reasons.append("claim_changed")
                continue
            already.append(claim_id)
            if reviewed_at and (now_dt - reviewed_at).total_seconds() < cooldown_minutes * 60:
                cooldown_active = True
                suppressed.append(claim_id)
                reasons.append("cooldown")
            else:
                suppressed.append(claim_id)
                reasons.append("already_reviewed")
        needed = bool(needed_claims)
        reason = ";".join(dict.fromkeys(reasons)) if reasons else ("needs_review" if needed else "already_reviewed")
        return {
            "needed": needed,
            "claim_review_needed": needed,
            "reason": reason,
            "claim_review_reason": reason,
            "already_reviewed_claim_ids": list(dict.fromkeys(already)),
            "new_or_updated_claim_ids": list(dict.fromkeys(needed_claims)),
            "reviewed_claim_ids": list(dict.fromkeys(already + needed_claims)),
            "cooldown_active": cooldown_active,
            "claim_review_cooldown_active": cooldown_active,
            "state_key": ";".join(state_keys[:3]),
            "claim_review_state_key": ";".join(state_keys[:3]),
            "suppressed_claim_ids": list(dict.fromkeys(suppressed)),
            "claim_review_suppressed_claim_ids": list(dict.fromkeys(suppressed)),
        }

    def record_claim_review_state(self, agent_id: str, claim_id: str, task: TaskState | None, decision_id: str, reason: str = "") -> None:
        agent = self.agents.get(agent_id)
        if agent is None or not claim_id:
            return
        meta = self._claim_metadata(claim_id)
        state = agent.claim_review_state if isinstance(agent.claim_review_state, dict) else {}
        entry = dict(state.get(claim_id, {}) or {})
        task_ids = list(dict.fromkeys([*(entry.get("task_ids", []) or []), *(([task.task_id] if task else []))]))
        route_ids = list(dict.fromkeys([*(entry.get("route_ids", []) or []), *((task.selected_route_ids if task else []) or []), *([meta.get("related_route")] if meta.get("related_route") else [])]))
        entry.update({
            "reviewed_at": self.world.current_time_iso(),
            "task_ids": task_ids,
            "route_ids": route_ids,
            "claim_status_seen": meta["status"],
            "claim_confidence_seen": meta["confidence"],
            "claim_updated_at_seen": meta["updated_at"],
            "acted_on_decision_id": decision_id,
            "last_trigger_reason": reason,
        })
        task_reviews = dict(entry.get("task_reviews", {}) or {})
        if task is not None:
            task_reviews[task.task_id] = {
                "reviewed_at": self.world.current_time_iso(),
                "claim_status_seen": meta["status"],
                "claim_confidence_seen": meta["confidence"],
                "claim_updated_at_seen": meta["updated_at"],
                "acted_on_decision_id": decision_id,
                "last_trigger_reason": reason,
            }
        entry["task_reviews"] = task_reviews
        state[claim_id] = entry
        agent.claim_review_state = state

    def relevant_claim_ids_for_task(self, agent_id: str, task: TaskState | None) -> list[str]:
        if task is None:
            return []
        candidate_route_ids: list[str] = []
        try:
            for candidate in self.world.route_candidates(self.agents[agent_id].current_place, task.destination_place, max_candidates=6):
                candidate_route_ids.extend(candidate.get("route_ids", []))
        except Exception:
            path_route_ids, _, _ = self.world.pathfind(self.agents[agent_id].current_place, task.destination_place)
            candidate_route_ids = path_route_ids
        route_set = set(candidate_route_ids)
        event_set = set(self.relevant_event_ids_for_task(task))
        active_route_ids = {rid for rid in route_set if self.world.resolve_route_state(rid, self.world.current_dt).get("temporal_status") == "disrupted"}
        results: list[str] = []
        for node in self.graph.find_nodes(label="KnowledgeClaim"):
            if node.properties.get("status") == ClaimStatus.OBSOLETE.value:
                continue
            temporal_status = str(node.properties.get("temporal_status") or "").lower()
            related_route = node.properties.get("related_route") or node.properties.get("related_route_id")
            related_event = node.properties.get("related_event") or node.properties.get("related_event_id")
            related_agent = node.properties.get("related_agent") or node.properties.get("related_agent_id")
            # Route-disruption claims with expired temporal scope remain in KGC,
            # but are no longer current evidence for hard route constraints.
            if temporal_status == "expired" and related_route:
                continue
            if related_route and related_route in active_route_ids:
                results.append(node.id)
                continue
            if related_event and related_event in event_set:
                results.append(node.id)
                continue
            if related_agent and related_agent == task.assigned_to:
                if related_event and not self.event_overlaps_task_decision_window(related_event, task, self.world.current_dt, int(getattr(task, "estimated_travel_minutes", 0) or 0)):
                    continue
                results.append(node.id)
        return list(dict.fromkeys(results))[:6]

    def relevant_event_ids_for_task(self, task: TaskState | None) -> list[str]:
        if task is None:
            return []
        origin = self.agents[task.assigned_to].current_place if task.assigned_to and task.assigned_to in self.agents else task.destination_place
        candidate_route_ids: list[str] = []
        try:
            for candidate in self.world.route_candidates(origin, task.destination_place, max_candidates=6):
                candidate_route_ids.extend(candidate.get("route_ids", []))
        except Exception:
            path_route_ids, _, _ = self.world.pathfind(origin, task.destination_place)
            candidate_route_ids = path_route_ids
        route_set = set(candidate_route_ids)
        active_route_event_ids = set(event_id for ids in self._route_event_ids_for_routes(list(route_set)).values() for event_id in ids)
        results: list[str] = []
        for node in self.graph.find_nodes(label="Event"):
            affected_targets = [edge.target for edge in self.graph.find_edges(source=node.id, edge_type="AFFECTS")]
            route_hit = any(route_id in affected_targets for route_id in route_set)
            place_hit = task.destination_place in affected_targets
            agent_hit = bool(task.assigned_to and task.assigned_to in affected_targets)
            if route_hit and node.id not in active_route_event_ids:
                continue
            if (route_hit or place_hit or agent_hit) and self.event_overlaps_task_decision_window(node.id, task, self.world.current_dt, int(getattr(task, "estimated_travel_minutes", 0) or 0)):
                results.append(node.id)
        return list(dict.fromkeys(results))[:6]

    def availability_disruption_summary(self, agent_id: str, task: TaskState | None) -> dict[str, Any]:
        if task is None:
            return {}
        active_constraint = self._agent_unavailability_constraint(agent_id, task)
        claim_ids: list[str] = []
        event_ids: list[str] = []
        for node in self.graph.find_nodes(label="KnowledgeClaim"):
            related_agent = node.properties.get("related_agent") or node.properties.get("related_agent_id")
            if related_agent != (task.assigned_to or agent_id):
                continue
            related_event = node.properties.get("related_event") or node.properties.get("related_event_id")
            if related_event and not self.event_overlaps_task_decision_window(related_event, task, self.world.current_dt, int(getattr(task, "estimated_travel_minutes", 0) or 0)):
                continue
            if node.properties.get("claim_type") == "agent_unavailability" or "unavailable" in str(node.properties.get("proposition", "")).lower():
                claim_ids.append(node.id)
                if related_event:
                    event_ids.append(related_event)
        if active_constraint:
            unique_claim_ids = list(dict.fromkeys(list(active_constraint.get("claim_ids", []) or []) + claim_ids))
            unique_event_ids = list(dict.fromkeys(list(active_constraint.get("event_ids", []) or []) + event_ids))
            active_constraint.update({
                "claim_ids": unique_claim_ids,
                "event_ids": unique_event_ids,
                "related_claim_ids": unique_claim_ids,
                "related_event_ids": unique_event_ids,
            })
            if unique_event_ids and not active_constraint.get("event_id"):
                active_constraint["event_id"] = unique_event_ids[0]
            return active_constraint
        if not claim_ids:
            return {}
        unique_claim_ids = list(dict.fromkeys(claim_ids))
        unique_event_ids = list(dict.fromkeys(event_ids))
        return {
            "affected_agent_id": task.assigned_to,
            "task_id": task.task_id,
            "task_name": task.name,
            "claim_ids": unique_claim_ids,
            "event_ids": unique_event_ids,
            "related_claim_ids": unique_claim_ids,
            "related_event_ids": unique_event_ids,
            "reason": "agent_unavailability_overlaps_task_window",
        }

    def validate_event_injection(self, payload: dict[str, Any]) -> dict[str, Any]:
        events = list(payload.get("events", []) or [])
        if not events:
            events = [payload]
        focus = dict(payload.get("expected_focus", {}) or {})
        route_ids: list[str] = []
        agent_ids: list[str] = []
        for event in events:
            if event.get("route_id"):
                route_ids.append(event["route_id"])
            route_ids.extend(event.get("route_ids", []) or [])
            if event.get("agent_id"):
                agent_ids.append(event["agent_id"])
        primary = focus.get("primary_agent")
        backups = list(focus.get("backup_agents", []) or [])
        if primary:
            agent_ids.append(primary)
        agent_ids.extend(backups)
        route_ids = list(dict.fromkeys(route_ids))
        agent_ids = list(dict.fromkeys(agent_ids))
        missing_routes = [rid for rid in route_ids if rid not in self.world.route_states]
        missing_agents = [aid for aid in agent_ids if aid not in self.agents]
        scenario_order = [str(route.get("id")) for route in self.scenario_runtime.raw.get("routes", []) if route.get("id")]
        aliases = {rid: f"R{idx:02d}" for idx, rid in enumerate(scenario_order, start=1)}
        route_checks: list[dict[str, Any]] = []
        for route_id in route_ids:
            state = self.world.route_states.get(route_id)
            route_def = self.world.route_defs.get(route_id, {})
            route_checks.append({
                "route_id": route_id,
                "route_no": aliases.get(route_id, ""),
                "exists": state is not None,
                "route_exists": state is not None,
                "route_name": route_def.get("name", route_id),
                "source_place": state.source_place if state else "",
                "target_place": state.target_place if state else "",
                "base_travel_minutes": state.base_travel_minutes if state else "",
            })
        focus_path_checks: list[dict[str, Any]] = []
        beneficiary = focus.get("beneficiary")
        for agent_id in agent_ids:
            if agent_id not in self.agents:
                continue
            agent = self.agents[agent_id]
            tasks = [task for task in agent.daily_tasks if task.status in {"pending", "in_progress", "coordination_pending"}]
            if beneficiary:
                tasks = [task for task in tasks if task.beneficiary_id == beneficiary] or tasks
            for task in tasks:
                try:
                    candidates = self.world.route_candidates(agent.current_place, task.destination_place, max_candidates=6)
                except Exception:
                    path, travel, rel = self.world.pathfind(agent.current_place, task.destination_place)
                    candidates = [{"route_ids": path, "travel_minutes": travel, "reliability": rel}]
                used = sorted({rid for cand in candidates for rid in cand.get("route_ids", []) if rid in set(route_ids)})
                focus_path_checks.append({
                    "agent_id": agent_id,
                    "task_id": task.task_id,
                    "task_name": task.name,
                    "beneficiary_id": task.beneficiary_id,
                    "origin_place": agent.current_place,
                    "destination_place": task.destination_place,
                    "candidate_route_ids": [cand.get("route_ids", []) for cand in candidates],
                    "target_route_ids_used": used,
                    "target_route_used": bool(used),
                    "task_window": f"{task.earliest_start}-{task.latest_finish}",
                })
        warnings: list[str] = []
        if missing_routes:
            warnings.append(f"Missing route ids: {missing_routes}")
        if missing_agents:
            warnings.append(f"Missing agent ids: {missing_agents}")
        if route_ids and not any(check.get("target_route_used") for check in focus_path_checks):
            warnings.append("No focus agent pending-task candidate path uses the injected route ids at this checkpoint.")
        if focus.get("responsibility_id") and focus.get("responsibility_id") not in self.scenario_runtime.responsibilities:
            warnings.append(f"Expected responsibility {focus.get('responsibility_id')} not found.")
        return {
            "valid": not missing_routes and not missing_agents,
            "event_id": payload.get("event_id", ""),
            "name": payload.get("name", ""),
            "route_ids": route_ids,
            "agent_ids": agent_ids,
            "missing_route_ids": missing_routes,
            "missing_agent_ids": missing_agents,
            "route_checks": route_checks,
            "focus_path_checks": focus_path_checks,
            "warnings": warnings,
        }

    def relevant_coordination_ids(self, agent_id: str, task: TaskState | None) -> list[str]:
        results: list[str] = []
        for episode_id, episode in self.coordination_registry.items():
            if episode.requester_id == agent_id or episode.target_id == agent_id:
                results.append(episode_id)
            elif task is not None and episode.task_id == task.task_id:
                results.append(episode_id)
        return results

    def next_pending_coordination_for(self, agent_id: str) -> str | None:
        for episode_id, episode in self.coordination_registry.items():
            if episode.target_id == agent_id and episode.acceptance_status == CoordinationAcceptance.PENDING:
                return episode_id
        return None

    def can_accept_coordination(self, agent_id: str, episode_id: str) -> bool:
        episode = self.coordination_registry[episode_id]
        agent = self.agents[agent_id]
        if is_agent_unavailable(agent, self.world.current_dt):
            return False
        task = self._find_task(episode.task_id)
        if task is None:
            return False
        _, travel_minutes, reliability = self.world.pathfind(agent.current_place, task.destination_place)
        if travel_minutes >= 9999 or reliability < 0.35:
            return False
        time_left = int((parse_dt(task.latest_finish) - self.world.current_dt).total_seconds() // 60)
        if travel_minutes > time_left:
            return False
        own_task = self.next_relevant_task(agent_id)
        if own_task and own_task.task_id != task.task_id:
            own_deadline_gap = int((parse_dt(own_task.latest_finish) - self.world.current_dt).total_seconds() // 60)
            _, own_travel, _ = self.world.pathfind(task.destination_place, own_task.destination_place)
            if own_deadline_gap < travel_minutes + own_travel and own_task.priority_level >= task.priority_level:
                return False
        return True


    def _graph_delta_row(self, action_type: str, object_id: str, reason: str, before_nodes: int | None = None, before_edges: int | None = None, after_nodes: int | None = None, after_edges: int | None = None) -> dict[str, Any]:
        stats = self.graph.stats()
        after_nodes = stats["node_count"] if after_nodes is None else after_nodes
        after_edges = stats["edge_count"] if after_edges is None else after_edges
        before_nodes = after_nodes if before_nodes is None else before_nodes
        before_edges = after_edges if before_edges is None else before_edges
        sim_time = self.world.current_time_iso()
        object_type = _infer_graph_object_type(action_type, object_id, reason)
        is_initial_static = _is_static_graph_object_type(object_type, action_type)
        is_dynamic = not is_initial_static
        source_event = object_id if "event" in str(action_type).lower() or "event" in str(object_id).lower() else ""
        source_decision_id = object_id if "decision" in str(action_type).lower() or str(object_id).startswith("decision_") else ""
        return self._with_branch_fields({
            "day": self.world.current_day_index,
            "day_index": self.world.current_day_index,
            "round": self.world.current_round,
            "round_index": self.world.current_round,
            "time": sim_time,
            "sim_time": sim_time,
            "created_at": sim_time,
            "action_type": action_type,
            "delta_type": action_type,
            "object_id": object_id,
            "object_type": object_type,
            "node_type": object_type,
            "edge_type": "",
            "is_initial_static": is_initial_static,
            "is_dynamic": is_dynamic,
            "dynamic_category": _dynamic_category_for_type(object_type or action_type or reason),
            "source_event": source_event,
            "source_decision_id": source_decision_id,
            "reason": reason,
            "before_node_count": before_nodes,
            "after_node_count": after_nodes,
            "node_delta": after_nodes - before_nodes,
            "before_edge_count": before_edges,
            "after_edge_count": after_edges,
            "edge_delta": after_edges - before_edges,
        })

    def record_graph_delta(self, delta_type: str, related_event_id: str = "", related_claim_id: str = "", created_node_ids: list[str] | None = None, created_edge_ids: list[str] | None = None) -> None:
        row = self._graph_delta_row(delta_type, related_event_id or related_claim_id, related_claim_id or related_event_id)
        row.update({
            "related_event_id": related_event_id,
            "related_claim_id": related_claim_id,
            "created_node_ids": list(created_node_ids or []),
            "created_edge_ids": list(created_edge_ids or []),
        })
        self.graph_delta_trace.append(row)

    def _write_audit_report(self, summary: dict[str, Any]) -> None:
        required = [
            "traces/decision_trace.csv",
            "traces/subgraph_activation_trace.csv",
            "traces/maintenance_trace.csv",
            "traces/belief_trace.csv",
            "traces/coordination_trace.csv",
            "traces/graph_delta_trace.csv",
            "run_summary.json",
        ]
        lines = [
            "# KGC-ABM sample run audit report",
            "",
            f"Scenario: `{summary.get('scenario')}`",
            f"Experiment mode: `{summary.get('experiment_mode', {}).get('name')}`",
            f"Completed days: {summary.get('days')}; rounds: {summary.get('rounds')}",
            "",
            "## Required artifacts",
        ]
        for rel in required:
            lines.append(f"- [{'x' if (self.output_dir / rel).exists() else ' '}] `{rel}`")
        lines.extend([
            "",
            "## Graph stats by day",
            "",
            f"- Node counts: {summary.get('graph_node_count_by_day')}",
            f"- Edge counts: {summary.get('graph_edge_count_by_day')}",
            "",
            "## Claim lifecycle summary",
            "",
            f"- Correction adoption rate: {summary.get('claim_correction_adoption_rate')}",
            f"- Obsolete claims: {summary.get('obsolete_claim_count')}",
            f"- Archived claims: {summary.get('archived_claim_count')}",
            "",
            "## Belief overlay summary",
            "",
            f"- Stale belief count: {summary.get('stale_belief_count')}",
            f"- Belief trace rows: {len(self.belief_trace)}",
            "",
            "## Coordination episode summary",
            "",
            f"- Coordination success rate: {summary.get('coordination_success_rate')}",
            f"- Coordination trace rows: {len(self.coordination_trace)}",
            "",
            "## Maintenance summary",
            "",
            f"- Reflection count: {summary.get('reflection_count')}",
            f"- Habit count: {summary.get('habit_count')}",
            f"- Maintenance trace rows: {len(self.maintenance_trace)}",
            "",
            "## Subgraph activation summary",
            "",
            f"- Activation trace rows: {len(self.subgraph_activation_trace)}",
            f"- Decision packets: {len(list((self.output_dir / 'decision_packets').glob('*.json'))) if (self.output_dir / 'decision_packets').exists() else 0}",
            "",
            "## Developer mode artifacts",
            "",
            f"- Checkpoints: {len(list((self.output_dir / 'checkpoints').glob('*.json'))) if (self.output_dir / 'checkpoints').exists() else 0}",
            f"- Neo4j day exports exist: {bool(list((self.output_dir / 'exports').glob('day_*/neo4j/nodes.csv'))) if (self.output_dir / 'exports').exists() else False}",
            "",
            "## Known limitations",
            "",
            "- The bundled default demo uses deterministic heuristic decisions unless an OpenAI-compatible API key is configured.",
            "- The route model is a compact undirected micro-urban grid intended for mechanism validation, not traffic engineering.",
        ])
        (self.output_dir / "audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _write_run_readme(self, summary: dict[str, Any]) -> None:
        text = f"""# Sample run output\n\nThis directory was generated by `python -m kgc_abm.cli run`.\n\n- Scenario: `{summary.get('scenario')}`\n- Experiment mode: `{summary.get('experiment_mode', {}).get('name')}`\n- Rounds: {summary.get('rounds')}\n- Decision count: {summary.get('decision_count')}\n- Reflections: {summary.get('reflection_count')}\n\nImportant folders:\n\n- `traces/`: decision, task timing, agent location, decision quality, subgraph activation, maintenance, belief, coordination and graph delta traces.
- `analysis/`: deadline/lateness and decision-quality summary tables.\n- `decision_packets/`: packet JSONs used by heuristic/LLM decision cores.\n- `activated_subgraphs/`: per-packet subgraph CSV exports.\n- `exports/day_XX/neo4j/`: Neo4j-compatible graph exports.\n- `checkpoints/`: rewind/interview/developer-mode state snapshots.\n"""
        (self.output_dir / "README.md").write_text(text, encoding="utf-8")

    # ------------------------------------------------------------------
    # Exports and traces
    # ------------------------------------------------------------------
    def export_day_bundle(self, day_index: int) -> None:
        base = ensure_dir(self.exports_dir / f"day_{day_index:02d}")
        self.neo4j_exporter.export_global(base / "neo4j")
        if self.config.export.export_subgraphs:
            focal_ids = [
                "agent_diego",
                "agent_fiona",
                "agent_karan",
                "agent_grace",
                "claim_upper_connector_closed",
                "claim_upper_connector_delay_detour",
                "claim_upper_connector_recovered",
            ]
            focal_ids += [node.id for node in self.graph.find_nodes(label="CoordinationEpisode")[:2]]
            focal_ids += [node.id for node in self.graph.find_nodes(label="Reflection")[:2]]
            for focal in focal_ids:
                if focal in self.graph.nodes:
                    if focal.startswith("agent_"):
                        data = self.extractor.extract_typed_subgraph("developer_audit", [focal], node_budget=120, edge_budget=240, max_hops=3)
                    elif focal.startswith("claim_"):
                        data = self.extractor.extract_claim_support_subgraph(focal)
                    elif focal.startswith("coord"):
                        data = self.extractor.extract_coordination_subgraph(focal)
                    else:
                        data = self.extractor.extract_maintenance_reflection_subgraph([focal])
                    self.neo4j_exporter.export_records(data["records"], base / "subgraphs" / focal)
        dump_json(base / "graph_stats.json", self.graph.stats())

    def _schedule_audit_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for facility_id, state in self.world.facility_states.items():
            agent_count = sum(1 for agent in self.agents.values() if agent.work_place == state.place_id)
            rows.append({
                "day": self.world.current_day_index,
                "round": self.world.current_round,
                "time": self.world.current_time_iso(),
                "facility_id": facility_id,
                "place_id": state.place_id,
                "facility_type": state.facility_type,
                "open_time": state.open_time,
                "close_time": state.close_time,
                "student_arrival_deadline": state.student_arrival_deadline,
                "staff_arrival_deadline": state.staff_arrival_deadline,
                "staff_shift_end": state.staff_shift_end,
                "staff_latest_departure": state.staff_latest_departure,
                "pickup_start": state.pickup_start,
                "pickup_deadline": state.pickup_deadline,
                "facility_availability": state.facility_availability,
                "resource_contention": state.resource_contention,
                "work_agent_count": agent_count,
            })
        return rows

    def write_outputs(self) -> None:
        self._write_csv(self.trace_dir / "decision_trace.csv", self.decision_trace)
        self._write_csv(self.trace_dir / "task_trace.csv", self.task_trace)
        self._write_csv(self.trace_dir / "task_timing_trace.csv", list(self.task_timing.values()))
        self._write_csv(self.trace_dir / "agent_location_trace.csv", self.agent_location_trace)
        self._write_csv(self.trace_dir / "decision_quality_trace.csv", self.decision_quality_trace)
        self._write_csv(self.trace_dir / "round_trace.csv", self.round_trace)
        self._write_csv(self.trace_dir / "subgraph_activation_trace.csv", self.subgraph_activation_trace)
        self._write_csv(self.trace_dir / "maintenance_trace.csv", self.maintenance_trace)
        self._write_csv(self.trace_dir / "maintenance_summary_by_day.csv", self.maintenance_summary_by_day)
        self._write_csv(self.trace_dir / "habit_trace.csv", self.habit_trace)
        self._write_csv(self.trace_dir / "belief_trace.csv", self.belief_trace)
        self._write_csv(self.trace_dir / "source_trust_trace.csv", list(getattr(self, "source_trust_trace", []) or []))
        self._write_csv(self.trace_dir / "belief_update_trace.csv", list(getattr(self, "belief_update_trace", []) or []))
        self._write_csv(self.trace_dir / "information_exposure_trace.csv", list(getattr(self, "information_exposure_trace", []) or []))
        self._write_csv(self.trace_dir / "interview_audit_trace.csv", list(getattr(self, "interview_audit_trace", []) or []))
        self._write_csv(self.trace_dir / "all_adult_claim_exposure_response_trace.csv", list(getattr(self, "all_adult_claim_exposure_response_trace", []) or []))
        self._write_csv(self.trace_dir / "interview_trace.csv", list(getattr(self, "interview_trace", []) or []))
        self._write_csv(self.trace_dir / "coordination_trace.csv", self.coordination_trace)
        self._write_csv(self.trace_dir / "graph_delta_trace.csv", self.graph_delta_trace)
        self._write_csv(self.trace_dir / "travel_progress_trace.csv", self.travel_progress_trace)
        self._write_csv(self.trace_dir / "blocked_intent_trace.csv", self.blocked_intent_trace)
        self._write_csv(self.trace_dir / "route_candidate_trace.csv", self.route_candidate_trace)
        self._write_csv(self.trace_dir / "evidence_trace.csv", self.evidence_trace)
        self._write_csv(self.trace_dir / "proposal_loop_trace.csv", list(getattr(self, "proposal_loop_trace", []) or []))
        self._write_csv(self.trace_dir / "schedule_audit.csv", self._schedule_audit_rows())
        # v5: emit communication trace and claim response trace, even if they
        # are empty for this run, so downstream tooling can rely on the file.
        self._emit_communication_trace()
        self._emit_claim_response_trace()
        self._write_branch_only_traces()
        self._write_analysis_tables()
        # v5: prompt logging summary CSV.
        try:
            if getattr(self, "prompt_logger", None) is not None:
                self.prompt_logger.flush_summary()
        except Exception:  # pragma: no cover - never fail the run for logging
            pass
        # v5: snapshot config + scenario for reproducibility.
        try:
            self._write_run_snapshots()
        except Exception:
            pass
        dump_json(self.output_dir / "decision_episodes.json", self.decision_episodes)
        # Save the final checkpoint before the raw manifest so
        # raw_trace_manifest.json can enumerate checkpoint_final.json.
        self.checkpoints.save(self, suffix="final")
        # v5: emit raw trace manifest after all run data-first artifacts exist.
        try:
            self._write_raw_trace_manifest()
        except Exception:
            pass

    def _emit_communication_trace(self) -> None:
        """Materialise traces/communication_trace.csv from communication.messages."""

        rows: list[dict[str, Any]] = list(getattr(self, "communication_trace", []) or [])
        seen_ids = {row.get("message_id") for row in rows}
        try:
            messages = list(self.communication.messages.values())
        except Exception:
            messages = []
        for msg in messages:
            if msg.message_id in seen_ids:
                continue
            rows.append({
                "message_id": msg.message_id,
                "message_type": msg.message_type,
                "visibility": msg.visibility,
                "sender_id": msg.sender_id,
                "recipient_ids": ",".join(msg.recipient_ids),
                "channel_id": msg.channel_id or "",
                "text": msg.text,
                "claim_id": msg.claim_id or "",
                "created_at": msg.created_at,
                "sim_time": msg.created_at,
                "day_index": "",
                "round_index": "",
                "delivered_to": ",".join(msg.delivered_to),
                "read_by": ",".join(msg.delivered_to),
                "related_coordination_id": "",
                "related_task_id": "",
                "related_decision_id": "",
                "source_type": msg.source_type,
                "evidence_event_id": msg.evidence_event_id or "",
            })
        # Cross-reference coordination_trace by message_id when available.
        coord_by_msg = {}
        for row in self.coordination_trace:
            mid = row.get("message_id")
            if mid:
                coord_by_msg.setdefault(str(mid), row)
        for row in rows:
            mid = str(row.get("message_id") or "")
            cross = coord_by_msg.get(mid) or {}
            if cross:
                row.setdefault("related_coordination_id", cross.get("coordination_id", "") or row.get("related_coordination_id", ""))
                row.setdefault("related_task_id", cross.get("task_id", "") or row.get("related_task_id", ""))
                row.setdefault("related_decision_id", cross.get("decision_id", "") or row.get("related_decision_id", ""))
                row["related_coordination_id"] = row.get("related_coordination_id") or cross.get("coordination_id", "")
                row["coordination_id"] = row.get("coordination_id") or cross.get("coordination_id", "")
                row["related_task_id"] = row.get("related_task_id") or cross.get("task_id", "")
                row["task_id"] = row.get("task_id") or cross.get("task_id", "")
                row["related_decision_id"] = row.get("related_decision_id") or cross.get("decision_id", "")
                row["decision_id"] = row.get("decision_id") or cross.get("decision_id", "")
                packet_id = cross.get("packet_id") or cross.get("related_request_packet_id") or cross.get("coordination_decision_packet_id") or ""
                if packet_id:
                    row["packet_id"] = row.get("packet_id") or packet_id
                    row["related_packet_id"] = row.get("related_packet_id") or packet_id
        # Always write header even when no rows so the file is present.
        if not rows:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            (self.trace_dir / "communication_trace.csv").write_text(
                "message_id,message_type,visibility,sender_id,recipient_ids,channel_id,text,claim_id,created_at,sim_time,day_index,round_index,delivered_to,read_by,related_coordination_id,coordination_id,related_task_id,task_id,related_decision_id,decision_id,packet_id,related_packet_id,source_type,evidence_event_id\n",
                encoding="utf-8",
            )
        else:
            self._write_csv(self.trace_dir / "communication_trace.csv", rows)

    def _emit_claim_response_trace(self) -> None:
        """Best-effort claim_response_trace from belief_trace + agent awareness.

        This writer skips incomplete belief observations instead of emitting
        unusable fallback rows. It now:

        * skip belief_trace observations that have no ``agent_id`` /
          ``time`` / ``claim_id`` (they were never agent-level responses);
        * fill ``route_relevant`` / ``task_relevant`` / ``used_in_plan``
          with explicit ``False`` defaults when belief_trace did not
          carry them, instead of leaving empty strings;
        * de-duplicate by ``(agent_id, claim_id, time)`` so the same
          observation cannot appear twice;
        * ensure every row carries the canonical 23 columns expected by
          downstream tooling.
        """

        rows: list[dict[str, Any]] = list(getattr(self, "claim_response_trace", []) or [])
        # Augment with belief_trace observations and known claim references.
        seen_keys: set[tuple[str, str, str]] = {
            (
                str(r.get("agent_id") or ""),
                str(r.get("claim_id") or ""),
                str(r.get("time") or ""),
            )
            for r in rows
        }
        skipped_empty = 0
        for row in self.belief_trace:
            agent_id = row.get("agent_id") or row.get("subject_id") or ""
            claim_id = row.get("claim_id") or row.get("target_id") or ""
            obs_time = str(row.get("time", "") or "")
            # Skip belief_trace rows that cannot be tied to an agent /
            # claim / instant - they are global events, not agent
            # responses, and would otherwise be empty fallback rows.
            if not agent_id or not claim_id or not obs_time:
                skipped_empty += 1
                continue
            key = (str(agent_id), str(claim_id), obs_time)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            agent_name = ""
            try:
                if str(agent_id) in self.agents:
                    agent_name = getattr(self.agents[str(agent_id)], "name", "")
            except Exception:
                agent_name = ""
            rows.append({
                "time": obs_time,
                "sim_time": obs_time,
                "day_index": row.get("day_index", ""),
                "round_index": row.get("round", ""),
                "agent_id": agent_id,
                "agent_name": agent_name,
                "claim_id": claim_id,
                "claim_source_type": row.get("source_type", "")
                or row.get("claim_source_type", ""),
                "claim_status": row.get("new_belief_status", "")
                or row.get("status", ""),
                "route_id": row.get("related_route_id", "")
                or row.get("route_id", ""),
                "received": True,
                "visible": True,
                "belief_status": row.get("new_belief_status", "")
                or row.get("status", ""),
                "belief_confidence": row.get("confidence", ""),
                # v5.2.1: explicit False defaults instead of empty
                # strings so analysts can rely on the column being
                # boolean.
                "route_relevant": False,
                "task_relevant": False,
                "used_in_plan": False,
                "used_in_decision_id": row.get("decision_id", ""),
                "selected_action": "",
                "selected_route_ids": "",
                "candidate_route_ids": "",
                "excluded_or_downweighted_route_ids": "",
                "notes": (
                    row.get("reason", "")
                    or "augmented from belief_trace; no explicit route response"
                ),
            })

        # Drop any pre-existing trace rows that still have empty agent_id
        # or empty time (defensive: protect downstream tools even if
        # callers forgot a field).
        cleaned: list[dict[str, Any]] = []
        for r in rows:
            if not str(r.get("agent_id") or "").strip():
                skipped_empty += 1
                continue
            if not str(r.get("time") or "").strip():
                skipped_empty += 1
                continue
            # Ensure boolean-ish columns are not the empty string.
            for col in ("route_relevant", "task_relevant", "used_in_plan"):
                if r.get(col) in (None, ""):
                    r[col] = False
            cleaned.append(r)
        rows = cleaned

        if skipped_empty:
            LOGGER.info(
                "claim_response_trace: skipped %d empty/fallback row(s) "
                "without agent_id+claim_id+time", skipped_empty,
            )

        if not rows:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            (self.trace_dir / "claim_response_trace.csv").write_text(
                "time,sim_time,day_index,round_index,agent_id,agent_name,claim_id,claim_source_type,claim_status,route_id,received,visible,belief_status,belief_confidence,route_relevant,task_relevant,used_in_plan,used_in_decision_id,selected_action,selected_route_ids,candidate_route_ids,excluded_or_downweighted_route_ids,notes\n",
                encoding="utf-8",
            )
        else:
            self._write_csv(self.trace_dir / "claim_response_trace.csv", rows)

    def _write_run_snapshots(self) -> None:
        """Snapshot the runtime config and scenario into the output dir."""

        import yaml as _yaml
        snapshot_cfg = self.config.to_dict() if hasattr(self.config, "to_dict") else {}
        try:
            (self.output_dir / "config_snapshot.yaml").write_text(
                _yaml.safe_dump(snapshot_cfg, sort_keys=False),
                encoding="utf-8",
            )
        except Exception:
            pass
        try:
            scenario_raw = getattr(self.scenario_runtime, "raw", None)
            if scenario_raw is not None:
                (self.output_dir / "scenario_snapshot.yaml").write_text(
                    _yaml.safe_dump(scenario_raw, sort_keys=False),
                    encoding="utf-8",
                )
        except Exception:
            pass

    def _write_raw_trace_manifest(self) -> None:
        """Write raw_trace_manifest.json describing what files this run produced."""

        import hashlib
        from datetime import datetime as _dt

        def _file_hash(path: Path) -> str | None:
            try:
                if not path.is_file():
                    return None
                h = hashlib.sha256()
                h.update(path.read_bytes())
                return h.hexdigest()
            except Exception:
                return None

        traces_files = {
            "agent_location": "traces/agent_location_trace.csv",
            "task": "traces/task_trace.csv",
            "task_timing": "traces/task_timing_trace.csv",
            "decision": "traces/decision_trace.csv",
            "decision_quality": "traces/decision_quality_trace.csv",
            "evidence": "traces/evidence_trace.csv",
            "subgraph_activation": "traces/subgraph_activation_trace.csv",
            "route_candidate": "traces/route_candidate_trace.csv",
            "coordination": "traces/coordination_trace.csv",
            "communication": "traces/communication_trace.csv",
            "belief": "traces/belief_trace.csv",
            "claim_response": "traces/claim_response_trace.csv",
            "graph_delta": "traces/graph_delta_trace.csv",
            "travel_progress": "traces/travel_progress_trace.csv",
            "schedule_audit": "traces/schedule_audit.csv",
            "habit": "traces/habit_trace.csv",
            "round": "traces/round_trace.csv",
            "maintenance": "traces/maintenance_trace.csv",
            "llm_prompt_records": getattr(self.config.logging, "prompt_log_path", "traces/llm_prompt_records.jsonl"),
            "llm_prompt_records_summary": getattr(self.config.logging, "prompt_log_summary_path", "traces/llm_prompt_records_summary.csv"),
        }
        checkpoints: list[str] = []
        cp_dir = self.output_dir / "checkpoints"
        if cp_dir.is_dir():
            for ck in sorted(cp_dir.glob("*.json")):
                checkpoints.append(f"checkpoints/{ck.name}")
        missing: list[str] = []
        not_applicable: list[str] = []
        traces_resolved: dict[str, str] = {}
        prompt_logging_enabled = bool(getattr(self.config.logging, "prompt_logging_enabled", False) or getattr(self.config.logging, "debug_save_llm_prompts", False))
        for key, rel in traces_files.items():
            path = self.output_dir / rel
            if path.is_file():
                traces_resolved[key] = rel
            else:
                if key.startswith("llm_prompt_records") and not prompt_logging_enabled:
                    not_applicable.append(rel)
                else:
                    missing.append(rel)
        analysis_tables: dict[str, str] = {}
        analysis_dir = self.output_dir / "analysis"
        if analysis_dir.is_dir():
            for table in sorted(analysis_dir.glob("*.csv")):
                analysis_tables[f"analysis/{table.stem}"] = f"analysis/{table.name}"
        base_checkpoint = str(self.run_metadata.get("parent_checkpoint_path", "") or "") or None
        base_checkpoint_sha256 = str(self.run_metadata.get("parent_checkpoint_sha256", "") or "") or None
        manifest = {
            "run_id": self.config.simulation.run_name,
            "branch_id": str(self.run_metadata.get("branch_id", "")),
            "experiment_mode": self.config.experiment_mode.name,
            "scenario_file": "scenario_snapshot.yaml" if (self.output_dir / "scenario_snapshot.yaml").is_file() else self.config.scenario_path,
            "config_file": "config_snapshot.yaml" if (self.output_dir / "config_snapshot.yaml").is_file() else "",
            "scenario_path_original": self.config.scenario_path,
            "base_checkpoint": base_checkpoint,
            "base_checkpoint_sha256": base_checkpoint_sha256,
            "config_sha256": _file_hash(self.output_dir / "config_snapshot.yaml") or "",
            "scenario_sha256": _file_hash(self.output_dir / "scenario_snapshot.yaml") or "",
            "created_at_wallclock": _dt.utcnow().isoformat() + "Z",
            "checkpoints": checkpoints,
            "traces": traces_resolved,
            "analysis_tables": analysis_tables,
            "figures": {},
            "missing": missing,
            "not_applicable": not_applicable,
        }
        # Optional extras: detect baseline_report dir.
        baseline_dir = self.output_dir / "baseline_report"
        if baseline_dir.is_dir():
            for csv_name in [
                "baseline_facility_occupancy.csv",
                "baseline_summary_table.csv",
                "kgc_dynamic_growth_by_day.csv",
            ]:
                p = baseline_dir / csv_name
                if p.is_file():
                    manifest["analysis_tables"][csv_name.replace(".csv", "")] = f"baseline_report/{csv_name}"
            for fig_name in [
                "facility_occupancy_heatmap.png",
                "facility_occupancy_heatmap.svg",
                "kgc_dynamic_growth.png",
                "kgc_dynamic_growth.svg",
            ]:
                p = baseline_dir / fig_name
                if p.is_file():
                    manifest["figures"][fig_name] = f"baseline_report/{fig_name}"
        dump_json(self.output_dir / "raw_trace_manifest.json", manifest)

    def _write_branch_only_traces(self) -> None:
        if not self.branch_context:
            return
        branch_tables = {
            "decision_trace_branch_only.csv": self._branch_only_rows(self.decision_trace),
            "task_trace_branch_only.csv": self._branch_only_rows(self.task_trace),
            "task_timing_trace_branch_only.csv": self._branch_only_rows(list(self.task_timing.values())),
            "decision_quality_trace_branch_only.csv": self._branch_only_rows(self.decision_quality_trace),
            "subgraph_activation_trace_branch_only.csv": self._branch_only_rows(self.subgraph_activation_trace),
            "coordination_trace_branch_only.csv": self._branch_only_rows(self.coordination_trace),
            "graph_delta_trace_branch_only.csv": self._branch_only_rows(self.graph_delta_trace),
            "travel_progress_trace_branch_only.csv": self._branch_only_rows(self.travel_progress_trace),
            "blocked_intent_trace_branch_only.csv": self._branch_only_rows(self.blocked_intent_trace),
            "route_candidate_trace_branch_only.csv": self._branch_only_rows(self.route_candidate_trace),
            "evidence_trace_branch_only.csv": self._branch_only_rows(self.evidence_trace),
            "proposal_loop_trace_branch_only.csv": self._branch_only_rows(list(getattr(self, "proposal_loop_trace", []) or [])),
            "all_adult_claim_exposure_response_trace_branch_only.csv": self._branch_only_rows(list(getattr(self, "all_adult_claim_exposure_response_trace", []) or [])),
            "interview_trace_branch_only.csv": self._branch_only_rows(list(getattr(self, "interview_trace", []) or [])),
        }
        for filename, rows in branch_tables.items():
            self._write_csv(self.trace_dir / filename, rows)
        dump_json(self.output_dir / "branch_context.json", self.branch_context)

    def _write_csv(self, path: Path, rows: list[dict[str, Any]]) -> None:
        ensure_dir(path.parent)
        if not rows:
            fieldnames = TRACE_HEADER_FIELDS.get(path.name)
            if fieldnames:
                with path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
            else:
                path.write_text("", encoding="utf-8")
            return
        configured = TRACE_HEADER_FIELDS.get(path.name, [])
        fieldnames = list(configured)
        for key in sorted({key for row in rows for key in row.keys()}):
            if key not in fieldnames:
                fieldnames.append(key)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                normalized = {k: (str(v) if isinstance(v, (dict, list, tuple)) else v) for k, v in row.items()}
                writer.writerow({k: normalized.get(k, "") for k in fieldnames})
