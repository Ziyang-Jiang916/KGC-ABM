from __future__ import annotations

from kgc_abm.agent.heuristics import HeuristicDecisionPolicy
from kgc_abm.agent.llm import OpenAICompatibleDecisionClient
from kgc_abm.config import LLMConfig
from kgc_abm.model.records import ActionDecision, DecisionPacket


class ConstraintDecisionEngine:
    def __init__(self, llm_config: LLMConfig) -> None:
        self.heuristic = HeuristicDecisionPolicy()
        self.llm = OpenAICompatibleDecisionClient(llm_config)
        self.last_mode = "heuristic"
        self.last_validation_status = "not_called"
        self.last_fallback_used = False
        self.last_fallback_reason = "none"
        self.last_error = ""
        self.last_llm_enabled = False
        self.last_llm_attempted = False
        self.last_llm_status = "disabled"
        self.last_llm_error_type = "none"
        self.last_llm_repair_attempted = False
        self.last_llm_repair_success = False
        self.last_raw_selected_action = ""
        self.last_normalized_action_kind = ""
        self.last_normalized_task_id = ""
        self.last_normalized_route_ids: list[str] = []
        self.last_matched_candidate_index: int | None = None
        self.last_normalization_applied = False
        self.last_normalization_notes = ""

    def decide(self, simulation: object, packet: DecisionPacket) -> ActionDecision:
        self.last_mode = "heuristic"
        self.last_fallback_used = False
        self.last_fallback_reason = "none"
        self.last_error = ""
        self.last_llm_enabled = bool(self.llm.config.enabled)
        self.last_llm_attempted = False
        self.last_llm_status = "disabled" if not self.llm.config.enabled else "skipped_no_api_key"
        self.last_llm_error_type = "none"
        llm_decision = self.llm.decide(packet)
        self._copy_llm_metadata()
        self.last_validation_status = self.llm.last_validation_status
        self.last_error = self.llm.last_error
        self.last_llm_attempted = bool(self.llm.enabled())
        if llm_decision is not None:
            self.last_mode = "llm"
            self.last_fallback_used = False
            self.last_fallback_reason = "none"
            self.last_llm_status = self.llm.last_validation_status
            return llm_decision
        self.last_mode = "heuristic"
        disabled_statuses = {"disabled", "disabled_no_api_key_or_not_enabled", "not_called"}
        self.last_fallback_used = self.last_validation_status not in disabled_statuses or self.llm.config.enabled
        self.last_fallback_reason = self._fallback_reason_from_status(self.last_validation_status, self.llm.last_error_type)
        if self.llm.last_error_type == "deadline_constraint" and self.llm.last_error:
            # Preserve the specific violated constraint (for example
            # wait_would_cause_lateness) while llm_error_type/fallback_category carry
            # the aggregate bucket used by summary metrics.
            self.last_fallback_reason = self.llm.last_error
        self.last_llm_status = self.last_validation_status if self.last_validation_status else "fallback"
        return self.heuristic.choose(simulation, packet)

    def _copy_llm_metadata(self) -> None:
        self.last_llm_error_type = self.llm.last_error_type
        self.last_llm_repair_attempted = self.llm.last_repair_attempted
        self.last_llm_repair_success = self.llm.last_repair_success
        self.last_raw_selected_action = self.llm.last_raw_selected_action
        self.last_normalized_action_kind = self.llm.last_normalized_action_kind
        self.last_normalized_task_id = self.llm.last_normalized_task_id
        self.last_normalized_route_ids = list(self.llm.last_normalized_route_ids)
        self.last_matched_candidate_index = self.llm.last_matched_candidate_index
        self.last_normalization_applied = self.llm.last_normalization_applied
        self.last_normalization_notes = self.llm.last_normalization_notes

    def _fallback_reason_from_status(self, status: str, error_type: str) -> str:
        if status in {"disabled", "disabled_no_api_key_or_not_enabled", "not_called"}:
            return "llm_disabled"
        if error_type in {"api_error", "timeout", "invalid_json", "invalid_action", "response_parse_error", "deadline_constraint", "validator_rejection", "rate_limit", "auth_error", "connection_error"}:
            return error_type
        if "invalid_json" in status or "missing" in status:
            return "invalid_json"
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
        if "api" in status or "client" in status or "error" in status:
            return "api_error"
        if "invalid_action" in status or "selected_action_not_in_candidates" in status:
            return "invalid_action"
        if "invalid" in status:
            return "invalid_action"
        return "no_feasible_llm_action"
