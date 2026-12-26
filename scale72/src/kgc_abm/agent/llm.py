from __future__ import annotations

import json
import logging
import re
from typing import Any

from kgc_abm.config import LLMConfig
from kgc_abm.model.enums import ActionKind
from kgc_abm.model.records import ActionDecision, DecisionPacket
from kgc_abm.utils import slugify


LOGGER = logging.getLogger(__name__)


class LLMResponseParseError(Exception):
    """Raised when an OpenAI-compatible response cannot yield chat content."""


_BASE_URL_WARNED: set[str] = set()


def _norm(value: Any) -> str:
    return slugify(str(value or "")).lower()


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def classify_llm_error(exc: Exception) -> str:
    """Classify network/client errors without collapsing timeout into api_error."""
    name = exc.__class__.__name__.lower()
    msg = str(exc).lower()
    if "timeout" in name or "timed out" in msg or "timeout" in msg:
        return "timeout"
    if "rate limit" in msg or "ratelimit" in name or "rate_limit" in name:
        return "rate_limit"
    if "authentication" in msg or "unauthorized" in msg or "api key" in msg or "permission" in msg:
        return "auth_error"
    if "connection" in msg or "connect" in name or "connection" in name:
        return "connection_error"
    return "api_error"


def _get_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _first_choice(choices: Any) -> Any:
    if choices is None:
        raise LLMResponseParseError("response has no choices")
    if isinstance(choices, (list, tuple)):
        if not choices:
            raise LLMResponseParseError("response choices is empty")
        return choices[0]
    try:
        return choices[0]
    except Exception as exc:
        raise LLMResponseParseError("response choices is not indexable") from exc


def _extract_from_mapping_or_object(response: Any) -> str:
    # Direct action payload from a relay: {"selected_action": ...}.
    if isinstance(response, dict) and any(k in response for k in ("selected_action", "action", "action_kind", "kind")) and "choices" not in response:
        return json.dumps(response, ensure_ascii=False)

    choices = _get_attr_or_key(response, "choices", None)
    if choices is None:
        # Some simple relays return {"content": "..."}.
        content = _get_attr_or_key(response, "content", None)
        if isinstance(content, str) and content.strip():
            return content
        raise LLMResponseParseError("response missing choices/message content")

    choice = _first_choice(choices)
    message = _get_attr_or_key(choice, "message", None)
    if message is not None:
        content = _get_attr_or_key(message, "content", None)
        if isinstance(content, str):
            return content
        if content is not None:
            return str(content)

    text = _get_attr_or_key(choice, "text", None)
    if isinstance(text, str):
        return text
    if text is not None:
        return str(text)

    content = _get_attr_or_key(choice, "content", None)
    if isinstance(content, str):
        return content
    if content is not None:
        return str(content)

    raise LLMResponseParseError("response choice missing message.content/text")


def extract_chat_content(response: Any) -> str:
    """Return model content from SDK objects, dicts, JSON strings, or plain action JSON.

    Supported forms:
    - OpenAI SDK ChatCompletion-like object: response.choices[0].message.content
    - dict response: response["choices"][0]["message"]["content"] or ["text"]
    - JSON string containing a ChatCompletion-like response
    - plain JSON action string such as {"selected_action": "travel", ...}
    """
    if response is None:
        raise LLMResponseParseError("empty response")

    if isinstance(response, str):
        stripped = response.strip()
        if not stripped:
            raise LLMResponseParseError("empty string response")
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                # It looks like JSON but cannot be parsed as a response or action payload.
                raise LLMResponseParseError("malformed JSON string response")
            if isinstance(parsed, dict) and "choices" in parsed:
                return _extract_from_mapping_or_object(parsed)
            # Plain JSON action content should flow to structured output parsing.
            return stripped
        raise LLMResponseParseError("string response is not JSON action content")

    try:
        content = _extract_from_mapping_or_object(response)
    except LLMResponseParseError:
        raise
    except Exception as exc:
        raise LLMResponseParseError("failed to extract chat content") from exc

    content = str(content or "").strip()
    if not content:
        raise LLMResponseParseError("empty chat content")
    return content


def llm_base_url_warning(config: LLMConfig) -> str | None:
    if str(config.provider or "").lower() != "openai_compatible":
        return None
    base_url = config.base_url()
    if not base_url:
        return None
    if not str(base_url).rstrip("/").endswith("/v1"):
        return "WARNING: KGC_ABM_BASE_URL does not end with /v1. This may call /chat/completions instead of /v1/chat/completions."
    return None


def emit_llm_config_warnings(config: LLMConfig) -> None:
    message = llm_base_url_warning(config)
    base_url = config.base_url() or ""
    if message and base_url not in _BASE_URL_WARNED:
        LOGGER.warning(message)
        _BASE_URL_WARNED.add(base_url)


class OpenAICompatibleDecisionClient:
    """OpenAI-compatible structured decision client with tolerant action matching.

    The simulator constrains the LLM to one of the packet's candidate actions. Real
    models often return a semantically correct but syntactically different action
    reference (for example ``{"selected_action": "travel", "task": "TASK_ABC"}``).
    This client normalizes action kind, task id, route ids and destination fields and
    accepts the unique matching candidate instead of falling back unnecessarily.
    """

    REQUIRED_KEYS = {"selected_action", "confidence", "explanation"}

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        emit_llm_config_warnings(config)
        self.last_validation_status = "disabled"
        self.last_error = ""
        self.last_error_type = "none"
        self.last_payload: dict[str, Any] | None = None
        self.last_raw_selected_action = ""
        self.last_normalized_action_kind = ""
        self.last_normalized_task_id = ""
        self.last_normalized_route_ids: list[str] = []
        self.last_matched_candidate_index: int | None = None
        self.last_normalization_applied = False
        self.last_normalization_notes = ""
        self.last_repair_attempted = False
        self.last_repair_success = False

    def enabled(self) -> bool:
        return bool(self.config.enabled and self.config.api_key())

    def decide(self, packet: DecisionPacket) -> ActionDecision | None:
        from kgc_abm.observability.prompt_logging import (
            LLMPromptRecord,
            coerce_evidence,
            get_active_logger,
            summarize_subgraph,
        )
        import time as _time

        self._reset_attempt_state()
        emit_llm_config_warnings(self.config)
        logger = get_active_logger()
        record_kwargs: dict[str, Any] = {}
        wallclock_start: float | None = None
        if logger is not None and logger.is_active():
            wallclock_start = _time.time()
            packet_dict = packet.to_dict() if hasattr(packet, "to_dict") else {}
            record_kwargs = {
                "call_id": logger.make_call_id("action_decision"),
                "decision_id": getattr(packet, "decision_id", "") or packet_dict.get("decision_id", ""),
                "packet_id": getattr(packet, "packet_id", "") or packet_dict.get("packet_id", ""),
                "agent_id": getattr(packet, "agent_id", "") or packet_dict.get("agent_id", ""),
                "day_index": getattr(packet, "day_index", None) if getattr(packet, "day_index", None) is not None else packet_dict.get("day_index"),
                "round_index": getattr(packet, "round_index", None) if getattr(packet, "round_index", None) is not None else (packet_dict.get("round_index") or packet_dict.get("round")),
                "sim_time": getattr(packet, "sim_time", "") or packet_dict.get("current_time") or packet_dict.get("decision_time") or packet_dict.get("time", ""),
                "branch_id": getattr(packet, "branch_id", "") or packet_dict.get("branch_id", ""),
                "decision_type": packet_dict.get("decision_type", "action_decision"),
                "llm_call_type": "action_decision",
                "model": str(self.config.model or ""),
                "provider": str(self.config.provider or ""),
                "temperature": float(self.config.temperature or 0.0),
                "candidate_actions": list(packet_dict.get("candidate_actions") or [])[:32],
                # RC1.8: prompt logs must not embed the full audit packet.
                # The exported decision_packets/ JSON remains the full audit artifact;
                # prompt logs carry only the sanitized LLM-visible packet and audit ids.
                "decision_packet": (packet_dict.get("llm_prompt_packet") or self._prompt_payload(packet)) if logger.config.include_decision_packet else None,
                "evidence_facts": coerce_evidence((packet_dict.get("llm_prompt_packet") or {}).get("visible_evidence_facts") or packet_dict.get("top_facts") or packet_dict.get("evidence_facts")),
                "active_subgraph_summary": summarize_subgraph(packet_dict.get("active_subgraph")),
                "hard_constraints": list(packet_dict.get("hard_constraints") or []),
                "soft_preferences": list(packet_dict.get("soft_preferences") or []),
                "prompt_visible_node_ids": list(packet_dict.get("prompt_visible_node_ids") or []),
                "prompt_visible_edge_ids": list(packet_dict.get("prompt_visible_edge_ids") or []),
                "audit_full_node_ids": list(packet_dict.get("audit_full_node_ids") or packet_dict.get("full_evidence_node_ids") or []),
                "audit_full_edge_ids": list(packet_dict.get("audit_full_edge_ids") or packet_dict.get("full_evidence_edge_ids") or []),
                "filtered_from_prompt_node_ids": list(packet_dict.get("filtered_from_prompt_node_ids") or []),
                "filtered_from_prompt_edge_ids": list(packet_dict.get("filtered_from_prompt_edge_ids") or []),
                "filtered_from_prompt_reasons": list(packet_dict.get("filtered_from_prompt_reasons") or []),
            }
        if not self.enabled():
            self.last_validation_status = "disabled_no_api_key_or_not_enabled"
            self.last_error_type = "llm_disabled"
            if logger is not None and logger.is_active():
                logger.record_kwargs(
                    **record_kwargs,
                    validation_status="disabled",
                    error_type="llm_disabled",
                    fallback_used=True,
                    fallback_reason="llm_disabled_or_no_api_key",
                )
            return None
        try:
            from openai import OpenAI
        except Exception as exc:  # pragma: no cover - optional import
            self.last_validation_status = "client_unavailable"
            self.last_error_type = classify_llm_error(exc)
            self.last_error = str(exc)
            LOGGER.warning("OpenAI client unavailable, falling back to heuristic: %s", exc)
            if logger is not None and logger.is_active():
                logger.record_kwargs(
                    **record_kwargs,
                    validation_status="client_unavailable",
                    error_type=self.last_error_type,
                    error_message=str(exc),
                    fallback_used=True,
                    fallback_reason="openai_client_unavailable",
                )
            return None
        client = OpenAI(api_key=self.config.api_key(), base_url=self.config.base_url(), timeout=self.config.timeout_seconds)
        prompt = self._prompt(packet)
        system_prompt = (
            "You are the constrained decision core of a KGC-ABM simulator. Only use the provided decision packet. "
            "Output strict JSON. You must choose exactly one provided candidate action. The value of `selected_action` MUST be exactly equal to one of the `action_id` values in `candidate_actions`. "
            "Do NOT output meta-actions like 'revise_plan', 'replan', 'do_plan_revision' unless that exact string appears as an action_id in candidate_actions. "
            "If you want to change plan, choose the specific concrete candidate action (e.g. travel_now, wait_10min_then_travel, request_backup_<agent_id>, recover_after_missed_deadline). "
            "Prefer action_id/kind/task_id from the packet. "
            "Never choose a candidate whose allowed field is false. If block_reason is wait_would_cause_lateness, choose feasible travel instead. "
            "If will_be_late_if_wait is true or deadline_margin_minutes <= safety_buffer_minutes, prefer travel unless it violates a hard constraint. "
            "If current_time > latest_finish, choose recover_after_missed_deadline if available; do not choose ordinary revise_plan. "
            "If already at destination, choose complete_task if available. "
            "For coordination requests (e.g. request_backup_agent_jun), the simulator will create a private DirectMessage to that backup; you do not need to write the message yourself. "
            "Required keys: selected_action, confidence, explanation. Optional keys: task_id, route_ids, destination_place, used_facts, constraint_checks, risk_assessment, fallback_plan."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        if logger is not None and logger.is_active():
            record_kwargs.update(
                {
                    "system_prompt": system_prompt,
                    "user_prompt": prompt,
                    "messages": messages,
                    "raw_request": {
                        "model": self.config.model,
                        "temperature": self.config.temperature,
                        "response_format": {"type": "json_object"},
                    },
                }
            )
        try:
            response = client.chat.completions.create(
                model=self.config.model,
                temperature=self.config.temperature,
                messages=messages,
                response_format={"type": "json_object"},
            )
        except Exception as exc:  # pragma: no cover - optional network path
            error_type = classify_llm_error(exc)
            self.last_validation_status = f"attempted_{error_type}"
            self.last_error_type = error_type
            self.last_error = str(exc)
            LOGGER.warning("LLM decision failed, falling back to heuristic: %s", exc)
            if logger is not None and logger.is_active():
                latency_ms = (_time.time() - (wallclock_start or _time.time())) * 1000.0
                logger.record_kwargs(
                    **record_kwargs,
                    validation_status=self.last_validation_status,
                    error_type=error_type,
                    error_message=str(exc),
                    fallback_used=True,
                    fallback_reason=error_type,
                    latency_ms=latency_ms,
                )
            return None

        try:
            content = extract_chat_content(response)
        except LLMResponseParseError as exc:
            self.last_validation_status = "attempted_response_parse_error"
            self.last_error_type = "response_parse_error"
            self.last_error = str(exc)
            LOGGER.warning("LLM response parse failed, falling back to heuristic: %s", exc)
            if logger is not None and logger.is_active():
                latency_ms = (_time.time() - (wallclock_start or _time.time())) * 1000.0
                logger.record_kwargs(
                    **record_kwargs,
                    raw_response=str(response)[:4000],
                    validation_status=self.last_validation_status,
                    error_type="response_parse_error",
                    error_message=str(exc),
                    fallback_used=True,
                    fallback_reason="response_parse_error",
                    latency_ms=latency_ms,
                )
            return None

        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            self.last_validation_status = "attempted_invalid_json"
            self.last_error_type = "invalid_json"
            self.last_error = str(exc)
            if logger is not None and logger.is_active():
                latency_ms = (_time.time() - (wallclock_start or _time.time())) * 1000.0
                logger.record_kwargs(
                    **record_kwargs,
                    raw_response=content,
                    validation_status="attempted_invalid_json",
                    error_type="invalid_json",
                    error_message=str(exc),
                    fallback_used=True,
                    fallback_reason="invalid_json",
                    latency_ms=latency_ms,
                )
            return None
        if not isinstance(payload, dict):
            self.last_validation_status = "attempted_invalid_json_non_object"
            self.last_error_type = "invalid_json"
            self.last_error = "LLM JSON payload is not an object"
            if logger is not None and logger.is_active():
                latency_ms = (_time.time() - (wallclock_start or _time.time())) * 1000.0
                logger.record_kwargs(
                    **record_kwargs,
                    raw_response=content,
                    parsed_output=payload,
                    validation_status="attempted_invalid_json_non_object",
                    error_type="invalid_json",
                    error_message=self.last_error,
                    fallback_used=True,
                    fallback_reason="invalid_json_non_object",
                    latency_ms=latency_ms,
                )
            return None
        decision = self._validate_and_convert(payload, packet)
        self.last_payload = payload
        if logger is not None and logger.is_active():
            latency_ms = (_time.time() - (wallclock_start or _time.time())) * 1000.0
            selected_raw = self.last_raw_selected_action
            normalized = self.last_normalized_action_kind
            logger.record_kwargs(
                **record_kwargs,
                raw_response=content,
                parsed_output=payload,
                selected_action_raw=selected_raw,
                selected_action_normalized=normalized,
                validation_status=self.last_validation_status,
                fallback_used=(decision is None),
                fallback_reason=("" if decision is not None else self.last_validation_status),
                normalization_applied=self.last_normalization_applied,
                normalization_reason=self.last_normalization_notes,
                error_type=self.last_error_type,
                error_message=self.last_error,
                latency_ms=latency_ms,
            )
        return decision

    def _reset_attempt_state(self) -> None:
        self.last_payload = None
        self.last_error = ""
        self.last_error_type = "none"
        self.last_raw_selected_action = ""
        self.last_normalized_action_kind = ""
        self.last_normalized_task_id = ""
        self.last_normalized_route_ids = []
        self.last_matched_candidate_index = None
        self.last_normalization_applied = False
        self.last_normalization_notes = ""
        self.last_repair_attempted = False
        self.last_repair_success = False

    def _validate_and_convert(self, payload: dict[str, Any], packet: DecisionPacket) -> ActionDecision | None:
        missing = self.REQUIRED_KEYS.difference(payload)
        if missing:
            # Continue for common model variants that use action_kind instead of selected_action.
            if "selected_action" not in missing and "confidence" not in missing:
                pass
            elif "selected_action" in missing and any(k in payload for k in ("action", "action_kind", "kind")):
                payload = dict(payload)
                payload["selected_action"] = payload.get("action") or payload.get("action_kind") or payload.get("kind")
                self.last_normalization_applied = True
                self.last_normalization_notes = "filled selected_action from action/action_kind/kind"
            else:
                self.last_validation_status = f"attempted_invalid_json_missing_{','.join(sorted(missing))}"
                self.last_error_type = "invalid_json"
                self.last_error = self.last_validation_status
                return None
        match = self.match_candidate(payload, packet.candidate_actions)
        if match is None:
            self.last_validation_status = "attempted_invalid_action"
            self.last_error_type = "invalid_action"
            self.last_error = str(payload.get("selected_action", ""))
            return None
        idx, action, notes = match
        self.last_matched_candidate_index = idx
        self.last_normalization_notes = "; ".join(dict.fromkeys([*(self.last_normalization_notes.split('; ') if self.last_normalization_notes else []), *notes]))
        if notes:
            self.last_normalization_applied = True
        if action.get("allowed") is False:
            block_reason = str(action.get("block_reason") or action.get("deadline_block_reason") or "candidate_blocked")
            if block_reason == "wait_would_cause_lateness" or "deadline" in block_reason or "lateness" in block_reason:
                self.last_validation_status = "rejected_by_deadline_constraint"
                self.last_error_type = "deadline_constraint"
            else:
                self.last_validation_status = "rejected_by_validator"
                self.last_error_type = "validator_rejection"
            self.last_error = block_reason
            return None
        try:
            kind = ActionKind(action["kind"])
        except Exception:
            self.last_validation_status = "attempted_invalid_action_kind"
            self.last_error_type = "invalid_action"
            self.last_error = str(action.get("kind"))
            return None
        try:
            confidence = float(payload.get("confidence", 0.5))
        except Exception:
            confidence = 0.5
            self.last_normalization_applied = True
            self.last_normalization_notes += "; confidence coerced to 0.5"
        confidence = max(0.0, min(1.0, confidence))
        self.last_validation_status = "attempted_success" if not self.last_normalization_applied else "repaired_success"
        self.last_error = ""
        self.last_error_type = "none"
        return ActionDecision(
            kind=kind,
            rationale=str(payload.get("explanation", action.get("summary", "LLM structured decision"))),
            confidence=confidence,
            parameters=dict(action.get("parameters", {})),
            follow_up=[],
        )

    def match_candidate(self, payload: dict[str, Any], candidates: list[dict[str, Any]]) -> tuple[int, dict[str, Any], list[str]] | None:
        selected_raw = payload.get("selected_action") or payload.get("action") or payload.get("action_kind") or payload.get("kind") or ""
        self.last_raw_selected_action = json.dumps(selected_raw, ensure_ascii=False) if isinstance(selected_raw, (dict, list)) else str(selected_raw)
        if isinstance(selected_raw, dict):
            for key in ("action_id", "kind", "action_kind", "selected_action"):
                if selected_raw.get(key):
                    selected_raw = selected_raw[key]
                    break
        # ------------------------------------------------------------------
        # v5.1 repair: exact action_id match FIRST.
        #
        # When the LLM (or a deterministic heuristic) emits ``selected_action``
        # equal to a candidate's ``action_id`` -- e.g. ``request_backup_agent_jun``
        # -- we must lock onto exactly that candidate. Falling back to the
        # kind-based scoring path below would let us pick the first ``request_backup``
        # candidate regardless of which backup agent it targets.
        #
        # Behaviour:
        #   * exact action_id match -> return immediately (no kind normalization)
        #   * record normalization_applied=False so observability stays accurate
        #   * if no action_id was supplied or no exact match, fall through to
        #     the legacy kind-based scoring
        # ------------------------------------------------------------------
        action_id_payload = payload.get("action_id") or payload.get("selected_action_id")
        if not action_id_payload and isinstance(selected_raw, str) and selected_raw:
            # Some models emit the action_id directly in selected_action.
            action_id_payload = selected_raw
        if action_id_payload:
            normalized_target = _norm(action_id_payload)
            for idx, candidate in enumerate(candidates):
                cand_action_id = str(candidate.get("action_id") or "")
                if cand_action_id and _norm(cand_action_id) == normalized_target:
                    self.last_normalized_action_kind = str(candidate.get("kind", ""))
                    self.last_normalized_task_id = str(
                        (candidate.get("parameters", {}) or {}).get("task_id") or ""
                    )
                    self.last_normalized_route_ids = list(
                        (candidate.get("parameters", {}) or {}).get("route_ids") or []
                    )
                    self.last_matched_candidate_index = idx
                    self.last_normalization_applied = False
                    self.last_normalization_notes = "exact action_id match"
                    return idx, candidate, ["exact action_id match"]
        # ------------------------------------------------------------------
        kind = self._extract_kind(payload, selected_raw)
        task_id = payload.get("task_id") or payload.get("task") or payload.get("active_task_id")
        dest = payload.get("destination_place") or payload.get("target_place") or payload.get("destination")
        route_ids = payload.get("route_ids") or payload.get("routes") or payload.get("route") or payload.get("route_id")
        self.last_normalized_action_kind = kind
        self.last_normalized_task_id = self._canonical_task_id(task_id, candidates)
        self.last_normalized_route_ids = self._canonical_route_ids(route_ids, candidates)
        notes: list[str] = []
        if kind and _norm(kind) != _norm(selected_raw):
            notes.append("normalized action kind")
        # Exact selected kind first.
        scored: list[tuple[int, int, dict[str, Any], list[str]]] = []
        for idx, candidate in enumerate(candidates):
            params = candidate.get("parameters", {}) or {}
            cand_kind = str(candidate.get("kind", ""))
            score = 0
            cand_notes: list[str] = []
            if kind and _norm(cand_kind) == _norm(kind):
                score += 100
            elif selected_raw and _norm(selected_raw) and _norm(selected_raw) in _norm(candidate.get("summary", "")):
                score += 55
                cand_notes.append("matched selected_action to summary")
            elif selected_raw and _norm(selected_raw) and _norm(selected_raw) in _norm(cand_kind):
                score += 45
            if self.last_normalized_task_id and _norm(params.get("task_id")) == _norm(self.last_normalized_task_id):
                score += 30
            if dest and _norm(params.get("destination_place")) == _norm(dest):
                score += 20
            cand_routes = {_norm(x) for x in _as_list(params.get("route_ids"))}
            payload_routes = {_norm(x) for x in self.last_normalized_route_ids}
            if payload_routes and cand_routes == payload_routes:
                score += 20
            if selected_raw and _norm(selected_raw) == _norm(candidate.get("summary", "")):
                score += 80
            if score > 0:
                scored.append((score, idx, candidate, [*notes, *cand_notes]))
        if not scored:
            return None
        scored.sort(key=lambda item: item[0], reverse=True)
        best_score = scored[0][0]
        best = [item for item in scored if item[0] == best_score]
        # v5.1 repair: when multiple candidates tie at the top, refuse the
        # match unless the LLM disambiguated by task_id, route_ids, or
        # destination. Previously we silently picked the first tied candidate
        # which let request_backup_agent_grace win even though the LLM said
        # request_backup. Returning None forces the caller into the heuristic
        # fallback, which is the correct behaviour for an ambiguous answer.
        if len(best) > 1:
            disambiguated = (
                self.last_normalized_task_id
                or self.last_normalized_route_ids
                or dest
            )
            if not disambiguated:
                self.last_normalization_notes = (
                    "multiple equally-scored candidates with no disambiguating "
                    "task_id/route_ids/destination; fallback to heuristic"
                )
                return None
            # Task/route disambiguation should already have separated the
            # winners; if it didn't, the answer is genuinely ambiguous.
            return None
        return best[0][1], best[0][2], best[0][3]

    def _extract_kind(self, payload: dict[str, Any], selected_raw: Any) -> str:
        candidates = [payload.get("action_kind"), payload.get("kind"), selected_raw]
        if isinstance(selected_raw, str):
            text = selected_raw.lower()
            for action in ActionKind:
                if _norm(action.value) == _norm(text) or action.value in text:
                    return action.value
            # Common variants.
            aliases = {
                "go": ActionKind.TRAVEL.value,
                "move": ActionKind.TRAVEL.value,
                "depart": ActionKind.TRAVEL.value,
                "replan": ActionKind.REVISE_PLAN.value,
                "revise": ActionKind.REVISE_PLAN.value,
                "complete": ActionKind.COMPLETE_TASK.value,
                "finish": ActionKind.COMPLETE_TASK.value,
                "recover": ActionKind.RECOVER_AFTER_MISSED_DEADLINE.value,
                "missed": ActionKind.RECOVER_AFTER_MISSED_DEADLINE.value,
            }
            for token, action in aliases.items():
                if token in text:
                    return action
        for value in candidates:
            if not value:
                continue
            for action in ActionKind:
                if _norm(value) == _norm(action.value):
                    return action.value
        return str(selected_raw or "")

    def _canonical_task_id(self, value: Any, candidates: list[dict[str, Any]]) -> str:
        if value is None:
            return ""
        normalized = _norm(value)
        for candidate in candidates:
            task_id = candidate.get("parameters", {}).get("task_id")
            if task_id and _norm(task_id) == normalized:
                return str(task_id)
        # Allow case-insensitive / underscore-normalized model output such as TASK_ABC.
        for candidate in candidates:
            task_id = candidate.get("parameters", {}).get("task_id")
            if task_id and normalized in {_norm(task_id), _norm(str(task_id).replace("task_", ""))}:
                return str(task_id)
        return str(value)

    def _canonical_route_ids(self, value: Any, candidates: list[dict[str, Any]]) -> list[str]:
        values = [_norm(v) for v in _as_list(value)]
        if not values:
            return []
        route_lookup: dict[str, str] = {}
        for candidate in candidates:
            for route_id in _as_list(candidate.get("parameters", {}).get("route_ids")):
                route_lookup[_norm(route_id)] = str(route_id)
        return [route_lookup.get(v, str(raw)) for raw, v in zip(_as_list(value), values)]

    def _prompt_payload(self, packet: DecisionPacket) -> dict[str, Any]:
        packet_dict = packet.to_dict() if hasattr(packet, "to_dict") else dict(getattr(packet, "__dict__", {}) or {})
        prompt_packet = packet_dict.get("llm_prompt_packet") or getattr(packet, "llm_prompt_packet", None)
        if isinstance(prompt_packet, dict) and prompt_packet:
            forbidden = {
                "ranked_nodes", "ranked_edges", "selected_node_ids", "selected_edge_ids",
                "full_evidence_node_ids", "full_evidence_edge_ids",
                "audit_full_node_ids", "audit_full_edge_ids",
                "filtered_from_prompt_node_ids", "filtered_from_prompt_edge_ids", "filtered_from_prompt_reasons",
            }
            clean = {k: v for k, v in prompt_packet.items() if k not in forbidden}
            if "filtered_from_prompt_counts" not in clean:
                clean["filtered_from_prompt_counts"] = {
                    "nodes": len(prompt_packet.get("filtered_from_prompt_node_ids", []) or []),
                    "edges": len(prompt_packet.get("filtered_from_prompt_edge_ids", []) or []),
                }
            return clean
        # Fallback for legacy tests/packets: construct a minimal prompt payload and
        # deliberately omit full ranked/selected evidence fields.
        return {
            "agent_id": packet_dict.get("agent_id", ""),
            "current_time": packet_dict.get("current_time", ""),
            "decision_type": packet_dict.get("decision_type", "action_decision"),
            "trigger": packet_dict.get("trigger", ""),
            "current_problem": packet_dict.get("current_problem", ""),
            "current_task": {
                "task_id": packet_dict.get("task_id", ""),
                "name": packet_dict.get("task_name", ""),
                "task_type": packet_dict.get("task_type", ""),
                "latest_finish": packet_dict.get("latest_finish", ""),
            },
            "current_place": packet_dict.get("current_place", ""),
            "route_candidates": packet_dict.get("route_candidates", []),
            "visible_top_facts": packet_dict.get("top_facts", []),
            "visible_evidence_facts": packet_dict.get("evidence_facts", packet_dict.get("top_facts", [])),
            "hard_constraints": packet_dict.get("hard_constraints", []),
            "soft_preferences": packet_dict.get("soft_preferences", []),
            "candidate_actions": packet_dict.get("candidate_actions", []),
            "prompt_visible_node_ids": packet_dict.get("prompt_visible_node_ids", packet_dict.get("evidence_node_ids", [])),
            "prompt_visible_edge_ids": packet_dict.get("prompt_visible_edge_ids", packet_dict.get("evidence_edge_ids", [])),
            "filtered_from_prompt_counts": {
                "nodes": len(packet_dict.get("filtered_from_prompt_node_ids", []) or []),
                "edges": len(packet_dict.get("filtered_from_prompt_edge_ids", []) or []),
            },
        }

    def _prompt(self, packet: DecisionPacket) -> str:
        return json.dumps(self._prompt_payload(packet), ensure_ascii=False, indent=2)
