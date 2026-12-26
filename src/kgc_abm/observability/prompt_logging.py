"""Structured prompt logging for KGC-ABM v5.

This module implements task A of the v3 development prompt: a single, generic
LLM-call recorder that can be reused from action decisions, interview answers,
reflections, and any future LLM-mediated component.

Design principles:

* The prompt logger is **process-global but explicitly bound** for each run via
  :func:`set_active_logger`. The simulation engine creates one instance per
  run and tears it down before checkpoint reload. Tests can construct an
  ad-hoc logger and pass it directly into helpers without touching the global
  slot.

* The logger never raises into the simulation. JSONL append errors are
  warning-logged but do not propagate, because the v3 prompt explicitly
  requires that the logger does not affect simulation results.

* Sensitive material (API keys, ``Authorization`` headers, base URLs that
  contain credentials, raw ``.env`` lines) is redacted before serialization.
  The redaction is conservative and structural - it walks the payload before
  it touches disk, rather than relying on the model to behave.

* The schema follows the v3 prompt section A.4 closely. Missing fields are
  preserved as ``None`` so that the JSONL stays auditable across runs.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import logging
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional


LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Redaction helpers
# ---------------------------------------------------------------------------

_SECRET_KEY_HINTS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "api-token",
    "api_token",
    "authorization",
    "auth_token",
    "bearer",
    "secret",
    "password",
    "openai_api_key",
)

_BASE_URL_CRED_RE = re.compile(r"(https?://)([^:/\s]+):([^@/\s]+)@")
_BEARER_RE = re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+")
_SK_KEY_RE = re.compile(r"sk-[A-Za-z0-9_\-]{16,}")


def _redact_string(value: str) -> str:
    """Best-effort string redaction for secrets that slipped into prose."""

    redacted = _BASE_URL_CRED_RE.sub(r"\1<redacted>:<redacted>@", value)
    redacted = _BEARER_RE.sub("Bearer <redacted>", redacted)
    redacted = _SK_KEY_RE.sub("sk-<redacted>", redacted)
    return redacted


def _redact_object(value: Any) -> Any:
    """Recursively redact secrets from arbitrary JSON-like payloads."""

    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if any(hint in lowered for hint in _SECRET_KEY_HINTS):
                out[str(key)] = "<redacted>"
            else:
                out[str(key)] = _redact_object(item)
        return out
    if isinstance(value, (list, tuple)):
        return [_redact_object(item) for item in value]
    if isinstance(value, str):
        return _redact_string(value)
    return value


# ---------------------------------------------------------------------------
# Config + record dataclasses
# ---------------------------------------------------------------------------

@dataclass
class PromptLoggingConfig:
    """Runtime configuration for prompt logging.

    The defaults intentionally favour caution: even when the logger is
    constructed, a default-valued config produces a small summary CSV but no
    full prompt material. Formal experiment configs flip the rich fields on.
    """

    enabled: bool = False
    log_full_prompt: bool = False
    log_raw_response: bool = False
    include_decision_packet: bool = False
    include_evidence: bool = False
    include_candidate_actions: bool = True
    redact_secrets: bool = True
    max_prompt_chars: int = 0  # 0 == no truncation
    log_path: str = "traces/llm_prompt_records.jsonl"
    summary_path: str = "traces/llm_prompt_records_summary.csv"
    debug_save_llm_prompts: bool = False  # legacy alias

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None) -> "PromptLoggingConfig":
        if not payload:
            return cls()
        clean: dict[str, Any] = {}
        # Accept both ``debug_save_llm_prompts`` (legacy v2) and the explicit
        # ``prompt_logging_*`` keys defined in the v3 prompt.
        legacy_alias = {
            "debug_save_llm_prompts": "debug_save_llm_prompts",
            "prompt_logging_enabled": "enabled",
            "prompt_log_full_prompt": "log_full_prompt",
            "prompt_log_raw_response": "log_raw_response",
            "prompt_log_include_decision_packet": "include_decision_packet",
            "prompt_log_include_evidence": "include_evidence",
            "prompt_log_include_candidate_actions": "include_candidate_actions",
            "prompt_log_redact_secrets": "redact_secrets",
            "prompt_log_max_prompt_chars": "max_prompt_chars",
            "prompt_log_path": "log_path",
            "prompt_log_summary_path": "summary_path",
        }
        for key, value in payload.items():
            if key in legacy_alias:
                clean[legacy_alias[key]] = value
            elif key in cls.__dataclass_fields__:
                clean[key] = value
        cfg = cls(**clean)
        # Treat the legacy ``debug_save_llm_prompts`` flag as an opt-in.
        if cfg.debug_save_llm_prompts and not cfg.enabled:
            cfg.enabled = True
            cfg.log_full_prompt = True
            cfg.log_raw_response = True
            cfg.include_candidate_actions = True
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LLMPromptRecord:
    """One LLM call. The schema mirrors the v3 prompt's A.4 specification."""

    record_id: str = ""
    call_id: str = ""
    decision_id: str = ""
    packet_id: str = ""
    run_id: str = ""
    branch_id: str = ""
    scenario_name: str = ""
    day_index: int | None = None
    round_index: int | None = None
    sim_time: str = ""
    agent_id: str = ""
    decision_type: str = ""
    llm_call_type: str = ""
    model: str = ""
    provider: str = ""
    temperature: float | None = None
    system_prompt: str | None = None
    user_prompt: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    decision_packet: dict[str, Any] | None = None
    candidate_actions: list[dict[str, Any]] = field(default_factory=list)
    hard_constraints: list[Any] = field(default_factory=list)
    soft_preferences: list[Any] = field(default_factory=list)
    evidence_facts: list[Any] = field(default_factory=list)
    active_subgraph_summary: dict[str, Any] | None = None
    # RC1.8 audit fields: metadata only, not inserted into the LLM-visible user prompt.
    prompt_visible_node_ids: list[str] = field(default_factory=list)
    prompt_visible_edge_ids: list[str] = field(default_factory=list)
    audit_full_node_ids: list[str] = field(default_factory=list)
    audit_full_edge_ids: list[str] = field(default_factory=list)
    filtered_from_prompt_node_ids: list[str] = field(default_factory=list)
    filtered_from_prompt_edge_ids: list[str] = field(default_factory=list)
    filtered_from_prompt_reasons: list[dict[str, Any]] = field(default_factory=list)
    raw_request: dict[str, Any] | None = None
    raw_response: Any = None
    parsed_output: Any = None
    selected_action_raw: str = ""
    selected_action_normalized: str = ""
    validation_status: str = ""
    fallback_used: bool = False
    fallback_reason: str = ""
    normalization_applied: bool = False
    normalization_reason: str = ""
    error_type: str = ""
    error_message: str = ""
    latency_ms: float | None = None
    created_at_wallclock: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------


class PromptLogger:
    """Append-only structured logger for LLM calls."""

    def __init__(
        self,
        config: PromptLoggingConfig,
        output_dir: str | os.PathLike[str] | None = None,
        *,
        run_id: str = "",
        branch_id: str = "",
        scenario_name: str = "",
    ) -> None:
        self.config = config
        self.run_id = run_id
        self.branch_id = branch_id
        self.scenario_name = scenario_name
        self._lock = threading.Lock()
        self._records: list[LLMPromptRecord] = []
        self._call_counter = 0
        if output_dir is None:
            self._jsonl_path: Optional[Path] = None
            self._summary_path: Optional[Path] = None
        else:
            base = Path(output_dir)
            self._jsonl_path = base / config.log_path
            self._summary_path = base / config.summary_path

    # --- public API -----------------------------------------------------

    def is_active(self) -> bool:
        return bool(self.config.enabled)

    def make_call_id(self, prefix: str = "llm_call") -> str:
        with self._lock:
            self._call_counter += 1
            return f"{prefix}_{self.run_id or 'run'}_{self._call_counter:08d}"

    def record(self, record: LLMPromptRecord) -> None:
        """Persist one record. Failures are swallowed with a warning."""

        if not self.config.enabled:
            return
        if not record.record_id:
            record.record_id = uuid.uuid4().hex
        if not record.created_at_wallclock:
            record.created_at_wallclock = _dt.datetime.utcnow().isoformat() + "Z"
        if not record.run_id:
            record.run_id = self.run_id
        if not record.branch_id:
            record.branch_id = self.branch_id
        if not record.scenario_name:
            record.scenario_name = self.scenario_name

        payload = self._prepare_payload(record)
        try:
            with self._lock:
                self._records.append(record)
                if self._jsonl_path is not None:
                    self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                    with self._jsonl_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(payload, ensure_ascii=False, default=str))
                        fh.write("\n")
        except Exception as exc:  # pragma: no cover - I/O failure is not actionable
            LOGGER.warning("PromptLogger failed to append JSONL: %s", exc)

    def record_kwargs(self, **fields: Any) -> LLMPromptRecord:
        """Convenience helper that builds and persists a record from kwargs."""

        record = LLMPromptRecord(**{k: v for k, v in fields.items() if k in LLMPromptRecord.__dataclass_fields__})
        self.record(record)
        return record

    def flush_summary(self) -> Optional[Path]:
        """Write a compact CSV summary alongside the JSONL."""

        if not self.config.enabled or self._summary_path is None:
            return None
        if not self._records:
            # Always materialise an empty file so downstream tools can rely on
            # its presence rather than having to test for ``exists()``.
            self._summary_path.parent.mkdir(parents=True, exist_ok=True)
            self._summary_path.write_text("", encoding="utf-8")
            return self._summary_path
        import csv  # local import to keep cold start fast

        fieldnames = [
            "record_id",
            "call_id",
            "decision_id",
            "packet_id",
            "run_id",
            "branch_id",
            "scenario_name",
            "day_index",
            "round_index",
            "sim_time",
            "agent_id",
            "llm_call_type",
            "decision_type",
            "model",
            "provider",
            "selected_action_raw",
            "selected_action_normalized",
            "validation_status",
            "fallback_used",
            "fallback_reason",
            "normalization_applied",
            "normalization_reason",
            "error_type",
            "error_message",
            "latency_ms",
            "created_at_wallclock",
        ]
        self._summary_path.parent.mkdir(parents=True, exist_ok=True)
        with self._summary_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for record in self._records:
                rec = record.to_dict()
                writer.writerow({key: rec.get(key, "") for key in fieldnames})
        return self._summary_path

    def records(self) -> list[LLMPromptRecord]:
        return list(self._records)

    # --- internals ------------------------------------------------------

    def _truncate(self, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        limit = int(self.config.max_prompt_chars or 0)
        if limit <= 0 or len(value) <= limit:
            return value
        return value[:limit] + f"... [truncated {len(value) - limit} chars]"

    def _prepare_payload(self, record: LLMPromptRecord) -> dict[str, Any]:
        data = record.to_dict()
        if not self.config.log_full_prompt:
            data["system_prompt"] = None
            data["user_prompt"] = None
            data["messages"] = []
            data["raw_request"] = None
        if not self.config.log_raw_response:
            data["raw_response"] = None
        if not self.config.include_decision_packet:
            data["decision_packet"] = None
        if not self.config.include_evidence:
            data["evidence_facts"] = []
            data["active_subgraph_summary"] = None
        if not self.config.include_candidate_actions:
            data["candidate_actions"] = []
        # Truncate large textual fields.
        for key in ("system_prompt", "user_prompt", "raw_response"):
            data[key] = self._truncate(data.get(key))
        if isinstance(data.get("messages"), list):
            data["messages"] = [
                {
                    **{k: v for k, v in msg.items() if k != "content"},
                    "content": self._truncate(msg.get("content")),
                }
                for msg in data["messages"]
                if isinstance(msg, Mapping)
            ]
        if self.config.redact_secrets:
            data = _redact_object(data)
        return data


# ---------------------------------------------------------------------------
# Process-global active logger
# ---------------------------------------------------------------------------


_ACTIVE_LOGGER: Optional[PromptLogger] = None
_ACTIVE_LOCK = threading.Lock()


def set_active_logger(logger: PromptLogger | None) -> None:
    """Bind a process-global active logger.

    The decision client uses this when no explicit logger was passed in so
    that legacy code paths continue to work without threading the logger
    everywhere.
    """

    global _ACTIVE_LOGGER
    with _ACTIVE_LOCK:
        _ACTIVE_LOGGER = logger


def get_active_logger() -> Optional[PromptLogger]:
    with _ACTIVE_LOCK:
        return _ACTIVE_LOGGER


@contextlib.contextmanager
def temporary_logger(logger: PromptLogger | None):
    """Bind ``logger`` for the duration of the ``with`` block."""

    previous = get_active_logger()
    set_active_logger(logger)
    try:
        yield logger
    finally:
        set_active_logger(previous)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def summarize_subgraph(active_subgraph: Mapping[str, Any] | None) -> dict[str, Any]:
    if not active_subgraph:
        return {}
    summary: dict[str, Any] = {
        "type": active_subgraph.get("type") or active_subgraph.get("subgraph_type"),
        "node_count": len(active_subgraph.get("selected_node_ids", []) or []),
        "edge_count": len(active_subgraph.get("selected_edge_ids", []) or []),
    }
    nodes = active_subgraph.get("selected_node_ids") or []
    edges = active_subgraph.get("selected_edge_ids") or []
    summary["sample_node_ids"] = list(nodes)[:6]
    summary["sample_edge_ids"] = list(edges)[:6]
    return summary


def coerce_evidence(evidence: Iterable[Any] | None, limit: int = 16) -> list[Any]:
    if evidence is None:
        return []
    out: list[Any] = []
    for idx, item in enumerate(evidence):
        if idx >= limit:
            break
        if isinstance(item, Mapping):
            out.append(dict(item))
        else:
            out.append(item)
    return out
