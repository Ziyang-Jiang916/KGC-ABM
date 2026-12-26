from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import os

import yaml


@dataclass
class ScoringConfig:
    semantic_weight: float = 0.25
    structural_weight: float = 0.30
    contextual_weight: float = 0.25
    role_weight: float = 0.20
    top_k_facts: int = 12
    max_subgraph_hops: int = 2


@dataclass
class SubgraphActivationConfig:
    default_node_budget: int = 40
    default_edge_budget: int = 80
    claim_support_node_budget: int = 50
    coordination_node_budget: int = 60
    developer_audit_node_budget: int = 120
    required_node_labels: list[str] = field(default_factory=lambda: [
        "Agent",
        "Task",
        "KnowledgeClaim",
        "Event",
        "CoordinationEpisode",
        "Reflection",
        "Habit",
    ])

    def node_budget_for(self, subgraph_type: str) -> int:
        mapping = {
            "claim_support": self.claim_support_node_budget,
            "coordination": self.coordination_node_budget,
            "developer_audit": self.developer_audit_node_budget,
        }
        return int(mapping.get(subgraph_type, self.default_node_budget))

    def edge_budget_for(self, subgraph_type: str) -> int:
        if subgraph_type == "developer_audit":
            return max(self.default_edge_budget, self.developer_audit_node_budget * 2)
        if subgraph_type == "coordination":
            return max(self.default_edge_budget, self.coordination_node_budget * 2)
        if subgraph_type == "claim_support":
            return max(self.default_edge_budget, self.claim_support_node_budget * 2)
        return self.default_edge_budget


@dataclass
class RetrievalControlConfig:
    enable_decision_episode_shell: bool = True
    enable_conditional_evidence_drilldown: bool = True
    enable_active_traversal_gating: bool = True
    enable_event_claim_tiering: bool = True
    enable_maintenance_compaction: bool = True
    enable_per_label_quota: bool = True

    max_recent_decision_episode_shells: int = 3
    max_same_task_episode_shells: int = 3
    max_same_route_episode_shells: int = 3
    max_failure_episode_shells: int = 5

    old_episode_age_hours: int = 12
    archive_episode_after_day_end: bool = True

    drilldown: dict[str, Any] = field(default_factory=lambda: {
        "allow_for_developer_audit": True,
        "allow_for_interview_why": True,
        "allow_for_high_risk_decision": True,
        "allow_for_same_route_or_claim": True,
        "high_risk_deadline_margin_multiplier": 2.0,
    })
    compaction: dict[str, Any] = field(default_factory=lambda: {
        "create_route_experience": True,
        "create_task_pattern": True,
        "create_coordination_pattern": True,
        "source_episode_window_days": 1,
        "preserve_source_decision_ids": True,
    })
    event_tiering: dict[str, Any] = field(default_factory=lambda: {
        "active_overlap_required_for_immediate_trigger": True,
        "near_future_hours": 8,
        "expired_event_default_traversable": False,
    })
    quota: dict[str, Any] = field(default_factory=lambda: {
        "protect_core_anchors": True,
        "use_per_label_quota": True,
    })
    per_label_quota: dict[str, dict[str, int]] = field(default_factory=lambda: {
        "ego": {"Agent": 8, "Task": 12, "Route": 8, "Responsibility": 6, "Obligation": 6, "Event": 6, "KnowledgeClaim": 6, "RouteReliabilityBelief": 4, "DecisionEpisode": 3, "Reflection": 3, "ReflectionEpisode": 0, "PlanSnapshot": 4, "RouteExperience": 4, "TaskPattern": 4},
        "plan_routine": {"Task": 14, "Route": 10, "Responsibility": 6, "Obligation": 6, "Event": 6, "KnowledgeClaim": 6, "DecisionEpisode": 3, "Reflection": 3, "PlanSnapshot": 6, "Agent": 6, "RouteExperience": 6, "TaskPattern": 6},
        "claim_support": {"KnowledgeClaim": 12, "Event": 10, "InformationItem": 8, "RouteReliabilityBelief": 8, "AgentAvailabilityBelief": 6, "DecisionEpisode": 4, "Reflection": 4},
        "belief_revision": {"KnowledgeClaim": 12, "Event": 10, "RouteReliabilityBelief": 8, "AgentAvailabilityBelief": 8, "Task": 8, "Route": 8, "DecisionEpisode": 4},
        "event_impact": {"Event": 12, "Route": 10, "Task": 10, "KnowledgeClaim": 8, "RouteReliabilityBelief": 8, "AgentAvailabilityBelief": 8, "DecisionEpisode": 3},
        "coordination": {"Agent": 12, "Responsibility": 8, "Task": 10, "CoordinationEpisode": 6, "HandoffEpisode": 6, "TrustPattern": 6, "BackupPreference": 6, "CoordinationPattern": 6},
    })


@dataclass
class DecisionEvidenceConfig:
    top_k_facts_for_llm: int = 12
    materialize_core_anchors: bool = True
    supporting_evidence_score_threshold: float = 0.65
    min_supporting_evidence_to_materialize: int = 3
    max_supporting_evidence_to_materialize: int = 7
    store_full_evidence_in_properties: bool = True
    store_full_evidence_in_trace: bool = True
    materialize_edge_evidence_as_source_target_edges: bool = False


@dataclass
class BeliefRevisionConfig:
    cooldown_minutes: int = 60
    cooldown_scope: str = "agent_claim_task"
    confidence_epsilon: float = 0.05
    planning_horizon_minutes: int = 120


@dataclass
class SubgraphTraversalConfig:
    ego_channel_policy: str = "message_or_claim_only"
    ego_communication_channel_terminal: bool = True
    ego_allow_channel_to_subscribers: bool = False
    ego_max_non_household_agents: int = 3
    coordination_channel_policy: str = "message_or_claim_only"
    coordination_expand_agents: str = "backups_and_role_related"
    diffusion_channel_policy: str = "expand_subscribers"
    diffusion_include_belief_edges: bool = True


@dataclass
class HabitPolicyConfig:
    day1_route_learning_label: str = "candidate_pattern"
    min_repetitions_for_habit: int = 3
    min_days_for_habit: int = 2


@dataclass
class MaintenanceConfig:
    belief_decay_per_day: float = 0.08
    archive_after_days: int = 3
    habit_repeat_threshold: int = 2
    weak_belief_threshold: float = 0.2
    compress_episode_threshold: int = 2
    reflection_archive_after_days: int = 7
    repeated_replan_threshold: int = 2


@dataclass
class ExportConfig:
    export_neo4j_every_day: bool = True
    export_subgraphs: bool = True
    export_time_traces: bool = True
    export_decision_packets: bool = True
    export_activated_subgraphs: bool = True


@dataclass
class LoggingConfig:
    """Prompt logging and observability flags.

    The defaults are intentionally conservative: even when the simulation is
    fully wired with an LLM, the operator must explicitly opt into full
    prompt persistence. Formal experiment configs flip the rich fields on.
    """

    debug_save_llm_prompts: bool = False
    prompt_logging_enabled: bool = False
    prompt_log_full_prompt: bool = False
    prompt_log_raw_response: bool = False
    prompt_log_include_decision_packet: bool = False
    prompt_log_include_evidence: bool = False
    prompt_log_include_candidate_actions: bool = True
    prompt_log_redact_secrets: bool = True
    prompt_log_max_prompt_chars: int = 0
    prompt_log_path: str = "traces/llm_prompt_records.jsonl"
    prompt_log_summary_path: str = "traces/llm_prompt_records_summary.csv"


@dataclass
class LLMConfig:
    provider: str = "mock"
    model: str = "gpt-4.1-mini"
    api_key_env: str = "KGC_ABM_API_KEY"
    base_url_env: str = "KGC_ABM_BASE_URL"
    temperature: float = 0.1
    timeout_seconds: int = 30
    enabled: bool = False
    max_repair_attempts: int = 1

    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env)

    def base_url(self) -> str | None:
        return os.environ.get(self.base_url_env)


@dataclass
class SimulationConfig:
    tick_minutes: int = 10
    decision_horizon_minutes: int = 60
    start_datetime: str = "2026-05-04T06:00:00"
    end_hour: int = 21
    end_time: str | None = None
    days: int = 3
    days_to_continue: int | None = None
    default_agent_count: int = 24
    random_seed: int = 7
    checkpoint_every_rounds: int = 6
    progress_every_rounds: int = 6
    log_action_payloads: bool = False
    log_level: str = "INFO"
    run_name: str = "community_demo"


@dataclass
class ExperimentModeConfig:
    name: str = "full_kgc_abm"
    enable_belief_overlay: bool = True
    enable_typed_subgraph_activation: bool = True
    enable_maintenance: bool = True
    enable_event_triggered_reflection: bool = True
    enable_llm_decision: bool = False
    enable_graph_decision_trace: bool = True
    enable_claim_correction: bool = True
    enable_coordination_memory: bool = True

    @classmethod
    def preset(cls, name: str) -> "ExperimentModeConfig":
        presets: dict[str, dict[str, Any]] = {
            "full_kgc_abm": {},
            "no_belief_overlay": {"enable_belief_overlay": False},
            "no_typed_subgraph_activation": {"enable_typed_subgraph_activation": False},
            "no_maintenance": {"enable_maintenance": False, "enable_event_triggered_reflection": False},
            "no_event_reflection": {"enable_event_triggered_reflection": False},
            "heuristic_only": {"enable_llm_decision": False},
            "llm_enabled": {"enable_llm_decision": True},
        }
        if name not in presets:
            raise ValueError(f"Unknown experiment mode: {name}")
        return cls(name=name, **presets[name])

    def merge(self, overrides: dict[str, Any]) -> "ExperimentModeConfig":
        data = self.__dict__.copy()
        data.update(overrides)
        return ExperimentModeConfig(**data)


@dataclass
class VisibilityConfig:
    enabled: bool = True
    sanitize_llm_prompts: bool = True
    filter_subgraph_traversal: bool = True
    unknown_private_by_default: bool = True
    allow_public_agent_nodes: bool = True
    prompt_forbidden_fields: list[str] = field(default_factory=lambda: [
        "ranked_nodes", "ranked_edges", "selected_node_ids", "selected_edge_ids",
        "full_evidence_node_ids", "full_evidence_edge_ids", "raw_selected_node_ids", "raw_selected_edge_ids",
    ])


@dataclass
class RuntimeConfig:
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    subgraph_activation: SubgraphActivationConfig = field(default_factory=SubgraphActivationConfig)
    subgraph_traversal: SubgraphTraversalConfig = field(default_factory=SubgraphTraversalConfig)
    retrieval_control: RetrievalControlConfig = field(default_factory=RetrievalControlConfig)
    decision_evidence: DecisionEvidenceConfig = field(default_factory=DecisionEvidenceConfig)
    belief_revision: BeliefRevisionConfig = field(default_factory=BeliefRevisionConfig)
    habit_policy: HabitPolicyConfig = field(default_factory=HabitPolicyConfig)
    maintenance: MaintenanceConfig = field(default_factory=MaintenanceConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    visibility: VisibilityConfig = field(default_factory=VisibilityConfig)
    experiment_mode: ExperimentModeConfig = field(default_factory=ExperimentModeConfig)
    scenario_path: str = "data/scenarios/community_demo.yaml"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RuntimeConfig":
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        mode_payload = dict(payload.get("experiment_mode", {}))
        mode_name = mode_payload.pop("name", "full_kgc_abm")
        # Experiment mode presets are the single source of truth.
        # Legacy YAML files may still contain boolean fields; they are ignored here.
        experiment_mode = ExperimentModeConfig.preset(mode_name)
        llm_payload = dict(payload.get("llm", {}))
        if experiment_mode.enable_llm_decision:
            llm_payload["enabled"] = bool(llm_payload.get("enabled", True))
        base_url_env = str(llm_payload.get("base_url_env") or "KGC_ABM_BASE_URL")
        if not os.environ.get(base_url_env) and os.environ.get("LLM_BASE_URL"):
            os.environ[base_url_env] = str(os.environ["LLM_BASE_URL"])
        if os.environ.get("LLM_MODEL_NAME"):
            llm_payload["model"] = str(os.environ["LLM_MODEL_NAME"])
        logging_payload = dict(payload.get("logging", {}))
        # Filter to known fields so legacy configs do not crash.
        logging_known = {k: v for k, v in logging_payload.items() if k in LoggingConfig.__dataclass_fields__}
        return cls(
            simulation=SimulationConfig(**payload.get("simulation", {})),
            scoring=ScoringConfig(**payload.get("scoring", {})),
            subgraph_activation=SubgraphActivationConfig(**payload.get("subgraph_activation", {})),
            subgraph_traversal=SubgraphTraversalConfig(**payload.get("subgraph_traversal", {})),
            retrieval_control=RetrievalControlConfig(**payload.get("retrieval_control", {})),
            decision_evidence=DecisionEvidenceConfig(**payload.get("decision_evidence", {})),
            belief_revision=BeliefRevisionConfig(**payload.get("belief_revision", {})),
            habit_policy=HabitPolicyConfig(**payload.get("habit_policy", {})),
            maintenance=MaintenanceConfig(**payload.get("maintenance", {})),
            export=ExportConfig(**payload.get("export", {})),
            llm=LLMConfig(**llm_payload),
            logging=LoggingConfig(**logging_known),
            visibility=VisibilityConfig(**{k: v for k, v in dict(payload.get("visibility", {})).items() if k in VisibilityConfig.__dataclass_fields__}),
            experiment_mode=experiment_mode,
            scenario_path=str(payload.get("scenario_path", "data/scenarios/community_demo.yaml")),
        )

    def with_experiment_mode(self, mode_name: str) -> "RuntimeConfig":
        data = self.to_dict()
        data["experiment_mode"] = ExperimentModeConfig.preset(mode_name).__dict__
        data["llm"]["enabled"] = data["experiment_mode"].get("enable_llm_decision", False)
        return RuntimeConfig(
            simulation=SimulationConfig(**data.get("simulation", {})),
            scoring=ScoringConfig(**data.get("scoring", {})),
            subgraph_activation=SubgraphActivationConfig(**data.get("subgraph_activation", {})),
            subgraph_traversal=SubgraphTraversalConfig(**data.get("subgraph_traversal", {})),
            retrieval_control=RetrievalControlConfig(**data.get("retrieval_control", {})),
            decision_evidence=DecisionEvidenceConfig(**data.get("decision_evidence", {})),
            belief_revision=BeliefRevisionConfig(**data.get("belief_revision", {})),
            habit_policy=HabitPolicyConfig(**data.get("habit_policy", {})),
            maintenance=MaintenanceConfig(**data.get("maintenance", {})),
            export=ExportConfig(**data.get("export", {})),
            llm=LLMConfig(**data.get("llm", {})),
            logging=LoggingConfig(**data.get("logging", {})),
            visibility=VisibilityConfig(**data.get("visibility", {})),
            experiment_mode=ExperimentModeConfig(**data.get("experiment_mode", {})),
            scenario_path=data.get("scenario_path", "data/scenarios/community_demo.yaml"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "simulation": self.simulation.__dict__.copy(),
            "scoring": self.scoring.__dict__.copy(),
            "subgraph_activation": self.subgraph_activation.__dict__.copy(),
            "subgraph_traversal": self.subgraph_traversal.__dict__.copy(),
            "retrieval_control": self.retrieval_control.__dict__.copy(),
            "decision_evidence": self.decision_evidence.__dict__.copy(),
            "belief_revision": self.belief_revision.__dict__.copy(),
            "habit_policy": self.habit_policy.__dict__.copy(),
            "maintenance": self.maintenance.__dict__.copy(),
            "export": self.export.__dict__.copy(),
            "llm": self.llm.__dict__.copy(),
            "logging": self.logging.__dict__.copy(),
            "visibility": self.visibility.__dict__.copy(),
            "experiment_mode": self.experiment_mode.__dict__.copy(),
            "scenario_path": self.scenario_path,
        }
