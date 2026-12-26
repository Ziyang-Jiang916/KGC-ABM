from __future__ import annotations

from pathlib import Path

from kgc_abm.agent.llm import OpenAICompatibleDecisionClient
from kgc_abm.config import LLMConfig, RuntimeConfig
from kgc_abm.model.enums import ActionKind, DecisionType
from kgc_abm.model.records import DecisionPacket
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path: Path) -> RuntimeConfig:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 2
    config.simulation.end_time = "06:30"
    config.simulation.end_hour = 24
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    config.simulation.run_name = "next_round_test"
    return config


def test_end_hour_24_resolves_to_midnight(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.simulation.start_datetime = "2026-05-04T23:40:00"
    config.simulation.end_time = None
    config.simulation.end_hour = 24
    config.simulation.default_agent_count = 1
    sim = KGCSimulation(config=config, output_dir=tmp_path / "midnight")
    assert sim._current_day_end_dt().isoformat() == "2026-05-05T00:00:00"


def test_already_at_destination_task_is_completed_without_travel_after_earliest_start(tmp_path: Path) -> None:
    sim = KGCSimulation(config=_config(tmp_path), output_dir=tmp_path / "already_there")
    sim._start_day_if_needed(1)
    agent = sim.agents["agent_diego"]
    task = agent.daily_tasks[0]
    task.destination_place = agent.current_place
    task.earliest_start = sim.world.current_time_iso()
    task.status = "pending"
    sim.graph_revision.sync_task(task, agent.agent_id, sim.world.current_day_index)
    sim.process_agent(agent.agent_id)
    assert task.status == "completed"
    assert sim.task_timing[task.task_id]["completion_reason"] == "already_at_destination_after_earliest_start"


def test_new_trace_files_and_analysis_tables_are_written(tmp_path: Path) -> None:
    sim = KGCSimulation(config=_config(tmp_path), output_dir=tmp_path / "traces")
    summary = sim.run()
    assert summary["ended_at"] == "2026-05-04T06:30:00"
    for rel in [
        "traces/task_timing_trace.csv",
        "traces/agent_location_trace.csv",
        "traces/decision_quality_trace.csv",
        "analysis/deadline_failures_by_reason.csv",
        "analysis/lateness_by_agent.csv",
    ]:
        assert (tmp_path / "traces" / rel).exists()


def test_llm_structured_output_normalizes_to_candidate_action() -> None:
    packet = DecisionPacket(
        agent_id="agent_a",
        decision_type=DecisionType.PLAN_REVISION,
        trigger="deadline",
        current_problem="go to school",
        current_time="2026-05-04T07:30:00",
        agent_role_summary="tester",
        active_subgraph_types=["ego"],
        top_facts=[],
        hard_constraints=[],
        soft_preferences=[],
        candidate_actions=[
            {"kind": "wait", "parameters": {}, "summary": "Wait."},
            {"kind": "travel", "parameters": {"task_id": "task_abc", "destination_place": "place_school", "route_ids": ["route_north_school"]}, "summary": "Travel to school."},
        ],
    )
    client = OpenAICompatibleDecisionClient(LLMConfig(enabled=False))
    decision = client._validate_and_convert(
        {"action": "go", "task": "TASK_ABC", "route": "route_north_school", "confidence": "0.8", "explanation": "Need to depart."},
        packet,
    )
    assert decision is not None
    assert decision.kind == ActionKind.TRAVEL
    assert client.last_normalization_applied is True


def test_neo4j_export_includes_graph_audit(tmp_path: Path) -> None:
    sim = KGCSimulation(config=_config(tmp_path), output_dir=tmp_path / "audit_source")
    sim._start_day_if_needed(1)
    result = sim.neo4j_exporter.export_global(tmp_path / "audit_export")
    assert Path(result["graph_stats_json"]).exists()
    assert Path(result["graph_audit_json"]).exists()
    assert Path(result["graph_audit_csv"]).exists()
