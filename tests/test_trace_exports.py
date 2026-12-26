import csv
from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]


def test_trace_exports_include_v3_audit_fields_and_analysis_tables(tmp_path: Path) -> None:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 4
    config.simulation.end_time = "08:30"
    config.simulation.end_hour = 24
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    config.export.export_decision_packets = False
    config.export.export_activated_subgraphs = False
    sim = KGCSimulation(config=config, output_dir=tmp_path / "trace_run")
    summary = sim.run()
    assert summary["invalid_decision_count"] == 0

    task_timing = tmp_path / "trace_run" / "traces" / "task_timing_trace.csv"
    decision_quality = tmp_path / "trace_run" / "traces" / "decision_quality_trace.csv"
    assert task_timing.exists()
    assert decision_quality.exists()

    with task_timing.open(newline="", encoding="utf-8") as fh:
        fields = set(csv.DictReader(fh).fieldnames or [])
    assert {
        "earliest_start",
        "task_window_state",
        "auto_completion_allowed",
        "auto_completion_block_reason",
        "completion_source",
        "is_future_task",
        "travel_in_progress",
        "travel_started_at",
        "estimated_arrival_at",
        "arrival_committed_at",
        "travel_replanned",
        "travel_replan_reason",
        "previous_estimated_arrival_at",
        "new_estimated_arrival_at",
        "continued_travel_without_llm",
    }.issubset(fields)

    with decision_quality.open(newline="", encoding="utf-8") as fh:
        fields = set(csv.DictReader(fh).fieldnames or [])
    assert {
        "llm_attempted",
        "llm_success",
        "llm_error_type",
        "fallback_reason",
        "fallback_used",
        "fallback_category",
        "normalization_applied",
        "matched_candidate_index",
        "deadline_constraint_rejection",
        "travel_in_progress",
        "estimated_arrival_at",
        "arrival_committed_at",
        "continued_travel_without_llm",
    }.issubset(fields)

    for rel in [
        "analysis/lateness_by_task_type.csv",
        "analysis/lateness_by_agent_role.csv",
        "analysis/fallback_rate_by_decision_type.csv",
        "analysis/deadline_margin_timeseries.csv",
        "analysis/task_window_completion_audit.csv",
        "analysis/travel_progress_audit.csv",
        "analysis/deadline_constraint_rejections.csv",
        "analysis/llm_error_breakdown.csv",
        "analysis/graph_growth_summary.csv",
    ]:
        assert (tmp_path / "trace_run" / rel).exists()
