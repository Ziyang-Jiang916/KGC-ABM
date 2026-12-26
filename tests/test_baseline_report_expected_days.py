from __future__ import annotations

import json
from pathlib import Path

from kgc_abm.experiments.baseline_report import build_baseline_report, infer_expected_days_for_report


def test_expected_days_resolution_prefers_cli_then_run_summary_then_checkpoints(tmp_path: Path) -> None:
    run = tmp_path / "run"
    cps = run / "checkpoints"
    cps.mkdir(parents=True)
    (run / "run_summary.json").write_text(json.dumps({"days": 5}), encoding="utf-8")
    (cps / "checkpoint_day_07_end.json").write_text(json.dumps({"graph": {"nodes": [], "edges": []}}), encoding="utf-8")
    assert infer_expected_days_for_report(run, {"days": 5}, explicit_expected_days=7) == 7
    assert infer_expected_days_for_report(run, {"days": 5}, explicit_expected_days=None) == 5
    assert infer_expected_days_for_report(run, {}, explicit_expected_days=None) == 7


def test_baseline_report_expected_days_7_writes_summary(tmp_path: Path) -> None:
    run = tmp_path / "run"
    traces = run / "traces"
    cps = run / "checkpoints"
    traces.mkdir(parents=True)
    cps.mkdir(parents=True)
    (run / "run_summary.json").write_text(json.dumps({"days": 7, "graph_initial_node_count": 0, "graph_initial_edge_count": 0}), encoding="utf-8")
    for day in range(1, 8):
        (cps / f"checkpoint_day_{day:02d}_end.json").write_text(json.dumps({"graph": {"nodes": [], "edges": []}, "agents": {}}), encoding="utf-8")
    (traces / "agent_location_trace.csv").write_text("time,agent_id,current_place,traveling\n2026-05-04T09:00:00,agent_a,place_school,False\n", encoding="utf-8")
    result = build_baseline_report(run, tmp_path / "report", expected_days=7, skip_figures=True, beneficiary_adjusted_occupancy=True)
    assert result["day_availability"]["expected_days"] == [1, 2, 3, 4, 5, 6, 7]
    summary = (tmp_path / "report" / "baseline_report_summary.md").read_text(encoding="utf-8")
    assert "Expected days: 7" in summary
    assert (tmp_path / "report" / "key_facility_occupancy_revised.csv").is_file()
    assert (tmp_path / "report" / "kgc_endofday_growth_stabilization.csv").is_file()
