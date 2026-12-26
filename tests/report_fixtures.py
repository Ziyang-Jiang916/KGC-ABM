from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = sorted({k for r in rows for k in r.keys()}) if rows else []
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _checkpoint(day: int) -> dict[str, Any]:
    nodes = [
        {"id": "agent_mei", "labels": ["Agent"], "properties": {"name": "Mei"}},
        {"id": "place_school", "labels": ["Place"], "properties": {"name": "School"}},
        {"id": f"task_day{day}", "labels": ["Task"], "properties": {"task_type": "childcare_pickup", "day_index": day}},
        {"id": f"decision_day{day}", "labels": ["DecisionEpisode"], "properties": {"day_index": day}},
        {"id": f"message_day{day}", "labels": ["Message"], "properties": {"day_index": day}},
        {"id": f"claim_day{day}", "labels": ["KnowledgeClaim"], "properties": {"day_index": day}},
    ]
    if day >= 2:
        nodes.append({"id": f"coord_day{day}", "labels": ["CoordinationEpisode"], "properties": {"day_index": day}})
    if day >= 3:
        nodes.append({"id": f"habit_day{day}", "labels": ["Habit"], "properties": {"day_index": day}})
    edges = [
        {"id": f"e{day}_1", "source": "agent_mei", "target": f"task_day{day}", "type": "ASSIGNED_TO", "properties": {}},
        {"id": f"e{day}_2", "source": f"decision_day{day}", "target": f"task_day{day}", "type": "ABOUT_TASK", "properties": {}},
        {"id": f"e{day}_3", "source": f"message_day{day}", "target": f"claim_day{day}", "type": "ABOUT_CLAIM", "properties": {}},
    ]
    return {"graph": {"nodes": nodes, "edges": edges}, "agents": {"agent_mei": {"current_place": "place_school"}}}


def seed_minimal_report_run(run_dir: Path) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    traces = run_dir / "traces"
    cps = run_dir / "checkpoints"
    traces.mkdir(parents=True, exist_ok=True)
    cps.mkdir(parents=True, exist_ok=True)

    location_rows = []
    for day, date in [(1, "2026-05-04"), (2, "2026-05-05"), (3, "2026-05-06")]:
        location_rows.extend([
            {"time": f"{date}T06:00:00", "day_index": day, "round": day * 10, "agent_id": "agent_mei", "agent_name": "Mei", "current_place": "North Homes", "traveling": "false", "active_task_id": ""},
            {"time": f"{date}T08:00:00", "day_index": day, "round": day * 10 + 1, "agent_id": "agent_mei", "agent_name": "Mei", "current_place": "School", "traveling": "false", "active_task_id": ""},
            {"time": f"{date}T17:00:00", "day_index": day, "round": day * 10 + 2, "agent_id": "agent_mei", "agent_name": "Mei", "current_place": "Community Clinic", "traveling": "false", "active_task_id": ""},
            {"time": f"{date}T18:00:00", "day_index": day, "round": day * 10 + 3, "agent_id": "agent_jun", "agent_name": "Jun", "current_place": "Market Square", "traveling": "false", "active_task_id": ""},
        ])
    write_csv(traces / "agent_location_trace.csv", location_rows)

    task_rows = [
        {"task_id": "work_day1", "task_type": "work_shift", "agent_id": "agent_mei", "status": "completed", "day_index": 1, "completed_at": "2026-05-04T17:00:00", "deadline_time": "2026-05-04T17:00:00", "lateness_minutes": 0, "is_late": "false"},
        {"task_id": "dropoff_day1", "task_type": "childcare_dropoff", "agent_id": "agent_mei", "status": "completed", "day_index": 1, "completed_at": "2026-05-04T08:00:00", "deadline_time": "2026-05-04T08:30:00", "lateness_minutes": 0, "is_late": "false"},
        {"task_id": "pickup_day2", "task_type": "childcare_pickup", "agent_id": "agent_mei", "status": "delegated", "day_index": 2, "deadline_time": "2026-05-05T18:00:00", "lateness_minutes": 0, "is_late": "false", "delegated_task_id": "pickup_day2__delegated_to_agent_jun", "resolved_by": "handoff"},
        {"task_id": "pickup_day2__delegated_to_agent_jun", "task_type": "childcare_pickup", "agent_id": "agent_jun", "assigned_to": "agent_jun", "status": "completed", "day_index": 2, "completed_at": "2026-05-05T17:30:00", "deadline_time": "2026-05-05T18:00:00", "lateness_minutes": 0, "is_late": "false", "source_task_id": "pickup_day2", "resolved_by": "handoff"},
        {"task_id": "pickup_day3", "task_type": "childcare_pickup", "agent_id": "agent_mei", "status": "completed", "day_index": 3, "completed_at": "2026-05-06T17:30:00", "deadline_time": "2026-05-06T18:00:00", "lateness_minutes": 0, "is_late": "false"},
    ]
    write_csv(traces / "task_timing_trace.csv", task_rows)
    write_csv(traces / "task_trace.csv", task_rows)

    decision_rows = [
        {"decision_id": "d1", "packet_id": "p1", "time": "2026-05-04T08:00:00", "day_index": 1, "round": 1, "agent_id": "agent_mei", "decision_type": "task", "selected_action": "travel", "decision_mode": "llm", "validation_status": "ok", "fallback_used": "false", "fallback_reason": ""},
        {"decision_id": "d2", "packet_id": "p2", "time": "2026-05-05T08:00:00", "day_index": 2, "round": 2, "agent_id": "agent_mei", "decision_type": "task", "selected_action": "travel", "decision_mode": "llm", "validation_status": "ok", "fallback_used": "false", "fallback_reason": ""},
        {"decision_id": "d3", "packet_id": "p3", "time": "2026-05-06T08:00:00", "day_index": 3, "round": 3, "agent_id": "agent_mei", "decision_type": "task", "selected_action": "travel", "decision_mode": "llm", "validation_status": "ok", "fallback_used": "false", "fallback_reason": ""},
    ]
    write_csv(traces / "decision_trace.csv", decision_rows)
    write_csv(traces / "decision_quality_trace.csv", decision_rows)

    maintenance_rows = [
        {"day": 1, "before_node_count": 10, "after_node_count": 16, "node_delta": 6, "before_edge_count": 20, "after_edge_count": 29, "edge_delta": 9, "reflections_created": 2, "habits_updated": 1, "forgotten_items": 3, "compressed_patterns": 0, "departure_buffer_adjustments": 0},
        {"day": 2, "before_node_count": 16, "after_node_count": 23, "node_delta": 7, "before_edge_count": 29, "after_edge_count": 40, "edge_delta": 11, "reflections_created": 2, "habits_updated": 2, "forgotten_items": 4, "compressed_patterns": 1, "departure_buffer_adjustments": 0},
        {"day": 3, "before_node_count": 23, "after_node_count": 31, "node_delta": 8, "before_edge_count": 40, "after_edge_count": 52, "edge_delta": 12, "reflections_created": 3, "habits_updated": 2, "forgotten_items": 5, "compressed_patterns": 1, "departure_buffer_adjustments": 1},
    ]
    write_csv(traces / "maintenance_summary_by_day.csv", maintenance_rows)
    write_csv(traces / "graph_delta_trace.csv", [])

    for day in (1, 2, 3):
        (cps / f"checkpoint_day_{day:02d}_end.json").write_text(json.dumps(_checkpoint(day)), encoding="utf-8")
    (cps / "checkpoint_final.json").write_text(json.dumps(_checkpoint(3)), encoding="utf-8")
    (run_dir / "run_summary.json").write_text(json.dumps({"llm_attempted_count": 3, "llm_success_count": 3, "fallback_count": 0, "invalid_decision_count": 0, "heuristic_decision_count": 0}, indent=2), encoding="utf-8")
    (run_dir / "raw_trace_manifest.json").write_text(json.dumps({"run_id": "fixture", "branch_id": "", "experiment_mode": "full_kgc_abm", "analysis_tables": {}, "figures": {}, "missing": [], "not_applicable": [], "traces": {}}, indent=2), encoding="utf-8")
    return run_dir
