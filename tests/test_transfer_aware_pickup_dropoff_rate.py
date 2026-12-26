from __future__ import annotations

from kgc_abm.experiments.baseline_report import build_baseline_summary


def test_raw_and_transfer_aware_pickup_dropoff_metrics_can_differ() -> None:
    task_rows = [
        {"task_id": "dropoff_day1", "task_type": "childcare_dropoff", "status": "completed", "day_index": 1, "deadline_time": "2026-05-04T08:30:00", "completed_at": "2026-05-04T08:00:00", "lateness_minutes": 0, "is_late": "false"},
        {"task_id": "pickup_day2", "task_type": "childcare_pickup", "status": "delegated", "day_index": 2, "deadline_time": "2026-05-05T18:00:00", "delegated_task_id": "pickup_day2__delegated_to_agent_jun", "resolved_by": "handoff"},
        {"task_id": "pickup_day2__delegated_to_agent_jun", "task_type": "childcare_pickup", "status": "completed", "day_index": 2, "deadline_time": "2026-05-05T18:00:00", "completed_at": "2026-05-05T17:30:00", "source_task_id": "pickup_day2", "lateness_minutes": 0, "is_late": "false", "resolved_by": "handoff"},
        {"task_id": "pickup_day3", "task_type": "childcare_pickup", "status": "completed", "day_index": 3, "deadline_time": "2026-05-06T18:00:00", "completed_at": "2026-05-06T17:30:00", "lateness_minutes": 0, "is_late": "false"},
    ]
    rows = build_baseline_summary([], [], task_rows)
    metrics = {r["metric"]: r for r in rows}
    assert "school_pickup_dropoff_on_time_rate_raw" in metrics
    assert "school_pickup_dropoff_on_time_rate_transfer_aware" in metrics
    assert metrics["school_pickup_dropoff_on_time_rate_raw"]["numerator"] == 3
    assert metrics["school_pickup_dropoff_on_time_rate_raw"]["denominator"] == 4
    assert metrics["school_pickup_dropoff_on_time_rate_transfer_aware"]["numerator"] == 3
    assert metrics["school_pickup_dropoff_on_time_rate_transfer_aware"]["denominator"] == 3
    assert float(metrics["school_pickup_dropoff_on_time_rate_transfer_aware"]["mean"]) <= 1.0
