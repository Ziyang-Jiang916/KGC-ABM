from __future__ import annotations

from datetime import date

from kgc_abm.experiments.reporting_utils import infer_base_date, resolve_day_index
from kgc_abm.experiments.baseline_report import build_baseline_performance_summary, build_baseline_summary


def test_resolve_day_index_supports_common_trace_fields() -> None:
    base = date(2026, 5, 4)
    assert resolve_day_index({"day": "Day1"}, base_date=base) == 1
    assert resolve_day_index({"day_index": "day_02"}, base_date=base) == 2
    assert resolve_day_index({"sim_time": "DAY3 18:30"}, base_date=base) == 3
    assert resolve_day_index({"timestamp": "2026-05-05T17:30:00"}, base_date=base) == 2
    assert resolve_day_index({"completed_at": "2026-05-06T17:30:00"}, base_date=base) == 3


def test_infer_base_date_from_earliest_trace_timestamp() -> None:
    base, source = infer_base_date(rows_by_source={"task_timing_trace": [{"completed_at": "2026-05-05T09:00:00"}, {"started_at": "2026-05-04T07:00:00"}]})
    assert base == date(2026, 5, 4)
    assert source.endswith("started_at")


def test_performance_pickup_dropoff_uses_day_field_not_only_day_index() -> None:
    task_rows = [
        {"task_id": "dropoff_day1", "task_type": "childcare_dropoff", "status": "completed", "day": "Day1", "deadline_time": "2026-05-04T08:30:00", "completed_at": "2026-05-04T08:00:00", "lateness_minutes": 0, "is_late": "false"},
        {"task_id": "pickup_day2", "task_type": "childcare_pickup", "status": "delegated", "day": "day_02", "deadline_time": "2026-05-05T18:00:00", "delegated_task_id": "pickup_day2__delegated_to_agent_jun", "resolved_by": "handoff"},
        {"task_id": "pickup_day2__delegated_to_agent_jun", "task_type": "childcare_pickup", "status": "completed", "day": "DAY2 17:30", "completed_at": "2026-05-05T17:30:00", "deadline_time": "2026-05-05T18:00:00", "source_task_id": "pickup_day2", "lateness_minutes": 0, "is_late": "false", "resolved_by": "handoff"},
        {"task_id": "pickup_day3", "task_type": "childcare_pickup", "status": "completed", "completed_at": "2026-05-06T17:30:00", "deadline_time": "2026-05-06T18:00:00", "lateness_minutes": 0, "is_late": "false"},
    ]
    summary_rows = build_baseline_summary([], [], task_rows)
    summary_pickup = next(r for r in summary_rows if r["metric"] == "school_pickup_dropoff_on_time_rate_transfer_aware")
    perf_rows = build_baseline_performance_summary({"llm_attempted_count": 0, "llm_success_count": 0}, [], [], task_rows)
    perf_pickup = next(r for r in perf_rows if r["metric"] == "Pickup/dropoff on-time rate (transfer-aware)")
    assert summary_pickup["numerator"] == 3
    assert summary_pickup["denominator"] == 3
    assert perf_pickup["numerator"] == 3
    assert perf_pickup["denominator"] == 3
    assert perf_pickup["rate"] == 1.0
