from __future__ import annotations

from datetime import date

from kgc_abm.experiments.baseline_report import build_beneficiary_adjusted_location_rows


def test_beneficiary_adjusted_occupancy_corrects_old_home_trace() -> None:
    location_rows = [
        {"time": "2026-05-04T09:00:00", "agent_id": "agent_ava", "current_place": "place_north_homes", "traveling": "False"},
        {"time": "2026-05-04T09:00:00", "agent_id": "agent_mei", "current_place": "place_clinic", "traveling": "False"},
    ]
    timing_rows = [
        {"task_id": "drop_ava", "task_type": "school_dropoff", "beneficiary_id": "agent_ava", "status": "completed", "completed_at": "2026-05-04T07:40:00", "destination_place": "place_school"},
        {"task_id": "pickup_ava", "task_type": "school_pickup", "beneficiary_id": "agent_ava", "status": "completed", "completed_at": "2026-05-04T17:20:00", "destination_place": "place_school", "agent_id": "agent_mei"},
        {"task_id": "escort_ava", "task_type": "escort_home", "beneficiary_id": "agent_ava", "status": "completed", "completed_at": "2026-05-04T17:40:00", "destination_place": "place_north_homes"},
    ]
    adjusted, audit = build_beneficiary_adjusted_location_rows(
        location_rows,
        timing_rows,
        checkpoints_dir=None,
        expected_days=1,
        base_date=date(2026, 5, 4),
        enabled=True,
    )
    ava = next(r for r in adjusted if r["agent_id"] == "agent_ava")
    assert ava["current_place"] == "place_school"
    assert ava["beneficiary_adjusted"] is True
    assert ava["raw_place"] == "place_north_homes"
    assert ava["adjusted_place"] == "place_school"
    assert ava["supporting_task_id"] == "drop_ava"
    assert ava["supporting_task_type"] == "school_dropoff"
    assert audit["adjusted_location_rows"] == 1
