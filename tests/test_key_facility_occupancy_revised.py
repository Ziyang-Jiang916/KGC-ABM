from __future__ import annotations

from kgc_abm.experiments.baseline_report import build_key_facility_occupancy_revised


def test_key_facility_occupancy_revised_uses_adjusted_child_place() -> None:
    rows = [
        {"time": "2026-05-04T09:00:00", "agent_id": "agent_ava", "current_place": "place_school", "beneficiary_adjusted": True, "raw_place": "place_north_homes", "adjusted_place": "place_school", "supporting_task_id": "drop_ava", "supporting_task_type": "school_dropoff"},
        {"time": "2026-05-04T09:00:00", "agent_id": "agent_mei", "current_place": "place_clinic", "beneficiary_adjusted": False},
    ]
    occ = build_key_facility_occupancy_revised(rows, expected_days=1, bin_minutes=60)
    school_09 = [r for r in occ if r["day"] == 1 and r["facility"] == "School" and r["bin_start"] == "09:00"]
    north_09 = [r for r in occ if r["day"] == 1 and r["facility"] == "North Homes" and r["bin_start"] == "09:00"]
    clinic_09 = [r for r in occ if r["day"] == 1 and r["facility"] == "Clinic" and r["bin_start"] == "09:00"]
    assert school_09 and school_09[0]["unique_agent_count"] == 1
    assert school_09[0]["beneficiary_adjusted"] is True
    assert north_09 and north_09[0]["unique_agent_count"] == 0
    assert clinic_09 and clinic_09[0]["unique_agent_count"] == 1
