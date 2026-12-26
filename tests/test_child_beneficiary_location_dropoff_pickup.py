from __future__ import annotations

import csv
from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.sim.engine import KGCSimulation


def _run_one_day(tmp_path: Path) -> Path:
    cfg = RuntimeConfig.from_yaml("configs/smoke_schedule_v2_1day.yaml")
    cfg.simulation.end_time = "19:00"
    cfg.simulation.end_hour = 20
    out = tmp_path / "run"
    KGCSimulation(config=cfg, output_dir=out).run()
    return out


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_dropoff_pickup_escort_home_child_state_updates(tmp_path: Path) -> None:
    run_dir = _run_one_day(tmp_path)
    timing = _rows(run_dir / "traces" / "task_timing_trace.csv")

    dropoffs = [r for r in timing if "dropoff" in r.get("task_type", "") and r.get("beneficiary_id")]
    pickups = [r for r in timing if "pickup" in r.get("task_type", "") and r.get("beneficiary_id")]
    escorts = [r for r in timing if r.get("task_type") == "escort_home" and r.get("beneficiary_id")]

    assert dropoffs, "expected completed child dropoff tasks"
    assert pickups, "expected completed child pickup tasks"
    assert escorts, "expected generated escort_home tasks"

    assert all(r.get("status") == "completed" for r in dropoffs)
    assert all(r.get("beneficiary_place_after") == "place_school" for r in dropoffs)
    assert all(str(r.get("beneficiary_state_update_applied")).lower() == "true" for r in dropoffs)
    assert all(str(r.get("child_attached")).lower() in {"false", "0", ""} for r in dropoffs)

    assert all(r.get("status") == "completed" for r in pickups)
    assert all(r.get("beneficiary_current_guardian") == r.get("agent_id") for r in pickups)
    assert all(str(r.get("child_attached")).lower() == "true" for r in pickups)

    assert all(r.get("status") == "completed" for r in escorts)
    assert all(r.get("beneficiary_place_after") == r.get("destination_place") for r in escorts)
    assert all(str(r.get("child_attached")).lower() in {"false", "0", ""} for r in escorts)

    loc_rows = _rows(run_dir / "traces" / "agent_location_trace.csv")
    school_children_at_noon = [
        r for r in loc_rows
        if r.get("time") == "2026-05-04T12:00:00"
        and r.get("current_place") == "place_school"
        and r.get("agent_id", "").startswith("agent_")
    ]
    assert len(school_children_at_noon) >= 8
