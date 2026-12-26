from __future__ import annotations

from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.model.records import TaskState
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]


def _sim(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 6
    sim = KGCSimulation(config=config, output_dir=tmp_path / "validator")
    sim._start_day_if_needed(1)
    task = TaskState(
        task_id="task_validator_pickup",
        name="Pick up Leo from school",
        task_type="pickup",
        destination_place="place_school",
        earliest_start="2026-05-04T15:20:00",
        latest_finish="2026-05-04T15:50:00",
        priority_level=5,
        deadline_rigidity=0.95,
        failure_cost=0.95,
        beneficiary_id="agent_leo",
        assigned_to="agent_diego",
        transferability=0.9,
    )
    sim.agents["agent_diego"].daily_tasks.insert(0, task)
    return sim


def test_event_validator_reports_existing_and_missing_routes(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    payload = {
        "event_id": "validator_unit",
        "events": [
            {"type": "route_disruption", "route_ids": ["route_office_market", "route_missing"]}
        ],
        "expected_focus": {
            "primary_agent": "agent_diego",
            "backup_agents": ["agent_fiona"],
            "beneficiary": "agent_leo",
            "responsibility_id": "resp_leo_pickup",
            "time_window": "15:20-15:50",
        },
    }
    result = sim.validate_event_injection(payload)
    by_route = {row["route_id"]: row for row in result["route_checks"]}
    assert by_route["route_office_market"]["exists"] is True
    assert by_route["route_missing"]["exists"] is False
    assert result["warnings"]
