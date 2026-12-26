from __future__ import annotations

from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.model.records import TaskState
from kgc_abm.sim.engine import KGCSimulation
from kgc_abm.utils import parse_dt

ROOT = Path(__file__).resolve().parents[1]


def _sim(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 6
    sim = KGCSimulation(config=config, output_dir=tmp_path / "overlap")
    sim._start_day_if_needed(1)
    sim.world.current_dt = parse_dt("2026-05-04T08:40:00")
    sim.graph.add_node(
        ["Event"],
        
        {
            "name": "Morning disruption",
            "event_type": "route_disruption",
            "starts_at": "2026-05-04T07:10:00",
            "ends_at": "2026-05-04T09:30:00",
            "active": True,
            "route_ids": ["route_north_school"],
        },
        node_id="evt_morning_route"
    )
    return sim


def _task(task_id: str, start: str, finish: str) -> TaskState:
    return TaskState(
        task_id=task_id,
        name=task_id,
        task_type="pickup",
        destination_place="place_school",
        earliest_start=start,
        latest_finish=finish,
        priority_level=4,
        deadline_rigidity=0.8,
        failure_cost=0.7,
        beneficiary_id="agent_leo",
        assigned_to="agent_diego",
    )


def test_event_overlaps_immediate_task_window(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    task = _task("task_morning", "2026-05-04T08:45:00", "2026-05-04T09:10:00")
    assert sim.event_overlaps_task_decision_window("evt_morning_route", task) is True


def test_event_does_not_trigger_evening_future_task(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    task = _task("task_evening", "2026-05-04T17:10:00", "2026-05-04T18:00:00")
    assert sim.event_overlaps_task_decision_window("evt_morning_route", task) is False
