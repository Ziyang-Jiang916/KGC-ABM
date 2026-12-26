from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.sim.engine import KGCSimulation
from kgc_abm.utils import parse_dt

ROOT = Path(__file__).resolve().parents[1]


def _sim(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 8
    config.simulation.end_time = "19:00"
    config.simulation.end_hour = 24
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    config.export.export_decision_packets = False
    config.export.export_activated_subgraphs = False
    sim = KGCSimulation(config=config, output_dir=tmp_path / "auto_completion")
    sim._start_day_if_needed(1)
    return sim


def _task(sim: KGCSimulation, agent_id: str, task_type: str):
    return next(task for task in sim.agents[agent_id].daily_tasks if task.task_type == task_type)


def test_future_return_home_not_auto_completed_at_morning_home(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    agent = sim.agents["agent_diego"]
    task = _task(sim, agent.agent_id, "return_home")
    assert agent.current_place == agent.home_place == task.destination_place
    assert sim._settle_already_at_destination(agent.agent_id) is False
    assert task.status == "pending"
    row = sim.task_timing[task.task_id]
    assert row["auto_completion_allowed"] is False
    assert row["auto_completion_block_reason"] == "future_return_home_not_eligible"


def test_future_school_pickup_not_completed_after_morning_dropoff(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    agent = sim.agents["agent_diego"]
    pickup = _task(sim, agent.agent_id, "school_pickup")
    sim.world.current_dt = parse_dt("2026-05-04T07:40:00")
    agent.current_place = pickup.destination_place
    assert sim._settle_already_at_destination(agent.agent_id) is False
    assert pickup.status == "pending"
    row = sim.task_timing[pickup.task_id]
    assert row["auto_completion_allowed"] is False
    assert row["auto_completion_block_reason"] == "future_pickup_not_eligible"


def test_return_home_in_afternoon_window_can_complete_after_leaving_home(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    agent = sim.agents["agent_diego"]
    task = _task(sim, agent.agent_id, "return_home")
    sim.world.current_dt = parse_dt("2026-05-04T17:20:00")
    agent.current_place = task.destination_place
    # A prior non-home completion proves this is a real return-home task, not a morning no-op.
    prior = _task(sim, agent.agent_id, "commute_work")
    prior.status = "completed"
    assert sim._complete_task(agent.agent_id, task, completion_reason="travel_arrival", resolution_source="travel_progress") is True
    assert task.status == "completed"
    assert sim.task_timing[task.task_id]["completion_reason"] in {"travel_arrival", "already_at_destination_after_earliest_start"}


def test_no_op_completion_allowed_after_earliest_start_at_destination(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    agent = sim.agents["agent_diego"]
    task = _task(sim, agent.agent_id, "school_dropoff")
    sim.world.current_dt = parse_dt(task.earliest_start)
    agent.current_place = task.destination_place
    assert sim._settle_already_at_destination(agent.agent_id) is True
    assert task.status == "completed"
    row = sim.task_timing[task.task_id]
    assert row["auto_completion_allowed"] is True
    assert row["task_window_state_at_completion"] in {"within_window", "in_progress"}


def test_deadline_scan_does_not_complete_future_task(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    agent = sim.agents["agent_diego"]
    task = _task(sim, agent.agent_id, "return_home")
    allowed, reason = sim.can_auto_complete_at_destination(agent, task, "deadline_scan")
    assert allowed is False
    assert reason == "future_return_home_not_eligible"
    assert task.status == "pending"
