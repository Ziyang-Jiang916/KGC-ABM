from datetime import timedelta
from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.model.enums import ActionKind
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]


def _sim(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 4
    config.simulation.end_time = "10:00"
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    config.export.export_decision_packets = False
    config.export.export_activated_subgraphs = False
    sim = KGCSimulation(config=config, output_dir=tmp_path / "travel_progression")
    sim._start_day_if_needed(sim.world.current_day_index)
    sim.world.current_dt = sim.world.current_dt.replace(hour=8, minute=30)
    sim.world.current_round = 15
    return sim


def _grace_commute(sim: KGCSimulation):
    return next(task for task in sim.agents["agent_grace"].daily_tasks if task.name == "Commute to Civic Hub")


def _route_params(sim: KGCSimulation, task):
    route_ids, _, _ = sim.world.pathfind(sim.agents["agent_grace"].current_place, task.destination_place)
    return {"task_id": task.task_id, "destination_place": task.destination_place, "route_ids": route_ids}


def _start_grace_travel(sim: KGCSimulation):
    task = _grace_commute(sim)
    assert sim._commit_travel("agent_grace", task, _route_params(sim, task)) is True
    return task, sim.agents["agent_grace"].travel_leg.arrival_time


def test_travel_in_progress_not_replanned_before_eta(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    task, eta = _start_grace_travel(sim)
    decision_count_before = len(sim.decision_trace)
    sim.world.current_dt = sim.world.current_dt + timedelta(minutes=10)
    sim.world.current_round += 1
    sim.process_agent("agent_grace")
    assert len(sim.decision_trace) == decision_count_before
    assert sim.agents["agent_grace"].travel_leg.arrival_time == eta
    row = sim.task_timing[task.task_id]
    assert row["travel_in_progress"] is True
    assert row["continued_travel_without_llm"] is True
    assert any(item["event_type"] == "continue_travel_without_llm" for item in sim.travel_progress_trace)


def test_travel_arrival_commits_once_when_eta_reached(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    task, _eta = _start_grace_travel(sim)
    sim.world.current_dt = sim.world.current_dt.replace(hour=8, minute=50)
    sim.world.current_round += 2
    sim._update_travel_progress(sim.world.current_time_iso())
    assert sim.agents["agent_grace"].travel_leg is None
    assert sim.agents["agent_grace"].current_place == task.destination_place
    assert task.status == "completed"
    row = sim.task_timing[task.task_id]
    assert row["arrival_committed_at"] == sim.world.current_time_iso()
    assert row["travel_in_progress"] is False
    assert row["resolution_source"] == "travel_progress"
    arrivals = [item for item in sim.travel_progress_trace if item["event_type"] == "arrival_committed" and item["task_id"] == task.task_id]
    assert len(arrivals) == 1


def test_repeated_travel_does_not_reset_eta(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    task, eta = _start_grace_travel(sim)
    assert sim._commit_travel("agent_grace", task, _route_params(sim, task)) is True
    assert sim.agents["agent_grace"].travel_leg.arrival_time == eta
    row = sim.task_timing[task.task_id]
    assert row["repeated_travel_decision_count"] == 1
    assert row["eta_reset_count"] == 0
    assert any(item["event_type"] == "repeated_travel_decision_ignored" for item in sim.travel_progress_trace)


def test_grace_like_commute_does_not_fail_when_initial_travel_arrives_before_deadline(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    task, eta = _start_grace_travel(sim)
    assert eta < task.latest_finish
    for _ in range(3):
        sim.world.current_dt += timedelta(minutes=10)
        sim.world.current_round += 1
        sim._update_travel_progress(sim.world.current_time_iso())
        sim.process_agent("agent_grace")
    assert task.status == "completed"
    row = sim.task_timing[task.task_id]
    assert row["failure_reason"] == ""
    assert row["is_late"] is False
    assert row["lateness_minutes"] == 0


def test_travel_can_replan_only_with_explicit_disruption_or_override(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    task, eta = _start_grace_travel(sim)
    sim.world.current_dt += timedelta(minutes=10)
    sim.world.current_round += 1
    blocked_params = {**_route_params(sim, task), "replan_reason": ""}
    assert sim._commit_travel("agent_grace", task, blocked_params) is True
    assert sim.agents["agent_grace"].travel_leg.arrival_time == eta

    override_params = {**_route_params(sim, task), "allow_replan": True, "replan_reason": "route_disruption"}
    assert sim._commit_travel("agent_grace", task, override_params) is True
    new_eta = sim.agents["agent_grace"].travel_leg.arrival_time
    assert new_eta != eta
    row = sim.task_timing[task.task_id]
    assert row["travel_replanned"] is True
    assert row["travel_replan_reason"] == "route_disruption"
    assert row["previous_estimated_arrival_at"] == eta
    assert row["new_estimated_arrival_at"] == new_eta
    assert row["eta_reset_count"] == 1
