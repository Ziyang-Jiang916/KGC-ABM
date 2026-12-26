from __future__ import annotations

from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.developer.intervention import DeveloperIntervention
from kgc_abm.environment.temporal import is_event_active
from kgc_abm.model.records import TaskState
from kgc_abm.sim.engine import KGCSimulation
from kgc_abm.utils import parse_dt

ROOT = Path(__file__).resolve().parents[1]


def _sim(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 6
    sim = KGCSimulation(config=config, output_dir=tmp_path / "temporal_event_validity")
    sim._start_day_if_needed(1)
    return sim


def _inject_south_school_disruption(sim: KGCSimulation) -> str:
    event_id = "branch_a_route_south_school_disruption"
    DeveloperIntervention().inject_route_event(
        sim,
        event_id=event_id,
        name="Branch A South Homes-School route disruption",
        route_id="route_south_school",
        severity="high",
        start_at="2026-05-04T07:10:00",
        end_at="2026-05-04T08:45:00",
        reliability=0.25,
        travel_time_multiplier=4.0,
        description="Temporary disruption on the South Homes-School route.",
    )
    return event_id


def _school_task() -> TaskState:
    return TaskState(
        task_id="task_temporal_school_dropoff",
        name="Temporal school route check",
        task_type="dropoff",
        destination_place="place_school",
        earliest_start="2026-05-04T07:20:00",
        latest_finish="2026-05-04T08:20:00",
        priority_level=5,
        deadline_rigidity=0.9,
        failure_cost=0.8,
        beneficiary_id="agent_ava",
        child_id="agent_ava",
        assigned_to="agent_karan",
    )


def test_unified_event_active_predicate_uses_half_open_interval() -> None:
    event = {
        "valid_from": "2026-05-04T07:10:00",
        "valid_until": "2026-05-04T08:45:00",
        "event_type": "route_disruption",
    }

    assert is_event_active(event, "2026-05-04T07:10:00") is True
    assert is_event_active(event, "2026-05-04T07:30:00") is True
    assert is_event_active(event, "2026-05-04T08:44:59") is True
    assert is_event_active(event, "2026-05-04T08:45:00") is False
    assert is_event_active(event, "2026-05-04T17:30:00") is False


def test_route_state_resolver_active_at_0730_and_baseline_at_1730(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    event_id = _inject_south_school_disruption(sim)

    sim.world.current_dt = parse_dt("2026-05-04T07:30:00")
    sim.event_manager.poll(sim)
    active_state = sim.world.resolve_route_state("route_south_school", sim.world.current_dt)
    assert active_state["temporal_status"] == "disrupted"
    assert active_state["effective_reliability"] == 0.25
    assert active_state["travel_time_multiplier"] == 4.0
    assert event_id in active_state["active_event_ids"]

    sim.world.current_dt = parse_dt("2026-05-04T17:30:00")
    sim.event_manager.poll(sim)
    expired_state = sim.world.resolve_route_state("route_south_school", sim.world.current_dt)
    baseline = sim.world.baseline_route_states["route_south_school"]
    assert expired_state["temporal_status"] == "baseline"
    assert expired_state["effective_reliability"] == baseline.route_reliability == 0.96
    assert expired_state["travel_time_multiplier"] == 1.0
    assert expired_state["active_event_ids"] == []
    assert event_id in expired_state["historical_event_ids"]


def test_decision_route_result_separates_active_and_historical_evidence(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    event_id = _inject_south_school_disruption(sim)
    task = _school_task()
    sim.agents["agent_karan"].current_place = "place_south_homes"

    sim.world.current_dt = parse_dt("2026-05-04T07:30:00")
    sim.event_manager.poll(sim)
    active_result = sim._build_route_result_for_decision("agent_karan", task)
    assert "route_south_school" in active_result["affected_route_ids"]
    assert event_id in active_result["related_event_ids"]
    assert any(e.get("event_id") == event_id and e.get("current_status") == "active" for e in active_result["active_evidence"])
    assert active_result["route_candidate_reason"]["reason"] == "active disruption reduced reliability"

    sim.world.current_dt = parse_dt("2026-05-04T17:30:00")
    sim.event_manager.poll(sim)
    expired_result = sim._build_route_result_for_decision("agent_karan", task)
    assert "route_south_school" not in expired_result["affected_route_ids"]
    assert event_id not in expired_result["related_event_ids"]
    assert expired_result["route_candidate_reason"]["reason"] != "active disruption reduced reliability"
    assert not any(e.get("event_id") == event_id for e in expired_result["active_evidence"])
    assert any(e.get("event_id") == event_id and e.get("current_status") == "expired" for e in expired_result["historical_evidence"])

    hard_constraints = sim.packet_builder._hard_constraints(sim, "agent_karan", task, expired_result)
    assert not any("Route disruption evidence" in c for c in hard_constraints)


def test_expired_event_kept_in_kgc_with_temporal_status(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    event_id = _inject_south_school_disruption(sim)

    sim.world.current_dt = parse_dt("2026-05-04T07:30:00")
    sim.event_manager.poll(sim)
    event_node = sim.graph.nodes[event_id]
    assert event_node.properties.get("temporal_status") == "active"

    sim.world.current_dt = parse_dt("2026-05-04T17:30:00")
    sim.event_manager.poll(sim)
    event_node = sim.graph.nodes[event_id]
    assert event_node.properties.get("temporal_status") == "expired"
    assert event_node.properties.get("active") is False

    route_beliefs = [
        node
        for node in sim.graph.find_nodes(label="RouteReliabilityBelief")
        if node.properties.get("route_id") == "route_south_school"
        and (node.properties.get("related_event") == event_id or node.properties.get("event_id") == event_id)
    ]
    assert route_beliefs
    assert all(node.properties.get("temporal_status") == "expired" for node in route_beliefs)

    claims = [
        node
        for node in sim.graph.find_nodes(label="KnowledgeClaim")
        if node.properties.get("related_event") == event_id
    ]
    assert claims
    assert all(node.properties.get("temporal_status") == "expired" for node in claims)
