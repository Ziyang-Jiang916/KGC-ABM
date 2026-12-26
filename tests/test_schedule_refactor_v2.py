from __future__ import annotations

from pathlib import Path

from kgc_abm.agent.llm import OpenAICompatibleDecisionClient
from kgc_abm.config import LLMConfig, RuntimeConfig
from kgc_abm.environment.world import EnvironmentModel
from kgc_abm.model.enums import DecisionType
from kgc_abm.model.records import DecisionPacket, TaskState
from kgc_abm.sim.engine import KGCSimulation
from kgc_abm.utils import parse_clock_minutes, parse_dt

ROOT = Path(__file__).resolve().parents[1]


def _sim(tmp_path: Path, agents: int = 24) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_schedule_v2_1day.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = agents
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    config.export.export_decision_packets = False
    config.export.export_activated_subgraphs = False
    sim = KGCSimulation(config=config, output_dir=tmp_path / "schedule_v2")
    sim._start_day_if_needed(1)
    return sim


def _task(sim: KGCSimulation, agent_id: str, task_type: str) -> TaskState:
    return next(task for task in sim.agents[agent_id].daily_tasks if task.task_type == task_type)


def _mark_before_pickup_completed(sim: KGCSimulation, agent_id: str) -> None:
    pickup = _task(sim, agent_id, "school_pickup")
    for task in sim.agents[agent_id].daily_tasks:
        if parse_dt(task.latest_finish) < parse_dt(pickup.latest_finish):
            task.status = "completed"


def test_hhmm_parser_and_legacy_hour_compatibility() -> None:
    assert parse_clock_minutes("07:30") == 450
    assert parse_clock_minutes("7:30") == 450
    assert parse_clock_minutes("17:00") == 1020
    scenario = {
        "places": [{"id": "place_school"}, {"id": "place_legacy"}],
        "routes": [],
        "facilities": [
            {"id": "facility_school", "place_id": "place_school", "open_time": "07:30", "open_hour": 6, "close_time": "18:00"},
            {"id": "facility_legacy", "place_id": "place_legacy", "open_hour": 7, "close_hour": 18},
        ],
    }
    env = EnvironmentModel.from_scenario(scenario, "2026-05-04T06:00:00", 10, 24, "23:00")
    assert env.facility_states["facility_school"].open_time == "07:30"
    assert env.facility_states["facility_school"].open_minutes == 450
    assert env.facility_states["facility_legacy"].open_time == "07:00"
    assert env.facility_states["facility_legacy"].close_time == "18:00"


def test_school_dropoff_pickup_window_guards(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    agent = sim.agents["agent_diego"]
    dropoff = _task(sim, agent.agent_id, "school_dropoff")
    pickup = _task(sim, agent.agent_id, "school_pickup")
    agent.current_place = "place_school"

    sim.world.current_dt = parse_dt("2026-05-04T07:20:00")
    allowed, reason = sim.can_auto_complete_at_destination(agent, dropoff, "pre_decision_check")
    assert (allowed, reason) == (False, "facility_not_open")

    sim.world.current_dt = parse_dt("2026-05-04T07:30:00")
    allowed, reason = sim.can_auto_complete_at_destination(agent, dropoff, "pre_decision_check")
    assert allowed is True

    sim.world.current_dt = parse_dt("2026-05-04T08:31:00")
    assert sim._late_status_for_task(dropoff, sim.world.current_dt)[0] == "school_late"

    sim.world.current_dt = parse_dt("2026-05-04T16:59:00")
    allowed, reason = sim.can_auto_complete_at_destination(agent, pickup, "pre_decision_check")
    assert (allowed, reason) == (False, "future_pickup_not_eligible")

    sim.world.current_dt = parse_dt("2026-05-04T17:00:00")
    allowed, reason = sim.can_auto_complete_at_destination(agent, pickup, "pre_decision_check")
    assert allowed is True

    sim.world.current_dt = parse_dt("2026-05-04T18:01:00")
    allowed, reason = sim.can_auto_complete_at_destination(agent, pickup, "pre_decision_check")
    assert (allowed, reason) == (False, "critical_pickup_deadline_missed")


def test_work_shift_blocks_ordinary_early_leave(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    diego_pickup = _task(sim, "agent_diego", "school_pickup")
    sim.agents["agent_diego"].current_place = "place_office_hub"
    sim.world.current_dt = parse_dt("2026-05-04T17:20:00")
    blocked, reason, shift = sim._ordinary_early_leave_violation("agent_diego", diego_pickup)
    assert blocked is True
    assert shift and shift["shift_end"] == "17:30"
    assert "ordinary_early_leave_blocked" in reason

    sim.world.current_dt = parse_dt("2026-05-04T17:30:00")
    blocked, _, _ = sim._ordinary_early_leave_violation("agent_diego", diego_pickup)
    assert blocked is False

    riya_return = _task(sim, "agent_riya", "return_home")
    sim.agents["agent_riya"].current_place = "place_school"
    sim.world.current_dt = parse_dt("2026-05-04T17:00:00")
    blocked, _, shift = sim._ordinary_early_leave_violation("agent_riya", riya_return)
    assert blocked is False
    assert shift and shift["shift_end"] == "17:00"


def test_windowed_pickup_planner_latest_safe_departure(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    pickup = _task(sim, "agent_diego", "school_pickup")
    sim.agents["agent_diego"].current_place = "place_office_hub"
    route = {"route_ids": ["route_office_school"], "travel_minutes": 9, "reliability": 1.0}

    sim.world.current_dt = parse_dt("2026-05-04T17:30:00")
    actions = sim.packet_builder._candidate_actions(sim, "agent_diego", DecisionType.PLAN_REVISION, pickup, route, {"claim_ids": [], "coordination_ids": [], "trigger": "test"})
    assert any(a["action_id"] == "travel_now" and a["allowed"] is True for a in actions)
    assert any(a["action_id"] == "wait_10min_then_travel" and a["allowed"] is True for a in actions)
    assert any(a["action_id"] == "wait_until_latest_safe_departure" for a in actions)
    assert next(a for a in actions if a["action_id"] == "travel_now")["latest_safe_departure_time"].endswith("17:43:00")

    sim.world.current_dt = parse_dt("2026-05-04T17:50:00")
    actions = sim.packet_builder._candidate_actions(sim, "agent_diego", DecisionType.PLAN_REVISION, pickup, route, {"claim_ids": [], "coordination_ids": [], "trigger": "test"})
    wait = next(a for a in actions if a["action_id"] == "wait_10min_then_travel")
    assert wait["allowed"] is False
    assert wait["block_reason"] == "wait_would_cause_lateness"


def test_unsafe_wait_proposal_validator_and_learning_update(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    pickup = _task(sim, "agent_diego", "school_pickup")
    packet = DecisionPacket(
        agent_id="agent_diego",
        decision_type=DecisionType.PLAN_REVISION,
        trigger="deadline pressure",
        current_problem="unsafe wait proposal",
        current_time="2026-05-04T17:50:00",
        agent_role_summary="parent",
        active_subgraph_types=["ego", "plan_routine"],
        top_facts=[],
        hard_constraints=["pickup_deadline=18:00"],
        soft_preferences=[],
        candidate_actions=[
            {"kind": "wait", "summary": "wait", "allowed": False, "block_reason": "wait_would_cause_lateness"},
            {"kind": "travel", "summary": "travel now", "allowed": True, "parameters": {"task_id": pickup.task_id, "route_ids": ["route_office_school"], "destination_place": "place_school"}},
        ],
    )
    client = OpenAICompatibleDecisionClient(LLMConfig(enabled=False))
    assert client._validate_and_convert({"selected_action": "wait", "confidence": 0.1, "explanation": "risky"}, packet) is None
    assert client.last_validation_status == "rejected_by_deadline_constraint"

    refs = sim._record_unsafe_proposal_learning("agent_diego", pickup, "decision_test", "wait", "travel", "wait_would_cause_lateness", 10, 1.0)
    assert len(refs) == 2
    assert sim.agents["agent_diego"].habit_scores[f"departure_buffer:{pickup.task_type}:{pickup.destination_place}"] >= 10
    assert any(node.properties.get("proposed_action") == "wait" for node in sim.graph.find_nodes(label="UnsafeProposal"))


def test_pickup_completion_auto_generates_escort_home_and_moves_child(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    caregiver = sim.agents["agent_diego"]
    child = sim.agents["agent_leo"]
    pickup = _task(sim, caregiver.agent_id, "school_pickup")
    _mark_before_pickup_completed(sim, caregiver.agent_id)
    sim.world.current_dt = parse_dt("2026-05-04T17:40:00")
    caregiver.current_place = "place_school"
    child.current_place = "place_school"

    assert sim._complete_task(caregiver.agent_id, pickup, completion_reason="test_pickup", resolution_source="manual_complete") is True
    escort = next(task for task in caregiver.daily_tasks if task.task_type == "escort_home" and task.source_task_id == pickup.task_id)
    assert escort.auto_generated_task is True
    assert escort.child_attached is True
    assert child.current_guardian == caregiver.agent_id
    assert pickup.escort_group_id == escort.escort_group_id

    route_ids, _, _ = sim.world.pathfind(caregiver.current_place, escort.destination_place)
    assert sim._commit_travel(caregiver.agent_id, escort, {"route_ids": route_ids}) is True
    arrival = caregiver.travel_leg.arrival_time
    sim.world.current_dt = parse_dt(arrival)
    sim._update_travel_progress(sim.world.current_time_iso())
    assert caregiver.current_place == caregiver.home_place
    assert child.current_place == caregiver.home_place
    assert escort.status == "completed"



def test_optional_late_completion_is_recorded_low_severity(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    agent = sim.agents["agent_diego"]
    agent.current_place = agent.home_place
    sim.world.current_dt = parse_dt("2026-05-04T12:10:00")
    optional = TaskState(
        task_id="task_optional_late_test",
        name="Optional errand",
        task_type="optional_errand",
        destination_place=agent.home_place,
        earliest_start="2026-05-04T11:00:00",
        latest_finish="2026-05-04T12:00:00",
        priority_level=1,
        deadline_rigidity=0.1,
        failure_cost=0.1,
        deadline_type="soft_optional",
        assigned_to=agent.agent_id,
        status="pending",
    )
    agent.daily_tasks.append(optional)

    assert sim._complete_task(agent.agent_id, optional, completion_reason="optional_late_allowed", resolution_source="manual_complete") is True
    row = sim.task_timing[optional.task_id]
    assert optional.status == "completed"
    assert row["is_late"] is True
    assert row["late_status"] == "late"
    assert row["late_severity"] == "low"
    assert row["hard_constraint_violated"] is False


def test_unavoidable_hard_pickup_failure_is_explicit(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    pickup = _task(sim, "agent_diego", "school_pickup")
    sim.world.current_dt = parse_dt("2026-05-04T18:10:00")

    assert sim._fail_task("agent_diego", pickup, failure_reason="deadline_missed_unavoidable", resolution_source="deadline_scan") is True
    row = sim.task_timing[pickup.task_id]
    assert pickup.status == "failed"
    assert row["is_late"] is True
    assert row["late_status"] == "critical_pickup_failure"
    assert row["late_severity"] == "critical"
    assert row["hard_constraint_violated"] is True
    assert row["failure_reason"] == "deadline_missed_unavoidable"

def test_coordination_request_when_shift_blocks_latest_safe_departure(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    _mark_before_pickup_completed(sim, "agent_diego")
    sim.agents["agent_diego"].current_place = "place_office_hub"
    sim.world.current_dt = parse_dt("2026-05-04T17:10:00")

    original_pathfind = sim.world.pathfind

    def slow_path(origin: str, destination: str):
        if origin == "place_office_hub" and destination == "place_school":
            return ["route_office_school"], 45, 1.0
        return original_pathfind(origin, destination)

    sim.world.pathfind = slow_path  # type: ignore[method-assign]
    routing = sim.router.route(sim, "agent_diego")
    assert routing["decision_type"] == DecisionType.COORDINATION_REQUEST
    assert "shift_end blocks latest safe departure" in routing["trigger"]
