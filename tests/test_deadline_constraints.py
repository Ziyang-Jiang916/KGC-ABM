from pathlib import Path

from kgc_abm.agent.llm import OpenAICompatibleDecisionClient
from kgc_abm.config import LLMConfig, RuntimeConfig
from kgc_abm.model.enums import ActionKind, DecisionType
from kgc_abm.model.records import DecisionPacket
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]


def _sim(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 4
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    config.export.export_decision_packets = False
    config.export.export_activated_subgraphs = False
    sim = KGCSimulation(config=config, output_dir=tmp_path / "deadline_constraints")
    sim._start_day_if_needed(sim.world.current_day_index)
    return sim


def _grace_commute(sim: KGCSimulation):
    return next(task for task in sim.agents["agent_grace"].daily_tasks if task.name == "Commute to Civic Hub")


def _route(sim: KGCSimulation, agent_id: str, task):
    route_ids, travel_minutes, reliability = sim.world.pathfind(sim.agents[agent_id].current_place, task.destination_place)
    return {"route_ids": route_ids, "travel_minutes": travel_minutes, "reliability": reliability}


def _packet_with_blocked_wait() -> DecisionPacket:
    return DecisionPacket(
        agent_id="agent_a",
        decision_type=DecisionType.PLAN_REVISION,
        trigger="deadline",
        current_problem="go now",
        current_time="2026-05-04T08:50:00",
        agent_role_summary="tester",
        active_subgraph_types=["ego"],
        top_facts=[],
        hard_constraints=[],
        soft_preferences=[],
        candidate_actions=[
            {"kind": "wait", "parameters": {}, "summary": "blocked", "allowed": False, "block_reason": "wait_would_cause_lateness"},
            {"kind": "travel", "parameters": {"task_id": "task_1", "destination_place": "place_civic_hub", "route_ids": ["route_a"]}, "summary": "go"},
        ],
    )


def test_wait_removed_or_blocked_when_wait_causes_lateness(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    sim.world.current_dt = sim.world.current_dt.replace(hour=8, minute=50)
    task = _grace_commute(sim)
    packet = sim.packet_builder.build(sim, "agent_grace", _route(sim, "agent_grace", task))
    wait = next(action for action in packet.candidate_actions if action["kind"] == ActionKind.WAIT.value)
    assert packet.will_be_late_if_wait is True
    assert wait["allowed"] is False
    assert wait["block_reason"] == "wait_would_cause_lateness"
    assert any(action["kind"] == ActionKind.TRAVEL.value for action in packet.candidate_actions)


def test_wait_allowed_when_no_feasible_travel_exists(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    sim.world.current_dt = sim.world.current_dt.replace(hour=9, minute=0)
    task = _grace_commute(sim)
    actions = sim.packet_builder._candidate_actions(
        sim,
        "agent_grace",
        DecisionType.PLAN_REVISION,
        task,
        {"route_ids": [], "travel_minutes": 9999, "reliability": 0.0},
        {"claim_ids": [], "coordination_ids": []},
    )
    wait = next(action for action in actions if action["kind"] == ActionKind.WAIT.value)
    assert wait["will_be_late_if_wait"] is True
    assert wait["allowed"] is True


def test_late_task_gets_recover_candidate(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    sim.world.current_dt = sim.world.current_dt.replace(hour=9, minute=10)
    task = _grace_commute(sim)
    actions = sim.packet_builder._candidate_actions(
        sim,
        "agent_grace",
        DecisionType.PLAN_REVISION,
        task,
        _route(sim, "agent_grace", task),
        {"claim_ids": [], "coordination_ids": []},
    )
    assert actions[0]["kind"] == ActionKind.RECOVER_AFTER_MISSED_DEADLINE.value
    assert actions[0]["parameters"]["failure_reason"] == "deadline_missed"


def test_deadline_constraint_rejection_is_not_api_error() -> None:
    client = OpenAICompatibleDecisionClient(LLMConfig(enabled=False))
    decision = client._validate_and_convert({"selected_action": "wait", "confidence": 0.2, "explanation": "pause"}, _packet_with_blocked_wait())
    assert decision is None
    assert client.last_validation_status == "rejected_by_deadline_constraint"
    assert client.last_error_type == "deadline_constraint"
    assert client.last_error == "wait_would_cause_lateness"


def test_deadline_constraint_rejection_summary_count(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    sim.decision_trace = [
        {
            "decision_mode": "heuristic",
            "validation_status": "rejected_by_deadline_constraint",
            "accepted": True,
            "fallback_used": True,
            "fallback_reason": "wait_would_cause_lateness",
            "llm_attempted": True,
            "llm_error_type": "deadline_constraint",
            "normalization_applied": False,
        }
    ]
    summary = sim._build_summary()
    assert summary["deadline_constraint_rejection_count"] == 1
    assert summary["fallback_due_to_deadline_constraint_count"] == 1
    assert summary["api_error_count"] == 0
    assert summary["invalid_decision_count"] == 0
