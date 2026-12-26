from __future__ import annotations

from datetime import datetime
from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.developer.intervention import DeveloperIntervention
from kgc_abm.model.enums import ActionKind
from kgc_abm.model.records import TaskState
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]


def _sim(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 6
    sim = KGCSimulation(config=config, output_dir=tmp_path / "availability")
    sim._start_day_if_needed(1)
    task = TaskState(
        task_id="task_diego_unavailable_overlap",
        name="Pick up Leo from school",
        task_type="pickup",
        destination_place="place_school",
        earliest_start="2026-05-04T06:15:00",
        latest_finish="2026-05-04T07:45:00",
        priority_level=5,
        deadline_rigidity=0.95,
        failure_cost=0.95,
        beneficiary_id="agent_leo",
        assigned_to="agent_diego",
        transferability=0.8,
    )
    sim.agents["agent_diego"].daily_tasks.insert(0, task)
    sim.graph_revision.sync_task(task, "agent_diego", sim.world.current_day_index)
    return sim


def test_agent_unavailability_materializes_claim_and_belief(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    DeveloperIntervention().inject_compound_event(
        sim,
        {
            "event_id": "dev_diego_unavailable",
            "name": "Diego unavailable",
            "events": [
                {
                    "type": "agent_unavailability",
                    "agent_id": "agent_diego",
                    "start_at": sim.world.current_time_iso(),
                    "end_at": "2026-05-04T07:45:00",
                    "unavailable_until": "2026-05-04T07:45:00",
                    "note": "Unexpected office review blocks departure.",
                }
            ],
        },
    )
    sim.event_manager.poll(sim)

    claims = [n for n in sim.graph.find_nodes(label="KnowledgeClaim") if n.properties.get("claim_type") == "agent_unavailability"]
    assert claims
    claim_id = claims[0].id
    assert sim.graph.find_edges(edge_type="REFERS_TO_AGENT", source=claim_id, target="agent_diego")
    assert sim.graph.find_nodes(label="AgentAvailabilityBelief")
    assert claim_id in sim.agents["agent_diego"].known_claim_ids

    task = sim.agents["agent_diego"].daily_tasks[0]
    summary = sim.availability_disruption_summary("agent_diego", task)
    assert summary["related_claim_ids"] == [claim_id]
    assert summary["affected_agent_id"] == "agent_diego"


def _inject_active_unavailability(sim: KGCSimulation) -> None:
    DeveloperIntervention().inject_compound_event(
        sim,
        {
            "event_id": "dev_diego_unavailable",
            "name": "Diego unavailable",
            "events": [
                {
                    "type": "agent_unavailability",
                    "agent_id": "agent_diego",
                    "start_at": sim.world.current_time_iso(),
                    "end_at": "2026-05-04T07:45:00",
                    "unavailable_until": "2026-05-04T07:45:00",
                    "note": "Unexpected office review blocks departure.",
                }
            ],
        },
    )
    sim.event_manager.poll(sim)


def test_unavailability_blocks_travel_and_uses_structured_defer_or_revise(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    _inject_active_unavailability(sim)
    sim.world.current_dt = sim.world.current_dt.replace(hour=6, minute=20)
    task = sim.agents["agent_diego"].daily_tasks[0]
    route_ids, travel_minutes, reliability = sim.world.pathfind(sim.agents["agent_diego"].current_place, task.destination_place)
    route = {"route_ids": route_ids, "travel_minutes": travel_minutes, "reliability": reliability}

    packet = sim.packet_builder.build(sim, "agent_diego", route)
    assert packet.availability_disruption_summary["active"] is True
    assert packet.availability_disruption_summary["blocked_until"] == "2026-05-04T07:45:00"

    travel = next(action for action in packet.candidate_actions if action["kind"] == ActionKind.TRAVEL.value)
    assert travel["allowed"] is False
    assert travel["block_reason"] == "agent_unavailable_until"

    defer = next(action for action in packet.candidate_actions if action.get("action_id") == "defer_action_due_to_constraint")
    assert defer["allowed"] is True
    assert defer["parameters"]["reason"] == "blocked_by_unavailability"
    assert defer["parameters"]["resume_after"] == "2026-05-04T07:45:00"
    assert defer["parameters"]["blocked_intent_id"]
    assert defer["parameters"]["intended_destination"] == task.destination_place
    assert defer["parameters"]["preserve_original_deadline_failure"] is True
    assert not any(str(action.get("action_id") or "") == "no_reaction" for action in packet.candidate_actions)

    decision = sim.decision_engine.decide(sim, packet)
    assert decision.kind in {ActionKind.REVISE_PLAN, ActionKind.WAIT}
    assert decision.kind != ActionKind.TRAVEL


def test_blocked_intent_release_requeues_recovery_without_rewriting_failed_source(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    _inject_active_unavailability(sim)
    sim.world.current_dt = sim.world.current_dt.replace(hour=6, minute=20)
    agent_id = "agent_diego"
    task = sim.agents[agent_id].daily_tasks[0]
    intent = sim._register_blocked_intent(  # noqa: SLF001 - regression test for engine registry semantics
        agent_id,
        task,
        {
            "reason": "blocked_by_unavailability",
            "blocked_until": "2026-05-04T07:45:00",
            "resume_after": "2026-05-04T07:45:00",
            "blocked_intent_id": f"blocked_intent__{task.task_id}",
            "intended_action": "travel_now",
            "intended_destination": task.destination_place,
            "preserve_original_deadline_failure": True,
        },
    )
    assert intent["status"] == "blocked"

    sim.world.current_dt = sim.world.current_dt.replace(hour=7, minute=50)
    sim._fail_task(  # noqa: SLF001 - failure preservation contract
        agent_id,
        task,
        failure_reason="deadline_missed_due_to_branch_unavailability",
        resolution_source="deadline_scan",
    )
    assert task.status == "failed"
    assert (sim.task_timing.get(task.task_id) or {}).get("failure_reason") == "deadline_missed_due_to_branch_unavailability"

    sim._clear_agent_unavailability_if_expired(agent_id, sim.world.current_time_iso())  # noqa: SLF001
    sim._release_blocked_intents_for_agent(agent_id)  # noqa: SLF001

    updated_intent = sim.blocked_intents[intent["blocked_intent_id"]]
    assert updated_intent["status"] == "requeued"
    assert updated_intent.get("recovery_task_id")
    recovery = next(t for t in sim.agents[agent_id].daily_tasks if t.task_id == updated_intent["recovery_task_id"])
    assert recovery.source_task_id == task.task_id
    assert recovery.destination_place == task.destination_place
    assert recovery.status == "pending"
    assert recovery.facility_id == ""
    assert task.status == "failed"

    route_ids, _travel_minutes, _reliability = sim.world.pathfind(sim.agents[agent_id].current_place, recovery.destination_place)
    assert sim._commit_travel(  # noqa: SLF001 - recovery should close via normal travel_progress
        agent_id,
        recovery,
        {"task_id": recovery.task_id, "destination_place": recovery.destination_place, "route_ids": route_ids},
    )
    sim.world.current_dt = datetime.fromisoformat(sim.agents[agent_id].travel_leg.arrival_time)
    sim._update_travel_progress(sim.world.current_time_iso())  # noqa: SLF001
    assert recovery.status == "completed"
    assert sim.task_timing[recovery.task_id]["completed_at"] == sim.world.current_time_iso()
    assert task.status == "failed"
