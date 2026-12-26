from __future__ import annotations

from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.model.records import TaskState
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]


def _make_sim(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 6
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    sim = KGCSimulation(config=config, output_dir=tmp_path / "claim_review")
    sim._start_day_if_needed(1)
    return sim


def _task() -> TaskState:
    return TaskState(
        task_id="task_claim_review_school",
        name="School pickup risk review",
        task_type="pickup",
        destination_place="place_school",
        earliest_start="2026-05-04T07:15:00",
        latest_finish="2026-05-04T08:15:00",
        priority_level=5,
        deadline_rigidity=0.95,
        failure_cost=0.95,
        beneficiary_id="agent_leo",
        assigned_to="agent_diego",
        transferability=0.8,
    )


def _add_claim(sim: KGCSimulation) -> str:
    sim.graph.add_node(
        ["Event"],
        
        {
            "name": "Morning route disruption",
            "event_type": "route_disruption",
            "starts_at": "2026-05-04T07:10:00",
            "ends_at": "2026-05-04T09:30:00",
            "active": True,
            "route_ids": ["route_north_school"],
        },
        node_id="evt_claim_review"
    )
    sim.graph_revision.upsert_claim(
        "claim_review_route",
        "route_north_school is disrupted",
        status="supported",
        confidence=0.9,
        related_event="evt_claim_review",
        related_route="route_north_school",
        source_type="developer",
        created_at="2026-05-04T07:10:00",
    )
    sim.graph.nodes["claim_review_route"].properties["updated_at"] = "2026-05-04T07:10:00"
    sim.agents["agent_diego"].known_claim_ids.append("claim_review_route")
    return "claim_review_route"


def test_claim_review_state_suppresses_repeated_unchanged_claim(tmp_path: Path) -> None:
    sim = _make_sim(tmp_path)
    task = _task()
    claim_id = _add_claim(sim)

    first = sim.evaluate_claim_review_need("agent_diego", task, [claim_id], ["evt_claim_review"])
    assert first["needed"] is True
    assert first["new_or_updated_claim_ids"] == [claim_id]

    sim.record_claim_review_state("agent_diego", claim_id, task, decision_id="decision_one", reason=first["reason"])
    second = sim.evaluate_claim_review_need("agent_diego", task, [claim_id], ["evt_claim_review"])
    assert second["needed"] is False
    assert claim_id in second["already_reviewed_claim_ids"]
    assert second["claim_review_cooldown_active"] is True

    loaded = KGCSimulation.from_dict(sim.to_dict())
    third = loaded.evaluate_claim_review_need("agent_diego", task, [claim_id], ["evt_claim_review"])
    assert third["needed"] is False
    assert claim_id in third["already_reviewed_claim_ids"]


def test_claim_update_bypasses_claim_review_cooldown(tmp_path: Path) -> None:
    sim = _make_sim(tmp_path)
    task = _task()
    claim_id = _add_claim(sim)
    first = sim.evaluate_claim_review_need("agent_diego", task, [claim_id], ["evt_claim_review"])
    sim.record_claim_review_state("agent_diego", claim_id, task, decision_id="decision_one", reason=first["reason"])

    claim = sim.graph.nodes[claim_id]
    claim.properties["confidence"] = 0.55
    claim.properties["updated_at"] = "2026-05-04T07:40:00"
    second = sim.evaluate_claim_review_need("agent_diego", task, [claim_id], ["evt_claim_review"])
    assert second["needed"] is True
    assert claim_id in second["new_or_updated_claim_ids"]
    assert second["claim_review_reason"] == "claim_changed"
