from __future__ import annotations

from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.model.enums import CoordinationAcceptance
from kgc_abm.model.records import CoordinationState, TaskState
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]


def _sim(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 6
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    sim = KGCSimulation(config=config, output_dir=tmp_path / "handoff")
    sim._start_day_if_needed(1)
    return sim


def test_committed_handoff_supersedes_original_task_and_creates_delegated_task(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    task = TaskState(
        task_id="task_original_pickup",
        name="Pick up Leo from school",
        task_type="pickup",
        destination_place=sim.agents["agent_fiona"].current_place,
        earliest_start="2026-05-04T06:15:00",
        latest_finish="2026-05-04T08:30:00",
        priority_level=5,
        deadline_rigidity=0.95,
        failure_cost=0.95,
        beneficiary_id="agent_leo",
        assigned_to="agent_diego",
        transferability=0.9,
    )
    sim.agents["agent_diego"].daily_tasks.insert(0, task)
    sim.graph_revision.sync_task(task, "agent_diego", sim.world.current_day_index)
    sim._ensure_task_timing(task, "agent_diego")

    episode = CoordinationState(
        episode_id="coord_unit_handoff",
        task_id=task.task_id,
        requester_id="agent_diego",
        target_id="agent_fiona",
        beneficiary_id="agent_leo",
        created_at=sim.world.current_time_iso(),
        available_backups=["agent_fiona"],
        delegation_feasibility=1.0,
        acceptance_status=CoordinationAcceptance.PENDING,
        handoff_deadline=task.latest_finish,
    )
    sim.coordination_registry[episode.episode_id] = episode
    sim.graph.add_node(
        ["CoordinationEpisode"],
        {
            "task_id": task.task_id,
            "requester_id": "agent_diego",
            "target_id": "agent_fiona",
            "beneficiary_id": "agent_leo",
            "status": "proposed",
        },
        node_id=episode.episode_id,
    )

    accepted = sim._commit_coordination_response("agent_fiona", {"episode_id": episode.episode_id, "response": "accepted"})
    assert accepted is True
    assert task.status == "delegated"
    assert task.delegated_to == "agent_fiona"
    assert task.delegated_task_id
    assert task.resolved_by == "handoff"
    assert task.handoff_committed_at == sim.world.current_time_iso()

    delegated = sim._find_task(task.delegated_task_id)
    assert delegated is not None
    assert delegated.assigned_to == "agent_fiona"
    assert delegated.source_task_id == task.task_id
    assert delegated.handoff_coordination_id == episode.episode_id
    assert sim.graph.find_edges(edge_type="REASSIGNS", source=episode.episode_id, target=task.task_id)
    assert sim.graph.find_edges(edge_type="DELEGATED_TO", source=task.task_id, target=task.delegated_task_id)

    metrics = sim._coordination_metrics()
    assert metrics["episode_count"] == 1
    assert metrics["handoff_committed_count"] == 1
    assert metrics["successful_episode_count"] == 1
    assert metrics["episode_success_rate"] == 1.0

    summary = sim._build_summary()
    assert summary["superseded_original_task_count"] >= 1
    assert summary["delegated_task_count"] >= 1
    original_rows = [row for row in sim.task_timing.values() if row.get("task_id") == task.task_id]
    assert original_rows[-1]["status"] == "delegated"
