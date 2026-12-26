from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.model.records import DecisionEpisode
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]


def _sim(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 1
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    return KGCSimulation(config=config, output_dir=tmp_path / "graph_delta_summary")


def test_graph_growth_counts_decision_reflection_and_habit_nodes(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    initial = sim.initial_graph_stats
    episode = DecisionEpisode(
        decision_id="decision_v4_test",
        agent_id="agent_diego",
        day=0,
        round=1,
        decision_type="plan_revision",
        packet_id="packet_v4_test",
        selected_action="wait",
    )
    sim.graph_revision.create_decision_episode(episode)
    sim.graph_revision.create_reflection(
        agent_id="agent_diego",
        created_at=sim.world.current_time_iso(),
        summary="v4 growth test",
        trigger_type="unit_test",
    )
    sim.graph_revision.create_or_update_habit(
        agent_id="agent_diego",
        habit_name="v4 unit-test route habit",
        related_route_ids=[],
        strength_delta=0.2,
        created_at=sim.world.current_time_iso(),
    )
    sim.maintenance_summary_by_day = [
        {"node_delta": 2, "edge_delta": 3},
        {"node_delta": 1, "edge_delta": 4},
    ]
    summary = sim._build_summary()
    stats = sim.graph.stats()
    expected_node_growth = stats["node_count"] - initial["node_count"]
    expected_edge_growth = stats["edge_count"] - initial["edge_count"]
    assert summary["decision_episode_count"] >= 1
    assert summary["reflection_node_count"] >= 1
    assert summary["habit_node_count"] >= 1
    assert summary["graph_growth_total_nodes"] == expected_node_growth
    assert summary["graph_growth_total_edges"] == expected_edge_growth
    assert summary["graph_delta_total_nodes"] == summary["graph_growth_total_nodes"]
    assert summary["graph_delta_total_edges"] == summary["graph_growth_total_edges"]
    assert summary["maintenance_node_delta_total"] == 3
    assert summary["maintenance_edge_delta_total"] == 7
    assert summary["graph_growth_total_nodes"] > 0
