from types import SimpleNamespace
from kgc_abm.config import MaintenanceConfig, RetrievalControlConfig
from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.maintenance.maintenance import MaintenanceEngine


def test_maintenance_compacts_decisions_into_route_and_task_patterns():
    graph = PropertyGraph()
    graph.add_node(node_id="agent_a", labels=["Agent"], properties={"name": "A"})
    graph.add_node(node_id="route_a", labels=["Route"], properties={"name": "Route A"})
    for i in range(2):
        did = f"decision_{i}"
        graph.add_node(node_id=did, labels=["DecisionEpisode", "Event"], properties={
            "agent_id": "agent_a",
            "day": 1,
            "task_type": "pickup",
            "beneficiary_id": "child_a",
            "selected_route_ids": ["route_a"],
            "deadline_missed": False,
            "lateness_minutes": 0,
            "episode_shell": {"decision_id": did, "agent_id": "agent_a", "day": 1, "task_type": "pickup", "beneficiary_id": "child_a", "selected_route_ids": ["route_a"]},
            "full_evidence_node_ids": ["route_a"],
        })
        graph.add_edge(did, "route_a", "USES_IN_DECISION", {"default_traversable": True})
    sim = SimpleNamespace(
        graph=graph,
        world=SimpleNamespace(current_day_index=1, current_round=48, current_time_iso=lambda: "2026-05-04T23:00:00"),
        config=SimpleNamespace(retrieval_control=RetrievalControlConfig()),
        maintenance_trace=[],
    )
    report = MaintenanceEngine(MaintenanceConfig())._run_retrieval_compaction(sim, "2026-05-04T23:00:00")
    assert report["archived_decision_episode_count"] == 2
    assert report["route_experience_count"] >= 1
    assert report["task_pattern_count"] >= 1
    assert graph.find_nodes(label="RouteExperience")
    assert graph.find_nodes(label="TaskPattern")
    assert all(edge.properties.get("default_traversable") is False for edge in graph.find_edges(edge_type="USES_IN_DECISION"))
