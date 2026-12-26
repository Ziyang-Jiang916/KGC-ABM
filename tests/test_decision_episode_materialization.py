from __future__ import annotations

from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.maintenance.graph_revision import GraphRevisionEngine
from kgc_abm.model.records import DecisionEpisode


def test_decision_episode_materializes_core_and_bounded_support_only() -> None:
    graph = PropertyGraph()
    graph.add_node(["Agent"], {"name": "Diego"}, node_id="agent_diego")
    graph.add_node(["Task"], {"name": "Pickup"}, node_id="task_pickup")
    graph.add_node(["Route"], {"name": "North route"}, node_id="route_north_school")
    graph.add_node(["Event"], {"name": "Closure"}, node_id="event_closure")
    full_edge = graph.add_edge("event_closure", "route_north_school", "AFFECTS", {"scope": "world"})

    episode = DecisionEpisode(
        decision_id="decision_test",
        agent_id="agent_diego",
        day=1,
        round=3,
        decision_type="plan_revision",
        packet_id="packet_test",
        selected_action="travel",
        used_node_ids=["task_pickup", "route_north_school", "event_closure"],
        used_edge_ids=[],
        core_anchor_node_ids=["task_pickup", "route_north_school"],
        supporting_evidence_node_ids=["event_closure"],
        full_evidence_node_ids=["agent_diego", "task_pickup", "route_north_school", "event_closure"],
        full_evidence_edge_ids=[full_edge],
        evidence_facts=[{"node_id": "event_closure", "score": 0.91}],
    )

    GraphRevisionEngine(graph).create_decision_episode(episode)

    uses_edges = graph.find_edges(edge_type="USES_IN_DECISION", source="decision_test")
    assert len(uses_edges) == 3
    roles = {edge.target: edge.properties.get("evidence_role") for edge in uses_edges}
    assert roles["task_pickup"] == "core_anchor"
    assert roles["route_north_school"] == "core_anchor"
    assert roles["event_closure"] == "supporting"
    assert not graph.find_edges(edge_type="EVIDENCE_FOR_DECISION", source="decision_test")
    assert graph.nodes["decision_test"].properties["full_evidence_edge_ids"] == [full_edge]
