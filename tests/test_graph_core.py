from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.graph.overlay import BeliefOverlayManager


def test_property_graph_and_overlay_basics() -> None:
    graph = PropertyGraph()
    graph.add_node(["Agent"], {"name": "Alice"}, node_id="agent_alice")
    graph.add_node(["KnowledgeClaim"], {"name": "claim_bridge", "status": "tentative"}, node_id="claim_bridge")
    graph.add_edge("agent_alice", "claim_bridge", "AWARE_OF", {"scope": "world"})

    overlay = BeliefOverlayManager(graph)
    overlay.believes("agent_alice", "claim_bridge", confidence=0.8, status="supported")

    stats = graph.stats()
    assert stats["node_count"] == 2
    assert stats["edge_types"]["BELIEVES"] == 1

    summary = overlay.belief_summary("agent_alice")
    assert summary
    assert summary[0]["target_id"] == "claim_bridge"
    assert summary[0]["status"] == "supported"
