from kgc_abm.config import RetrievalControlConfig
from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.graph.subgraph import SubgraphExtractor


def test_expired_events_are_filtered_unless_core_anchor():
    graph = PropertyGraph()
    graph.add_node(node_id="agent_a", labels=["Agent"], properties={"name": "A"})
    graph.add_node(node_id="event_old", labels=["Event"], properties={"name": "old", "retrieval_tier": "expired_event"})
    graph.add_node(node_id="event_now", labels=["Event"], properties={"name": "now", "retrieval_tier": "active_event"})
    graph.add_edge("agent_a", "event_old", "AWARE_OF", {})
    graph.add_edge("agent_a", "event_now", "AWARE_OF", {})
    extractor = SubgraphExtractor(graph, RetrievalControlConfig())
    sub = extractor.extract_typed_subgraph("ego", ["agent_a"], retrieval_context={"current_day": 2, "current_time": "2026-05-05T09:00:00"})
    assert "event_now" in sub["selected_node_ids"]
    assert "event_old" not in sub["selected_node_ids"]
    assert sub["expired_event_filtered_count"] >= 1
