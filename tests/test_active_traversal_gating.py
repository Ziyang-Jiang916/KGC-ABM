from kgc_abm.config import RetrievalControlConfig
from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.graph.subgraph import SubgraphExtractor


def test_old_episode_does_not_expand_uses_in_decision_by_default():
    graph = PropertyGraph()
    graph.add_node(node_id="decision_old", labels=["DecisionEpisode", "Event"], properties={"day": 1, "time": "2026-05-04T08:00:00", "archived_for_default_traversal": True, "episode_shell": {"decision_id": "decision_old"}})
    graph.add_node(node_id="detail", labels=["InformationItem"], properties={"name": "full detail"})
    graph.add_edge("decision_old", "detail", "USES_IN_DECISION", {"default_traversable": False})
    extractor = SubgraphExtractor(graph, RetrievalControlConfig())
    sub = extractor.extract_typed_subgraph("claim_support", ["decision_old"], retrieval_context={"current_day": 2, "current_time": "2026-05-05T09:00:00"})
    assert "detail" not in sub["selected_node_ids"]
    assert sub["traversal_gating_reasons"].get("blocked_old_episode_evidence_expansion", 0) >= 1
