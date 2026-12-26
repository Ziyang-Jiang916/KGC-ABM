from kgc_abm.config import RetrievalControlConfig
from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.graph.subgraph import SubgraphExtractor


def _graph_with_episode():
    graph = PropertyGraph()
    graph.add_node(node_id="agent_a", labels=["Agent"], properties={"name": "A"})
    graph.add_node(node_id="task_pickup", labels=["Task"], properties={"name": "Pickup", "task_type": "pickup"})
    graph.add_node(node_id="claim_route", labels=["KnowledgeClaim"], properties={"name": "Claim", "retrieval_tier": "active_claim"})
    graph.add_node(node_id="evidence_detail", labels=["InformationItem"], properties={"name": "Detailed evidence"})
    graph.add_node(node_id="decision_old", labels=["DecisionEpisode", "Event"], properties={
        "name": "decision_old",
        "agent_id": "agent_a",
        "day": 1,
        "time": "2026-05-04T08:00:00",
        "episode_shell": {"decision_id": "decision_old", "selected_action": "travel", "task_type": "pickup", "selected_route_ids": ["route_a"]},
        "used_node_ids": ["evidence_detail"],
        "full_evidence_node_ids": ["evidence_detail"],
        "evidence_facts": [{"secret": "full chain"}],
        "evidence_detail_available": True,
        "archived_for_default_traversal": True,
        "evidence_default_traversable": False,
    })
    graph.add_edge("decision_old", "evidence_detail", "USES_IN_DECISION", {"default_traversable": False, "evidence_detail_edge": True})
    graph.add_edge("decision_old", "claim_route", "USES_IN_DECISION", {"default_traversable": False, "evidence_detail_edge": True})
    return graph


def test_default_decision_episode_shell_hides_evidence_details():
    graph = _graph_with_episode()
    extractor = SubgraphExtractor(graph, RetrievalControlConfig())
    sub = extractor.extract_typed_subgraph(
        "claim_support",
        ["decision_old"],
        node_budget=20,
        edge_budget=40,
        retrieval_context={"current_day": 2, "current_time": "2026-05-05T09:00:00"},
    )
    assert "decision_old" in sub["selected_node_ids"]
    assert "evidence_detail" not in sub["selected_node_ids"]
    decision_record = next(n for n in sub["records"]["nodes"] if n["id"] == "decision_old")
    assert decision_record["properties"]["episode_shell"]["selected_action"] == "travel"
    assert "full_evidence_node_ids" not in decision_record["properties"]
    assert sub["decision_episode_shell_count_used"] >= 0
