from kgc_abm.config import RetrievalControlConfig
from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.graph.subgraph import SubgraphExtractor


def test_explicit_drilldown_exposes_full_evidence_records():
    graph = PropertyGraph()
    graph.add_node(node_id="decision_old", labels=["DecisionEpisode", "Event"], properties={
        "name": "decision_old",
        "agent_id": "agent_a",
        "day": 1,
        "episode_shell": {"decision_id": "decision_old", "selected_action": "travel"},
        "full_evidence_node_ids": ["evidence_detail"],
        "evidence_facts": [{"fact": "route closure"}],
        "archived_for_default_traversal": True,
        "evidence_detail_available": True,
    })
    graph.add_node(node_id="evidence_detail", labels=["InformationItem"], properties={"name": "Detailed evidence"})
    graph.add_edge("decision_old", "evidence_detail", "USES_IN_DECISION", {"default_traversable": False})
    extractor = SubgraphExtractor(graph, RetrievalControlConfig())
    sub = extractor.extract_typed_subgraph(
        "developer_audit",
        ["decision_old"],
        node_budget=20,
        edge_budget=40,
        retrieval_context={"current_day": 2, "current_time": "2026-05-05T09:00:00"},
        enable_evidence_drilldown=True,
    )
    assert "evidence_detail" in sub["selected_node_ids"]
    decision_record = next(n for n in sub["records"]["nodes"] if n["id"] == "decision_old")
    assert decision_record["properties"]["full_evidence_node_ids"] == ["evidence_detail"]
    assert sub["decision_episode_evidence_drilldown_count"] >= 0
