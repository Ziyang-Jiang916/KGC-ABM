from kgc_abm.config import RetrievalControlConfig
from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.graph.subgraph import SubgraphExtractor


def test_developer_audit_keeps_full_decision_evidence_properties():
    graph = PropertyGraph()
    graph.add_node(node_id="decision_1", labels=["DecisionEpisode", "Event"], properties={"full_evidence_node_ids": ["n1"], "used_node_ids": ["n1"], "episode_shell": {"decision_id": "decision_1"}, "evidence_detail_available": True})
    graph.add_node(node_id="n1", labels=["InformationItem"], properties={"name": "n1"})
    graph.add_edge("decision_1", "n1", "USES_IN_DECISION", {"default_traversable": False})
    sub = SubgraphExtractor(graph, RetrievalControlConfig()).extract_typed_subgraph("developer_audit", ["decision_1"], node_budget=10, edge_budget=20, enable_evidence_drilldown=True)
    rec = next(n for n in sub["records"]["nodes"] if n["id"] == "decision_1")
    assert rec["properties"]["full_evidence_node_ids"] == ["n1"]
    assert "n1" in sub["selected_node_ids"]
