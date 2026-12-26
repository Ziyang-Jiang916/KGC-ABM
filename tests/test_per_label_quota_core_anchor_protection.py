from kgc_abm.config import RetrievalControlConfig
from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.graph.subgraph import SubgraphExtractor


def test_quota_prunes_optional_decisions_but_keeps_core_anchor():
    rc = RetrievalControlConfig()
    rc.per_label_quota["plan_routine"]["DecisionEpisode"] = 2
    graph = PropertyGraph()
    graph.add_node(node_id="agent_a", labels=["Agent"], properties={"name": "A"})
    graph.add_node(node_id="task_core", labels=["Task"], properties={"name": "Core task"})
    graph.add_edge("agent_a", "task_core", "RELATED_TO", {})
    for i in range(6):
        did = f"decision_{i}"
        graph.add_node(node_id=did, labels=["DecisionEpisode", "Event"], properties={"day": 1, "episode_shell": {"decision_id": did}, "archived_for_default_traversal": True})
        graph.add_edge("agent_a", did, "RELATED_TO", {})
    extractor = SubgraphExtractor(graph, rc)
    sub = extractor.extract_typed_subgraph("plan_routine", ["agent_a"], node_budget=10, core_anchor_node_ids=["task_core"], retrieval_context={"current_day": 2})
    retained_decisions = [nid for nid in sub["selected_node_ids"] if nid.startswith("decision_")]
    assert "task_core" in sub["selected_node_ids"]
    assert sub["pruned_core_anchor_node_ids"] == []
    assert len(retained_decisions) <= 2
    assert sub["quota_hit_by_label"].get("DecisionEpisode", 0) >= 1
