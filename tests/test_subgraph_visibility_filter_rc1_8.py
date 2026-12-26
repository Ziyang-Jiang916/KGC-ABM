from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.graph.subgraph import SubgraphExtractor
from kgc_abm.graph.visibility import is_visible_to_agent


def test_rc18_subgraph_blocks_other_agent_private_route_experience_through_shared_route():
    g = PropertyGraph()
    g.add_node(["Agent"], {"name": "Mei"}, "agent_mei")
    g.add_node(["Agent"], {"name": "Diego"}, "agent_diego")
    g.add_node(["Route"], {"name": "South to School", "scope": "world"}, "route_south_school")
    g.add_node(["RouteExperience"], {"name": "Mei route exp"}, "route_exp_agent_mei_route_south_school_day7")
    g.add_node(["RouteExperience"], {"name": "Diego route exp"}, "route_exp_agent_diego_route_south_school_day7")
    g.add_edge("agent_mei", "route_south_school", "USES_IN_PLAN", {"scope": "world"}, "e1")
    g.add_edge("route_south_school", "route_exp_agent_mei_route_south_school_day7", "ROUTE_EXPERIENCE", {"scope": "world"}, "e2")
    g.add_edge("route_south_school", "route_exp_agent_diego_route_south_school_day7", "ROUTE_EXPERIENCE", {"scope": "world"}, "e3")
    sub = SubgraphExtractor(g).extract_typed_subgraph("ego", ["agent_mei"], max_hops=2, retrieval_context={"agent_id": "agent_mei"})
    assert "route_south_school" in sub["selected_node_ids"]
    assert "route_exp_agent_mei_route_south_school_day7" in sub["selected_node_ids"]
    assert "route_exp_agent_diego_route_south_school_day7" not in sub["selected_node_ids"]
    assert any(row["reason"] == "other_agent_private_route_experience" for row in sub.get("visibility_filtered_nodes", []))


def test_rc18_visibility_examples_for_branch_b_context():
    ctx = {"agent_id": "agent_mei", "current_task_ids": ["task_pickup_ava"], "beneficiary_ids": ["agent_ava"], "backup_candidate_ids": ["agent_jun"], "fallback_candidate_ids": ["agent_grace"], "responsibility_ids": ["resp_ava_pickup"]}
    for nid, labels in [("agent_jun", ["Agent"]), ("agent_grace", ["Agent"]), ("agent_ava", ["Agent"]), ("resp_ava_pickup", ["Responsibility"]), ("route_south_school", ["Route"] )]:
        assert is_visible_to_agent({"node_id": nid, "labels": labels, "properties": {}}, "agent_mei", ctx)
    assert not is_visible_to_agent({"node_id": "task_pattern_agent_hannah_market", "labels": ["TaskPattern"], "properties": {}}, "agent_mei", ctx)
