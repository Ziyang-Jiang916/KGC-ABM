from kgc_abm.graph.visibility import complete_node_visibility_metadata, properties_from_any


def test_rc23_private_decision_episode_is_not_relabelled_world_or_public():
    node = {
        "node_id": "decision_agent_jun_route_private",
        "labels": ["DecisionEpisode", "Event"],
        "properties": {"visibility_scope": "world", "agent_id": "agent_jun"},
    }
    complete_node_visibility_metadata(node, agent_id="agent_jun")
    props = properties_from_any(node)
    assert props["visibility_scope"] == "agent_private"
    assert props["owner_agent_id"] == "agent_jun"
    assert props["private_by_owner"] is True
    assert props["visibility_scope"] not in {"world", "public", "shared"}
