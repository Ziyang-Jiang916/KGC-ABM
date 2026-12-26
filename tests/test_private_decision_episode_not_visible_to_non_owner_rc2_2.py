from __future__ import annotations

from kgc_abm.graph.visibility import get_visibility_scope, node_visibility_reason


def test_rc22_raw_decision_episode_is_owner_private_even_with_event_label() -> None:
    node = {
        "node_id": "decision_95e0262d01",
        "labels": ["DecisionEpisode", "Event"],
        "properties": {"agent_id": "agent_mei", "packet_id": "packet_737f474e75"},
    }

    assert get_visibility_scope(node["labels"], node["properties"]) == "agent_private"
    assert node_visibility_reason(node, "agent_mei", {"strict_graph_semantic": True}) == (True, "allowed")

    visible, reason = node_visibility_reason(node, "agent_ava", {"strict_graph_semantic": True})
    assert visible is False
    assert reason == "owner_mismatch"
