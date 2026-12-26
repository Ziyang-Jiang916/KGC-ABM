from __future__ import annotations

from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.graph.subgraph import SubgraphExtractor


def _graph_with_channel() -> PropertyGraph:
    graph = PropertyGraph()
    graph.add_node(["Agent"], {"name": "A"}, node_id="agent_a")
    graph.add_node(["Agent"], {"name": "B"}, node_id="agent_b")
    graph.add_node(["Agent"], {"name": "C"}, node_id="agent_c")
    graph.add_node(["CommunicationChannel"], {"name": "Town"}, node_id="channel_town_square")
    graph.add_node(["InformationItem"], {"name": "Official notice"}, node_id="info_notice")
    graph.add_node(["KnowledgeClaim"], {"name": "Claim"}, node_id="claim_notice")
    for agent_id in ["agent_a", "agent_b", "agent_c"]:
        graph.add_edge(agent_id, "channel_town_square", "AWARE_OF", {"scope": "belief", "owner_agent_id": agent_id})
    graph.add_edge("channel_town_square", "info_notice", "VISIBLE_TO", {"scope": "world"})
    graph.add_edge("info_notice", "claim_notice", "CONTAINS_CLAIM", {"scope": "world"})
    return graph


def test_ego_subgraph_does_not_fan_out_from_channel_to_all_subscribers() -> None:
    subgraph = SubgraphExtractor(_graph_with_channel()).extract_typed_subgraph("ego", ["agent_a"], max_hops=3)
    nodes = set(subgraph["selected_node_ids"])
    assert "agent_a" in nodes
    assert "channel_town_square" in nodes
    assert "info_notice" in nodes
    assert "claim_notice" in nodes
    assert "agent_b" not in nodes
    assert "agent_c" not in nodes
