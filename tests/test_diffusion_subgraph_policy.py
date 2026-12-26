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
    for agent_id in ["agent_a", "agent_b", "agent_c"]:
        graph.add_edge(agent_id, "channel_town_square", "AWARE_OF", {"scope": "belief", "owner_agent_id": agent_id})
    graph.add_edge("channel_town_square", "info_notice", "VISIBLE_TO", {"scope": "world"})
    return graph


def test_diffusion_subgraph_can_expand_channel_subscribers() -> None:
    subgraph = SubgraphExtractor(_graph_with_channel()).extract_typed_subgraph("diffusion", ["channel_town_square"], max_hops=2)
    nodes = set(subgraph["selected_node_ids"])
    assert {"agent_a", "agent_b", "agent_c", "info_notice"}.issubset(nodes)
