from __future__ import annotations

from kgc_abm.graph.property_graph import PropertyGraph


def _full_scan(graph: PropertyGraph, **filters):
    edge_type = filters.get("edge_type")
    source = filters.get("source")
    target = filters.get("target")
    return [
        edge
        for edge in graph.edges.values()
        if (edge_type is None or edge.type == edge_type)
        and (source is None or edge.source == source)
        and (target is None or edge.target == target)
    ]


def test_find_edges_uses_indexes_and_matches_full_scan_after_load() -> None:
    graph = PropertyGraph()
    for node_id in ["a", "b", "c", "d"]:
        graph.add_node(["Thing"], {}, node_id=node_id)
    graph.add_edge("a", "b", "KNOWS", edge_id="e1")
    graph.add_edge("a", "c", "AFFECTS", edge_id="e2")
    graph.add_edge("d", "c", "AFFECTS", edge_id="e3")

    for filters in [
        {"source": "a"},
        {"target": "c"},
        {"edge_type": "AFFECTS"},
        {"source": "a", "target": "c", "edge_type": "AFFECTS"},
    ]:
        assert {e.id for e in graph.find_edges(**filters)} == {e.id for e in _full_scan(graph, **filters)}

    graph.add_edge("b", "d", "SUPPORTS", edge_id="e2")
    assert "e2" not in {e.id for e in graph.find_edges(source="a")}
    assert "e2" in {e.id for e in graph.find_edges(source="b", edge_type="SUPPORTS")}

    loaded = PropertyGraph.from_dict(graph.to_dict())
    assert "e2" in {e.id for e in loaded.find_edges(source="b", target="d", edge_type="SUPPORTS")}
    assert "e2" not in {e.id for e in loaded.find_edges(source="a")}
