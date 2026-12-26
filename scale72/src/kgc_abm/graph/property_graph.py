from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Iterable

from kgc_abm.model.records import EdgeRecord, NodeRecord
from kgc_abm.utils import short_id


@dataclass
class GraphSelection:
    node_ids: list[str]
    edge_ids: list[str]

    def to_dict(self) -> dict[str, list[str]]:
        return {"selected_node_ids": list(self.node_ids), "selected_edge_ids": list(self.edge_ids)}


class PropertyGraph:
    """Lightweight property graph with Neo4j-friendly records.

    The simulator uses this graph as the global cognitive world graph. Belief overlays are
    stored as edges with ``scope='belief'`` and an ``owner_agent_id`` property; world edges
    use ``scope='world'``.
    """

    def __init__(self) -> None:
        self.nodes: dict[str, NodeRecord] = {}
        self.edges: dict[str, EdgeRecord] = {}
        self.outgoing: dict[str, set[str]] = defaultdict(set)
        self.incoming: dict[str, set[str]] = defaultdict(set)
        self.edge_type_index: dict[str, set[str]] = defaultdict(set)
        self.outgoing_index = self.outgoing
        self.incoming_index = self.incoming

    # ------------------------------------------------------------------
    # Node operations
    # ------------------------------------------------------------------
    def add_node(
        self,
        labels: Iterable[str],
        properties: dict[str, Any] | None = None,
        node_id: str | None = None,
    ) -> str:
        resolved_id = node_id or short_id("node")
        if resolved_id in self.nodes:
            existing = self.nodes[resolved_id]
            existing.labels = list(dict.fromkeys([*existing.labels, *list(labels)]))
            if properties:
                existing.properties.update(properties)
            return resolved_id
        self.nodes[resolved_id] = NodeRecord(
            id=resolved_id,
            labels=list(dict.fromkeys(labels)),
            properties=dict(properties or {}),
        )
        return resolved_id

    def upsert_node(self, node_id: str, labels: Iterable[str], properties: dict[str, Any] | None = None) -> str:
        return self.add_node(labels=labels, properties=properties, node_id=node_id)

    def get_node(self, node_id: str) -> NodeRecord:
        return self.nodes[node_id]

    def find_nodes(
        self,
        label: str | None = None,
        **property_filters: Any,
    ) -> list[NodeRecord]:
        results: list[NodeRecord] = []
        for node in self.nodes.values():
            if label and label not in node.labels:
                continue
            matched = True
            for key, expected in property_filters.items():
                if node.properties.get(key) != expected:
                    matched = False
                    break
            if matched:
                results.append(node)
        return results

    def update_node_properties(self, node_id: str, **updates: Any) -> None:
        node = self.nodes[node_id]
        node.properties.update(updates)

    # ------------------------------------------------------------------
    # Edge operations
    # ------------------------------------------------------------------
    def add_edge(
        self,
        source: str,
        target: str,
        edge_type: str,
        properties: dict[str, Any] | None = None,
        edge_id: str | None = None,
    ) -> str:
        resolved_id = edge_id or short_id("edge")
        payload = dict(properties or {})
        if resolved_id in self.edges:
            existing = self.edges[resolved_id]
            self.outgoing.get(existing.source, set()).discard(resolved_id)
            self.incoming.get(existing.target, set()).discard(resolved_id)
            self.edge_type_index.get(existing.type, set()).discard(resolved_id)
            existing.source = source
            existing.target = target
            existing.type = edge_type
            existing.properties.update(payload)
            self.outgoing[source].add(resolved_id)
            self.incoming[target].add(resolved_id)
            self.edge_type_index[edge_type].add(resolved_id)
            return resolved_id
        self.edges[resolved_id] = EdgeRecord(
            id=resolved_id,
            source=source,
            target=target,
            type=edge_type,
            properties=payload,
        )
        self.outgoing[source].add(resolved_id)
        self.incoming[target].add(resolved_id)
        self.edge_type_index[edge_type].add(resolved_id)
        return resolved_id

    def merge_edge(
        self,
        source: str,
        target: str,
        edge_type: str,
        match_properties: dict[str, Any] | None = None,
        properties: dict[str, Any] | None = None,
    ) -> str:
        match_properties = dict(match_properties or {})
        for edge_id in self.outgoing.get(source, set()):
            edge = self.edges[edge_id]
            if edge.target != target or edge.type != edge_type:
                continue
            if all(edge.properties.get(k) == v for k, v in match_properties.items()):
                if properties:
                    edge.properties.update(properties)
                return edge_id
        merged_properties = {**match_properties, **dict(properties or {})}
        return self.add_edge(source, target, edge_type, merged_properties)

    def update_edge_properties(self, edge_id: str, **updates: Any) -> None:
        self.edges[edge_id].properties.update(updates)

    def neighbors(
        self,
        node_id: str,
        edge_types: set[str] | None = None,
        direction: str = "both",
        scope: str | None = None,
    ) -> list[tuple[EdgeRecord, NodeRecord]]:
        candidate_edges: set[str] = set()
        if direction in {"out", "both"}:
            candidate_edges.update(self.outgoing.get(node_id, set()))
        if direction in {"in", "both"}:
            candidate_edges.update(self.incoming.get(node_id, set()))
        results: list[tuple[EdgeRecord, NodeRecord]] = []
        for edge_id in candidate_edges:
            edge = self.edges[edge_id]
            if edge_types and edge.type not in edge_types:
                continue
            if scope and edge.properties.get("scope", "world") != scope:
                continue
            other_id = edge.target if edge.source == node_id else edge.source
            if other_id not in self.nodes:
                continue
            results.append((edge, self.nodes[other_id]))
        return results

    def find_edges(
        self,
        edge_type: str | None = None,
        source: str | None = None,
        target: str | None = None,
        **property_filters: Any,
    ) -> list[EdgeRecord]:
        """Find edges using adjacency/type indexes whenever possible."""
        candidate_sets: list[set[str]] = []
        if source is not None:
            candidate_sets.append(set(self.outgoing.get(source, set())))
        if target is not None:
            candidate_sets.append(set(self.incoming.get(target, set())))
        if edge_type is not None:
            candidate_sets.append(set(self.edge_type_index.get(edge_type, set())))
        if candidate_sets:
            candidate_ids = set.intersection(*candidate_sets) if len(candidate_sets) > 1 else candidate_sets[0]
            iterable = (self.edges[eid] for eid in candidate_ids if eid in self.edges)
        else:
            iterable = self.edges.values()
        results: list[EdgeRecord] = []
        for edge in iterable:
            if edge_type and edge.type != edge_type:
                continue
            if source and edge.source != source:
                continue
            if target and edge.target != target:
                continue
            matched = True
            for key, expected in property_filters.items():
                if edge.properties.get(key) != expected:
                    matched = False
                    break
            if matched:
                results.append(edge)
        return results

    def remove_edge(self, edge_id: str) -> None:
        edge = self.edges.pop(edge_id, None)
        if edge is None:
            return
        self.outgoing.get(edge.source, set()).discard(edge_id)
        self.incoming.get(edge.target, set()).discard(edge_id)
        self.edge_type_index.get(edge.type, set()).discard(edge_id)

    def rebuild_indexes(self) -> None:
        self.outgoing = defaultdict(set)
        self.incoming = defaultdict(set)
        self.edge_type_index = defaultdict(set)
        self.outgoing_index = self.outgoing
        self.incoming_index = self.incoming
        for edge_id, edge in self.edges.items():
            self.outgoing[edge.source].add(edge_id)
            self.incoming[edge.target].add(edge_id)
            self.edge_type_index[edge.type].add(edge_id)

    # ------------------------------------------------------------------
    # Graph traversal / extraction
    # ------------------------------------------------------------------
    def bfs_selection(
        self,
        seed_node_ids: Iterable[str],
        max_hops: int = 2,
        allowed_edge_types: set[str] | None = None,
        scope: str | None = None,
    ) -> GraphSelection:
        visited_nodes: set[str] = set()
        visited_edges: set[str] = set()
        queue = deque((seed, 0) for seed in seed_node_ids if seed in self.nodes)
        while queue:
            node_id, depth = queue.popleft()
            if node_id in visited_nodes:
                continue
            visited_nodes.add(node_id)
            if depth >= max_hops:
                continue
            for edge, neighbor in self.neighbors(node_id, allowed_edge_types, direction="both", scope=scope):
                visited_edges.add(edge.id)
                if neighbor.id not in visited_nodes:
                    queue.append((neighbor.id, depth + 1))
        return GraphSelection(node_ids=sorted(visited_nodes), edge_ids=sorted(visited_edges))

    def induced_edges(self, node_ids: Iterable[str]) -> list[str]:
        node_set = set(node_ids)
        results: list[str] = []
        for edge_id, edge in self.edges.items():
            if edge.source in node_set and edge.target in node_set:
                results.append(edge_id)
        return results

    def subgraph_records(self, node_ids: Iterable[str], edge_ids: Iterable[str] | None = None) -> dict[str, list[dict[str, Any]]]:
        nodes = [self.nodes[node_id].to_dict() for node_id in node_ids if node_id in self.nodes]
        if edge_ids is None:
            edge_ids = self.induced_edges(node_ids)
        edges = [self.edges[edge_id].to_dict() for edge_id in edge_ids if edge_id in self.edges]
        return {"nodes": nodes, "edges": edges}

    def shortest_hops(self, source_id: str, target_id: str, edge_types: set[str] | None = None) -> int | None:
        if source_id == target_id:
            return 0
        queue = deque([(source_id, 0)])
        visited = {source_id}
        while queue:
            node_id, depth = queue.popleft()
            for edge, neighbor in self.neighbors(node_id, edge_types=edge_types, direction="both"):
                if neighbor.id in visited:
                    continue
                if neighbor.id == target_id:
                    return depth + 1
                visited.add(neighbor.id)
                queue.append((neighbor.id, depth + 1))
        return None

    # ------------------------------------------------------------------
    # Serialization / export support
    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [node.to_dict() for node in self.nodes.values()],
            "edges": [edge.to_dict() for edge in self.edges.values()],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PropertyGraph":
        graph = cls()
        for raw_node in payload.get("nodes", []):
            node = NodeRecord.from_dict(raw_node)
            graph.nodes[node.id] = node
        for raw_edge in payload.get("edges", []):
            edge = EdgeRecord.from_dict(raw_edge)
            graph.edges[edge.id] = edge
        graph.rebuild_indexes()
        return graph

    def stats(self) -> dict[str, Any]:
        label_counts: dict[str, int] = defaultdict(int)
        edge_type_counts: dict[str, int] = defaultdict(int)
        for node in self.nodes.values():
            for label in node.labels:
                label_counts[label] += 1
        for edge in self.edges.values():
            edge_type_counts[edge.type] += 1
        return {
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "node_labels": dict(sorted(label_counts.items())),
            "edge_types": dict(sorted(edge_type_counts.items())),
        }
