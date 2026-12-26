from __future__ import annotations

from typing import Any

from kgc_abm.config import ScoringConfig
from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.utils import clamp, overlap_score, tokenize


class RelevanceScorer:
    def __init__(self, graph: PropertyGraph, config: ScoringConfig) -> None:
        self.graph = graph
        self.config = config

    def rank_nodes(
        self,
        candidate_node_ids: list[str],
        query_text: str,
        agent_context: dict[str, Any],
        anchor_node_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        ranked: list[dict[str, Any]] = []
        anchor_node_ids = list(anchor_node_ids or [])
        anchor_distances = self._multi_source_distances(anchor_node_ids) if anchor_node_ids else {}
        role_tags = list(agent_context.get("role_tags", []))
        current_place = agent_context.get("current_place")
        task_tags = tokenize(agent_context.get("active_task_name"), agent_context.get("current_problem"))
        query_tokens = tokenize(query_text)
        for node_id in candidate_node_ids:
            node = self.graph.nodes.get(node_id)
            if not node:
                continue
            semantic = overlap_score(query_tokens, tokenize(node.properties, node.labels))
            structural = self._structural_score(node_id, anchor_node_ids, anchor_distances)
            contextual = self._contextual_score(node.properties, current_place, task_tags)
            role_match = overlap_score(role_tags, tokenize(node.properties.get("role_tags"), node.properties.get("task_type"), node.properties.get("agent_archetype")))
            importance = self._importance_score(node.labels, node.properties)
            recency = 1.0 if any(key in node.properties for key in ["created_at", "last_updated_at", "starts_at"]) else 0.45
            trust = clamp(float(node.properties.get("source_reliability", node.properties.get("confidence", 0.5))))
            task_urgency = clamp(float(node.properties.get("priority_level", 0)) / 10.0 + float(node.properties.get("deadline_rigidity", 0.0)) * 0.4 + float(node.properties.get("failure_cost", 0.0)) * 0.2)
            coordination_responsibility = clamp(float(node.properties.get("criticality", 0.0)) + float(node.properties.get("obligation_strength", 0.0)) * 0.4 + float(node.properties.get("delegation_feasibility", 0.0)) * 0.3)
            score = (
                self.config.semantic_weight * semantic
                + self.config.structural_weight * structural
                + self.config.contextual_weight * contextual
                + self.config.role_weight * role_match
            )
            final_score = clamp(0.55 * score + 0.15 * importance + 0.10 * recency + 0.10 * trust + 0.05 * task_urgency + 0.05 * coordination_responsibility)
            ranked.append(
                {
                    "node_id": node_id,
                    "labels": list(node.labels),
                    "name": node.properties.get("name"),
                    "score": round(final_score, 4),
                    "final_score": round(final_score, 4),
                    "semantic": round(semantic, 4),
                    "structural": round(structural, 4),
                    "contextual": round(contextual, 4),
                    "role_match": round(role_match, 4),
                    "importance": round(importance, 4),
                    "recency": round(recency, 4),
                    "trust": round(trust, 4),
                    "task_urgency": round(task_urgency, 4),
                    "coordination_responsibility": round(coordination_responsibility, 4),
                    "inclusion_reason": "ranked by typed relevance scorer",
                    "pruning_reason": "",
                    "properties": dict(node.properties),
                }
            )
        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked

    def rank_edges(
        self,
        candidate_edge_ids: list[str],
        prioritized_node_ids: list[str],
    ) -> list[dict[str, Any]]:
        prioritized_node_set = set(prioritized_node_ids)
        ranked: list[dict[str, Any]] = []
        for edge_id in candidate_edge_ids:
            edge = self.graph.edges.get(edge_id)
            if not edge:
                continue
            score = 0.2
            if edge.source in prioritized_node_set:
                score += 0.4
            if edge.target in prioritized_node_set:
                score += 0.4
            ranked.append(
                {
                    "edge_id": edge_id,
                    "type": edge.type,
                    "source": edge.source,
                    "target": edge.target,
                    "score": round(clamp(score), 4),
                    "properties": dict(edge.properties),
                }
            )
        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked


    def _importance_score(self, labels: list[str], node_props: dict[str, Any]) -> float:
        weights = {
            "DecisionEpisode": 0.7,
            "RouteExperience": 0.9,
            "TaskPattern": 0.86,
            "CoordinationPattern": 0.86,
            "RiskPattern": 0.86,
            "KnowledgeClaim": 0.95,
            "Event": 0.9,
            "CoordinationEpisode": 0.9,
            "RouteReliabilityBelief": 0.92,
            "Task": 0.9,
            "Responsibility": 0.86,
            "Obligation": 0.84,
            "PlanSnapshot": 0.82,
            "Reflection": 0.8,
            "InformationItem": 0.78,
            "Route": 0.78,
            "Habit": 0.65,
            "Agent": 0.55,
        }
        base = max([weights.get(label, 0.35) for label in labels] or [0.35])
        if node_props.get("archived_for_default_traversal") and "DecisionEpisode" in labels:
            base = min(base, 0.52)
        if node_props.get("status") in {"supported", "corrected", "obsolete", "contested"}:
            base += 0.05
        return clamp(base)

    def _structural_score(self, node_id: str, anchor_node_ids: list[str], distances: dict[str, int] | None = None) -> float:
        if not anchor_node_ids:
            return 0.2
        if distances is not None:
            hops = distances.get(node_id)
            return 0.0 if hops is None else 1.0 / (1.0 + hops)
        hop_scores: list[float] = []
        for anchor_id in anchor_node_ids:
            hops = self.graph.shortest_hops(anchor_id, node_id)
            if hops is None:
                continue
            hop_scores.append(1.0 / (1.0 + hops))
        if not hop_scores:
            return 0.0
        return sum(hop_scores) / len(hop_scores)

    def _multi_source_distances(self, anchor_node_ids: list[str]) -> dict[str, int]:
        from collections import deque

        # Relevance scoring only needs the local neighborhood around the current
        # decision anchors. Unbounded all-graph BFS can become pathological after
        # long runs have accumulated many decision/message/task nodes.
        # Keep this traversal bounded so smoke runs cannot stall while still
        # preserving local structural ranking for subgraph activation.
        max_depth = int(getattr(self.config, "structural_max_hops", 4) or 4)
        max_nodes = int(getattr(self.config, "structural_max_nodes", 5000) or 5000)
        max_depth = max(0, max_depth)
        max_nodes = max(1, max_nodes)

        distances: dict[str, int] = {}
        queue = deque()
        for anchor_id in anchor_node_ids:
            if len(distances) >= max_nodes:
                break
            if anchor_id in self.graph.nodes and anchor_id not in distances:
                distances[anchor_id] = 0
                queue.append(anchor_id)
        while queue and len(distances) < max_nodes:
            node_id = queue.popleft()
            depth = distances[node_id]
            if depth >= max_depth:
                continue
            for _edge, neighbor in self.graph.neighbors(node_id, direction="both"):
                if neighbor.id in distances:
                    continue
                distances[neighbor.id] = depth + 1
                if len(distances) >= max_nodes:
                    break
                queue.append(neighbor.id)
        return distances

    def _contextual_score(self, node_props: dict[str, Any], current_place: str | None, task_tags: list[str]) -> float:
        score = 0.0
        if current_place and node_props.get("place_id") == current_place:
            score += 0.4
        if node_props.get("destination_place") == current_place:
            score += 0.2
        if node_props.get("availability") is False:
            score += 0.1
        score += 0.4 * overlap_score(task_tags, tokenize(node_props.get("name"), node_props.get("description"), node_props.get("task_type")))
        return clamp(score)
