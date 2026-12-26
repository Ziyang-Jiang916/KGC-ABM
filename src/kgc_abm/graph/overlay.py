from __future__ import annotations

from typing import Any

from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.model.enums import ClaimStatus
from kgc_abm.utils import clamp


class BeliefOverlayManager:
    """Maintains subjective cognition edges on top of the world graph."""

    def __init__(self, graph: PropertyGraph) -> None:
        self.graph = graph

    def _merge_overlay(self, source: str, target: str, edge_type: str, owner_agent_id: str, **props: Any) -> str:
        return self.graph.merge_edge(
            source=source,
            target=target,
            edge_type=edge_type,
            match_properties={"scope": "belief", "owner_agent_id": owner_agent_id},
            properties={"scope": "belief", "owner_agent_id": owner_agent_id, **props},
        )

    def aware_of(self, agent_id: str, target_id: str, confidence: float = 0.5, observed_at: str | None = None) -> str:
        return self._merge_overlay(
            source=agent_id,
            target=target_id,
            edge_type="AWARE_OF",
            owner_agent_id=agent_id,
            confidence=clamp(confidence),
            observed_at=observed_at,
        )

    def observed(self, agent_id: str, target_id: str, confidence: float = 0.7, observed_at: str | None = None) -> str:
        return self._merge_overlay(
            source=agent_id,
            target=target_id,
            edge_type="OBSERVED",
            owner_agent_id=agent_id,
            confidence=clamp(confidence),
            observed_at=observed_at,
        )

    def believes(
        self,
        agent_id: str,
        claim_id: str,
        confidence: float,
        status: str | ClaimStatus = ClaimStatus.SUPPORTED,
        last_updated_at: str | None = None,
    ) -> str:
        return self._merge_overlay(
            source=agent_id,
            target=claim_id,
            edge_type="BELIEVES",
            owner_agent_id=agent_id,
            confidence=clamp(confidence),
            belief_status=status.value if isinstance(status, ClaimStatus) else status,
            last_updated_at=last_updated_at,
        )

    def doubts(self, agent_id: str, claim_id: str, confidence: float, last_updated_at: str | None = None) -> str:
        return self._merge_overlay(
            source=agent_id,
            target=claim_id,
            edge_type="DOUBTS",
            owner_agent_id=agent_id,
            confidence=clamp(confidence),
            last_updated_at=last_updated_at,
        )

    def uses_in_plan(self, agent_id: str, target_id: str, confidence: float = 0.5, rationale: str = "") -> str:
        return self._merge_overlay(
            source=agent_id,
            target=target_id,
            edge_type="USES_IN_PLAN",
            owner_agent_id=agent_id,
            confidence=clamp(confidence),
            rationale=rationale,
        )

    def trusts(self, agent_id: str, target_id: str, score: float, rationale: str = "") -> str:
        return self._merge_overlay(
            source=agent_id,
            target=target_id,
            edge_type="TRUSTS",
            owner_agent_id=agent_id,
            confidence=clamp(score),
            rationale=rationale,
        )

    def get_overlay_edges(self, agent_id: str, edge_type: str | None = None) -> list[dict[str, Any]]:
        edges = self.graph.find_edges(source=agent_id, owner_agent_id=agent_id, scope="belief")
        results: list[dict[str, Any]] = []
        for edge in edges:
            if edge_type and edge.type != edge_type:
                continue
            target_node = self.graph.nodes.get(edge.target)
            results.append(
                {
                    "edge_id": edge.id,
                    "type": edge.type,
                    "target_id": edge.target,
                    "target_labels": list(target_node.labels) if target_node else [],
                    "target_name": target_node.properties.get("name") if target_node else None,
                    "properties": dict(edge.properties),
                }
            )
        return results

    def trust_score(self, agent_id: str, target_id: str, default: float = 0.5) -> float:
        for edge in self.graph.find_edges(edge_type="TRUSTS", source=agent_id, target=target_id, owner_agent_id=agent_id, scope="belief"):
            return float(edge.properties.get("confidence", default))
        return default

    def belief_summary(self, agent_id: str) -> list[dict[str, Any]]:
        beliefs: list[dict[str, Any]] = []
        for edge in self.graph.find_edges(source=agent_id, owner_agent_id=agent_id, scope="belief"):
            if edge.type not in {"BELIEVES", "DOUBTS", "USES_IN_PLAN", "AWARE_OF", "OBSERVED"}:
                continue
            target = self.graph.nodes.get(edge.target)
            beliefs.append(
                {
                    "edge_type": edge.type,
                    "target_id": edge.target,
                    "target_name": target.properties.get("name") if target else None,
                    "target_labels": list(target.labels) if target else [],
                    "confidence": edge.properties.get("confidence", 0.0),
                    "status": edge.properties.get("belief_status") or (target.properties.get("status") if target else None),
                }
            )
        beliefs.sort(key=lambda item: float(item.get("confidence", 0.0)), reverse=True)
        return beliefs
