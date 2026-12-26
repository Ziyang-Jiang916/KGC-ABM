from __future__ import annotations

from datetime import timedelta
from typing import Any

from kgc_abm.model.enums import ClaimStatus
from kgc_abm.utils import clamp, parse_dt


class ForgettingEngine:
    """Archives stale low-salience material and supersedes corrected claims."""

    def apply(self, simulation: Any, now_iso: str) -> dict[str, int]:
        now = parse_dt(now_iso)
        archived_messages = 0
        archived_reflections = 0
        decayed_beliefs = 0
        superseded_claims = 0
        archive_before = now - timedelta(days=simulation.config.maintenance.archive_after_days)
        reflection_archive_before = now - timedelta(days=simulation.config.maintenance.reflection_archive_after_days)
        for node in simulation.graph.find_nodes(label="InformationItem"):
            created_at = node.properties.get("created_at")
            if created_at and parse_dt(created_at) < archive_before and not node.properties.get("archived"):
                node.properties["archived"] = True
                archived_messages += 1
                self._trace(simulation, "archive", "InformationItem", node.id, "active", "archived", "old raw message archived after consolidation")
        for node in simulation.graph.find_nodes(label="Reflection"):
            created_at = node.properties.get("created_at")
            salience = float(node.properties.get("salience", 0.5))
            if created_at and salience < 0.5 and parse_dt(created_at) < reflection_archive_before and not node.properties.get("archived"):
                node.properties["archived"] = True
                archived_reflections += 1
                self._trace(simulation, "compress", "Reflection", node.id, "active", "archived", "low-salience reflection compressed")
        for edge in list(simulation.graph.edges.values()):
            if edge.properties.get("scope") != "belief":
                continue
            old = float(edge.properties.get("confidence", 0.5))
            edge.properties["confidence"] = clamp(old - simulation.config.maintenance.belief_decay_per_day)
            if edge.properties["confidence"] < simulation.config.maintenance.weak_belief_threshold:
                edge.properties["decayed"] = True
            decayed_beliefs += 1
            if old != edge.properties["confidence"]:
                self._trace(simulation, "belief_decay", "BeliefEdge", edge.id, "", "", "belief confidence decayed", old, edge.properties["confidence"], updated_edge_id=edge.id)
        for edge in simulation.graph.find_edges(edge_type="CORRECTS"):
            correcting_id, corrected_id = edge.source, edge.target
            if corrected_id not in simulation.graph.nodes or correcting_id not in simulation.graph.nodes:
                continue
            corrected = simulation.graph.nodes[corrected_id]
            correcting = simulation.graph.nodes[correcting_id]
            if corrected.properties.get("status") == ClaimStatus.OBSOLETE.value:
                continue
            old = corrected.properties.get("status", "")
            rel_a = float(corrected.properties.get("source_reliability", 0.5))
            rel_b = float(correcting.properties.get("source_reliability", 0.5))
            if rel_b >= rel_a:
                simulation.graph_revision.supersede_claim(corrected_id, correcting_id, now_iso)
                superseded_claims += 1
                self._trace(simulation, "supersede", "KnowledgeClaim", corrected_id, old, ClaimStatus.OBSOLETE.value, f"{correcting_id} corrected this claim", rel_a, rel_b)
        return {
            "archived_messages": archived_messages,
            "archived_reflections": archived_reflections,
            "decayed_beliefs": decayed_beliefs,
            "superseded_claims": superseded_claims,
        }

    def _trace(self, simulation: Any, action_type: str, target_type: str, target_id: str, old_status: str, new_status: str, reason: str, old_score: Any = "", new_score: Any = "", updated_edge_id: str = "") -> None:
        if not hasattr(simulation, "maintenance_trace"):
            return
        simulation.maintenance_trace.append(
            {
                "day": simulation.world.current_day_index,
                "round": simulation.world.current_round,
                "agent_id": "system",
                "trigger_type": "daily",
                "action_type": action_type,
                "created_node_id": "",
                "updated_node_id": target_id if not updated_edge_id else "",
                "updated_edge_id": updated_edge_id,
                "target_type": target_type,
                "target_id": target_id,
                "old_status": old_status,
                "new_status": new_status,
                "old_score": old_score,
                "new_score": new_score,
                "reason": reason,
                "evidence_node_ids": [target_id] if target_id in simulation.graph.nodes else [],
                "evidence_edge_ids": [updated_edge_id] if updated_edge_id else [],
            }
        )
