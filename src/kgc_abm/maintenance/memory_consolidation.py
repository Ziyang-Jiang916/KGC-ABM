from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from kgc_abm.utils import clamp, short_id


class MemoryConsolidationEngine:
    """Promotes repeated daily reflections into durable pattern nodes."""

    def consolidate(self, simulation: Any) -> dict[str, int]:
        counts: Counter[tuple[str, str]] = Counter()
        routes: defaultdict[str, list[str]] = defaultdict(list)
        backups: Counter[tuple[str, str]] = Counter()
        for node in simulation.graph.find_nodes(label="Reflection"):
            agent_id = node.properties.get("agent_id")
            summary = str(node.properties.get("summary", ""))
            if agent_id:
                counts[(agent_id, summary[:80])] += 1
        for edge in simulation.graph.find_edges(edge_type="REQUIRES_ROUTE"):
            if edge.target in simulation.graph.nodes:
                task = simulation.graph.nodes.get(edge.source)
                agent_id = task.properties.get("assigned_to") if task else None
                if agent_id:
                    routes[agent_id].append(edge.target)
        for node in simulation.graph.find_nodes(label="CoordinationEpisode"):
            requester = node.properties.get("requester_id") or node.properties.get("initiator_agent_id")
            target = node.properties.get("target_id") or node.properties.get("recipient_agent_id")
            if requester and target:
                backups[(requester, target)] += 1
        created = 0
        for (agent_id, summary), n in counts.items():
            if n < simulation.config.maintenance.habit_repeat_threshold:
                continue
            pattern_id = f"trust_pattern_{agent_id}_{abs(hash(summary)) % 100000}"
            simulation.graph.add_node(
                node_id=pattern_id,
                labels=["TrustPattern"],
                properties={"name": f"Trust pattern {agent_id}", "agent_id": agent_id, "summary": summary, "strength": clamp(0.35 + 0.1 * n)},
            )
            simulation.graph.merge_edge(agent_id, pattern_id, "UPDATES_TRUST", properties={"scope": "world"})
            self._trace(simulation, agent_id, "consolidate_trust_pattern", pattern_id, summary, [pattern_id])
            created += 1
        for agent_id, route_ids in routes.items():
            if not route_ids:
                continue
            route_id, n = Counter(route_ids).most_common(1)[0]
            if n < simulation.config.maintenance.habit_repeat_threshold:
                continue
            belief_id = f"route_reliability_{agent_id}_{route_id}"
            simulation.graph.add_node(
                node_id=belief_id,
                labels=["RouteReliabilityBelief"],
                properties={"name": f"Route reliability {route_id}", "agent_id": agent_id, "route_id": route_id, "confidence": clamp(0.45 + 0.1 * n)},
            )
            simulation.graph.merge_edge(agent_id, belief_id, "AFFECTS_BELIEF", properties={"scope": "world"})
            simulation.graph.merge_edge(belief_id, route_id, "ROUTE_EXPERIENCE", properties={"scope": "world"})
            self._trace(simulation, agent_id, "consolidate_route_belief", belief_id, route_id, [belief_id, route_id])
            created += 1
        for (requester, target), n in backups.items():
            if n < 1:
                continue
            pref_id = f"backup_preference_{requester}_{target}"
            simulation.graph.add_node(
                node_id=pref_id,
                labels=["BackupPreference", "CoordinationPattern"],
                properties={"name": f"Backup preference {requester}->{target}", "agent_id": requester, "backup_agent_id": target, "strength": clamp(0.5 + 0.1 * n)},
            )
            simulation.graph.merge_edge(requester, pref_id, "COORDINATION_LESSON", properties={"scope": "world"})
            simulation.graph.merge_edge(pref_id, target, "TARGETS", properties={"scope": "world"})
            self._trace(simulation, requester, "consolidate_backup_preference", pref_id, target, [pref_id, target])
            created += 1
        return {"consolidated_patterns": created}

    def _trace(self, simulation: Any, agent_id: str, action_type: str, node_id: str, reason: str, evidence_node_ids: list[str]) -> None:
        if not hasattr(simulation, "maintenance_trace"):
            return
        simulation.maintenance_trace.append({
            "day": simulation.world.current_day_index,
            "round": simulation.world.current_round,
            "agent_id": agent_id,
            "trigger_type": "long_term",
            "action_type": action_type,
            "created_node_id": node_id,
            "updated_node_id": "",
            "updated_edge_id": "",
            "target_type": "ConsolidatedPattern",
            "target_id": node_id,
            "old_status": "daily_reflection",
            "new_status": "consolidated_pattern",
            "old_score": "",
            "new_score": "",
            "reason": str(reason),
            "evidence_node_ids": evidence_node_ids,
            "evidence_edge_ids": [],
        })
