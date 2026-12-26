from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kgc_abm.utils import short_id


@dataclass
class ReflectionRequest:
    agent_id: str
    trigger_type: str
    summary: str
    target_type: str
    target_id: str
    salience: float = 0.7
    confidence: float = 0.75
    evidence_node_ids: list[str] | None = None
    evidence_edge_ids: list[str] | None = None


class EventReflectionEngine:
    """Creates immediate reflections when events change cognition, plans or coordination."""

    def reflect(self, simulation: Any, request: ReflectionRequest) -> str:
        reflection_id = simulation.graph_revision.create_reflection(
            agent_id=request.agent_id,
            created_at=simulation.world.current_time_iso(),
            summary=request.summary,
            related_task_ids=[request.target_id] if request.target_type == "task" else [],
            trigger_type=request.trigger_type,
            salience=request.salience,
            confidence=request.confidence,
            created_at_day=simulation.world.current_day_index,
            created_at_round=simulation.world.current_round,
            evidence_node_ids=request.evidence_node_ids or [request.target_id],
            evidence_edge_ids=request.evidence_edge_ids or [],
            target_id=request.target_id,
            target_type=request.target_type,
        )
        if request.target_id in simulation.graph.nodes:
            if request.target_type in {"claim", "belief"}:
                simulation.graph.add_edge(reflection_id, request.target_id, "AFFECTS_BELIEF", {"scope": "world"})
            if request.target_type == "coordination":
                simulation.graph.add_edge(reflection_id, request.target_id, "COORDINATION_LESSON", {"scope": "world"})
            if request.target_type == "route":
                simulation.graph.add_edge(reflection_id, request.target_id, "ROUTE_EXPERIENCE", {"scope": "world"})
        self._trace(simulation, request, reflection_id)
        return reflection_id

    def reflect_for_all_agents(self, simulation: Any, trigger_type: str, summary: str, target_type: str, target_id: str, agent_ids: list[str] | None = None) -> list[str]:
        ids = agent_ids or list(simulation.agents.keys())[:4]
        return [
            self.reflect(
                simulation,
                ReflectionRequest(
                    agent_id=agent_id,
                    trigger_type=trigger_type,
                    summary=summary,
                    target_type=target_type,
                    target_id=target_id,
                    evidence_node_ids=[target_id],
                ),
            )
            for agent_id in ids
            if agent_id in simulation.agents
        ]

    def _trace(self, simulation: Any, request: ReflectionRequest, reflection_id: str) -> None:
        if not hasattr(simulation, "maintenance_trace"):
            return
        simulation.maintenance_trace.append(
            {
                "day": simulation.world.current_day_index,
                "round": simulation.world.current_round,
                "agent_id": request.agent_id,
                "trigger_type": request.trigger_type,
                "action_type": "event_reflection",
                "created_node_id": reflection_id,
                "updated_node_id": request.target_id,
                "updated_edge_id": "",
                "target_type": request.target_type,
                "target_id": request.target_id,
                "old_status": "",
                "new_status": "reflected",
                "old_score": "",
                "new_score": request.salience,
                "reason": request.summary,
                "evidence_node_ids": request.evidence_node_ids or [request.target_id],
                "evidence_edge_ids": request.evidence_edge_ids or [],
            }
        )
