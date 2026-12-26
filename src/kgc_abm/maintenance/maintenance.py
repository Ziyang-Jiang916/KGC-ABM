from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from kgc_abm.config import MaintenanceConfig
from kgc_abm.maintenance.forgetting import ForgettingEngine
from kgc_abm.maintenance.memory_consolidation import MemoryConsolidationEngine
from kgc_abm.model.enums import CoordinationAcceptance
from kgc_abm.utils import clamp, short_id


class MaintenanceEngine:
    """Three-layer cognitive maintenance.

    Immediate event-triggered reflections are created by ``EventReflectionEngine`` during the
    simulation. This class handles daily reflection and long-term consolidation, then delegates
    stale memory compression and supersede operations to ``ForgettingEngine``.
    """

    def __init__(self, config: MaintenanceConfig) -> None:
        self.config = config
        self.forgetting = ForgettingEngine()
        self.consolidation = MemoryConsolidationEngine()

    def run_daily(self, simulation: Any) -> dict[str, Any]:
        if not simulation.config.experiment_mode.enable_maintenance:
            if hasattr(simulation, "maintenance_trace"):
                simulation.maintenance_trace.append({
                    "day": simulation.world.current_day_index,
                    "round": simulation.world.current_round,
                    "agent_id": "system",
                    "trigger_type": "daily",
                    "action_type": "maintenance_skipped",
                    "created_node_id": "",
                    "updated_node_id": "",
                    "updated_edge_id": "",
                    "target_type": "experiment_mode",
                    "target_id": simulation.config.experiment_mode.name,
                    "old_status": "enabled",
                    "new_status": "disabled",
                    "old_score": "",
                    "new_score": "",
                    "reason": "experiment_mode disabled maintenance",
                    "evidence_node_ids": [],
                    "evidence_edge_ids": [],
                })
            return {"skipped": True, "reason": "experiment_mode disabled maintenance"}
        now_iso = simulation.world.current_time_iso()
        reflections: list[str] = []
        habits: list[str] = []
        for agent_id, agent in simulation.agents.items():
            summary, related_task_ids, route_ids = self._summarize_agent_day(agent)
            reflection_id = simulation.graph_revision.create_reflection(
                agent_id=agent_id,
                created_at=now_iso,
                summary=summary,
                related_task_ids=related_task_ids,
                trigger_type="daily",
                salience=0.55,
                confidence=0.75,
                created_at_day=simulation.world.current_day_index,
                created_at_round=simulation.world.current_round,
                evidence_node_ids=related_task_ids[:6],
                target_type="daily_summary",
                target_id=related_task_ids[0] if related_task_ids else agent_id,
            )
            reflections.append(reflection_id)
            self._trace_daily_reflection(simulation, agent_id, reflection_id, summary, related_task_ids)
            if route_ids:
                counter = Counter(route_ids)
                for route_id, count in counter.items():
                    agent.route_familiarity[route_id] = clamp(agent.route_familiarity.get(route_id, 0.2) + 0.1 * count)
                preferred_route, count = counter.most_common(1)[0]
                if count >= self.config.habit_repeat_threshold:
                    habit_id = simulation.graph_revision.create_or_update_habit(
                        agent_id=agent_id,
                        habit_name=f"route preference for {preferred_route}",
                        related_route_ids=[preferred_route],
                        strength_delta=0.15,
                        created_at=now_iso,
                    )
                    habits.append(habit_id)
                    agent.habit_scores[preferred_route] = clamp(agent.habit_scores.get(preferred_route, 0.0) + 0.2)
                    self._trace_habit(simulation, agent_id, habit_id, preferred_route)
        forgotten = self.forgetting.apply(simulation, now_iso)
        retrieval_compaction = self._run_retrieval_compaction(simulation, now_iso)
        compressed = self._compress_coordination_patterns(simulation, now_iso)
        consolidated = self.consolidation.consolidate(simulation)
        return {
            "reflections_created": reflections,
            "habits_updated": habits,
            "forgotten": forgotten,
            "retrieval_compaction": retrieval_compaction,
            "compressed": compressed,
            "consolidated": consolidated,
        }

    def _summarize_agent_day(self, agent: Any) -> tuple[str, list[str], list[str]]:
        completed = [task for task in agent.daily_tasks if task.status == "completed"]
        failed = [task for task in agent.daily_tasks if task.status in {"failed", "missed"}]
        delegated = [task for task in agent.daily_tasks if "Delegated" in task.current_plan_note or task.status == "delegated"]
        task_names = [task.name for task in completed[:3]]
        summary = f"Completed {len(completed)} tasks"
        if task_names:
            summary += f" including {', '.join(task_names)}"
        if failed:
            summary += f"; failed {len(failed)} tasks"
        if delegated:
            summary += f"; delegated {len(delegated)} tasks"
        related_task_ids = [task.task_id for task in completed + failed + delegated]
        used_routes = [route_id for task in completed for route_id in task.selected_route_ids]
        return summary, related_task_ids, used_routes

    def _run_retrieval_compaction(self, simulation: Any, now_iso: str) -> dict[str, Any]:
        rc = getattr(simulation.config, "retrieval_control", None)
        if rc is None or not getattr(rc, "enable_maintenance_compaction", True):
            return {"skipped": True, "reason": "retrieval control compaction disabled"}
        archive_count = self._archive_decision_episode_evidence(simulation)
        route_count = self._create_route_experiences(simulation, now_iso)
        task_count = self._create_task_patterns(simulation, now_iso)
        coordination_count = self._create_coordination_patterns(simulation, now_iso)
        return {
            "archived_decision_episode_count": archive_count,
            "route_experience_count": route_count,
            "task_pattern_count": task_count,
            "coordination_pattern_count": coordination_count,
        }

    def _archive_decision_episode_evidence(self, simulation: Any) -> int:
        current_day = int(getattr(simulation.world, "current_day_index", 1))
        archived = 0
        for node in simulation.graph.find_nodes(label="DecisionEpisode"):
            try:
                day = int(node.properties.get("day") or node.properties.get("episode_shell", {}).get("day") or 0)
            except Exception:
                day = 0
            if day <= current_day and not node.properties.get("archived_for_default_traversal"):
                node.properties["archived_for_default_traversal"] = True
                node.properties["default_traversable"] = True
                node.properties["evidence_default_traversable"] = False
                archived += 1
                for edge in simulation.graph.find_edges(source=node.id):
                    if edge.type in {"USES_IN_DECISION", "EVIDENCE_FOR_DECISION"}:
                        edge.properties["default_traversable"] = False
                        edge.properties["archived_for_default_traversal"] = True
                if hasattr(simulation, "maintenance_trace"):
                    simulation.maintenance_trace.append({
                        "day": simulation.world.current_day_index,
                        "round": simulation.world.current_round,
                        "agent_id": node.properties.get("agent_id", "system"),
                        "trigger_type": "daily",
                        "action_type": "archive_decision_episode_evidence",
                        "created_node_id": "",
                        "updated_node_id": node.id,
                        "updated_edge_id": "",
                        "target_type": "DecisionEpisode",
                        "target_id": node.id,
                        "old_status": "evidence_default_traversable",
                        "new_status": "shell_default_traversable",
                        "old_score": "",
                        "new_score": "",
                        "reason": "daily retrieval compaction archived evidence details but kept episode shell",
                        "evidence_node_ids": list(node.properties.get("full_evidence_node_ids", []) or []),
                        "evidence_edge_ids": list(node.properties.get("full_evidence_edge_ids", []) or []),
                    })
        return archived

    def _create_route_experiences(self, simulation: Any, now_iso: str) -> int:
        buckets: dict[tuple[str, str], list[Any]] = defaultdict(list)
        current_day = int(getattr(simulation.world, "current_day_index", 1))
        for node in simulation.graph.find_nodes(label="DecisionEpisode"):
            props = node.properties
            try:
                if int(props.get("day") or props.get("episode_shell", {}).get("day") or 0) != current_day:
                    continue
            except Exception:
                continue
            agent_id = props.get("agent_id") or props.get("episode_shell", {}).get("agent_id")
            route_ids = props.get("selected_route_ids") or props.get("episode_shell", {}).get("selected_route_ids") or []
            for route_id in route_ids:
                if agent_id and route_id:
                    buckets[(agent_id, route_id)].append(node)
        created = 0
        for (agent_id, route_id), episodes in buckets.items():
            if not episodes:
                continue
            node_id = f"route_exp_{agent_id}_{route_id}_day{current_day}".replace("/", "_")
            lateness = [float(ep.properties.get("lateness_minutes", 0) or ep.properties.get("episode_shell", {}).get("lateness_minutes", 0) or 0) for ep in episodes]
            failures = [ep for ep in episodes if ep.properties.get("deadline_missed") or ep.properties.get("episode_shell", {}).get("deadline_missed")]
            successes = [ep for ep in episodes if not (ep.properties.get("deadline_missed") or ep.properties.get("episode_shell", {}).get("deadline_missed"))]
            source_ids = [ep.id for ep in episodes]
            avg_lateness = round(sum(lateness) / max(1, len(lateness)), 2)
            reliability = round(len(successes) / max(1, len(episodes)), 4)
            simulation.graph.add_node(node_id=node_id, labels=["RouteExperience", "DecisionPattern"], properties={
                "name": f"RouteExperience {agent_id} {route_id} day {current_day}",
                "agent_id": agent_id,
                "route_id": route_id,
                "route_path": [route_id],
                "experience_window": f"day_{current_day}",
                "observed_reliability": reliability,
                "average_lateness": avg_lateness,
                "success_count": len(successes),
                "failure_count": len(failures),
                "relevant_event_ids": sorted({eid for ep in episodes for eid in (ep.properties.get("related_event_ids") or ep.properties.get("episode_shell", {}).get("related_event_ids") or [])}),
                "summary_text": f"{route_id} used {len(episodes)} times by {agent_id}; reliability={reliability:.2f}; avg_lateness={avg_lateness:.1f} min.",
                "source_decision_ids": source_ids,
                "created_at": now_iso,
                "retrieval_tier": "active_pattern",
                "default_traversable": True,
            })
            simulation.graph.merge_edge(agent_id, node_id, "ROUTE_EXPERIENCE", properties={"scope": "world", "created_at": now_iso})
            if route_id in simulation.graph.nodes:
                simulation.graph.merge_edge(node_id, route_id, "REFERS_TO_ROUTE", properties={"scope": "world"})
            for decision_id in source_ids[:8]:
                simulation.graph.merge_edge(node_id, decision_id, "SUMMARIZES", properties={"scope": "world", "default_traversable": True})
            created += 1
        return created

    def _create_task_patterns(self, simulation: Any, now_iso: str) -> int:
        buckets: dict[tuple[str, str, str], list[Any]] = defaultdict(list)
        current_day = int(getattr(simulation.world, "current_day_index", 1))
        for node in simulation.graph.find_nodes(label="DecisionEpisode"):
            props = node.properties
            shell = props.get("episode_shell", {}) if isinstance(props.get("episode_shell"), dict) else {}
            try:
                if int(props.get("day") or shell.get("day") or 0) != current_day:
                    continue
            except Exception:
                continue
            agent_id = props.get("agent_id") or shell.get("agent_id")
            task_type = props.get("task_type") or shell.get("task_type") or "unknown_task"
            beneficiary = props.get("beneficiary_id") or shell.get("beneficiary_id") or ""
            if agent_id and task_type:
                buckets[(agent_id, task_type, beneficiary)].append(node)
        created = 0
        for (agent_id, task_type, beneficiary), episodes in buckets.items():
            node_id = f"task_pattern_{agent_id}_{task_type}_{beneficiary or 'none'}_day{current_day}".replace("/", "_")
            late = [ep for ep in episodes if ep.properties.get("deadline_missed") or ep.properties.get("episode_shell", {}).get("deadline_missed")]
            routes = []
            for ep in episodes:
                routes.extend(ep.properties.get("selected_route_ids") or ep.properties.get("episode_shell", {}).get("selected_route_ids") or [])
            route = Counter(routes).most_common(1)[0][0] if routes else ""
            source_ids = [ep.id for ep in episodes]
            simulation.graph.add_node(node_id=node_id, labels=["TaskPattern", "DecisionPattern"], properties={
                "name": f"TaskPattern {agent_id} {task_type} day {current_day}",
                "agent_id": agent_id,
                "task_type": task_type,
                "beneficiary_id": beneficiary,
                "usual_departure_window": "same-day observed",
                "usual_route_path": [route] if route else [],
                "success_count": max(0, len(episodes) - len(late)),
                "late_count": len(late),
                "summary_text": f"{task_type} decisions for {agent_id}: {len(episodes)} episodes, {len(late)} late/missed; usual route={route}.",
                "source_decision_ids": source_ids,
                "created_at": now_iso,
                "retrieval_tier": "active_pattern",
                "default_traversable": True,
            })
            simulation.graph.merge_edge(agent_id, node_id, "SUMMARIZES", properties={"scope": "world", "created_at": now_iso})
            if route and route in simulation.graph.nodes:
                simulation.graph.merge_edge(node_id, route, "REFERS_TO_ROUTE", properties={"scope": "world"})
            for decision_id in source_ids[:8]:
                simulation.graph.merge_edge(node_id, decision_id, "SUMMARIZES", properties={"scope": "world", "default_traversable": True})
            created += 1
        return created

    def _create_coordination_patterns(self, simulation: Any, now_iso: str) -> int:
        buckets: dict[tuple[str, str, str], list[Any]] = defaultdict(list)
        for node in simulation.graph.find_nodes(label="CoordinationEpisode"):
            initiator = node.properties.get("requester_id") or node.properties.get("initiator_agent_id")
            recipient = node.properties.get("target_id") or node.properties.get("recipient_agent_id")
            beneficiary = node.properties.get("beneficiary_id") or node.properties.get("beneficiary_agent_id") or ""
            if initiator and recipient:
                buckets[(initiator, recipient, beneficiary)].append(node)
        created = 0
        current_day = int(getattr(simulation.world, "current_day_index", 1))
        for (initiator, recipient, beneficiary), episodes in buckets.items():
            node_id = f"coord_pattern_{initiator}_{recipient}_{beneficiary or 'none'}_day{current_day}".replace("/", "_")
            accepted = [ep for ep in episodes if ep.properties.get("accepted") is True or ep.properties.get("status") in {"accepted", "completed", "committed", "consolidated"}]
            rejected = [ep for ep in episodes if ep.properties.get("accepted") is False or ep.properties.get("status") in {"rejected", "failed"}]
            source_ids = [ep.id for ep in episodes]
            simulation.graph.add_node(node_id=node_id, labels=["CoordinationPattern"], properties={
                "name": f"CoordinationPattern {initiator}->{recipient}",
                "initiator": initiator,
                "recipient": recipient,
                "beneficiary": beneficiary,
                "success_count": len(accepted),
                "rejection_count": len(rejected),
                "average_response_quality": round(len(accepted) / max(1, len(episodes)), 4),
                "summary_text": f"Coordination {initiator}->{recipient}: {len(accepted)} successes, {len(rejected)} rejections from {len(episodes)} episodes.",
                "source_coordination_ids": source_ids,
                "created_at": now_iso,
                "retrieval_tier": "active_pattern",
                "default_traversable": True,
            })
            simulation.graph.merge_edge(initiator, node_id, "COORDINATION_LESSON", properties={"scope": "world", "created_at": now_iso})
            simulation.graph.merge_edge(node_id, recipient, "RELATED_TO", properties={"scope": "world"})
            for episode_id in source_ids[:8]:
                simulation.graph.merge_edge(node_id, episode_id, "SUMMARIZES", properties={"scope": "world", "default_traversable": True})
            created += 1
        return created

    def _compress_coordination_patterns(self, simulation: Any, now_iso: str) -> dict[str, int]:
        buckets: dict[tuple[str, str], list[str]] = defaultdict(list)
        for node in simulation.graph.find_nodes(label="CoordinationEpisode"):
            requester = node.properties.get("requester_id") or node.properties.get("initiator_agent_id")
            target = node.properties.get("target_id") or node.properties.get("recipient_agent_id")
            if requester and target:
                buckets[(requester, target)].append(node.id)
        compressed = 0
        for (requester, target), episode_ids in buckets.items():
            if len(episode_ids) < self.config.compress_episode_threshold:
                continue
            reflection_id = simulation.graph_revision.create_reflection(
                agent_id=requester,
                created_at=now_iso,
                summary=f"Compressed repeated coordination pattern with {target}",
                related_task_ids=[],
                trigger_type="daily",
                salience=0.65,
                confidence=0.7,
                created_at_day=simulation.world.current_day_index,
                created_at_round=simulation.world.current_round,
                evidence_node_ids=episode_ids,
                target_type="coordination_pattern",
                target_id=episode_ids[0],
            )
            for episode_id in episode_ids:
                simulation.graph.add_edge(reflection_id, episode_id, "SUMMARIZES", {"scope": "world"})
                if episode_id in simulation.graph.nodes:
                    simulation.graph.nodes[episode_id].properties["status"] = CoordinationAcceptance.CONSOLIDATED.value
            if hasattr(simulation, "maintenance_trace"):
                simulation.maintenance_trace.append({
                    "day": simulation.world.current_day_index,
                    "round": simulation.world.current_round,
                    "agent_id": requester,
                    "trigger_type": "long_term",
                    "action_type": "compress_coordination_pattern",
                    "created_node_id": reflection_id,
                    "updated_node_id": episode_ids[0],
                    "updated_edge_id": "",
                    "target_type": "CoordinationEpisode",
                    "target_id": episode_ids[0],
                    "old_status": "episodic",
                    "new_status": "consolidated",
                    "old_score": len(episode_ids),
                    "new_score": 0.65,
                    "reason": f"compressed {len(episode_ids)} repeated coordination episodes with {target}",
                    "evidence_node_ids": episode_ids,
                    "evidence_edge_ids": [],
                })
            compressed += 1
        return {"coordination_patterns": compressed}

    def _trace_daily_reflection(self, simulation: Any, agent_id: str, reflection_id: str, summary: str, related_task_ids: list[str]) -> None:
        if not hasattr(simulation, "maintenance_trace"):
            return
        simulation.maintenance_trace.append(
            {
                "day": simulation.world.current_day_index,
                "round": simulation.world.current_round,
                "agent_id": agent_id,
                "trigger_type": "daily",
                "action_type": "daily_reflection",
                "created_node_id": reflection_id,
                "updated_node_id": "",
                "updated_edge_id": "",
                "target_type": "daily_summary",
                "target_id": related_task_ids[0] if related_task_ids else agent_id,
                "old_status": "",
                "new_status": "reflected",
                "old_score": "",
                "new_score": 0.55,
                "reason": summary,
                "evidence_node_ids": related_task_ids[:8],
                "evidence_edge_ids": [],
            }
        )

    def _trace_habit(self, simulation: Any, agent_id: str, habit_id: str, route_id: str) -> None:
        if not hasattr(simulation, "maintenance_trace"):
            return
        simulation.maintenance_trace.append(
            {
                "day": simulation.world.current_day_index,
                "round": simulation.world.current_round,
                "agent_id": agent_id,
                "trigger_type": "daily",
                "action_type": "promote_habit",
                "created_node_id": habit_id,
                "updated_node_id": route_id,
                "updated_edge_id": "",
                "target_type": "Route",
                "target_id": route_id,
                "old_status": "episode",
                "new_status": "habit",
                "old_score": "",
                "new_score": "",
                "reason": "repeated route experience promoted to Habit",
                "evidence_node_ids": [route_id],
                "evidence_edge_ids": [],
            }
        )
