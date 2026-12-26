from __future__ import annotations

from collections import Counter
import re
from typing import Any

from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.model.enums import ClaimStatus, CoordinationAcceptance
from kgc_abm.model.records import ClaimState, CoordinationState, PlanSnapshotState, TaskState
from kgc_abm.graph.visibility import VISIBILITY_POLICY_VERSION, make_visibility_metadata
from kgc_abm.utils import clamp, short_id


class GraphRevisionEngine:
    def __init__(self, graph: PropertyGraph) -> None:
        self.graph = graph

    @staticmethod
    def _safe_id_part(value: str | None) -> str:
        text = str(value or "").strip().lower()
        text = re.sub(r"[^a-z0-9_]+", "_", text)
        text = re.sub(r"_+", "_", text).strip("_")
        return text or "unknown"

    def _world_visibility_metadata(self, reason: str) -> dict[str, Any]:
        return {
            "visibility_scope": "world",
            "visibility_reason": reason,
            "visibility_policy_version": VISIBILITY_POLICY_VERSION,
            "audit_only": False,
            "prompt_visible": True,
        }

    def _coordination_visibility_metadata(
        self,
        *,
        owner_agent_id: str | None = None,
        allowed_agent_ids: list[str] | None = None,
        reason: str = "coordination shell shared with participants",
    ) -> dict[str, Any]:
        return make_visibility_metadata(
            scope="coordination_visible",
            owner_agent_id=owner_agent_id,
            allowed_agent_ids=allowed_agent_ids or [],
            participants=allowed_agent_ids or [],
            visibility_reason=reason,
            audit_only=False,
            prompt_visible=True,
        )

    def _merge_visible_edge(
        self,
        source: str,
        target: str,
        edge_type: str,
        *,
        allowed_agent_ids: list[str] | None = None,
        reason: str = "coordination shell edge visible to participants",
        extra: dict[str, Any] | None = None,
    ) -> str | None:
        if not source or not target:
            return None
        if source not in self.graph.nodes or target not in self.graph.nodes:
            return None
        props = {
            "scope": "coordination_visible",
            **self._coordination_visibility_metadata(allowed_agent_ids=allowed_agent_ids or [], reason=reason),
            **dict(extra or {}),
        }
        return self.graph.merge_edge(source, target, edge_type, properties=props)

    def materialize_coordination_plan_shells(
        self,
        *,
        task_id: str,
        requester_id: str,
        delegate_agent_id: str,
        beneficiary_id: str | None = None,
        deadline: str = "",
        coordination_id: str = "",
        message_id: str = "",
        delegated_task_id: str = "",
        status: str = "committed",
        created_at: str = "",
    ) -> dict[str, Any]:
        """Materialize RC2.0 limited shared shells for a coordination handoff.

        Full private PlanSnapshot nodes stay private-by-owner. Cross-agent prompt
        evidence uses these compact shared shell objects instead.
        """
        task_key = self._safe_id_part(task_id)
        delegate_key = self._safe_id_part(delegate_agent_id)
        requester_key = self._safe_id_part(requester_id)
        coord_key = self._safe_id_part(coordination_id or f"{task_id}_{requester_id}_{delegate_agent_id}")
        allowed = [x for x in [requester_id, delegate_agent_id, beneficiary_id] if x]
        allowed = list(dict.fromkeys(allowed))
        task_node = self.graph.nodes.get(task_id)
        task_name = str(task_node.properties.get("name") if task_node else task_id)
        deadline_value = deadline or str(task_node.properties.get("deadline") if task_node else "")

        assignment_id = f"task_assignment_{task_key}_to_{delegate_key}"
        commitment_id = f"plan_commitment_{delegate_key}_{task_key}"
        shell_id = f"coordination_plan_shell_{coord_key}_{requester_key}_{delegate_key}"

        assignment_props = {
            "name": f"Task assignment {task_id} to {delegate_agent_id}",
            "shell_kind": "task_assignment",
            "assignment_id": assignment_id,
            "task_id": task_id,
            "task_name": task_name,
            "assigned_to": delegate_agent_id,
            "assigned_agent_id": delegate_agent_id,
            "assigned_by": requester_id,
            "requester_id": requester_id,
            "beneficiary_id": beneficiary_id or "",
            "deadline": deadline_value,
            "delegated_task_id": delegated_task_id or "",
            "coordination_id": coordination_id or "",
            "status": status,
            "created_at": created_at,
            "default_traversable": True,
            **self._coordination_visibility_metadata(owner_agent_id=requester_id, allowed_agent_ids=allowed, reason="RC2.0 shared TaskAssignment shell for coordination participants"),
        }
        commitment_props = {
            "name": f"Plan commitment {delegate_agent_id} for {task_id}",
            "shell_kind": "plan_commitment",
            "commitment_id": commitment_id,
            "coordination_id": coordination_id or "",
            "task_id": task_id,
            "committed_agent_id": delegate_agent_id,
            "requester_id": requester_id,
            "beneficiary_id": beneficiary_id or "",
            "deadline": deadline_value,
            "status": status,
            "committed_at": created_at,
            "default_traversable": True,
            **self._coordination_visibility_metadata(owner_agent_id=delegate_agent_id, allowed_agent_ids=allowed, reason="RC2.0 shared PlanCommitment shell; private plan details excluded"),
        }
        shell_props = {
            "name": f"Coordination plan shell {requester_id}->{delegate_agent_id}",
            "shell_kind": "coordination_plan_shell",
            "coordination_id": coordination_id or "",
            "source_agent_id": requester_id,
            "requester_id": requester_id,
            "target_agent_id": delegate_agent_id,
            "delegate_agent_id": delegate_agent_id,
            "task_id": task_id,
            "beneficiary_id": beneficiary_id or "",
            "message_id": message_id or "",
            "delegated_task_id": delegated_task_id or "",
            "status": status,
            "deadline": deadline_value,
            "created_at": created_at,
            "default_traversable": True,
            **self._coordination_visibility_metadata(owner_agent_id=requester_id, allowed_agent_ids=allowed, reason="RC2.0 shared CoordinationPlanShell; private PlanSnapshot not exposed"),
        }

        self.graph.add_node(node_id=assignment_id, labels=["TaskAssignment"], properties=assignment_props)
        self.graph.add_node(node_id=commitment_id, labels=["PlanCommitment"], properties=commitment_props)
        self.graph.add_node(node_id=shell_id, labels=["CoordinationPlanShell"], properties=shell_props)

        edge_ids: list[str] = []
        def add_edge(source: str, target: str, etype: str, **extra: Any) -> None:
            edge_id = self._merge_visible_edge(source, target, etype, allowed_agent_ids=allowed, extra=extra)
            if edge_id:
                edge_ids.append(edge_id)

        add_edge(assignment_id, delegate_agent_id, "ASSIGNED_TO", task_id=task_id, coordination_id=coordination_id)
        add_edge(assignment_id, requester_id, "REQUESTED_BY", task_id=task_id, coordination_id=coordination_id)
        if beneficiary_id:
            add_edge(assignment_id, beneficiary_id, "BENEFITS", task_id=task_id, coordination_id=coordination_id)
        add_edge(assignment_id, task_id, "REFERENCES_TASK", coordination_id=coordination_id)
        add_edge(commitment_id, task_id, "COMMITS_TO", coordination_id=coordination_id)
        add_edge(commitment_id, delegate_agent_id, "ASSIGNED_TO", task_id=task_id, coordination_id=coordination_id)
        add_edge(commitment_id, requester_id, "REQUESTED_BY", task_id=task_id, coordination_id=coordination_id)
        if beneficiary_id:
            add_edge(commitment_id, beneficiary_id, "BENEFITS", task_id=task_id, coordination_id=coordination_id)
        add_edge(shell_id, commitment_id, "HAS_COMMITMENT", task_id=task_id, coordination_id=coordination_id)
        add_edge(shell_id, assignment_id, "REFERENCES_TASK", task_id=task_id, coordination_id=coordination_id)
        add_edge(shell_id, task_id, "REFERENCES_TASK", coordination_id=coordination_id)
        if coordination_id:
            add_edge(shell_id, coordination_id, "DERIVED_FROM_COORDINATION", task_id=task_id, coordination_id=coordination_id)
        if message_id:
            add_edge(shell_id, message_id, "REFERENCES_MESSAGE", task_id=task_id, coordination_id=coordination_id)

        return {
            "task_assignment_id": assignment_id,
            "plan_commitment_id": commitment_id,
            "coordination_plan_shell_id": shell_id,
            "shared_shell_node_ids": [assignment_id, commitment_id, shell_id],
            "shared_shell_edge_ids": list(dict.fromkeys(edge_ids)),
            "allowed_agent_ids": allowed,
        }

    def upsert_claim(
        self,
        claim_id: str,
        proposition: str,
        status: str = ClaimStatus.TENTATIVE.value,
        confidence: float = 0.5,
        related_event: str | None = None,
        related_route: str | None = None,
        source_type: str = "community",
        created_at: str = "",
        source_id: str | None = None,
        source_reliability: float | None = None,
        valid_until: str | None = None,
    ) -> str:
        confidence = clamp(confidence)
        existing = self.graph.nodes.get(claim_id)
        support_count = int(existing.properties.get("support_count", 0)) + 1 if existing else 1
        contradiction_count = int(existing.properties.get("contradiction_count", 0)) if existing else 0
        if status == ClaimStatus.CORRECTED.value and existing:
            existing.properties["status"] = ClaimStatus.CORRECTED.value
        self.graph.add_node(
            node_id=claim_id,
            labels=["KnowledgeClaim"],
            properties={
                "name": claim_id,
                "claim_id": claim_id,
                "proposition": proposition,
                "status": status,
                "confidence": confidence,
                "source_id": source_id,
                "source_type": source_type,
                "source_reliability": clamp(source_reliability if source_reliability is not None else (0.9 if source_type == "official" else 0.6)),
                "support_count": support_count,
                "contradiction_count": contradiction_count,
                "corrected_by": existing.properties.get("corrected_by") if existing else None,
                "source_diversity": int(existing.properties.get("source_diversity", 0)) + 1 if existing else 1,
                "freshness": 1.0,
                "related_event": related_event,
                "related_event_id": related_event,
                "related_route": related_route,
                "related_route_id": related_route,
                "valid_from": existing.properties.get("valid_from", created_at) if existing else created_at,
                "valid_until": valid_until,
                "last_activated_day": None,
                "last_activated_round": None,
                "last_updated_at": created_at,
                "created_at": existing.properties.get("created_at", created_at) if existing else created_at,
                "retrieval_tier": ("corrected_claim" if status == ClaimStatus.CORRECTED.value else ("superseded_claim" if status == ClaimStatus.OBSOLETE.value else "active_claim")),
                "default_traversable": True,
            },
        )
        if related_event:
            self.graph.merge_edge(claim_id, related_event, "REFERS_TO_EVENT", properties={"scope": "world"})
        if related_route:
            self.graph.merge_edge(claim_id, related_route, "REFERS_TO_ROUTE", properties={"scope": "world"})
        return claim_id

    def mark_claim_contradiction(self, claim_id: str, contradicted_by: str, created_at: str) -> None:
        node = self.graph.nodes[claim_id]
        node.properties["contradiction_count"] = int(node.properties.get("contradiction_count", 0)) + 1
        node.properties["status"] = ClaimStatus.CONTESTED.value
        node.properties["last_updated_at"] = created_at
        self.graph.add_edge(contradicted_by, claim_id, "CONTRADICTS", {"scope": "world", "created_at": created_at})

    def sync_task(self, task: TaskState, agent_id: str, day_index: int) -> None:
        self.graph.add_node(
            node_id=task.task_id,
            labels=["Task"],
            properties={
                "name": task.name,
                "task_type": task.task_type,
                "destination_place": task.destination_place,
                "earliest_start": task.earliest_start,
                "latest_finish": task.latest_finish,
                "priority_level": task.priority_level,
                "deadline": task.latest_finish,
                "deadline_rigidity": task.deadline_rigidity,
                "failure_cost": task.failure_cost,
                "responsibility_id": getattr(task, "responsibility_id", ""),
                "beneficiary_id": task.beneficiary_id or "",
                "child_id": getattr(task, "child_id", "") or task.beneficiary_id or "",
                "origin_place": getattr(task, "origin_place", ""),
                "pickup_start": getattr(task, "pickup_start", ""),
                "pickup_deadline": getattr(task, "pickup_deadline", ""),
                "criticality": task.responsibility_criticality,
                "transferability": task.transferability,
                "obligation_strength": task.obligation_strength,
                "status": task.status,
                "assigned_to": agent_id,
                "day_index": day_index,
                "route_reliability": task.route_reliability,
                "plan_note": task.current_plan_note,
                "owner_agent_id": agent_id,
                **self._world_visibility_metadata("task state visible as shared task/coordination object"),
            },
        )
        self.graph.merge_edge(agent_id, task.task_id, "ASSIGNED_TO", properties={"scope": "world", **self._world_visibility_metadata("task assignment edge visible in world/task context")})
        self.graph.merge_edge(task.task_id, task.destination_place, "AFFECTS", properties={"scope": "world", **self._world_visibility_metadata("task destination edge visible in world/task context")})
        if task.beneficiary_id:
            self.graph.merge_edge(task.task_id, task.beneficiary_id, "BENEFITS", properties={"scope": "world", **self._world_visibility_metadata("task beneficiary edge visible in world/task context")})
        for route_id in task.selected_route_ids:
            self.graph.merge_edge(task.task_id, route_id, "REQUIRES_ROUTE", properties={"scope": "world", **self._world_visibility_metadata("task route edge visible in world/task context")})

    def create_plan_snapshot(self, agent_id: str, day_index: int, task_ids: list[str], generated_at: str, summary: str) -> PlanSnapshotState:
        plan_id = short_id("plan")
        snapshot = PlanSnapshotState(
            plan_id=plan_id,
            agent_id=agent_id,
            day_index=day_index,
            generated_at=generated_at,
            task_ids=list(task_ids),
            summary=summary,
        )
        self.graph.add_node(
            node_id=plan_id,
            labels=["PlanSnapshot"],
            properties={
                "name": f"Plan {agent_id} day {day_index}",
                "agent_id": agent_id,
                "owner_agent_id": agent_id,
                "visibility_scope": "agent_private",
                "private_by_owner": True,
                "audit_allowed": True,
                "prompt_visible_to_owner": True,
                "prompt_visible_to_other_agent": False,
                "audit_only": False,
                "prompt_visible": True,
                "visibility_reason": "PlanSnapshot is private-by-owner; visible only to owner in prompt path",
                "visibility_policy_version": VISIBILITY_POLICY_VERSION,
                "prompt_safe": True,
                "day_index": day_index,
                "generated_at": generated_at,
                "summary": summary,
            },
        )
        self.graph.merge_edge(agent_id, plan_id, "USES_IN_PLAN", properties={"scope": "agent_private", "visibility_scope": "agent_private", "owner_agent_id": agent_id, "private_by_owner": True, "visibility_reason": "owner-private PlanSnapshot edge", "visibility_policy_version": VISIBILITY_POLICY_VERSION, "audit_only": False, "prompt_visible": True})
        for task_id in task_ids:
            self.graph.merge_edge(plan_id, task_id, "PART_OF_PLAN", properties={"scope": "agent_private", "visibility_scope": "agent_private", "owner_agent_id": agent_id, "private_by_owner": True, "visibility_reason": "owner-private PlanSnapshot task edge", "visibility_policy_version": VISIBILITY_POLICY_VERSION, "audit_only": False, "prompt_visible": True})
        return snapshot

    def record_route_choice(self, task_id: str, route_ids: list[str], reliability: float) -> None:
        node = self.graph.get_node(task_id)
        node.properties["selected_route_ids"] = list(route_ids)
        node.properties["route_reliability"] = reliability
        for route_id in route_ids:
            self.graph.merge_edge(task_id, route_id, "REQUIRES_ROUTE", properties={"scope": "world", "reliability": reliability})

    def create_coordination_episode(
        self,
        task_id: str,
        requester_id: str,
        target_id: str,
        beneficiary_id: str | None,
        created_at: str,
        available_backups: list[str],
        delegation_feasibility: float,
        coordination_load: float,
        unresolved_dependencies: list[str],
        substitution_cost: float,
        role_match_score: float,
        handoff_deadline: str,
        evidence_claim_ids: list[str],
        note: str,
    ) -> CoordinationState:
        episode_id = short_id("coord")
        state = CoordinationState(
            episode_id=episode_id,
            task_id=task_id,
            requester_id=requester_id,
            target_id=target_id,
            beneficiary_id=beneficiary_id,
            created_at=created_at,
            available_backups=available_backups,
            delegation_feasibility=delegation_feasibility,
            coordination_load=coordination_load,
            unresolved_dependencies=unresolved_dependencies,
            substitution_cost=substitution_cost,
            role_match_score=role_match_score,
            handoff_deadline=handoff_deadline,
            evidence_claim_ids=evidence_claim_ids,
            note=note,
        )
        self.graph.add_node(
            node_id=episode_id,
            labels=["CoordinationEpisode", "Event"],
            properties={
                "name": f"Coordination {requester_id}->{target_id}",
                "coordination_id": episode_id,
                "initiator_agent_id": requester_id,
                "recipient_agent_id": target_id,
                "beneficiary_agent_id": beneficiary_id,
                "task_id": task_id,
                "deadline": handoff_deadline,
                "status": "proposed",
                "trigger_event_id": None,
                "trigger_claim_id": evidence_claim_ids[0] if evidence_claim_ids else None,
                "reason": note,
                "accepted": None,
                "failure_reason": None,
                "created_at_day": None,
                "created_at_round": None,
                "resolved_at_day": None,
                "resolved_at_round": None,
                **self._coordination_visibility_metadata(owner_agent_id=requester_id, allowed_agent_ids=[requester_id, target_id, *( [beneficiary_id] if beneficiary_id else [] )], reason="coordination episode visible to participants and beneficiary context"),
                **state.to_dict(),
            },
        )
        self.graph.add_edge(requester_id, episode_id, "INITIATES", {"scope": "coordination_visible", **self._coordination_visibility_metadata(owner_agent_id=requester_id, allowed_agent_ids=[requester_id, target_id, *( [beneficiary_id] if beneficiary_id else [] )], reason="coordination edge visible to participants") })
        self.graph.add_edge(episode_id, target_id, "TARGETS", {"scope": "coordination_visible", **self._coordination_visibility_metadata(owner_agent_id=requester_id, allowed_agent_ids=[requester_id, target_id, *( [beneficiary_id] if beneficiary_id else [] )], reason="coordination edge visible to participants") })
        self.graph.add_edge(episode_id, task_id, "TRIGGERS_COORDINATION", {"scope": "coordination_visible", **self._coordination_visibility_metadata(owner_agent_id=requester_id, allowed_agent_ids=[requester_id, target_id, *( [beneficiary_id] if beneficiary_id else [] )], reason="coordination edge visible to participants") })
        if beneficiary_id:
            self.graph.add_edge(episode_id, beneficiary_id, "BENEFITS", {"scope": "coordination_visible", **self._coordination_visibility_metadata(owner_agent_id=requester_id, allowed_agent_ids=[requester_id, target_id, *( [beneficiary_id] if beneficiary_id else [] )], reason="coordination edge visible to participants") })
        for claim_id in evidence_claim_ids:
            self.graph.add_edge(episode_id, claim_id, "JUSTIFIES_DELEGATION", {"scope": "coordination_visible", **self._coordination_visibility_metadata(owner_agent_id=requester_id, allowed_agent_ids=[requester_id, target_id, *( [beneficiary_id] if beneficiary_id else [] )], reason="coordination edge visible to participants") })
        return state

    def update_coordination_status(self, episode_id: str, acceptance_status: CoordinationAcceptance, note: str = "") -> None:
        node = self.graph.get_node(episode_id)
        node.properties["acceptance_status"] = acceptance_status.value
        node.properties["status"] = acceptance_status.value
        if acceptance_status == CoordinationAcceptance.ACCEPTED:
            node.properties["accepted"] = True
        elif acceptance_status == CoordinationAcceptance.REJECTED:
            node.properties["accepted"] = False
        elif acceptance_status in {CoordinationAcceptance.DEFERRED, CoordinationAcceptance.IGNORED, CoordinationAcceptance.FAILED}:
            node.properties["failure_reason"] = note or acceptance_status.value
        if note:
            node.properties["note"] = note
        if acceptance_status == CoordinationAcceptance.ACCEPTED:
            handoff_id = short_id("handoff")
            self.graph.add_node(
                node_id=handoff_id,
                labels=["HandoffEpisode", "Event"],
                properties={
                    "name": f"Handoff for {episode_id}",
                    "coordination_id": episode_id,
                    "status": acceptance_status.value,
                    **self._coordination_visibility_metadata(reason="handoff episode visible to coordination participants"),
                },
            )
            self.graph.add_edge(episode_id, handoff_id, "RESULTS_IN", {"scope": "world"})

    def create_conflict_episode(self, agent_id: str, task_ids: list[str], created_at: str, note: str) -> str:
        episode_id = short_id("conflict")
        self.graph.add_node(
            node_id=episode_id,
            labels=["ConflictEpisode", "Event"],
            properties={"name": f"Conflict {agent_id}", "created_at": created_at, "note": note},
        )
        self.graph.add_edge(agent_id, episode_id, "INITIATES", {"scope": "world"})
        for task_id in task_ids:
            self.graph.add_edge(episode_id, task_id, "RELATED_TO", {"scope": "world"})
        return episode_id

    def create_reflection(
        self,
        agent_id: str,
        created_at: str,
        summary: str,
        related_task_ids: list[str] | None = None,
        trigger_type: str = "daily",
        salience: float = 0.55,
        confidence: float = 0.7,
        created_at_day: int | None = None,
        created_at_round: int | None = None,
        evidence_node_ids: list[str] | None = None,
        evidence_edge_ids: list[str] | None = None,
        target_id: str | None = None,
        target_type: str | None = None,
    ) -> str:
        related_task_ids = list(related_task_ids or [])
        evidence_node_ids = list(evidence_node_ids or [])
        evidence_edge_ids = list(evidence_edge_ids or [])
        reflection_id = short_id("reflection")
        episode_id = short_id("reflection_episode")
        self.graph.add_node(
            node_id=reflection_id,
            labels=["Reflection"],
            properties={
                "name": f"Reflection {agent_id}",
                "reflection_id": reflection_id,
                "agent_id": agent_id,
                "trigger_type": trigger_type,
                "summary": summary,
                "salience": clamp(salience),
                "confidence": clamp(confidence),
                "created_at": created_at,
                "created_at_day": created_at_day,
                "created_at_round": created_at_round,
                "evidence_node_ids": evidence_node_ids,
                "evidence_edge_ids": evidence_edge_ids,
                "promote_candidate": salience >= 0.5,
                "archive_after_days": 7,
                "target_type": target_type,
                "target_id": target_id,
                "retrieval_tier": "current_day_reflection",
                "default_traversable": True,
            },
        )
        self.graph.add_node(
            node_id=episode_id,
            labels=["ReflectionEpisode", "Event"],
            properties={"name": f"ReflectionEpisode {agent_id}", "created_at": created_at, "trigger_type": trigger_type, "retrieval_tier": "current_day_reflection", "default_traversable": True},
        )
        self.graph.add_edge(agent_id, episode_id, "INITIATES", {"scope": "world"})
        self.graph.add_edge(episode_id, reflection_id, "RESULTS_IN", {"scope": "world"})
        focal_targets = list(dict.fromkeys([*(related_task_ids or []), *(evidence_node_ids or []), *([target_id] if target_id else [])]))
        for item_id in focal_targets:
            if item_id in self.graph.nodes:
                self.graph.add_edge(reflection_id, item_id, "REFLECTS_ON", {"scope": "world", "trigger_type": trigger_type})
        for task_id in related_task_ids:
            if task_id in self.graph.nodes:
                self.graph.add_edge(reflection_id, task_id, "SUMMARIZES", {"scope": "world"})
        return reflection_id

    def create_decision_episode(self, episode: Any) -> str:
        decision_id = episode.decision_id if hasattr(episode, "decision_id") else episode.get("decision_id")
        payload = episode.to_dict() if hasattr(episode, "to_dict") else dict(episode)
        full_node_ids = list(payload.get("full_evidence_node_ids", []) or payload.get("used_node_ids", []) or [])
        full_edge_ids = list(payload.get("full_evidence_edge_ids", []) or payload.get("used_edge_ids", []) or [])
        shell = dict(payload.get("episode_shell") or self._build_episode_shell(decision_id, payload))
        agent_id = payload.get("agent_id")
        node_props = {"name": decision_id, **payload}
        node_props["episode_shell"] = shell
        node_props["full_evidence_node_ids"] = full_node_ids
        node_props["full_evidence_edge_ids"] = full_edge_ids
        node_props["evidence_detail_available"] = True
        node_props.setdefault("default_traversable", True)
        node_props["evidence_default_traversable"] = bool(node_props.get("evidence_default_traversable", False))
        node_props.setdefault("archived_for_default_traversal", bool(payload.get("archived_for_default_traversal", False)))
        node_props.setdefault("drilldown_allowed_reasons", ["developer_audit", "interview_why", "same_route_or_claim", "high_risk_decision"])
        if agent_id:
            node_props.update(
                make_visibility_metadata(
                    scope="agent_private",
                    owner_agent_id=agent_id,
                    visibility_reason="RC2.2 raw DecisionEpisode private to owner; expose cross-agent coordination through shared shells only",
                    audit_only=False,
                    prompt_visible=True,
                    private_by_owner=True,
                )
            )
            node_props["prompt_visible_to_owner"] = True
            node_props["prompt_visible_to_other_agent"] = False
        else:
            node_props.update(
                make_visibility_metadata(
                    scope="audit_only",
                    visibility_reason="RC2.2 DecisionEpisode missing owner blocked from prompt visibility",
                    audit_only=True,
                    prompt_visible=False,
                    private_by_owner=True,
                )
            )
            node_props["prompt_visible_to_owner"] = False
            node_props["prompt_visible_to_other_agent"] = False
        self.graph.add_node(node_id=decision_id, labels=["DecisionEpisode", "Event"], properties=node_props)
        packet_id = payload.get("packet_id")
        if agent_id and agent_id in self.graph.nodes:
            self.graph.add_edge(agent_id, decision_id, "INITIATES", {"scope": "world", "default_traversable": True})
        core_anchor_ids = list(payload.get("core_anchor_node_ids", []) or [])
        supporting_ids = list(payload.get("supporting_evidence_node_ids", []) or [])
        role_by_node = {node_id: "core_anchor" for node_id in core_anchor_ids}
        role_by_node.update({node_id: "supporting" for node_id in supporting_ids if node_id not in role_by_node})
        for node_id in list(dict.fromkeys([*core_anchor_ids, *supporting_ids])):
            if node_id in self.graph.nodes:
                self.graph.add_edge(
                    decision_id,
                    node_id,
                    "USES_IN_DECISION",
                    {
                        "scope": "world",
                        "packet_id": packet_id,
                        "evidence_role": role_by_node.get(node_id, "supporting"),
                        "source": "core_anchor_rule" if role_by_node.get(node_id) == "core_anchor" else "ranked_evidence",
                        "evidence_detail_edge": True,
                        "default_traversable": False,
                    },
                )
        # Edge evidence remains auditable in DecisionEpisode properties and evidence_trace.
        # It is materialized only when the episode explicitly requests it.
        if payload.get("materialize_edge_evidence_as_source_target_edges"):
            for edge_id in payload.get("used_edge_ids", []) or []:
                edge = self.graph.edges.get(edge_id)
                if edge:
                    self.graph.add_edge(decision_id, edge.source, "EVIDENCE_FOR_DECISION", {"scope": "world", "edge_id": edge_id, "packet_id": packet_id, "evidence_role": "supporting", "evidence_detail_edge": True, "default_traversable": False})
                    self.graph.add_edge(decision_id, edge.target, "EVIDENCE_FOR_DECISION", {"scope": "world", "edge_id": edge_id, "packet_id": packet_id, "evidence_role": "supporting", "evidence_detail_edge": True, "default_traversable": False})
        return decision_id

    def _build_episode_shell(self, decision_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "decision_id": decision_id,
            "agent_id": payload.get("agent_id", ""),
            "time": payload.get("time") or payload.get("created_at") or payload.get("timestamp") or "",
            "day": payload.get("day"),
            "round": payload.get("round"),
            "decision_type": payload.get("decision_type", ""),
            "decision_origin": payload.get("decision_origin", ""),
            "selected_action": payload.get("selected_action", ""),
            "active_task_id": payload.get("active_task_id", ""),
            "task_name": payload.get("task_name", ""),
            "task_type": payload.get("task_type", ""),
            "beneficiary_id": payload.get("beneficiary_id", ""),
            "selected_route_ids": list(payload.get("selected_route_ids", []) or []),
            "selected_route_names": list(payload.get("selected_route_names", []) or []),
            "related_event_ids": list(payload.get("related_event_ids", []) or []),
            "related_claim_ids": list(payload.get("related_claim_ids", []) or []),
            "route_candidate_reason": payload.get("route_candidate_reason", {}),
            "route_disruption_summary": payload.get("route_disruption_summary", {}),
            "availability_disruption_summary": payload.get("availability_disruption_summary", {}),
            "result": payload.get("result", payload.get("outcome", "")),
            "outcome": payload.get("outcome", payload.get("result", "")),
            "completed_on_time": bool(payload.get("completed_on_time", False)),
            "deadline_missed": bool(payload.get("deadline_missed", False)),
            "lateness_minutes": int(payload.get("lateness_minutes", 0) or 0),
            "fallback_used": bool(payload.get("fallback_used", False)),
            "invalid_decision": bool(payload.get("invalid_decision", False)),
            "short_rationale": payload.get("short_rationale") or payload.get("explanation", "")[:240],
        }

    def supersede_claim(self, corrected_claim_id: str, correcting_claim_id: str, created_at: str) -> None:
        if corrected_claim_id not in self.graph.nodes or correcting_claim_id not in self.graph.nodes:
            return
        corrected = self.graph.nodes[corrected_claim_id]
        correcting = self.graph.nodes[correcting_claim_id]
        old_status = corrected.properties.get("status")
        corrected.properties["status"] = ClaimStatus.OBSOLETE.value
        corrected.properties["corrected_by"] = correcting_claim_id
        corrected.properties["last_updated_at"] = created_at
        self.graph.merge_edge(correcting_claim_id, corrected_claim_id, "CORRECTS", properties={"scope": "world", "created_at": created_at})
        self.graph.merge_edge(corrected_claim_id, correcting_claim_id, "SUPERSEDED_BY", properties={"scope": "world", "old_status": old_status, "new_status": ClaimStatus.OBSOLETE.value, "created_at": created_at})

    def create_or_update_habit(self, agent_id: str, habit_name: str, related_route_ids: list[str], strength_delta: float, created_at: str) -> str:
        habit_id = f"habit_{agent_id}_{short_id('h')[:12]}_{habit_name.replace(' ', '_')[:20]}"
        existing = [node for node in self.graph.find_nodes(label="Habit") if node.properties.get("agent_id") == agent_id and node.properties.get("habit_name") == habit_name]
        if existing:
            node = existing[0]
            node.properties["strength"] = clamp(float(node.properties.get("strength", 0.4)) + strength_delta)
            node.properties["last_activated_at"] = created_at
            return node.id
        self.graph.add_node(
            node_id=habit_id,
            labels=["Habit"],
            properties={
                "name": habit_name,
                "habit_name": habit_name,
                "agent_id": agent_id,
                "strength": clamp(0.4 + strength_delta),
                "created_at": created_at,
                "last_activated_at": created_at,
                **make_visibility_metadata(scope="agent_private", owner_agent_id=agent_id, visibility_reason="Habit is private cognition owned by the agent", private_by_owner=True, audit_only=False, prompt_visible=True),
            },
        )
        self.graph.add_edge(agent_id, habit_id, "USES_IN_PLAN", {"scope": "agent_private", "visibility_scope": "agent_private", "owner_agent_id": agent_id, "visibility_reason": "private habit edge", "visibility_policy_version": VISIBILITY_POLICY_VERSION, "private_by_owner": True, "audit_only": False, "prompt_visible": True})
        for route_id in related_route_ids:
            self.graph.add_edge(habit_id, route_id, "RELATED_TO", {"scope": "agent_private", "visibility_scope": "agent_private", "owner_agent_id": agent_id, "visibility_reason": "private habit-route edge", "visibility_policy_version": VISIBILITY_POLICY_VERSION, "private_by_owner": True, "audit_only": False, "prompt_visible": True})
        return habit_id

    def claim_status_counts(self) -> dict[str, int]:
        counter = Counter()
        for node in self.graph.find_nodes(label="KnowledgeClaim"):
            counter[str(node.properties.get("status", ClaimStatus.TENTATIVE.value))] += 1
        return dict(sorted(counter.items()))
