from __future__ import annotations

from typing import Any

from kgc_abm.model.enums import ActionKind, DecisionType
from kgc_abm.model.records import ActionDecision, DecisionPacket


class HeuristicDecisionPolicy:
    """Deterministic fallback policy.

    It is intentionally packet-centric: the choice is based on the structured packet, not on hidden
    access to the entire graph. The simulator still validates feasibility before committing actions.
    """

    def choose(self, simulation: Any, packet: DecisionPacket) -> ActionDecision:
        complete = self._first(packet, ActionKind.COMPLETE_TASK)
        if complete:
            return ActionDecision(
                kind=ActionKind.COMPLETE_TASK,
                rationale="The task is already satisfied at the destination, so it should be closed without further replanning.",
                confidence=0.95,
                parameters=complete["parameters"],
            )
        recovery = self._first(packet, ActionKind.RECOVER_AFTER_MISSED_DEADLINE)
        if recovery:
            return ActionDecision(
                kind=ActionKind.RECOVER_AFTER_MISSED_DEADLINE,
                rationale="The task deadline has already passed; use explicit recovery instead of ordinary revise_plan.",
                confidence=0.92,
                parameters=recovery["parameters"],
            )
        availability_summary = getattr(packet, "availability_disruption_summary", {}) or {}
        if availability_summary.get("active"):
            revise = self._first(packet, ActionKind.REVISE_PLAN)
            if revise:
                return ActionDecision(
                    kind=ActionKind.REVISE_PLAN,
                    rationale="An active hard unavailability constraint blocks immediate movement, so the intent must be revised/deferred until the engine-computed resume_after time.",
                    confidence=0.91,
                    parameters=revise["parameters"],
                )
            wait = self._first(packet, ActionKind.WAIT)
            if wait:
                return ActionDecision(
                    kind=ActionKind.WAIT,
                    rationale="An active hard unavailability constraint blocks immediate movement, so the agent must defer action until the constraint ends.",
                    confidence=0.86,
                    parameters=wait["parameters"],
                )
        urgent_travel = self._urgent_travel(packet)
        if urgent_travel:
            return ActionDecision(
                kind=ActionKind.TRAVEL,
                rationale="Deadline timing fields show waiting would create lateness risk, so travel is preferred.",
                confidence=0.84,
                parameters=urgent_travel["parameters"],
            )

        if packet.decision_type == DecisionType.COORDINATION_REQUEST:
            action = self._first(packet, ActionKind.REQUEST_BACKUP)
            if action:
                return ActionDecision(
                    kind=ActionKind.REQUEST_BACKUP,
                    rationale="Task infeasibility under current constraints suggests delegating to the highest-ranked backup.",
                    confidence=0.81,
                    parameters=action["parameters"],
                    follow_up=self._belief_follow_up(packet),
                )

        if packet.decision_type == DecisionType.COORDINATION_RESPONSE:
            accept = self._first(packet, ActionKind.RESPOND_COORDINATION, response="accepted")
            reject = self._first(packet, ActionKind.RESPOND_COORDINATION, response="rejected")
            if accept and simulation.can_accept_coordination(packet.agent_id, accept["parameters"]["episode_id"]):
                return ActionDecision(
                    kind=ActionKind.RESPOND_COORDINATION,
                    rationale="Availability and role fit indicate the coordination request is feasible.",
                    confidence=0.77,
                    parameters=accept["parameters"],
                )
            if reject:
                return ActionDecision(
                    kind=ActionKind.RESPOND_COORDINATION,
                    rationale="Current availability or route feasibility does not support accepting the coordination request.",
                    confidence=0.68,
                    parameters=reject["parameters"],
                )

        if packet.decision_type == DecisionType.BELIEF_REVISION:
            belief = self._first(packet, ActionKind.UPDATE_BELIEF)
            if belief:
                follow_up = []
                revise = self._first(packet, ActionKind.REVISE_PLAN)
                if revise:
                    follow_up.append(revise)
                return ActionDecision(
                    kind=ActionKind.UPDATE_BELIEF,
                    rationale="New claim evidence is available and should be integrated before the next plan adjustment.",
                    confidence=0.74,
                    parameters=belief["parameters"],
                    follow_up=follow_up,
                )

        if packet.decision_type in {DecisionType.PLAN_REVISION, DecisionType.DAILY_PLANNING}:
            revise = self._first(packet, ActionKind.REVISE_PLAN)
            travel = self._first(packet, ActionKind.TRAVEL)
            if packet.related_claim_ids and revise:
                return ActionDecision(
                    kind=ActionKind.REVISE_PLAN,
                    rationale="The packet activates relevant claim/event evidence, so the plan should be revised before movement.",
                    confidence=0.72,
                    parameters=revise["parameters"],
                    follow_up=[travel] if travel else [],
                )
            if travel:
                return ActionDecision(
                    kind=ActionKind.TRAVEL,
                    rationale="The best route is feasible and directly supports the most imminent task.",
                    confidence=0.7,
                    parameters=travel["parameters"],
                )
            if revise:
                return ActionDecision(
                    kind=ActionKind.REVISE_PLAN,
                    rationale="The task remains active but movement is not yet feasible; revising the plan keeps the packet updated.",
                    confidence=0.61,
                    parameters=revise["parameters"],
                )

        wait = self._first(packet, ActionKind.WAIT)
        return ActionDecision(
            kind=ActionKind.WAIT,
            rationale="No stronger constrained action dominates the current packet.",
            confidence=0.5,
            parameters=wait["parameters"] if wait else {},
        )

    def _first(self, packet: DecisionPacket, kind: ActionKind, **parameter_filter: str) -> dict[str, Any] | None:
        for action in packet.candidate_actions:
            if action.get("kind") != kind.value:
                continue
            if action.get("allowed") is False:
                continue
            params = action.get("parameters", {})
            if any(params.get(key) != value for key, value in parameter_filter.items()):
                continue
            return action
        return None

    def _urgent_travel(self, packet: DecisionPacket) -> dict[str, Any] | None:
        for action in packet.candidate_actions:
            if action.get("kind") != ActionKind.TRAVEL.value:
                continue
            if action.get("allowed") is False:
                continue
            try:
                margin = int(action.get("deadline_margin_minutes", 10**6))
                buffer = int(action.get("safety_buffer_minutes", 0))
            except Exception:
                margin = 10**6
                buffer = 0
            if action.get("will_be_late_if_wait") is True or margin <= buffer:
                return action
        return None

    def _belief_follow_up(self, packet: DecisionPacket) -> list[dict[str, Any]]:
        revise = self._first(packet, ActionKind.REVISE_PLAN)
        return [revise] if revise else []
