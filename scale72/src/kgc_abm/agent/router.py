from __future__ import annotations

from typing import Any
from datetime import timedelta

from kgc_abm.model.enums import DecisionType
from kgc_abm.utils import is_agent_unavailable, parse_dt


class DecisionTypeRouter:
    def route(self, simulation: Any, agent_id: str) -> dict[str, Any]:
        agent = simulation.agents[agent_id]
        now = simulation.world.current_dt
        pending_episode_id = simulation.next_pending_coordination_for(agent_id)
        if pending_episode_id:
            return {
                "decision_type": DecisionType.COORDINATION_RESPONSE,
                "trigger": f"pending coordination request {pending_episode_id}",
                "coordination_ids": [pending_episode_id],
                "event_ids": [],
                "claim_ids": [],
                "subgraphs": ["ego", "coordination", "claim_support"],
            }

        active_task = simulation.next_relevant_task(agent_id)
        if active_task is None:
            if now.hour == 6 and now.minute == 0:
                return {
                    "decision_type": DecisionType.DAILY_PLANNING,
                    "trigger": "daily planning window",
                    "coordination_ids": [],
                    "event_ids": [],
                    "claim_ids": [],
                    "subgraphs": ["ego", "plan_routine"],
                }
            return {
                "decision_type": DecisionType.NO_OP,
                "trigger": "no imminent task",
                "coordination_ids": [],
                "event_ids": [],
                "claim_ids": [],
                "subgraphs": [],
            }

        route_ids, travel_minutes, reliability = simulation.world.pathfind(agent.current_place, active_task.destination_place)
        minutes_until_deadline = int((parse_dt(active_task.latest_finish) - now).total_seconds() // 60)
        claim_ids = simulation.relevant_claim_ids_for_task(agent_id, active_task)
        event_ids = simulation.relevant_event_ids_for_task(active_task)
        claim_review = simulation.evaluate_claim_review_need(agent_id, active_task, claim_ids, event_ids) if hasattr(simulation, "evaluate_claim_review_need") else {"needed": bool(claim_ids), "reason": "legacy"}

        unavailable_blocks_task = bool(
            is_agent_unavailable(agent, now)
            and minutes_until_deadline <= simulation.config.simulation.decision_horizon_minutes + 30
        )

        if hasattr(simulation, "_ordinary_early_leave_violation") and "pickup" in str(active_task.task_type or "").lower():
            blocked, block_reason, shift = simulation._ordinary_early_leave_violation(agent_id, active_task)
            if blocked and shift:
                safety_buffer = 8
                if reliability < 0.75:
                    safety_buffer += 5
                latest_safe_departure = parse_dt(active_task.latest_finish) - timedelta(minutes=(travel_minutes if travel_minutes < 9999 else 0) + safety_buffer)
                try:
                    shift_end_dt = simulation._clock_dt(simulation.world.current_day_index, shift.get("shift_end"))
                except Exception:
                    shift_end_dt = now
                if shift_end_dt > latest_safe_departure and active_task.transferability >= 0.4:
                    return {
                        "decision_type": DecisionType.COORDINATION_REQUEST,
                        "trigger": f"pickup {active_task.name} risk: shift_end blocks latest safe departure",
                        "coordination_ids": [],
                        "event_ids": event_ids,
                        "claim_ids": claim_ids,
                        "claim_review": claim_review,
                        "availability_disruption_summary": simulation.availability_disruption_summary(agent_id, active_task) if hasattr(simulation, "availability_disruption_summary") else {},
                        "subgraphs": ["ego", "coordination", "event_impact", "claim_support"],
                    }

        if unavailable_blocks_task and active_task.transferability >= 0.4:
            return {
                "decision_type": DecisionType.COORDINATION_REQUEST,
                "trigger": f"task {active_task.name} infeasible for current holder due to agent unavailability",
                "coordination_ids": [],
                "event_ids": event_ids,
                "claim_ids": claim_ids,
                "claim_review": claim_review,
                "availability_disruption_summary": simulation.availability_disruption_summary(agent_id, active_task) if hasattr(simulation, "availability_disruption_summary") else {},
                "subgraphs": ["ego", "coordination", "event_impact", "claim_support"],
            }

        if minutes_until_deadline <= simulation.config.simulation.decision_horizon_minutes and not active_task.selected_route_ids:
            return {
                "decision_type": DecisionType.PLAN_REVISION,
                "trigger": f"task {active_task.name} enters planning horizon",
                "coordination_ids": [],
                "event_ids": event_ids,
                "claim_ids": claim_ids,
                "claim_review": claim_review,
                "availability_disruption_summary": simulation.availability_disruption_summary(agent_id, active_task) if hasattr(simulation, "availability_disruption_summary") else {},
                "subgraphs": ["ego", "plan_routine", "event_impact"],
            }

        infeasible = travel_minutes > minutes_until_deadline or reliability < 0.45 or unavailable_blocks_task
        if infeasible and active_task.transferability >= 0.4:
            return {
                "decision_type": DecisionType.COORDINATION_REQUEST,
                "trigger": f"task {active_task.name} infeasible for current holder",
                "coordination_ids": [],
                "event_ids": event_ids,
                "claim_ids": claim_ids,
                "claim_review": claim_review,
                "availability_disruption_summary": simulation.availability_disruption_summary(agent_id, active_task) if hasattr(simulation, "availability_disruption_summary") else {},
                "subgraphs": ["ego", "coordination", "event_impact", "claim_support"],
            }

        if claim_review.get("needed"):
            # RC1.6: claim review for a route/event shock must still activate the
            # event-impact view.  Claim/support evidence and public/official trust
            # updates are not a broad routine-context union; they need the compact
            # event-impact packet/export path to separate active from historical
            # route effects.
            review_subgraphs = ["ego", "claim_support", "event_impact", "plan_routine"] if (event_ids or claim_ids) else ["ego", "claim_support", "plan_routine"]
            return {
                "decision_type": DecisionType.BELIEF_REVISION,
                "trigger": f"claim review needed for {active_task.name}: {claim_review.get('reason', 'new_or_changed_claim')}",
                "coordination_ids": [],
                "event_ids": event_ids,
                "claim_ids": claim_ids,
                "claim_review": claim_review,
                "availability_disruption_summary": simulation.availability_disruption_summary(agent_id, active_task) if hasattr(simulation, "availability_disruption_summary") else {},
                "subgraphs": review_subgraphs,
            }

        if minutes_until_deadline <= 30:
            return {
                "decision_type": DecisionType.PLAN_REVISION,
                "trigger": f"deadline approaching for {active_task.name}",
                "coordination_ids": [],
                "event_ids": event_ids,
                "claim_ids": claim_ids,
                "claim_review": claim_review,
                "availability_disruption_summary": simulation.availability_disruption_summary(agent_id, active_task) if hasattr(simulation, "availability_disruption_summary") else {},
                "subgraphs": ["ego", "event_impact", "plan_routine"],
            }

        return {
            "decision_type": DecisionType.NO_OP,
            "trigger": "task already feasible with current plan",
            "coordination_ids": [],
            "event_ids": event_ids,
            "claim_ids": claim_ids,
            "claim_review": claim_review,
            "availability_disruption_summary": simulation.availability_disruption_summary(agent_id, active_task) if hasattr(simulation, "availability_disruption_summary") else {},
            "subgraphs": [],
        }
