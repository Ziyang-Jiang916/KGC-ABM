from __future__ import annotations

from typing import Any

from kgc_abm.environment.events import ScheduledEvent, ScheduledMessageSpec
from kgc_abm.model.enums import EventSeverity
from kgc_abm.model.records import EventState
from kgc_abm.utils import resolve_agent_id


class DeveloperIntervention:
    def _maybe_agent_id(self, simulation: Any, value: str) -> str:
        try:
            return resolve_agent_id(value, simulation.agents)
        except KeyError:
            return value

    def inject_route_event(
        self,
        simulation: Any,
        event_id: str,
        name: str,
        route_id: str | list[str],
        severity: str,
        start_at: str,
        end_at: str | None,
        reliability: float,
        travel_time_multiplier: float,
        description: str,
        source_type: str = "developer",
    ) -> str:
        route_ids = list(route_id if isinstance(route_id, list) else [route_id]) if route_id else []
        event = ScheduledEvent(
            state=EventState(
                event_id=event_id,
                name=name,
                event_type="developer_route_event",
                severity=EventSeverity(severity),
                description=description,
                starts_at=start_at,
                ends_at=end_at,
                route_ids=route_ids,
                source_type=source_type,
            ),
            route_updates=[
                {
                    "route_id": rid,
                    "route_availability": True,
                    "route_reliability": reliability,
                    "travel_time_multiplier": travel_time_multiplier,
                    "disruption_severity": 1.0 - reliability,
                }
                for rid in route_ids
            ],
        )
        simulation.event_manager.events[event_id] = event
        for update in event.route_updates:
            rid = str(update.get("route_id") or "")
            if rid and hasattr(simulation.world, "register_route_event_effect"):
                simulation.world.register_route_event_effect(
                    event_id=event_id,
                    route_id=rid,
                    valid_from=start_at,
                    valid_until=end_at,
                    updates={k: v for k, v in update.items() if k != "route_id"},
                    event_name=name,
                    event_type=event.state.event_type,
                    severity=severity,
                    description=description,
                    source_type=source_type,
                )
        return event_id


    def inject_compound_event(self, simulation: Any, payload: dict[str, Any]) -> str:
        event_id = str(payload["event_id"])
        name = str(payload.get("name", event_id))
        description = str(payload.get("description", name))
        child_events = list(payload.get("events", []))
        route_updates: list[dict[str, Any]] = []
        agent_updates: list[dict[str, Any]] = []
        route_ids: list[str] = []
        start_times = []
        end_times = []
        severity = str(payload.get("severity", "high"))
        for child in child_events:
            ctype = str(child.get("type"))
            if child.get("start_at"):
                start_times.append(str(child["start_at"]))
            if child.get("end_at"):
                end_times.append(str(child["end_at"]))
            if ctype == "route_disruption":
                for rid in child.get("route_ids", []):
                    if rid not in simulation.world.route_states:
                        raise ValueError(f"Unknown route_id in compound intervention: {rid}")
                    route_ids.append(rid)
                    reliability = float(child.get("reliability", 0.25))
                    route_updates.append({
                        "route_id": rid,
                        "route_availability": True,
                        "route_reliability": reliability,
                        "travel_time_multiplier": float(child.get("travel_time_multiplier", 3.0)),
                        "disruption_severity": 1.0 - reliability,
                    })
                    severity = str(child.get("severity", severity))
            elif ctype == "agent_unavailability":
                agent_id = resolve_agent_id(str(child["agent_id"]), simulation.agents)
                # v5.2: support an explicit unavailable_from window. Older
                # payloads only carried unavailable_until, which under
                # legacy semantics was sometimes incorrectly applied to
                # the entire day.
                agent_updates.append({
                    "agent_id": agent_id,
                    "unavailable_until": child.get("unavailable_until") or child.get("end_at"),
                    "unavailable_from": child.get("unavailable_from") or child.get("start_at"),
                    "unavailable_reason": child.get("unavailable_reason") or child.get("note"),
                    "note": child.get("note", description),
                })
        if not start_times:
            start_times = [simulation.world.current_time_iso()]
        event = ScheduledEvent(
            state=EventState(
                event_id=event_id,
                name=name,
                event_type="developer_compound_event",
                severity=EventSeverity(severity),
                description=description,
                starts_at=min(start_times),
                ends_at=max(end_times) if end_times else None,
                route_ids=list(dict.fromkeys(route_ids)),
                source_type="developer",
            ),
            route_updates=route_updates,
            agent_updates=agent_updates,
        )
        simulation.event_manager.events[event_id] = event
        for update in event.route_updates:
            rid = str(update.get("route_id") or "")
            if rid and hasattr(simulation.world, "register_route_event_effect"):
                simulation.world.register_route_event_effect(
                    event_id=event_id,
                    route_id=rid,
                    valid_from=event.state.starts_at,
                    valid_until=event.state.ends_at,
                    updates={k: v for k, v in update.items() if k != "route_id"},
                    event_name=name,
                    event_type=event.state.event_type,
                    severity=severity,
                    description=description,
                    source_type="developer",
                )
        return event_id

    def post_public(
        self,
        simulation: Any,
        sender_id: str,
        channel_id: str,
        text: str,
        claim_id: str | None = None,
        source_type: str = "system",
    ) -> str:
        sender_id = self._maybe_agent_id(simulation, sender_id)
        message_id = simulation.communication.create_public_post(
            sender_id=sender_id,
            channel_id=channel_id,
            text=text,
            created_at=simulation.world.current_time_iso(),
            source_type=source_type,
            claim_id=claim_id,
        )
        recipients = [agent_id for agent_id, agent in simulation.agents.items() if channel_id in agent.subscribed_channels]
        simulation.communication.deliver_message(message_id, recipients)
        return message_id

    def send_private_message(self, simulation: Any, sender_id: str, recipient_id: str, text: str, claim_id: str | None = None) -> str:
        sender_id = self._maybe_agent_id(simulation, sender_id)
        recipient_id = resolve_agent_id(recipient_id, simulation.agents)
        message_id = simulation.communication.create_direct_message(
            sender_id=sender_id,
            recipient_id=recipient_id,
            text=text,
            created_at=simulation.world.current_time_iso(),
            claim_id=claim_id,
            source_type="system",
        )
        simulation.communication.deliver_message(message_id, [recipient_id])
        return message_id

    def set_agent_unavailable(
        self,
        simulation: Any,
        agent_id: str,
        unavailable_until: str,
        note: str,
        unavailable_from: str | None = None,
        unavailable_reason: str | None = None,
    ) -> None:
        """Mark an agent as unavailable inside ``[from, until)``.

        ``unavailable_from`` is a first-class argument so a future absence no
        longer leaks backwards across the whole day.
        ``unavailable_from`` is optional for backwards compatibility - if
        omitted the legacy "unavailable up to ``unavailable_until``"
        behaviour is preserved.
        """

        agent_id = resolve_agent_id(agent_id, simulation.agents)
        agent = simulation.agents[agent_id]
        agent.unavailable_until = unavailable_until
        # Preserve any previously-set unavailable_from unless the caller
        # explicitly provides one.
        if unavailable_from is not None:
            agent.unavailable_from = unavailable_from
        if unavailable_reason is not None:
            agent.unavailable_reason = unavailable_reason
        agent.notes.append(note)

    def set_route_state(self, simulation: Any, route_id: str, availability: bool | None = None, reliability: float | None = None, travel_time_multiplier: float | None = None) -> None:
        updates: dict[str, Any] = {}
        if availability is not None:
            updates["route_availability"] = availability
        if reliability is not None:
            updates["route_reliability"] = reliability
            updates["disruption_severity"] = 1.0 - reliability
        if travel_time_multiplier is not None:
            updates["travel_time_multiplier"] = travel_time_multiplier
        simulation.world.update_route(route_id, **updates)
        simulation.sync_route_node(route_id)

    def set_facility_state(self, simulation: Any, facility_id: str, availability: bool | None = None, contention: float | None = None) -> None:
        updates: dict[str, Any] = {}
        if availability is not None:
            updates["facility_availability"] = availability
        if contention is not None:
            updates["resource_contention"] = contention
        simulation.world.update_facility(facility_id, **updates)
        simulation.sync_facility_node(facility_id)
