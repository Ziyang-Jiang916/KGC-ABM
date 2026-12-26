from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kgc_abm.environment.communication import CommunicationManager
from kgc_abm.environment.temporal import event_temporal_status, is_event_active, normalize_event_temporal_fields
from kgc_abm.environment.world import EnvironmentModel
from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.model.enums import ClaimStatus, EventSeverity
from kgc_abm.model.records import EventState
from kgc_abm.utils import short_id


@dataclass
class ScheduledMessageSpec:
    at: str
    actor_id: str
    channel_id: str | None
    message_type: str
    source_type: str
    text: str
    claim: dict[str, Any] | None = None
    recipient_ids: list[str] = field(default_factory=list)
    emitted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "at": self.at,
            "actor_id": self.actor_id,
            "channel_id": self.channel_id,
            "message_type": self.message_type,
            "source_type": self.source_type,
            "text": self.text,
            "claim": self.claim,
            "recipient_ids": list(self.recipient_ids),
            "emitted": self.emitted,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ScheduledMessageSpec":
        return cls(**payload)


@dataclass
class ScheduledEvent:
    state: EventState
    route_updates: list[dict[str, Any]] = field(default_factory=list)
    facility_updates: list[dict[str, Any]] = field(default_factory=list)
    agent_updates: list[dict[str, Any]] = field(default_factory=list)
    messages: list[ScheduledMessageSpec] = field(default_factory=list)
    activated: bool = False
    completed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.to_dict(),
            "route_updates": self.route_updates,
            "facility_updates": self.facility_updates,
            "agent_updates": self.agent_updates,
            "messages": [m.to_dict() for m in self.messages],
            "activated": self.activated,
            "completed": self.completed,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ScheduledEvent":
        return cls(
            state=EventState.from_dict(payload["state"]),
            route_updates=list(payload.get("route_updates", [])),
            facility_updates=list(payload.get("facility_updates", [])),
            agent_updates=list(payload.get("agent_updates", [])),
            messages=[ScheduledMessageSpec.from_dict(item) for item in payload.get("messages", [])],
            activated=bool(payload.get("activated", False)),
            completed=bool(payload.get("completed", False)),
        )


class EventManager:
    def __init__(self, graph: PropertyGraph, communication: CommunicationManager) -> None:
        self.graph = graph
        self.communication = communication
        self.events: dict[str, ScheduledEvent] = {}

    @classmethod
    def from_scenario(cls, scenario: dict[str, Any], world: EnvironmentModel, graph: PropertyGraph, communication: CommunicationManager) -> "EventManager":
        manager = cls(graph=graph, communication=communication)
        for raw_event in scenario.get("events", []):
            start_iso = world.resolve_absolute_time(int(raw_event["day_index"]), raw_event["start_time"])
            end_iso = world.resolve_absolute_time(int(raw_event["day_index"]), raw_event["end_time"]) if raw_event.get("end_time") else None
            event_state = EventState(
                event_id=raw_event["id"],
                name=raw_event["name"],
                event_type=raw_event["event_type"],
                severity=EventSeverity(raw_event.get("severity", "low")),
                description=raw_event.get("description", raw_event["name"]),
                starts_at=start_iso,
                ends_at=end_iso,
                route_ids=list(raw_event.get("route_ids", [])),
                place_ids=list(raw_event.get("place_ids", [])),
                resource_ids=list(raw_event.get("resource_ids", [])),
                source_agent_id=raw_event.get("source_agent_id"),
                source_type=raw_event.get("source_type", "system"),
            )
            messages: list[ScheduledMessageSpec] = []
            for raw_msg in raw_event.get("public_messages", []) + raw_event.get("private_messages", []):
                at_iso = world.resolve_absolute_time(int(raw_event["day_index"]), raw_msg["at"])
                messages.append(
                    ScheduledMessageSpec(
                        at=at_iso,
                        actor_id=raw_msg["actor_id"],
                        channel_id=raw_msg.get("channel_id"),
                        message_type=raw_msg.get("message_type", "public_post"),
                        source_type=raw_msg.get("source_type", raw_event.get("source_type", "community")),
                        text=raw_msg["text"],
                        claim=raw_msg.get("claim"),
                        recipient_ids=list(raw_msg.get("recipient_ids", [])),
                    )
                )
            agent_updates = []
            for raw_update in raw_event.get("impacts", {}).get("agent_updates", []):
                resolved = dict(raw_update)
                if resolved.get("unavailable_until") and isinstance(resolved["unavailable_until"], str) and len(resolved["unavailable_until"]) <= 5:
                    resolved["unavailable_until"] = world.resolve_absolute_time(int(raw_event["day_index"]), resolved["unavailable_until"])
                agent_updates.append(resolved)
            manager.events[event_state.event_id] = ScheduledEvent(
                state=event_state,
                route_updates=list(raw_event.get("impacts", {}).get("route_updates", [])),
                facility_updates=list(raw_event.get("impacts", {}).get("facility_updates", [])),
                agent_updates=agent_updates,
                messages=messages,
            )
        return manager

    def poll(self, simulation: Any) -> list[str]:
        now_iso = simulation.world.current_time_iso()
        triggered: list[str] = []
        for scheduled in self.events.values():
            if not scheduled.activated and now_iso >= scheduled.state.starts_at:
                scheduled.activated = True
                scheduled.state.active = is_event_active(scheduled.state, now_iso)
                self._activate_event(simulation, scheduled)
                triggered.append(scheduled.state.event_id)
            if scheduled.activated:
                for message in scheduled.messages:
                    if not message.emitted and now_iso >= message.at:
                        self._emit_message(simulation, scheduled, message)
                        message.emitted = True
            if scheduled.activated and not scheduled.completed and scheduled.state.ends_at and now_iso >= scheduled.state.ends_at:
                scheduled.state.active = False
                scheduled.completed = True
                self._expire_event(simulation, scheduled)
        return triggered

    def _activate_event(self, simulation: Any, scheduled: ScheduledEvent) -> None:
        event = scheduled.state
        temporal_fields = normalize_event_temporal_fields(event)
        currently_active = is_event_active(event, simulation.world.current_time_iso())
        self.graph.add_node(
            node_id=event.event_id,
            labels=["Event"],
            properties={
                "name": event.name,
                "event_type": event.event_type,
                "severity": event.severity.value,
                "description": event.description,
                "starts_at": event.starts_at,
                "ends_at": event.ends_at,
                "valid_from": temporal_fields.get("valid_from") or event.starts_at,
                "valid_until": temporal_fields.get("valid_until") or (event.ends_at or ""),
                "active": currently_active,
                "status": "active" if currently_active else event_temporal_status(event, simulation.world.current_time_iso()),
                "temporal_status": "active" if currently_active else event_temporal_status(event, simulation.world.current_time_iso()),
                "source_type": event.source_type,
                "created_at": event.starts_at,
                "retrieval_tier": "active_event" if currently_active else "expired_event",
                "default_traversable": bool(currently_active),
            },
        )
        affected_route_ids = list(dict.fromkeys([*event.route_ids, *[update.get("route_id") for update in scheduled.route_updates if update.get("route_id")]]))
        for route_id in affected_route_ids:
            self.graph.add_edge(event.event_id, route_id, "AFFECTS", {"scope": "world"})
        for place_id in event.place_ids:
            self.graph.add_edge(event.event_id, place_id, "AFFECTS", {"scope": "world"})
        for update in scheduled.route_updates:
            route_id = update["route_id"]
            simulation.world.register_route_event_effect(
                event_id=event.event_id,
                route_id=route_id,
                valid_from=event.starts_at,
                valid_until=event.ends_at,
                updates={k: v for k, v in update.items() if k != "route_id"},
                event_name=event.name,
                event_type=event.event_type,
                severity=event.severity.value,
                description=event.description,
                source_type=event.source_type,
            )
            simulation.sync_route_node(route_id)
        for update in scheduled.facility_updates:
            facility_id = update["facility_id"]
            simulation.world.update_facility(facility_id, **{k: v for k, v in update.items() if k != "facility_id"})
            simulation.sync_facility_node(facility_id)
        for update in scheduled.agent_updates:
            agent = simulation.agents[update["agent_id"]]
            agent.unavailable_until = update.get("unavailable_until")
            # v5.2: propagate unavailable_from / unavailable_reason if present
            # so the time-window unavailability semantics work via compound
            # interventions as well.
            if update.get("unavailable_from") is not None:
                agent.unavailable_from = update.get("unavailable_from")
            if update.get("unavailable_reason") is not None:
                agent.unavailable_reason = update.get("unavailable_reason")
            if update.get("note"):
                agent.notes.append(update["note"])
        self._materialize_event_epistemics(simulation, scheduled, affected_route_ids)

    def _agent_task_uses_route(self, simulation: Any, agent_id: str, route_id: str) -> bool:
        agent = simulation.agents.get(agent_id)
        if not agent:
            return False
        for task in agent.daily_tasks:
            if task.status not in {"pending", "in_progress", "coordination_pending"}:
                continue
            try:
                candidates = simulation.world.route_candidates(agent.current_place, task.destination_place, max_candidates=4)
            except Exception:
                candidates = []
            if any(route_id in candidate.get("route_ids", []) for candidate in candidates):
                return True
            if route_id in (task.selected_route_ids or []):
                return True
        return False

    def _materialize_event_epistemics(self, simulation: Any, scheduled: ScheduledEvent, affected_route_ids: list[str]) -> None:
        event = scheduled.state
        affected_agent_ids = list(dict.fromkeys([update.get("agent_id") for update in scheduled.agent_updates if update.get("agent_id")]))
        if not affected_route_ids and not affected_agent_ids:
            return
        source_type = "official" if event.source_type in {"official", "system", "developer"} else event.source_type
        info_id = f"info_{event.event_id}_{source_type}"
        self.graph.add_node(
            node_id=info_id,
            labels=["InformationItem"],
            properties={
                "name": f"Information about {event.name}",
                "information_id": info_id,
                "source_type": source_type,
                "source_event_id": event.event_id,
                "text": event.description,
                "summary": event.description,
                "created_at": simulation.world.current_time_iso(),
                "valid_from": event.starts_at,
                "valid_until": event.ends_at or "",
                "temporal_status": "active" if is_event_active(event, simulation.world.current_time_iso()) else event_temporal_status(event, simulation.world.current_time_iso()),
                "confidence": 0.9 if source_type == "official" else 0.75,
                "source_reliability": 0.9 if source_type == "official" else 0.75,
            },
        )
        self.graph.merge_edge(info_id, event.event_id, "REFERS_TO_EVENT", properties={"scope": "world"})
        created_claim_ids: list[str] = []
        official_channels = {"channel_official", "channel_school", "channel_town_square"}
        route_set = set(affected_route_ids)
        for route_id in affected_route_ids:
            state = simulation.world.route_states.get(route_id)
            route_def = simulation.world.route_defs.get(route_id, {})
            if not state:
                continue
            claim_id = f"claim_{event.event_id}_{route_id}_disrupted"
            start_time = event.starts_at[-8:-3] if event.starts_at else ""
            end_time = event.ends_at[-8:-3] if event.ends_at else ""
            proposition = f"{route_id} is disrupted from {start_time} to {end_time}" if end_time else f"{route_id} is disrupted from {start_time}"
            simulation.graph_revision.upsert_claim(
                claim_id=claim_id,
                proposition=proposition,
                status=ClaimStatus.SUPPORTED.value,
                confidence=0.9,
                related_event=event.event_id,
                related_route=route_id,
                source_type=source_type,
                source_id=info_id,
                source_reliability=0.9,
                created_at=simulation.world.current_time_iso(),
                valid_until=event.ends_at,
            )
            claim_node = self.graph.nodes.get(claim_id)
            if claim_node:
                claim_node.properties.update({
                    "updated_at": simulation.world.current_time_iso(),
                    "claim_type": "route_disruption",
                    "related_route_id": route_id,
                    "related_event_id": event.event_id,
                    "valid_from": event.starts_at,
                    "valid_until": event.ends_at or "",
                    "temporal_status": "active" if is_event_active(event, simulation.world.current_time_iso()) else event_temporal_status(event, simulation.world.current_time_iso()),
                })
            created_claim_ids.append(claim_id)
            self.graph.merge_edge(info_id, claim_id, "ASSERTS", properties={"scope": "world"})
            self.graph.merge_edge(info_id, claim_id, "CONTAINS_CLAIM", properties={"scope": "world"})
            self.graph.merge_edge(claim_id, event.event_id, "REFERS_TO_EVENT", properties={"scope": "world"})
            self.graph.merge_edge(claim_id, route_id, "REFERS_TO_ROUTE", properties={"scope": "world"})
            self.graph.merge_edge(info_id, route_id, "REFERS_TO_ROUTE", properties={"scope": "world"})
            resolved_route_state = simulation.world.resolve_route_state(route_id, simulation.world.current_time_iso()) if hasattr(simulation.world, "resolve_route_state") else {}
            belief_id = f"route_belief_{event.event_id}_{route_id}"
            self.graph.add_node(
                node_id=belief_id,
                labels=["RouteReliabilityBelief"],
                properties={
                    "name": f"Reliability belief for {route_id}",
                    "route_id": route_id,
                    "route_name": route_def.get("name", route_id),
                    "event_id": event.event_id,
                    "claim_id": claim_id,
                    "reliability": resolved_route_state.get("effective_reliability", state.route_reliability),
                    "route_reliability": resolved_route_state.get("effective_reliability", state.route_reliability),
                    "baseline_reliability": resolved_route_state.get("baseline_reliability", ""),
                    "effective_reliability": resolved_route_state.get("effective_reliability", state.route_reliability),
                    "travel_time_multiplier": resolved_route_state.get("travel_time_multiplier", state.travel_time_multiplier),
                    "severity": event.severity.value,
                    "confidence": 0.9,
                    "valid_from": event.starts_at,
                    "valid_until": event.ends_at or "",
                    "temporal_status": "active" if is_event_active(event, simulation.world.current_time_iso()) else event_temporal_status(event, simulation.world.current_time_iso()),
                    "retrieval_tier": "active_event" if is_event_active(event, simulation.world.current_time_iso()) else "expired_event",
                    "created_at": simulation.world.current_time_iso(),
                },
            )
            self.graph.merge_edge(belief_id, route_id, "REFERS_TO_ROUTE", properties={"scope": "world"})
            self.graph.merge_edge(belief_id, event.event_id, "REFERS_TO_EVENT", properties={"scope": "world"})
            self.graph.merge_edge(claim_id, belief_id, "AFFECTS_BELIEF", properties={"scope": "world"})
            self.graph.merge_edge(event.event_id, belief_id, "AFFECTS_BELIEF", properties={"scope": "world"})
            for agent_id, agent in simulation.agents.items():
                if official_channels.intersection(set(agent.subscribed_channels or [])):
                    simulation.overlay.aware_of(agent_id, info_id, confidence=0.85, observed_at=simulation.world.current_time_iso())
                if self._agent_task_uses_route(simulation, agent_id, route_id):
                    simulation.overlay.believes(agent_id, claim_id, confidence=0.9, last_updated_at=simulation.world.current_time_iso())
                    if claim_id not in agent.known_claim_ids:
                        agent.known_claim_ids.append(claim_id)
                    if info_id not in agent.inbox_message_ids:
                        agent.inbox_message_ids.append(info_id)
        # Backups/caregivers with related pickup responsibility get potential-relevance awareness.
        for resp in simulation.scenario_runtime.responsibilities.values():
            for backup_id in list(resp.backup_agent_ids or []):
                if backup_id not in simulation.agents:
                    continue
                for route_id in route_set:
                    claim_id = f"claim_{event.event_id}_{route_id}_disrupted"
                    if claim_id in self.graph.nodes:
                        simulation.overlay.aware_of(backup_id, claim_id, confidence=0.65, observed_at=simulation.world.current_time_iso())
                        if claim_id not in simulation.agents[backup_id].known_claim_ids:
                            simulation.agents[backup_id].known_claim_ids.append(claim_id)

        for update in scheduled.agent_updates:
            agent_id = update.get("agent_id")
            if not agent_id or agent_id not in simulation.agents:
                continue
            self.graph.merge_edge(event.event_id, agent_id, "AFFECTS", properties={"scope": "availability"})
            unavailable_until = update.get("unavailable_until") or event.ends_at or ""
            start_time = event.starts_at[-8:-3] if event.starts_at else ""
            end_time = unavailable_until[-8:-3] if unavailable_until else (event.ends_at[-8:-3] if event.ends_at else "")
            claim_id = f"claim_{event.event_id}_{agent_id}_unavailable"
            note = update.get("note") or event.description
            proposition = f"{agent_id} is unavailable from {start_time} to {end_time}: {note}"
            simulation.graph_revision.upsert_claim(
                claim_id=claim_id,
                proposition=proposition,
                status=ClaimStatus.SUPPORTED.value,
                confidence=0.9,
                related_event=event.event_id,
                related_route=None,
                source_type=source_type,
                source_id=info_id,
                source_reliability=0.9,
                created_at=simulation.world.current_time_iso(),
                valid_until=unavailable_until or event.ends_at,
            )
            claim_node = self.graph.nodes.get(claim_id)
            if claim_node:
                claim_node.properties.update({
                    "updated_at": simulation.world.current_time_iso(),
                    "claim_type": "agent_unavailability",
                    "related_agent": agent_id,
                    "related_agent_id": agent_id,
                    "unavailable_from": event.starts_at,
                    "unavailable_until": unavailable_until,
                    "valid_from": event.starts_at,
                    "valid_until": unavailable_until or event.ends_at or "",
                    "temporal_status": "active" if is_event_active(event, simulation.world.current_time_iso()) else event_temporal_status(event, simulation.world.current_time_iso()),
                    "note": note,
                })
            created_claim_ids.append(claim_id)
            self.graph.merge_edge(info_id, claim_id, "ASSERTS", properties={"scope": "world"})
            self.graph.merge_edge(info_id, claim_id, "CONTAINS_CLAIM", properties={"scope": "world"})
            self.graph.merge_edge(claim_id, event.event_id, "REFERS_TO_EVENT", properties={"scope": "world"})
            self.graph.merge_edge(claim_id, agent_id, "REFERS_TO_AGENT", properties={"scope": "availability"})
            belief_id = f"availability_belief_{event.event_id}_{agent_id}"
            self.graph.add_node(
                node_id=belief_id,
                labels=["AgentAvailabilityBelief"],
                properties={
                    "name": f"Availability belief for {agent_id}",
                    "agent_id": agent_id,
                    "event_id": event.event_id,
                    "claim_id": claim_id,
                    "available": False,
                    "unavailable_from": event.starts_at,
                    "unavailable_until": unavailable_until,
                    "valid_from": event.starts_at,
                    "valid_until": unavailable_until or event.ends_at or "",
                    "temporal_status": "active" if is_event_active(event, simulation.world.current_time_iso()) else event_temporal_status(event, simulation.world.current_time_iso()),
                    "severity": event.severity.value,
                    "confidence": 0.9,
                    "created_at": simulation.world.current_time_iso(),
                },
            )
            self.graph.merge_edge(belief_id, agent_id, "REFERS_TO_AGENT", properties={"scope": "availability"})
            self.graph.merge_edge(belief_id, event.event_id, "REFERS_TO_EVENT", properties={"scope": "world"})
            self.graph.merge_edge(claim_id, belief_id, "AFFECTS_BELIEF", properties={"scope": "availability"})
            self.graph.merge_edge(event.event_id, belief_id, "AFFECTS_BELIEF", properties={"scope": "availability"})
            target_agent = simulation.agents[agent_id]
            simulation.overlay.believes(agent_id, claim_id, confidence=0.9, last_updated_at=simulation.world.current_time_iso())
            if claim_id not in target_agent.known_claim_ids:
                target_agent.known_claim_ids.append(claim_id)
            for other_id, other in simulation.agents.items():
                if other_id == agent_id:
                    continue
                # Household members and backup candidates for overlapping tasks are aware of availability claims.
                aware = other.household_id == target_agent.household_id
                for task in target_agent.daily_tasks:
                    if task.status not in {"pending", "in_progress", "coordination_pending"}:
                        continue
                    if hasattr(simulation, "event_overlaps_task_decision_window") and not simulation.event_overlaps_task_decision_window(event.event_id, task, simulation.world.current_dt, int(getattr(task, "estimated_travel_minutes", 0) or 0)):
                        continue
                    backups = [b.get("agent_id") for b in simulation.available_backups_for_task(task)[:5]] if hasattr(simulation, "available_backups_for_task") else []
                    if other_id in backups:
                        aware = True
                        self.graph.merge_edge(event.event_id, task.task_id, "AFFECTS", properties={"scope": "availability"})
                if aware:
                    simulation.overlay.aware_of(other_id, claim_id, confidence=0.75, observed_at=simulation.world.current_time_iso())
                    if claim_id not in other.known_claim_ids:
                        other.known_claim_ids.append(claim_id)
        if created_claim_ids and hasattr(simulation, "record_graph_delta"):
            simulation.record_graph_delta(
                delta_type="epistemic_materialization",
                related_event_id=event.event_id,
                related_claim_id=created_claim_ids[0],
                created_node_ids=[info_id, *created_claim_ids],
                created_edge_ids=[],
            )

    def _emit_message(self, simulation: Any, scheduled: ScheduledEvent, message: ScheduledMessageSpec) -> None:
        claim_id: str | None = None
        if message.claim:
            claim_payload = dict(message.claim)
            claim_id = claim_payload["claim_id"]
            simulation.graph_revision.upsert_claim(
                claim_id=claim_id,
                proposition=claim_payload["proposition"],
                status=claim_payload.get("status", "tentative"),
                confidence=float(claim_payload.get("confidence", 0.5)),
                related_event=scheduled.state.event_id,
                related_route=claim_payload.get("related_route"),
                source_type=message.source_type,
                created_at=message.at,
                source_id=message.actor_id,
                source_reliability=0.9 if message.source_type == "official" else 0.6,
            )
            self.graph.merge_edge(message.actor_id, claim_id, "ASSERTS", properties={"scope": "world", "created_at": message.at})
            if claim_payload.get("corrects"):
                self.graph.add_edge(claim_id, claim_payload["corrects"], "CORRECTS", {"scope": "world", "created_at": message.at})
                if getattr(simulation.config.experiment_mode, "enable_claim_correction", True):
                    simulation.graph_revision.supersede_claim(claim_payload["corrects"], claim_id, message.at)
                    if hasattr(simulation, "record_claim_correction"):
                        simulation.record_claim_correction(correcting_claim_id=claim_id, corrected_claim_id=claim_payload["corrects"], source_type=message.source_type, source_id=message.actor_id)
            if claim_payload.get("supports"):
                for support_target in claim_payload["supports"]:
                    self.graph.add_edge(claim_id, support_target, "SUPPORTS", {"scope": "world", "created_at": message.at})
            if claim_payload.get("contradicts"):
                for contradicted in claim_payload["contradicts"]:
                    self.graph.add_edge(claim_id, contradicted, "CONTRADICTS", {"scope": "world", "created_at": message.at})
        if message.message_type.lower() == "public_post":
            message_id = self.communication.create_public_post(
                sender_id=message.actor_id,
                channel_id=message.channel_id or "channel_town_square",
                text=message.text,
                created_at=message.at,
                source_type=message.source_type,
                claim_id=claim_id,
                event_id=scheduled.state.event_id,
            )
            recipients = [agent_id for agent_id, agent in simulation.agents.items() if (message.channel_id or "channel_town_square") in agent.subscribed_channels]
            self.communication.deliver_message(message_id, recipients)
        else:
            for recipient_id in message.recipient_ids:
                message_id = self.communication.create_direct_message(
                    sender_id=message.actor_id,
                    recipient_id=recipient_id,
                    text=message.text,
                    created_at=message.at,
                    claim_id=claim_id,
                    source_type=message.source_type,
                )
                self.communication.deliver_message(message_id, [recipient_id])
        if claim_id:
            for agent_id, agent in simulation.agents.items():
                if claim_id in agent.known_claim_ids:
                    continue
                if message.channel_id and message.channel_id not in agent.subscribed_channels:
                    continue
                agent.known_claim_ids.append(claim_id)

    def _expire_event(self, simulation: Any, scheduled: ScheduledEvent) -> None:
        event = scheduled.state
        now_iso = simulation.world.current_time_iso()
        event_node = self.graph.nodes.get(event.event_id)
        if event_node is not None:
            event_node.properties.update({
                "active": False,
                "status": "expired",
                "temporal_status": "expired",
                "retrieval_tier": "expired_event",
                "default_traversable": False,
            })
        for node in self.graph.nodes.values():
            props = node.properties
            related_event = props.get("related_event") or props.get("related_event_id") or props.get("event_id") or props.get("source_event_id")
            if related_event != event.event_id:
                continue
            props.setdefault("valid_from", event.starts_at)
            props.setdefault("valid_until", event.ends_at or "")
            props["temporal_status"] = "expired"
            if "KnowledgeClaim" in node.labels:
                props["retrieval_tier"] = "expired_claim"
                props["default_traversable"] = False
            elif "RouteReliabilityBelief" in node.labels or "AgentAvailabilityBelief" in node.labels:
                props["retrieval_tier"] = "expired_event"
                props["default_traversable"] = False
            elif "InformationItem" in node.labels:
                props["retrieval_tier"] = "historical_evidence"
                props["default_traversable"] = False
            props["updated_at"] = now_iso
        for update in scheduled.route_updates:
            route_id = update.get("route_id")
            if route_id:
                simulation.sync_route_node(str(route_id))

    def to_dict(self) -> dict[str, Any]:
        return {"events": {k: v.to_dict() for k, v in self.events.items()}}

    @classmethod
    def from_dict(cls, payload: dict[str, Any], graph: PropertyGraph, communication: CommunicationManager) -> "EventManager":
        manager = cls(graph=graph, communication=communication)
        manager.events = {key: ScheduledEvent.from_dict(value) for key, value in payload.get("events", {}).items()}
        return manager
