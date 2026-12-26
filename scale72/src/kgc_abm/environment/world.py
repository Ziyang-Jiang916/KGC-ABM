from __future__ import annotations

import heapq
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any

from kgc_abm.environment.temporal import event_temporal_status, is_event_active
from kgc_abm.utils import clamp, dt_to_iso, format_clock_minutes, normalize_clock_time, parse_clock_minutes, parse_dt, time_between


@dataclass
class RouteRuntimeState:
    route_id: str
    source_place: str
    target_place: str
    base_travel_minutes: int
    route_availability: bool = True
    route_reliability: float = 1.0
    disruption_severity: float = 0.0
    travel_time_multiplier: float = 1.0

    def weight(self) -> float:
        if not self.route_availability:
            return float("inf")
        effective = self.base_travel_minutes * max(1.0, self.travel_time_multiplier)
        reliability_penalty = 1.0 + max(0.0, 1.0 - self.route_reliability)
        return effective * reliability_penalty

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route_id,
            "source_place": self.source_place,
            "target_place": self.target_place,
            "base_travel_minutes": self.base_travel_minutes,
            "route_availability": self.route_availability,
            "route_reliability": self.route_reliability,
            "disruption_severity": self.disruption_severity,
            "travel_time_multiplier": self.travel_time_multiplier,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RouteRuntimeState":
        return cls(**payload)


@dataclass
class FacilityRuntimeState:
    facility_id: str
    place_id: str = ""
    facility_type: str = ""
    services: list[str] = field(default_factory=list)
    facility_availability: bool = True
    resource_contention: float = 0.0
    open_hour: int = 0
    close_hour: int = 24
    open_time: str = ""
    close_time: str = ""
    open_minutes: int = 0
    close_minutes: int = 1440
    student_arrival_deadline: str = ""
    staff_arrival_deadline: str = ""
    staff_shift_end: str = ""
    staff_latest_departure: str = ""
    pickup_start: str = ""
    pickup_deadline: str = ""

    def __post_init__(self) -> None:
        self.normalize_schedule_fields()

    def normalize_schedule_fields(self) -> None:
        self.open_time = normalize_clock_time(self.open_time, hour_fallback=self.open_hour, default="00:00")
        self.close_time = normalize_clock_time(self.close_time, hour_fallback=self.close_hour, default="24:00")
        self.open_minutes = parse_clock_minutes(self.open_time)
        self.close_minutes = parse_clock_minutes(self.close_time)
        self.open_hour = self.open_minutes // 60
        self.close_hour = 24 if self.close_minutes == 1440 else self.close_minutes // 60
        for attr in ("student_arrival_deadline", "staff_arrival_deadline", "staff_shift_end", "staff_latest_departure", "pickup_start", "pickup_deadline"):
            value = getattr(self, attr, "")
            if value not in (None, ""):
                setattr(self, attr, normalize_clock_time(value))

    def is_open(self, when: datetime) -> bool:
        minute = when.hour * 60 + when.minute
        return self.facility_availability and self.open_minutes <= minute <= self.close_minutes

    def to_dict(self) -> dict[str, Any]:
        return {
            "facility_id": self.facility_id,
            "place_id": self.place_id,
            "facility_type": self.facility_type,
            "services": list(self.services),
            "facility_availability": self.facility_availability,
            "resource_contention": self.resource_contention,
            "open_hour": self.open_hour,
            "close_hour": self.close_hour,
            "open_time": self.open_time,
            "close_time": self.close_time,
            "open_minutes": self.open_minutes,
            "close_minutes": self.close_minutes,
            "student_arrival_deadline": self.student_arrival_deadline,
            "staff_arrival_deadline": self.staff_arrival_deadline,
            "staff_shift_end": self.staff_shift_end,
            "staff_latest_departure": self.staff_latest_departure,
            "pickup_start": self.pickup_start,
            "pickup_deadline": self.pickup_deadline,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FacilityRuntimeState":
        return cls(**payload)


@dataclass
class EnvironmentModel:
    start_datetime: str
    tick_minutes: int
    end_hour: int
    end_time: str | None = None
    current_dt: datetime = field(init=False)
    current_round: int = 0
    current_day_index: int = 1
    route_states: dict[str, RouteRuntimeState] = field(default_factory=dict)
    baseline_route_states: dict[str, RouteRuntimeState] = field(default_factory=dict)
    route_event_effects: list[dict[str, Any]] = field(default_factory=list)
    facility_states: dict[str, FacilityRuntimeState] = field(default_factory=dict)
    route_defs: dict[str, dict[str, Any]] = field(default_factory=dict)
    place_defs: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.current_dt = parse_dt(self.start_datetime)

    @classmethod
    def from_scenario(cls, scenario: dict[str, Any], start_datetime: str, tick_minutes: int, end_hour: int, end_time: str | None = None) -> "EnvironmentModel":
        model = cls(start_datetime=start_datetime, tick_minutes=tick_minutes, end_hour=end_hour, end_time=end_time)
        model.place_defs = {item["id"]: dict(item) for item in scenario.get("places", [])}
        for route in scenario.get("routes", []):
            model.route_defs[route["id"]] = dict(route)
            route_state = RouteRuntimeState(
                route_id=route["id"],
                source_place=route["source_place"],
                target_place=route["target_place"],
                base_travel_minutes=int(route["base_travel_minutes"]),
                route_availability=bool(route.get("route_availability", True)),
                route_reliability=float(route.get("route_reliability", 1.0)),
                disruption_severity=float(route.get("disruption_severity", 0.0)),
                travel_time_multiplier=float(route.get("travel_time_multiplier", 1.0)),
            )
            model.route_states[route["id"]] = route_state
            model.baseline_route_states[route["id"]] = replace(route_state)
        schedules = dict(scenario.get("facility_schedules", {}) or {})
        for facility in scenario.get("facilities", []):
            schedule = dict(schedules.get(facility["id"], {}) or {})
            merged = {**facility, **schedule}
            model.facility_states[facility["id"]] = FacilityRuntimeState(
                facility_id=facility["id"],
                place_id=str(merged.get("place_id", "")),
                facility_type=str(merged.get("facility_type", "")),
                services=list(merged.get("services", []) or []),
                facility_availability=bool(merged.get("facility_availability", True)),
                resource_contention=float(merged.get("resource_contention", 0.0)),
                open_hour=int(merged.get("open_hour", 0)),
                close_hour=int(merged.get("close_hour", 24)),
                open_time=str(merged.get("open_time", "") or ""),
                close_time=str(merged.get("close_time", "") or ""),
                student_arrival_deadline=str(merged.get("student_arrival_deadline", "") or ""),
                staff_arrival_deadline=str(merged.get("staff_arrival_deadline", "") or ""),
                staff_shift_end=str(merged.get("staff_shift_end", "") or ""),
                staff_latest_departure=str(merged.get("staff_latest_departure", "") or ""),
                pickup_start=str(merged.get("pickup_start", "") or ""),
                pickup_deadline=str(merged.get("pickup_deadline", "") or ""),
            )
        return model

    def advance(self) -> None:
        self.current_dt += timedelta(minutes=self.tick_minutes)
        self.current_round += 1

    def current_time_iso(self) -> str:
        return dt_to_iso(self.current_dt)

    def minutes_until(self, iso_time: str) -> int:
        delta = parse_dt(iso_time) - self.current_dt
        return int(delta.total_seconds() // 60)

    def resolve_absolute_time(self, day_index: int, hhmm: str) -> str:
        base = parse_dt(self.start_datetime)
        target_date = base.date() + timedelta(days=day_index - 1)
        minutes = parse_clock_minutes(hhmm)
        return dt_to_iso(datetime.combine(target_date, datetime.min.time()) + timedelta(minutes=minutes))

    def is_within(self, when_iso: str, start_iso: str, end_iso: str | None) -> bool:
        if end_iso is None:
            return parse_dt(when_iso) >= parse_dt(start_iso)
        return time_between(when_iso, start_iso, end_iso)

    def update_route(self, route_id: str, **updates: Any) -> None:
        """Persistently update a route baseline state.

        Time-scoped route disruptions should be registered with
        ``register_route_event_effect`` instead.  This method remains the
        persistent/manual route-state mutation path used by legacy developer
        interventions.
        """
        state = self.route_states[route_id]
        baseline = self.baseline_route_states.setdefault(route_id, replace(state))
        for key, value in updates.items():
            if hasattr(state, key):
                setattr(state, key, value)
            if hasattr(baseline, key):
                setattr(baseline, key, value)

    def register_route_event_effect(
        self,
        *,
        event_id: str,
        route_id: str,
        valid_from: str,
        valid_until: str | None,
        updates: dict[str, Any],
        event_name: str = "",
        event_type: str = "route_disruption",
        severity: str = "",
        description: str = "",
        source_type: str = "",
        priority: float | None = None,
    ) -> None:
        if route_id not in self.route_states:
            return
        baseline = self.baseline_route_states.setdefault(route_id, replace(self.route_states[route_id]))
        reliability = float(updates.get("route_reliability", baseline.route_reliability))
        travel_time_multiplier = float(updates.get("travel_time_multiplier", baseline.travel_time_multiplier))
        disruption_severity = float(updates.get("disruption_severity", max(0.0, 1.0 - reliability)))
        effect = {
            "event_id": event_id,
            "route_id": route_id,
            "valid_from": valid_from,
            "valid_until": valid_until or "",
            "starts_at": valid_from,
            "ends_at": valid_until or "",
            "route_availability": bool(updates.get("route_availability", baseline.route_availability)),
            "route_reliability": reliability,
            "travel_time_multiplier": travel_time_multiplier,
            "disruption_severity": disruption_severity,
            "event_name": event_name,
            "event_type": event_type,
            "severity": severity,
            "description": description,
            "source_type": source_type,
            "priority": float(priority if priority is not None else disruption_severity),
        }
        self.route_event_effects = [
            item for item in self.route_event_effects
            if not (str(item.get("event_id")) == str(event_id) and str(item.get("route_id")) == str(route_id))
        ]
        self.route_event_effects.append(effect)

    def active_route_event_effects(self, route_id: str, current_time: datetime | str | None = None) -> list[dict[str, Any]]:
        now = current_time or self.current_dt
        return [
            dict(effect)
            for effect in self.route_event_effects
            if str(effect.get("route_id")) == str(route_id) and is_event_active(effect, now)
        ]

    def historical_route_event_effects(self, route_id: str, current_time: datetime | str | None = None) -> list[dict[str, Any]]:
        now = current_time or self.current_dt
        return [
            dict(effect)
            for effect in self.route_event_effects
            if str(effect.get("route_id")) == str(route_id) and event_temporal_status(effect, now) == "expired"
        ]

    def resolve_route_state(self, route_id: str, current_time: datetime | str | None = None) -> dict[str, Any]:
        """Resolve current route state from baseline plus active time-scoped events.

        This is the single source of truth for route disruption effects used by
        pathfinding, candidate generation and trace/audit serialization. Expired
        event effects remain available as historical evidence but do not affect
        the returned effective reliability or travel time.
        """
        baseline = self.baseline_route_states.get(route_id) or self.route_states[route_id]
        now = current_time or self.current_dt
        active_effects = self.active_route_event_effects(route_id, now)
        historical_effects = self.historical_route_event_effects(route_id, now)
        baseline_travel = int(baseline.base_travel_minutes)
        if not active_effects:
            return {
                "route_id": route_id,
                "source_place": baseline.source_place,
                "target_place": baseline.target_place,
                "route_availability": baseline.route_availability,
                "baseline_reliability": float(baseline.route_reliability),
                "effective_reliability": float(baseline.route_reliability),
                "baseline_travel_minutes": baseline_travel,
                "effective_travel_time": baseline_travel,
                "travel_time_multiplier": float(baseline.travel_time_multiplier),
                "disruption_severity": 0.0,
                "temporal_status": "baseline",
                "active_event_ids": [],
                "historical_event_ids": [str(e.get("event_id")) for e in historical_effects],
                "valid_from": "",
                "valid_until": "",
                "reason": "baseline route state",
            }
        active_effects.sort(key=lambda e: (float(e.get("priority", 0.0) or 0.0), str(e.get("valid_from") or "")), reverse=True)
        effect = active_effects[0]
        multiplier = float(effect.get("travel_time_multiplier", baseline.travel_time_multiplier) or 1.0)
        reliability = float(effect.get("route_reliability", baseline.route_reliability) or baseline.route_reliability)
        severity = float(effect.get("disruption_severity", max(0.0, 1.0 - reliability)) or 0.0)
        status = "disrupted" if (severity > 0 or multiplier > 1.0 or reliability < float(baseline.route_reliability)) else "active"
        return {
            "route_id": route_id,
            "source_place": baseline.source_place,
            "target_place": baseline.target_place,
            "route_availability": bool(effect.get("route_availability", baseline.route_availability)),
            "baseline_reliability": float(baseline.route_reliability),
            "effective_reliability": reliability,
            "baseline_travel_minutes": baseline_travel,
            "effective_travel_time": baseline_travel * max(1.0, multiplier),
            "travel_time_multiplier": multiplier,
            "disruption_severity": severity,
            "temporal_status": status,
            "active_event_ids": [str(e.get("event_id")) for e in active_effects],
            "historical_event_ids": [str(e.get("event_id")) for e in historical_effects],
            "valid_from": str(effect.get("valid_from") or effect.get("starts_at") or ""),
            "valid_until": str(effect.get("valid_until") or effect.get("ends_at") or ""),
            "reason": "active route disruption" if status == "disrupted" else "active route event",
            "event_name": effect.get("event_name", ""),
            "event_type": effect.get("event_type", ""),
            "severity": effect.get("severity", ""),
        }

    @staticmethod
    def _weight_from_resolved_state(resolved: dict[str, Any]) -> float:
        if not resolved.get("route_availability", True):
            return float("inf")
        effective = float(resolved.get("effective_travel_time", resolved.get("baseline_travel_minutes", 0)) or 0)
        reliability = float(resolved.get("effective_reliability", 1.0) or 1.0)
        reliability_penalty = 1.0 + max(0.0, 1.0 - reliability)
        return effective * reliability_penalty

    def update_facility(self, facility_id: str, **updates: Any) -> None:
        state = self.facility_states[facility_id]
        for key, value in updates.items():
            if hasattr(state, key):
                setattr(state, key, value)
        state.normalize_schedule_fields()

    def facility_for_place(self, place_id: str) -> FacilityRuntimeState | None:
        for facility in self.facility_states.values():
            if facility.place_id == place_id:
                return facility
        return None

    def place_open(self, place_id: str, when: datetime | None = None) -> bool:
        when = when or self.current_dt
        facility = self.facility_for_place(place_id) or self.facility_states.get(place_id)
        if facility is None:
            return True
        return facility.is_open(when)

    def _pathfind_excluding(self, origin_place: str, destination_place: str, excluded_routes: set[str] | None = None) -> tuple[list[str], int, float, float]:
        excluded_routes = excluded_routes or set()
        if origin_place == destination_place:
            return [], 0, 1.0, 0.0
        adjacency: dict[str, list[tuple[float, str, str]]] = {}
        for route_state in self.route_states.values():
            if route_state.route_id in excluded_routes:
                continue
            resolved = self.resolve_route_state(route_state.route_id)
            if not resolved.get("route_availability", True):
                continue
            weight = self._weight_from_resolved_state(resolved)
            adjacency.setdefault(route_state.source_place, []).append((weight, route_state.target_place, route_state.route_id))
            adjacency.setdefault(route_state.target_place, []).append((weight, route_state.source_place, route_state.route_id))

        pq: list[tuple[float, str, list[str]]] = [(0.0, origin_place, [])]
        visited: dict[str, float] = {origin_place: 0.0}
        while pq:
            cost, place_id, route_ids = heapq.heappop(pq)
            if place_id == destination_place:
                travel_minutes = int(round(cost))
                reliability = self._aggregate_route_reliability(route_ids)
                return route_ids, travel_minutes, reliability, cost
            if cost > visited.get(place_id, float("inf")):
                continue
            for edge_weight, neighbor_place, route_id in adjacency.get(place_id, []):
                new_cost = cost + edge_weight
                if new_cost < visited.get(neighbor_place, float("inf")):
                    visited[neighbor_place] = new_cost
                    heapq.heappush(pq, (new_cost, neighbor_place, [*route_ids, route_id]))
        return [], 9999, 0.0, float("inf")

    def pathfind(self, origin_place: str, destination_place: str) -> tuple[list[str], int, float]:
        route_ids, travel_minutes, reliability, _cost = self._pathfind_excluding(origin_place, destination_place)
        return route_ids, travel_minutes, reliability

    def route_candidates(self, origin_place: str, destination_place: str, max_candidates: int = 5) -> list[dict[str, Any]]:
        """Return auditable route candidates, including disrupted alternatives.

        The first candidate is the simulator/router-selected minimum-cost path.
        Additional candidates are generated by excluding one route at a time and
        by including direct origin-destination links even when disruptions make
        them unattractive.
        """
        seen: set[tuple[str, ...]] = set()
        candidates: list[dict[str, Any]] = []

        def add_candidate(route_ids: list[str], travel_minutes: int, reliability: float, cost: float, reason: str) -> None:
            key = tuple(route_ids)
            if key in seen or travel_minutes >= 9999:
                return
            seen.add(key)
            route_names = []
            states = []
            affected = []
            max_severity = 0.0
            for rid in route_ids:
                route_def = self.route_defs.get(rid, {})
                state = self.route_states.get(rid)
                route_names.append(str(route_def.get("name") or rid))
                if state:
                    resolved = self.resolve_route_state(rid)
                    max_severity = max(max_severity, float(resolved.get("disruption_severity") or 0.0))
                    if resolved.get("temporal_status") == "disrupted" and resolved.get("active_event_ids"):
                        affected.append(rid)
                    states.append({
                        "route_id": rid,
                        "route_name": route_def.get("name") or rid,
                        "baseline_reliability": resolved.get("baseline_reliability"),
                        "route_reliability": resolved.get("effective_reliability"),
                        "effective_reliability": resolved.get("effective_reliability"),
                        "baseline_travel_minutes": resolved.get("baseline_travel_minutes"),
                        "effective_travel_time": resolved.get("effective_travel_time"),
                        "travel_time_multiplier": resolved.get("travel_time_multiplier"),
                        "disruption_severity": resolved.get("disruption_severity"),
                        "temporal_status": resolved.get("temporal_status"),
                        "active_event_ids": resolved.get("active_event_ids", []),
                        "historical_event_ids": resolved.get("historical_event_ids", []),
                        "valid_from": resolved.get("valid_from", ""),
                        "valid_until": resolved.get("valid_until", ""),
                        "reason": resolved.get("reason", ""),
                    })
            candidates.append({
                "route_ids": list(route_ids),
                "route_names": route_names,
                "travel_minutes": int(travel_minutes),
                "reliability": round(float(reliability), 4),
                "total_weight": round(float(cost), 4) if cost != float("inf") else 9999,
                "route_states": states,
                "affected": bool(affected),
                "affected_by_route_ids": affected,
                "affected_by_event_ids": list(dict.fromkeys(eid for st in states for eid in (st.get("active_event_ids", []) or []))),
                "historical_event_ids": list(dict.fromkeys(eid for st in states for eid in (st.get("historical_event_ids", []) or []))),
                "disruption_severity": round(max_severity, 4),
                "generation_reason": reason,
            })

        route_ids, minutes, reliability, cost = self._pathfind_excluding(origin_place, destination_place)
        add_candidate(route_ids, minutes, reliability, cost, "best_weighted_path")
        for rid in list(route_ids):
            alt_ids, alt_minutes, alt_rel, alt_cost = self._pathfind_excluding(origin_place, destination_place, {rid})
            add_candidate(alt_ids, alt_minutes, alt_rel, alt_cost, f"exclude_{rid}")
        for rid, state in self.route_states.items():
            if {state.source_place, state.target_place} == {origin_place, destination_place}:
                resolved = self.resolve_route_state(rid)
                weight = self._weight_from_resolved_state(resolved)
                add_candidate([rid], int(round(weight)), self._aggregate_route_reliability([rid]), weight, "direct_origin_destination_route")
        candidates.sort(key=lambda item: (item.get("total_weight", 9999), -item.get("reliability", 0.0)))
        return candidates[:max_candidates]

    def _aggregate_route_reliability(self, route_ids: list[str]) -> float:
        if not route_ids:
            return 1.0
        reliability = 1.0
        for route_id in route_ids:
            resolved = self.resolve_route_state(route_id)
            reliability *= clamp(float(resolved.get("effective_reliability", 1.0) or 1.0), 0.01, 1.0)
        return clamp(reliability)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_datetime": self.start_datetime,
            "tick_minutes": self.tick_minutes,
            "end_hour": self.end_hour,
            "end_time": self.end_time,
            "current_dt": dt_to_iso(self.current_dt),
            "current_round": self.current_round,
            "current_day_index": self.current_day_index,
            "route_states": {k: v.to_dict() for k, v in self.route_states.items()},
            "baseline_route_states": {k: v.to_dict() for k, v in self.baseline_route_states.items()},
            "route_event_effects": list(self.route_event_effects),
            "facility_states": {k: v.to_dict() for k, v in self.facility_states.items()},
            "route_defs": self.route_defs,
            "place_defs": self.place_defs,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EnvironmentModel":
        model = cls(
            start_datetime=payload["start_datetime"],
            tick_minutes=int(payload["tick_minutes"]),
            end_hour=int(payload.get("end_hour", 21)),
            end_time=payload.get("end_time"),
        )
        model.current_dt = parse_dt(payload["current_dt"])
        model.current_round = int(payload.get("current_round", 0))
        model.current_day_index = int(payload.get("current_day_index", 1))
        model.route_defs = dict(payload.get("route_defs", {}))
        model.place_defs = dict(payload.get("place_defs", {}))
        model.route_states = {
            key: RouteRuntimeState.from_dict(value) for key, value in payload.get("route_states", {}).items()
        }
        raw_baseline = payload.get("baseline_route_states") or {}
        if raw_baseline:
            model.baseline_route_states = {key: RouteRuntimeState.from_dict(value) for key, value in raw_baseline.items()}
        else:
            model.baseline_route_states = {key: replace(value) for key, value in model.route_states.items()}
        model.route_event_effects = [dict(item) for item in payload.get("route_event_effects", []) or []]
        model.facility_states = {
            key: FacilityRuntimeState.from_dict(value) for key, value in payload.get("facility_states", {}).items()
        }
        return model
