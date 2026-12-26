from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from kgc_abm.graph.overlay import BeliefOverlayManager
from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.model.records import AgentState, TaskState
from kgc_abm.utils import format_clock_minutes, normalize_clock_time, parse_clock_minutes, short_id, slugify


@dataclass
class ResponsibilityDefinition:
    responsibility_id: str
    name: str
    beneficiary_id: str
    primary_agent_id: str
    backup_agent_ids: list[str]
    task_template: dict[str, Any]
    criticality: float
    transferability: float
    obligation_strength: float


@dataclass
class ScenarioRuntime:
    raw: dict[str, Any]
    agents_raw: dict[str, dict[str, Any]]
    responsibilities: dict[str, ResponsibilityDefinition]
    organizations: dict[str, dict[str, Any]]
    channels: dict[str, dict[str, Any]]

    def generate_daily_tasks(self, agent_id: str, day_index: int, world: Any) -> list[TaskState]:
        agent = self.agents_raw[agent_id]
        tasks: list[TaskState] = []
        for raw_task in agent.get("daily_task_templates", []):
            tasks.append(self._materialize_task(agent_id, raw_task, day_index, world))
        for raw_task in agent.get("special_tasks", []):
            if int(raw_task.get("day_index", day_index)) != day_index:
                continue
            tasks.append(self._materialize_task(agent_id, raw_task, day_index, world))
        for responsibility in self.responsibilities.values():
            if responsibility.primary_agent_id != agent_id:
                continue
            task = self._materialize_task(agent_id, responsibility.task_template, day_index, world)
            task.beneficiary_id = responsibility.beneficiary_id
            task.responsibility_id = responsibility.responsibility_id
            task.child_id = responsibility.beneficiary_id
            task.responsibility_criticality = responsibility.criticality
            task.transferability = responsibility.transferability
            task.obligation_strength = responsibility.obligation_strength
            task.current_plan_note = f"Primary responsibility: {responsibility.name}"
            tasks.append(task)
        tasks.sort(key=lambda item: item.earliest_start)
        return tasks

    def _materialize_task(self, agent_id: str, raw_task: dict[str, Any], day_index: int, world: Any) -> TaskState:
        earliest = normalize_clock_time(raw_task["earliest_start"])
        latest = normalize_clock_time(raw_task["latest_finish"])
        task = TaskState(
            task_id=short_id("task"),
            name=raw_task["name"],
            task_type=raw_task["task_type"],
            destination_place=raw_task["destination_place"],
            earliest_start=world.resolve_absolute_time(day_index, earliest),
            latest_finish=world.resolve_absolute_time(day_index, latest),
            priority_level=int(raw_task.get("priority_level", 5)),
            deadline_rigidity=float(raw_task.get("deadline_rigidity", 0.5)),
            failure_cost=float(raw_task.get("failure_cost", 0.5)),
            assigned_to=agent_id,
            current_plan_note=raw_task.get("note", ""),
            obligation_strength=float(raw_task.get("obligation_strength", 0.6)),
            responsibility_criticality=float(raw_task.get("responsibility_criticality", raw_task.get("criticality", 0.6))),
            transferability=float(raw_task.get("transferability", 0.2)),
            responsibility_id=str(raw_task.get("responsibility_id", "") or ""),
            child_id=str(raw_task.get("child_id", raw_task.get("beneficiary_id", "")) or ""),
            deadline_type=str(raw_task.get("deadline_type", "") or ""),
            facility_id=str(raw_task.get("facility_id", "") or ""),
            origin_place=str(raw_task.get("origin_place", "") or ""),
            arrival_deadline=str(raw_task.get("arrival_deadline", "") or ""),
            shift_end=str(raw_task.get("shift_end", "") or ""),
            latest_departure=str(raw_task.get("latest_departure", "") or ""),
            pickup_start=str(raw_task.get("pickup_start", "") or ""),
            pickup_deadline=str(raw_task.get("pickup_deadline", "") or ""),
            auto_generated_task=bool(raw_task.get("auto_generated_task", raw_task.get("auto_generated", False))),
            child_attached=bool(raw_task.get("child_attached", False)),
            escort_group_id=str(raw_task.get("escort_group_id", "") or ""),
        )
        return task


class ScenarioBuilder:
    def load(self, path: str | Path) -> dict[str, Any]:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    def build(self, path: str | Path, graph: PropertyGraph, overlay: BeliefOverlayManager) -> tuple[ScenarioRuntime, dict[str, AgentState]]:
        raw = self._normalize_schedule_payload(self.load(path))
        organizations = {item["id"]: dict(item) for item in raw.get("organizations", [])}
        channels = {item["id"]: dict(item) for item in raw.get("channels", [])}
        agents_raw = {item["id"]: dict(item) for item in raw.get("agents", [])}
        responsibilities = {
            item["id"]: ResponsibilityDefinition(
                responsibility_id=item["id"],
                name=item["name"],
                beneficiary_id=item["beneficiary_id"],
                primary_agent_id=item["primary_agent_id"],
                backup_agent_ids=list(item.get("backup_agent_ids", [])),
                task_template=dict(item["task_template"]),
                criticality=float(item.get("criticality", 0.8)),
                transferability=float(item.get("transferability", 0.5)),
                obligation_strength=float(item.get("obligation_strength", 0.9)),
            )
            for item in raw.get("responsibilities", [])
        }

        self._build_static_world(raw, graph, overlay, responsibilities)
        agent_states = self._build_agents(raw, graph)
        self._build_relationships(raw, graph, overlay, responsibilities)
        runtime = ScenarioRuntime(
            raw=raw,
            agents_raw=agents_raw,
            responsibilities=responsibilities,
            organizations=organizations,
            channels=channels,
        )
        return runtime, agent_states

    def _normalize_schedule_payload(self, raw_payload: dict[str, Any]) -> dict[str, Any]:
        raw = deepcopy(raw_payload)
        schedules = dict(raw.get("facility_schedules", {}) or {})
        facility_by_id = {facility["id"]: facility for facility in raw.get("facilities", [])}
        place_to_facility: dict[str, str] = {}
        for facility_id, facility in facility_by_id.items():
            schedule = dict(schedules.get(facility_id, {}) or {})
            merged = {**facility, **schedule}
            open_time = normalize_clock_time(merged.get("open_time"), hour_fallback=merged.get("open_hour"), default="00:00")
            close_time = normalize_clock_time(merged.get("close_time"), hour_fallback=merged.get("close_hour"), default="24:00")
            facility["open_time"] = open_time
            facility["close_time"] = close_time
            facility["open_hour"] = parse_clock_minutes(open_time) // 60
            close_minutes = parse_clock_minutes(close_time)
            facility["close_hour"] = 24 if close_minutes == 1440 else close_minutes // 60
            for key in ("services", "student_arrival_deadline", "staff_arrival_deadline", "staff_shift_end", "staff_latest_departure", "pickup_start", "pickup_deadline"):
                if key in schedule:
                    facility[key] = schedule[key]
            for key in ("student_arrival_deadline", "staff_arrival_deadline", "staff_shift_end", "staff_latest_departure", "pickup_start", "pickup_deadline"):
                if facility.get(key):
                    facility[key] = normalize_clock_time(facility[key])
            schedules[facility_id] = {**schedule, **{k: facility[k] for k in facility if k in {"open_time", "close_time", "services", "student_arrival_deadline", "staff_arrival_deadline", "staff_shift_end", "staff_latest_departure", "pickup_start", "pickup_deadline"}}}
            if facility.get("place_id"):
                place_to_facility[str(facility["place_id"])] = facility_id
        raw["facility_schedules"] = schedules

        schedule_v2 = bool(schedules) and str(raw.get("schedule_version", "")).lower() in {"schedule_v2", "v2", "2"}
        if not schedule_v2:
            return raw

        def schedule_for_place(place_id: str) -> tuple[str, dict[str, Any]]:
            facility_id = place_to_facility.get(place_id, "")
            return facility_id, dict(schedules.get(facility_id, {}) or {})

        for resp in raw.get("responsibilities", []):
            template = resp.get("task_template", {}) or {}
            self._normalize_task_template(template, *schedule_for_place(str(template.get("destination_place", ""))))
            if "pickup" in str(template.get("task_type", "")).lower() or "dropoff" in str(template.get("task_type", "")).lower():
                resp["criticality"] = max(float(resp.get("criticality", 0.0)), 0.98 if "pickup" in str(template.get("task_type", "")).lower() else 0.95)
                resp["obligation_strength"] = max(float(resp.get("obligation_strength", 0.0)), 0.98)
        for agent in raw.get("agents", []):
            work_place = str(agent.get("work_place", "") or "")
            work_facility_id, work_schedule = schedule_for_place(work_place)
            if work_facility_id and work_schedule:
                agent["work_shift"] = {
                    "agent_id": agent["id"],
                    "facility_id": work_facility_id,
                    "arrival_deadline": normalize_clock_time(work_schedule.get("staff_arrival_deadline") or "09:00"),
                    "shift_end": normalize_clock_time(work_schedule.get("staff_shift_end") or "17:30"),
                    "latest_departure": normalize_clock_time(work_schedule.get("staff_latest_departure") or work_schedule.get("close_time") or "19:00"),
                    "allow_early_leave": False,
                }
            for template in agent.get("daily_task_templates", []) or []:
                task_type = str(template.get("task_type", "")).lower()
                dest = str(template.get("destination_place", "") or "")
                facility_id, schedule = schedule_for_place(dest)
                if task_type == "commute_work" and work_schedule:
                    facility_id = work_facility_id
                    schedule = work_schedule
                if task_type == "return_home" and work_schedule:
                    facility_id = work_facility_id
                    schedule = work_schedule
                self._normalize_task_template(template, facility_id, schedule, work_shift=agent.get("work_shift", {}))
        return raw

    def _normalize_task_template(self, template: dict[str, Any], facility_id: str, schedule: dict[str, Any], work_shift: dict[str, Any] | None = None) -> None:
        task_type = str(template.get("task_type", "")).lower()
        if facility_id:
            template["facility_id"] = facility_id
        if "pickup" in task_type:
            template["earliest_start"] = normalize_clock_time(schedule.get("pickup_start") or "17:00")
            template["latest_finish"] = normalize_clock_time(schedule.get("pickup_deadline") or schedule.get("close_time") or "18:00")
            template["pickup_start"] = template["earliest_start"]
            template["pickup_deadline"] = template["latest_finish"]
            template["deadline_type"] = "hard_child_pickup"
            template["priority_level"] = 10
            template["deadline_rigidity"] = 1.0
            template["failure_cost"] = 1.0
            template["criticality"] = 1.0
            template["responsibility_criticality"] = 1.0
            return
        if "dropoff" in task_type:
            template["earliest_start"] = normalize_clock_time(schedule.get("open_time") or "07:30")
            template["latest_finish"] = normalize_clock_time(schedule.get("student_arrival_deadline") or "08:30")
            template["arrival_deadline"] = template["latest_finish"]
            template["deadline_type"] = "hard_child_dropoff"
            template["priority_level"] = 10
            template["deadline_rigidity"] = 1.0
            template["failure_cost"] = 1.0
            template["criticality"] = 1.0
            template["responsibility_criticality"] = 1.0
            return
        if task_type == "commute_work" and schedule:
            deadline = normalize_clock_time(schedule.get("staff_arrival_deadline") or template.get("latest_finish") or "09:00")
            deadline_minutes = parse_clock_minutes(deadline)
            earliest = normalize_clock_time(template.get("earliest_start"), default=format_clock_minutes(max(0, deadline_minutes - 60)))
            if parse_clock_minutes(earliest) >= deadline_minutes:
                earliest = format_clock_minutes(max(0, deadline_minutes - 60))
            template["earliest_start"] = earliest
            template["latest_finish"] = deadline
            template["arrival_deadline"] = deadline
            template["deadline_type"] = "hard_work_arrival"
            template["deadline_rigidity"] = max(float(template.get("deadline_rigidity", 0.5)), 0.75)
            template["failure_cost"] = max(float(template.get("failure_cost", 0.5)), 0.5)
            return
        if task_type == "return_home" and schedule:
            shift_end = normalize_clock_time((work_shift or {}).get("shift_end") or schedule.get("staff_shift_end") or template.get("earliest_start") or "17:30")
            latest_departure = normalize_clock_time((work_shift or {}).get("latest_departure") or schedule.get("staff_latest_departure") or schedule.get("close_time") or template.get("latest_finish") or "19:00")
            template["earliest_start"] = shift_end
            template["latest_finish"] = latest_departure
            template["shift_end"] = shift_end
            template["latest_departure"] = latest_departure
            template["deadline_type"] = "shift_return_home"
            return
        for key in ("earliest_start", "latest_finish"):
            if template.get(key):
                template[key] = normalize_clock_time(template[key])

    def _build_static_world(
        self,
        raw: dict[str, Any],
        graph: PropertyGraph,
        overlay: BeliefOverlayManager,
        responsibilities: dict[str, ResponsibilityDefinition],
    ) -> None:
        for org in raw.get("organizations", []):
            graph.add_node(node_id=org["id"], labels=["Organization"], properties={"name": org["name"], **org})
        for place in raw.get("places", []):
            graph.add_node(node_id=place["id"], labels=["Place"], properties={"name": place["name"], **place})
        for facility in raw.get("facilities", []):
            graph.add_node(node_id=facility["id"], labels=["Facility"], properties={"name": facility["name"], **facility})
            graph.add_edge(facility["id"], facility["place_id"], "LOCATED_AT", {"scope": "world"})
        for resource in raw.get("resources", []):
            graph.add_node(node_id=resource["id"], labels=["Resource"], properties={"name": resource["name"], **resource})
            if resource.get("place_id"):
                graph.add_edge(resource["id"], resource["place_id"], "LOCATED_AT", {"scope": "world"})
        for route in raw.get("routes", []):
            graph.add_node(node_id=route["id"], labels=["Route"], properties={"name": route["name"], **route})
            graph.add_edge(route["id"], route["source_place"], "CONNECTS_FROM", {"scope": "world"})
            graph.add_edge(route["id"], route["target_place"], "CONNECTS_TO", {"scope": "world"})
        for channel in raw.get("channels", []):
            graph.add_node(node_id=channel["id"], labels=["CommunicationChannel"], properties={"name": channel["name"], **channel})
            if channel.get("owner_org_id"):
                graph.add_edge(channel["owner_org_id"], channel["id"], "HAS_CHANNEL", {"scope": "world"})
        for household in raw.get("households", []):
            graph.add_node(node_id=household["id"], labels=["Household"], properties={"name": household["name"], **household})
            graph.add_edge(household["id"], household["home_place"], "LOCATED_AT", {"scope": "world"})
        for resp in responsibilities.values():
            props = {
                "name": resp.name,
                "beneficiary_id": resp.beneficiary_id,
                "criticality": resp.criticality,
                "transferability": resp.transferability,
                "obligation_strength": resp.obligation_strength,
                "task_template": dict(resp.task_template),
                "pickup_start": resp.task_template.get("pickup_start", ""),
                "pickup_deadline": resp.task_template.get("pickup_deadline", resp.task_template.get("latest_finish", "")),
                "deadline_type": resp.task_template.get("deadline_type", ""),
            }
            graph.add_node(node_id=resp.responsibility_id, labels=["Responsibility"], properties=props)
            graph.add_node(
                node_id=f"obl_{resp.responsibility_id}",
                labels=["Obligation"],
                properties={"name": f"Obligation for {resp.name}", "strength": resp.obligation_strength, "responsibility_id": resp.responsibility_id},
            )
            graph.add_edge(f"obl_{resp.responsibility_id}", resp.responsibility_id, "RELATED_TO", {"scope": "world"})
        for agent in raw.get("agents", []):
            for channel_id in agent.get("subscribed_channels", []):
                overlay.aware_of(agent["id"], channel_id, confidence=0.8)

    def _build_agents(self, raw: dict[str, Any], graph: PropertyGraph) -> dict[str, AgentState]:
        states: dict[str, AgentState] = {}
        for agent in raw.get("agents", []):
            graph.add_node(
                node_id=agent["id"],
                labels=["Agent"],
                properties={
                    "name": agent["name"],
                    "agent_archetype": agent["archetype"],
                    "role_tags": list(agent.get("role_tags", [])),
                    "home_place": agent["home_place"],
                    "work_place": agent.get("work_place"),
                    "mobility_preference": agent.get("mobility_preference", "balanced"),
                },
            )
            if agent.get("work_org_id"):
                graph.add_edge(agent["id"], agent["work_org_id"], "WORKS_AT", {"scope": "world"})
            if agent.get("work_shift"):
                shift = dict(agent["work_shift"])
                shift_id = f"workshift_{agent['id']}_{shift.get('facility_id', 'facility') }".replace(" ", "_")
                graph.add_node(node_id=shift_id, labels=["WorkShift"], properties={"name": f"Work shift for {agent['name']}", **shift})
                graph.add_edge(agent["id"], shift_id, "HAS_WORK_SHIFT", {"scope": "world"})
                if shift.get("facility_id"):
                    graph.add_edge(shift_id, shift["facility_id"], "AT_FACILITY", {"scope": "world"})
            states[agent["id"]] = AgentState(
                agent_id=agent["id"],
                name=agent["name"],
                household_id=agent["household_id"],
                archetype=agent["archetype"],
                current_place=agent["home_place"],
                home_place=agent["home_place"],
                role_tags=list(agent.get("role_tags", [])),
                mobility_preference=agent.get("mobility_preference", "balanced"),
                work_place=agent.get("work_place"),
                subscribed_channels=list(agent.get("subscribed_channels", [])),
                trust_overrides=dict(agent.get("trust_overrides", {})),
                route_familiarity=dict(agent.get("route_familiarity", {})),
                habit_scores=dict(agent.get("habit_scores", {})),
            )
        return states

    def _build_relationships(
        self,
        raw: dict[str, Any],
        graph: PropertyGraph,
        overlay: BeliefOverlayManager,
        responsibilities: dict[str, ResponsibilityDefinition],
    ) -> None:
        for household in raw.get("households", []):
            for member_id in household.get("member_ids", []):
                graph.add_edge(member_id, household["id"], "MEMBER_OF", {"scope": "world"})
                graph.add_edge(member_id, household["home_place"], "LIVES_WITH", {"scope": "world"})
        for relation in raw.get("relationships", []):
            graph.add_edge(relation["source"], relation["target"], relation["type"], {"scope": "world", **relation.get("properties", {})})
        for trust in raw.get("trust_edges", []):
            overlay.trusts(trust["source"], trust["target"], score=float(trust.get("score", 0.5)), rationale=trust.get("rationale", ""))
        for resp in responsibilities.values():
            graph.add_edge(resp.primary_agent_id, resp.responsibility_id, "RESPONSIBLE_FOR", {"scope": "world"})
            graph.add_edge(resp.responsibility_id, resp.beneficiary_id, "BENEFITS", {"scope": "world"})
            for backup_id in resp.backup_agent_ids:
                graph.add_edge(backup_id, resp.responsibility_id, "BACKUP_FOR", {"scope": "world", "role_match_score": 0.7})
