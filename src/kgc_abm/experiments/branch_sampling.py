from __future__ import annotations

"""Seeded event selection for paper-reproduction branches.

The sampler is intentionally a thin experiment layer. It reads scenario data,
chooses branch objects with ``random.Random(seed)``, and returns normal
``run_day4_branches`` payloads plus an auditable selection manifest.
"""

import heapq
import random
from pathlib import Path
from typing import Any, Iterable

import yaml

from kgc_abm.utils import dump_json, ensure_dir, parse_clock_minutes


PUBLIC_BRANCHES = {
    "A_route_disruption",
    "B_caregiver_unavailable",
    "C_public_claim_confirmation",
}


def generate_branch_selection(
    *,
    scenario_path: str | Path,
    branches: Iterable[str],
    seed: int,
    branch_day_label: str = "DAY8",
) -> dict[str, Any]:
    """Return sampled branch payloads and an auditable manifest."""

    scenario = _load_scenario(scenario_path)
    rng = random.Random(int(seed))
    requested = [str(branch) for branch in branches if str(branch) in PUBLIC_BRANCHES]
    candidate_pools = _candidate_pools(scenario)
    payloads: dict[str, dict[str, Any]] = {}
    selected: dict[str, Any] = {}
    validation_notes: list[str] = []

    if "A_route_disruption" in requested:
        choice = rng.choice(candidate_pools["A_route_disruption"])
        selected["A_route_disruption"] = choice
        payloads["A_route_disruption"] = _branch_a_payload(choice)

    if "B_caregiver_unavailable" in requested:
        choice = rng.choice(candidate_pools["B_caregiver_unavailable"])
        selected["B_caregiver_unavailable"] = choice
        payloads["B_caregiver_unavailable"] = _branch_b_payload(choice, scenario)

    if "C_public_claim_confirmation" in requested:
        c_pool = candidate_pools["C_public_claim_confirmation"]
        route_choice = rng.choice(c_pool["routes"])
        focal_choice = rng.choice(route_choice["focal_agents"])
        source_candidates = [
            item
            for item in c_pool["public_sources"]
            if item["agent_id"] != focal_choice["agent_id"]
        ] or list(c_pool["public_sources"])
        source_choice = rng.choice(source_candidates)
        irrelevant = [
            item
            for item in c_pool["adult_agents"]
            if item["agent_id"]
            not in {source_choice["agent_id"], focal_choice["agent_id"], *route_choice["route_relevant_agent_ids"]}
        ]
        control_choice = rng.choice(irrelevant or c_pool["adult_agents"])
        selected["C_public_claim_confirmation"] = {
            "route": route_choice,
            "focal_agent": focal_choice,
            "public_source": source_choice,
            "control_agent": control_choice,
        }
        payloads["C_public_claim_confirmation"] = _branch_c_payload(
            route_choice=route_choice,
            focal_choice=focal_choice,
            source_choice=source_choice,
            control_choice=control_choice,
            irrelevant_agents=irrelevant,
        )

    if not requested:
        validation_notes.append("No public branches requested; generated payloads are empty.")

    return {
        "selection_mode": "seeded-random",
        "seed": int(seed),
        "branch_day_label": str(branch_day_label),
        "scenario_path": str(Path(scenario_path)),
        "branches": requested,
        "candidate_pools": candidate_pools,
        "selected": selected,
        "payloads": payloads,
        "validation_notes": validation_notes,
    }


def write_branch_selection_manifest(manifest: dict[str, Any], out_dir: str | Path) -> Path:
    """Write ``branch_selection_manifest.json`` under ``out_dir``."""

    path = ensure_dir(out_dir) / "branch_selection_manifest.json"
    dump_json(path, manifest)
    return path


def _load_scenario(scenario_path: str | Path) -> dict[str, Any]:
    path = Path(scenario_path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Scenario YAML is not a mapping: {path}")
    return payload


def _candidate_pools(scenario: dict[str, Any]) -> dict[str, Any]:
    routes = _route_candidates(scenario)
    pickup_responsibilities = _pickup_responsibilities(scenario)
    public_sources = _public_source_agents(scenario)
    adult_agents = _adult_agents(scenario)
    route_task_relevance = _route_task_relevance(scenario, routes)
    c_routes = []
    for route in routes:
        focal_agents = route_task_relevance.get(route["route_id"], [])
        if not focal_agents:
            continue
        c_routes.append({
            **route,
            "focal_agents": focal_agents,
            "route_relevant_agent_ids": sorted({item["agent_id"] for item in focal_agents}),
        })

    if not routes:
        raise ValueError("No route candidates with alternate paths were found.")
    if not pickup_responsibilities:
        raise ValueError("No pickup responsibilities with backup adults were found.")
    if not c_routes:
        raise ValueError("No Branch C route candidates with route-relevant focal agents were found.")
    if not public_sources:
        raise ValueError("No adult public source agents were found.")

    return {
        "A_route_disruption": routes,
        "B_caregiver_unavailable": pickup_responsibilities,
        "C_public_claim_confirmation": {
            "routes": c_routes,
            "public_sources": public_sources,
            "adult_agents": adult_agents,
        },
    }


def _route_candidates(scenario: dict[str, Any]) -> list[dict[str, Any]]:
    routes = list(scenario.get("routes") or [])
    out = []
    for route in routes:
        route_id = str(route.get("id") or "")
        source = str(route.get("source_place") or "")
        target = str(route.get("target_place") or "")
        if not route_id or not source or not target:
            continue
        alt = _shortest_path(routes, source, target, excluded_route_id=route_id)
        if not alt:
            continue
        out.append({
            "route_id": route_id,
            "route_name": str(route.get("name") or route_id),
            "source_place": source,
            "target_place": target,
            "base_travel_minutes": int(route.get("base_travel_minutes") or 0),
            "alternative_route_ids": alt,
        })
    return sorted(out, key=lambda item: item["route_id"])


def _shortest_path(
    routes: list[dict[str, Any]],
    source_place: str,
    target_place: str,
    *,
    excluded_route_id: str = "",
) -> list[str]:
    if source_place == target_place:
        return []
    adjacency: dict[str, list[tuple[int, str, str]]] = {}
    for route in routes:
        route_id = str(route.get("id") or "")
        if not route_id or route_id == excluded_route_id:
            continue
        source = str(route.get("source_place") or "")
        target = str(route.get("target_place") or "")
        if not source or not target:
            continue
        minutes = int(route.get("base_travel_minutes") or 1)
        adjacency.setdefault(source, []).append((minutes, target, route_id))
        adjacency.setdefault(target, []).append((minutes, source, route_id))

    queue: list[tuple[int, str, list[str]]] = [(0, source_place, [])]
    best: dict[str, int] = {source_place: 0}
    while queue:
        cost, place, path = heapq.heappop(queue)
        if place == target_place:
            return path
        if cost > best.get(place, 10**9):
            continue
        for minutes, nxt, route_id in adjacency.get(place, []):
            next_cost = cost + minutes
            if next_cost < best.get(nxt, 10**9):
                best[nxt] = next_cost
                heapq.heappush(queue, (next_cost, nxt, [*path, route_id]))
    return []


def _pickup_responsibilities(scenario: dict[str, Any]) -> list[dict[str, Any]]:
    agents = _agent_map(scenario)
    out = []
    for responsibility in scenario.get("responsibilities") or []:
        template = dict(responsibility.get("task_template") or {})
        task_type = str(template.get("task_type") or "").lower()
        if "pickup" not in task_type:
            continue
        backup_ids = [str(item) for item in responsibility.get("backup_agent_ids") or [] if str(item)]
        if not backup_ids:
            continue
        primary_id = str(responsibility.get("primary_agent_id") or "")
        child_id = str(responsibility.get("beneficiary_id") or "")
        out.append({
            "responsibility_id": str(responsibility.get("id") or ""),
            "responsibility_name": str(responsibility.get("name") or ""),
            "primary_agent_id": primary_id,
            "primary_agent_name": _agent_name(agents, primary_id),
            "beneficiary_id": child_id,
            "beneficiary_name": _agent_name(agents, child_id),
            "backup_agent_ids": backup_ids,
            "backup_agent_names": [_agent_name(agents, item) for item in backup_ids],
            "destination_place": str(template.get("destination_place") or ""),
            "pickup_start": _clock(template.get("pickup_start") or template.get("earliest_start") or "17:00"),
            "pickup_deadline": _clock(template.get("pickup_deadline") or template.get("latest_finish") or "18:00"),
        })
    return sorted(out, key=lambda item: item["responsibility_id"])


def _public_source_agents(scenario: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        item
        for item in _adult_agents(scenario)
        if "channel_town_square" in set(item.get("subscribed_channels") or [])
    ]


def _adult_agents(scenario: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for agent in scenario.get("agents") or []:
        tags = {str(item).lower() for item in agent.get("role_tags") or []}
        archetype = str(agent.get("archetype") or "").lower()
        if "child" in tags or "student" in tags or "child" in archetype:
            continue
        out.append({
            "agent_id": str(agent.get("id") or ""),
            "agent_name": str(agent.get("name") or agent.get("id") or ""),
            "home_place": str(agent.get("home_place") or ""),
            "work_place": str(agent.get("work_place") or ""),
            "subscribed_channels": list(agent.get("subscribed_channels") or []),
        })
    return sorted(out, key=lambda item: item["agent_id"])


def _route_task_relevance(
    scenario: dict[str, Any],
    route_candidates: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    routes = list(scenario.get("routes") or [])
    route_ids = {item["route_id"] for item in route_candidates}
    out: dict[str, list[dict[str, Any]]] = {route_id: [] for route_id in route_ids}
    for agent in scenario.get("agents") or []:
        tags = {str(item).lower() for item in agent.get("role_tags") or []}
        if "child" in tags or "student" in tags:
            continue
        agent_id = str(agent.get("id") or "")
        home = str(agent.get("home_place") or "")
        work = str(agent.get("work_place") or "")
        for task in agent.get("daily_task_templates") or []:
            destination = str(task.get("destination_place") or "")
            if not destination:
                continue
            task_type = str(task.get("task_type") or "")
            origin = work if task_type == "return_home" and work else home
            path = _shortest_path(routes, origin, destination)
            for route_id in route_ids.intersection(path):
                alt = _shortest_path(routes, origin, destination, excluded_route_id=route_id)
                if not alt:
                    continue
                out.setdefault(route_id, []).append({
                    "agent_id": agent_id,
                    "agent_name": str(agent.get("name") or agent_id),
                    "task_name": str(task.get("name") or ""),
                    "task_type": task_type,
                    "origin_place": origin,
                    "destination_place": destination,
                    "direct_route_ids": path,
                    "alternative_route_ids": alt,
                })
    return {
        route_id: sorted(items, key=lambda item: (item["agent_id"], item["task_name"]))
        for route_id, items in out.items()
    }


def _branch_a_payload(choice: dict[str, Any]) -> dict[str, Any]:
    route_id = choice["route_id"]
    return {
        "branch_id": "day4_A_route_disruption",
        "event_id": f"day4_A_{route_id}_disruption",
        "name": f"Day4 A disruption on {choice['route_name']}",
        "event_type": "route_disruption",
        "route_id": route_id,
        "severity": "high",
        "start_at": "DAY4 07:10",
        "end_at": "DAY4 08:45",
        "travel_time_multiplier": 4.0,
        "reliability": 0.25,
        "description": f"Seeded-random route disruption on {choice['route_name']}; use alternate routes when possible.",
        "detour_routes": list(choice["alternative_route_ids"]),
    }


def _branch_b_payload(choice: dict[str, Any], scenario: dict[str, Any]) -> dict[str, Any]:
    agents = _agent_map(scenario)
    primary_id = choice["primary_agent_id"]
    child_id = choice["beneficiary_id"]
    backup_ids = list(choice["backup_agent_ids"])
    preferred_id = backup_ids[0]
    fallback_id = backup_ids[1] if len(backup_ids) > 1 else backup_ids[0]
    primary_name = _agent_name(agents, primary_id)
    child_name = _agent_name(agents, child_id)
    preferred_name = _agent_name(agents, preferred_id)
    deadline = choice["pickup_deadline"]
    unavailable_until = _shift_day4(deadline, 10)
    start_at = _shift_day4(choice["pickup_start"], -20)
    dm_at = _shift_day4(choice["pickup_start"], -15)
    return {
        "branch_id": "day4_B_caregiver_unavailable_private_dm",
        "event_id": f"day4_B_{primary_id.removeprefix('agent_')}_unavailable_{choice['responsibility_id']}",
        "event_type": "agent_unavailability",
        "agent_id": primary_id,
        "agent_name": primary_name,
        "start_at": start_at,
        "unavailable_until": unavailable_until,
        "target_responsibility_id": choice["responsibility_id"],
        "target_child_id": child_id,
        "target_child_name": child_name,
        "preferred_backup_agent_id": preferred_id,
        "fallback_backup_agent_id": fallback_id,
        "private_dm_text": (
            f"{preferred_name}, I am stuck at Community Clinic until {_strip_day(unavailable_until)}. "
            f"Can you pick up {child_name} from School before {deadline}?"
        ),
        "private_dm_send_at": dm_at,
        "note": (
            f"Seeded-random caregiver handoff: {primary_name} is unavailable "
            f"for {child_name}'s pickup until {_strip_day(unavailable_until)}."
        ),
    }


def _branch_c_payload(
    *,
    route_choice: dict[str, Any],
    focal_choice: dict[str, Any],
    source_choice: dict[str, Any],
    control_choice: dict[str, Any],
    irrelevant_agents: list[dict[str, Any]],
) -> dict[str, Any]:
    route_id = route_choice["route_id"]
    route_name = route_choice["route_name"]
    source_id = source_choice["agent_id"]
    source_name = source_choice["agent_name"]
    focal_id = focal_choice["agent_id"]
    focal_name = focal_choice["agent_name"]
    control_id = control_choice["agent_id"]
    alternatives = list(focal_choice.get("alternative_route_ids") or route_choice["alternative_route_ids"])
    irrelevant_ids = [item["agent_id"] for item in irrelevant_agents[:4] if item["agent_id"] != control_id]
    if control_id not in irrelevant_ids:
        irrelevant_ids.insert(0, control_id)
    relevant_ids = sorted({source_id, focal_id, *route_choice.get("route_relevant_agent_ids", [])})
    return {
        "branch_id": "day4_C_public_claim_confirmation",
        "affected_agent_id": focal_id,
        "preferred_control_agent_id": control_id,
        "affected_route_id": route_id,
        "alternative_route_ids": alternatives,
        "events": [
            {
                "event_id": f"day4_C_public_claim_{route_id}",
                "event_type": "public_post",
                "time": "DAY4 07:30",
                "sender_id": source_id,
                "channel_id": "channel_town_square",
                "content": (
                    f"I saw a disruption on {route_name}. "
                    f"Traffic is blocked and people should consider alternate routes."
                ),
                "claim_id": f"claim_day4_C_{route_id}_public",
                "related_route_id": route_id,
                "source_type": "witness",
                "confidence": 0.6,
                "status": "tentative",
            },
            {
                "event_id": f"day4_C_official_confirmation_{route_id}",
                "event_type": "official_post_and_route_disruption",
                "time": "DAY4 07:40",
                "sender_id": "system_official",
                "channel_id": "channel_official",
                "content": (
                    f"Official update: disruption confirmed on {route_name}. "
                    "Expect major delays until 09:30."
                ),
                "claim_id": f"claim_day4_C_{route_id}_official",
                "related_route_id": route_id,
                "source_type": "official",
                "confidence": 0.9,
                "status": "supported",
                "supports": f"claim_day4_C_{route_id}_public",
                "route_disruption": {
                    "route_id": route_id,
                    "start_at": "DAY4 07:40",
                    "end_at": "DAY4 09:30",
                    "travel_time_multiplier": 4.0,
                    "reliability": 0.25,
                    "severity": "high",
                },
            },
        ],
        "route_relevant_agents": relevant_ids,
        "route_irrelevant_agents": irrelevant_ids[:4],
        "selection_notes": {
            "source_agent_name": source_name,
            "affected_agent_name": focal_name,
            "affected_task_name": focal_choice.get("task_name", ""),
            "affected_route_name": route_name,
        },
    }


def _agent_map(scenario: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item.get("id") or ""): dict(item) for item in scenario.get("agents") or []}


def _agent_name(agents: dict[str, dict[str, Any]], agent_id: str) -> str:
    return str((agents.get(agent_id) or {}).get("name") or agent_id.replace("agent_", "").title())


def _clock(value: Any) -> str:
    minutes = parse_clock_minutes(value)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _shift_day4(value: Any, delta_minutes: int) -> str:
    minutes = max(0, min(23 * 60 + 59, parse_clock_minutes(value) + int(delta_minutes)))
    return f"DAY4 {minutes // 60:02d}:{minutes % 60:02d}"


def _strip_day(value: str) -> str:
    text = str(value or "").strip()
    if text.upper().startswith("DAY") and " " in text:
        return text.split(" ", 1)[1]
    return text

