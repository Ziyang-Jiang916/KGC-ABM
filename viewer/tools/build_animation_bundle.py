from __future__ import annotations

import argparse
import ast
import csv
import json
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as exc:  # pragma: no cover - local environment has PyYAML
    raise SystemExit("PyYAML is required to read scenario_snapshot.yaml") from exc


VIEWER_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_PATH = VIEWER_ROOT / "experiments.json"
DEFAULT_CALIBRATION_PATH = VIEWER_ROOT / "assets" / "map_calibration.json"
HOUSEHOLD_COLORS = [
    "#3f7fdb",
    "#e8753f",
    "#51a45f",
    "#b65ac8",
    "#d6a83f",
    "#47a6a6",
    "#d95472",
    "#6b7fd7",
]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def parse_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def parse_route_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        values: list[str] = []
        for item in value:
            values.extend(parse_route_list(item))
        return values

    text = str(value).strip()
    if not text or text in {"[]", "[[]]"}:
        return []

    if "|" in text and not text.startswith("["):
        return [item.strip().strip("'\"") for item in text.split("|") if item.strip()]

    if text.startswith("["):
        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            parsed = None
        if isinstance(parsed, (list, tuple)):
            return parse_route_list(parsed)

    cleaned = text.strip("[]").strip().strip("'\"")
    if not cleaned:
        return []
    if "," in cleaned:
        return [item.strip().strip("'\"") for item in cleaned.split(",") if item.strip()]
    return [cleaned]


def parse_agent_list(value: str) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def iso_or_empty(*values: str | None) -> str:
    for value in values:
        if value:
            return value
    return ""


def get_trace_path(run_dir: Path, filename: str) -> Path:
    direct = run_dir / "traces" / filename
    if direct.exists():
        return direct
    evidence = run_dir / "final_evidence_pack" / filename
    if evidence.exists():
        return evidence
    return direct


def load_experiments() -> dict[str, dict[str, Any]]:
    data = read_json(EXPERIMENTS_PATH)
    return {item["id"]: item for item in data["experiments"]}


def normalized_calibration(calibration_path: Path) -> dict[str, Any]:
    calibration = read_json(calibration_path)
    image = dict(calibration["image"])
    image["path"] = "assets/community_map.png"
    calibration["image"] = image
    return calibration


def build_agents(scenario: dict[str, Any]) -> dict[str, dict[str, Any]]:
    household_colors: dict[str, str] = {}
    agents: dict[str, dict[str, Any]] = {}

    for agent in scenario.get("agents", []):
        household_id = agent.get("household_id", "")
        if household_id and household_id not in household_colors:
            household_colors[household_id] = HOUSEHOLD_COLORS[len(household_colors) % len(HOUSEHOLD_COLORS)]

        role_tags = agent.get("role_tags", []) or []
        archetype = agent.get("archetype", "")
        is_child = "child" in role_tags or "child" in str(archetype)
        agents[agent["id"]] = {
            "id": agent["id"],
            "name": agent.get("name", agent["id"]),
            "householdId": household_id,
            "homePlace": agent.get("home_place", ""),
            "workPlace": agent.get("work_place", ""),
            "archetype": archetype,
            "roleTags": role_tags,
            "isChild": is_child,
            "color": household_colors.get(household_id, "#6b7280"),
        }
    return agents


def build_frames(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    frames: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for row in rows:
        time = row.get("time", "")
        if not time:
            continue
        frame = frames.setdefault(
            time,
            {
                "time": time,
                "day": int(row.get("day") or row.get("day_index") or 0),
                "round": int(row.get("round") or 0),
                "agents": {},
            },
        )
        frame["agents"][row["agent_id"]] = {
            "place": row.get("current_place", ""),
            "traveling": parse_bool(row.get("traveling")),
            "originPlace": row.get("travel_origin_place", ""),
            "destinationPlace": row.get("travel_destination_place", ""),
            "arrivalTime": row.get("travel_arrival_time", ""),
            "departureTime": row.get("travel_departure_time", ""),
            "routeIds": parse_route_list(row.get("travel_route_ids", "")),
            "activeTaskId": row.get("active_task_id", ""),
            "guardianId": row.get("current_guardian", ""),
            "escortGroupId": row.get("escort_group_id", ""),
            "unavailableFrom": row.get("unavailable_from", ""),
            "unavailableUntil": row.get("unavailable_until", ""),
            "unavailableReason": row.get("unavailable_reason", ""),
        }
    return list(frames.values())


def route_polyline(calibration: dict[str, Any], route_id: str, origin_place: str, destination_place: str) -> list[list[float]]:
    route = calibration.get("routes", {}).get(route_id, {})
    polyline = [list(point) for point in route.get("polyline", [])]
    if route.get("source") == origin_place and route.get("target") == destination_place:
        return polyline
    if route.get("source") == destination_place and route.get("target") == origin_place:
        return list(reversed(polyline))
    return polyline


def build_segment_polyline(
    calibration: dict[str, Any],
    route_ids: list[str],
    origin_place: str,
    destination_place: str,
) -> list[list[float]]:
    places = calibration.get("places", {})
    routes = calibration.get("routes", {})
    points: list[list[float]] = []

    if origin_place in places:
        points.append(list(places[origin_place].get("stop", places[origin_place].get("entry", [0, 0]))))
        points.append(list(places[origin_place].get("entry", places[origin_place].get("stop", [0, 0]))))

    current = origin_place
    for route_id in route_ids:
        route = routes.get(route_id, {})
        if route.get("source") == current:
            segment = [list(point) for point in route.get("polyline", [])]
            current = route.get("target", current)
        elif route.get("target") == current:
            segment = [list(point) for point in reversed(route.get("polyline", []))]
            current = route.get("source", current)
        elif route.get("target") == destination_place:
            segment = [list(point) for point in route.get("polyline", [])]
            current = route.get("target", current)
        elif route.get("source") == destination_place:
            segment = [list(point) for point in reversed(route.get("polyline", []))]
            current = route.get("source", current)
        else:
            segment = [list(point) for point in route.get("polyline", [])]
            current = route.get("target", current)

        for point in segment:
            if not points or point != points[-1]:
                points.append(point)

    if destination_place in places:
        for point in [
            places[destination_place].get("entry", places[destination_place].get("stop", [0, 0])),
            places[destination_place].get("stop", places[destination_place].get("entry", [0, 0])),
        ]:
            point_list = list(point)
            if not points or point_list != points[-1]:
                points.append(point_list)

    return points


def build_travel_segments(
    rows: list[dict[str, str]],
    calibration: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str, str, tuple[str, ...]]] = set()

    for row in rows:
        start_time = iso_or_empty(row.get("travel_started_at"), row.get("time"))
        end_time = iso_or_empty(row.get("arrival_time"), row.get("estimated_arrival_at"), row.get("new_estimated_arrival_at"))
        origin = row.get("origin_place") or row.get("from_place") or row.get("beneficiary_place_before") or ""
        destination = row.get("destination_place") or row.get("to_place") or row.get("beneficiary_place_after") or ""
        route_ids = parse_route_list(row.get("route_ids") or row.get("route_id") or "")
        agent_id = row.get("agent_id", "")

        if not agent_id or not start_time or not end_time or not origin or not destination:
            continue
        if start_time == end_time:
            continue

        key = (agent_id, start_time, end_time, origin, destination, tuple(route_ids))
        if key in seen:
            continue
        seen.add(key)

        segment = {
            "id": f"travel_{len(segments) + 1:05d}",
            "agentId": agent_id,
            "taskId": row.get("task_id", ""),
            "taskName": row.get("task_name", ""),
            "taskType": row.get("task_type", ""),
            "startTime": start_time,
            "endTime": end_time,
            "originPlace": origin,
            "destinationPlace": destination,
            "routeIds": route_ids,
            "childId": row.get("child_id", ""),
            "childAttached": parse_bool(row.get("child_attached")),
            "escortGroupId": row.get("escort_group_id", ""),
            "coordinationId": row.get("coordination_id", ""),
            "replanned": parse_bool(row.get("travel_replanned")),
            "replanReason": row.get("travel_replan_reason", ""),
        }
        if calibration is not None:
            segment["polyline"] = build_segment_polyline(calibration, route_ids, origin, destination)
        segments.append(segment)

    return segments


def build_messages(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for row in rows:
        time = iso_or_empty(row.get("sim_time"), row.get("created_at"), row.get("created_at_sim_time"))
        text = row.get("text", "")
        if not time or not text:
            continue
        source_type = row.get("source_type", "")
        sender_id = row.get("sender_id", "")
        messages.append(
            {
                "id": row.get("message_id") or f"message_{len(messages) + 1}",
                "time": time,
                "type": row.get("message_type", ""),
                "visibility": row.get("visibility", ""),
                "senderId": sender_id,
                "recipientIds": parse_agent_list(row.get("recipient_ids", "")),
                "deliveredTo": parse_agent_list(row.get("delivered_to", "")),
                "readBy": parse_agent_list(row.get("read_by", "")),
                "channelId": row.get("channel_id", ""),
                "text": text,
                "claimId": row.get("claim_id", ""),
                "sourceType": source_type or ("official" if sender_id == "system_official" else ""),
            }
        )
    return messages


def agent_display_name(agent_id: str) -> str:
    value = (agent_id or "").removeprefix("agent_").replace("_", " ").strip()
    return value.title() if value else "the child"


def build_coordination_response_messages(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for row in rows:
        trigger_type = row.get("trigger_type", "")
        status = row.get("new_status") or row.get("outcome", "")
        if trigger_type != "coordination_response" or status != "accepted":
            continue

        time = iso_or_empty(row.get("sim_time"), row.get("time"))
        sender_id = row.get("target_agent_id") or row.get("target_id", "")
        requester_id = row.get("requester_id") or row.get("source_agent_id", "")
        coordination_id = row.get("coordination_id", "")
        if not time or not sender_id or not requester_id:
            continue

        key = (coordination_id, time, sender_id)
        if key in seen:
            continue
        seen.add(key)

        child_name = agent_display_name(row.get("beneficiary_id", ""))
        messages.append(
            {
                "id": f"coordination_reply_{coordination_id}_{len(messages) + 1}",
                "time": time,
                "type": "DirectMessage",
                "visibility": "private",
                "senderId": sender_id,
                "recipientIds": [requester_id],
                "deliveredTo": [requester_id],
                "readBy": [requester_id],
                "channelId": "",
                "text": f"OK, I will pick {child_name} up.",
                "claimId": "",
                "sourceType": "coordination_response",
            }
        )
    return messages


def build_coordination_events(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for row in rows:
        time = iso_or_empty(row.get("sim_time"), row.get("time"))
        status = row.get("new_status") or row.get("outcome") or row.get("trigger_type")
        key = (row.get("coordination_id", ""), time, status)
        if not time or key in seen:
            continue
        seen.add(key)
        events.append(
            {
                "id": f"coord_{len(events) + 1:04d}",
                "time": time,
                "coordinationId": row.get("coordination_id", ""),
                "type": row.get("trigger_type", ""),
                "status": status,
                "outcome": row.get("outcome", ""),
                "sourceAgentId": row.get("source_agent_id") or row.get("requester_id", ""),
                "targetAgentId": row.get("target_agent_id") or row.get("target_id", ""),
                "beneficiaryId": row.get("beneficiary_id", ""),
                "messageId": row.get("message_id") or row.get("communication_id", ""),
                "deadline": row.get("deadline", ""),
                "taskName": row.get("task_name", ""),
                "note": row.get("note") or row.get("notes", ""),
            }
        )
    return events


def build_route_events(experiment: dict[str, Any], run_dir: Path) -> list[dict[str, Any]]:
    kind = experiment["kind"]
    if kind == "route_disruption":
        audit_rows = read_csv(run_dir / "day4_A_route_response_audit.csv")
        decisions = []
        seen_decisions: set[tuple[str, str, str]] = set()
        for row in audit_rows:
            key = (row.get("agent_id", ""), row.get("task_id", ""), row.get("decision_id", ""))
            if key in seen_decisions:
                continue
            seen_decisions.add(key)
            decisions.append(
                {
                    "agentId": row.get("agent_id", ""),
                    "taskId": row.get("task_id", ""),
                    "originPlace": row.get("origin_place", ""),
                    "destinationPlace": row.get("destination_place", ""),
                    "directRouteId": row.get("direct_route_id", ""),
                    "directRouteDisrupted": parse_bool(row.get("direct_route_disrupted")),
                    "selectedRouteIds": parse_route_list(row.get("selected_route_ids", "")),
                    "alternativeRouteIds": parse_route_list(row.get("alternative_route_ids", "")),
                    "usedEventInDecision": parse_bool(row.get("used_event_in_decision")),
                    "notes": row.get("notes", ""),
                }
            )
        return [
            {
                "id": "day8_a_south_school_disruption",
                "type": "route_disruption",
                "label": "South Homes to School disruption",
                "startTime": "2026-05-11T07:10:00",
                "endTime": "2026-05-11T08:45:00",
                "routeId": "route_south_school",
                "reliability": 0.25,
                "travelTimeMultiplier": 4.0,
                "description": "Reliability drops on the South Homes to School link; affected agents evaluate detours.",
                "decisions": decisions,
            }
        ]
    if kind == "claim_confirmation":
        return [
            {
                "id": "day8_c_north_office_confirmed",
                "type": "official_route_disruption",
                "label": "North Homes to Office Hub confirmed disruption",
                "startTime": "2026-05-11T07:40:00",
                "endTime": "2026-05-11T09:30:00",
                "routeId": "route_north_office",
                "description": "Official confirmation converts the public claim into route-relevant planning evidence.",
            }
        ]
    return []


def build_claim_events(experiment: dict[str, Any], run_dir: Path) -> list[dict[str, Any]]:
    if experiment["kind"] != "claim_confirmation":
        return []

    response_rows = read_csv(run_dir / "all_adult_social_trust_response_summary.csv")
    responses_by_claim: dict[str, list[dict[str, Any]]] = {}
    for row in response_rows:
        responses_by_claim.setdefault(row.get("claim_id", ""), []).append(
            {
                "agentId": row.get("agent_id", ""),
                "agentName": row.get("agent_name", ""),
                "stage": row.get("stage", ""),
                "sourceType": row.get("source_type", ""),
                "routeRelevance": row.get("route_relevance", ""),
                "taskRelevance": row.get("task_relevance", ""),
                "selectedAction": row.get("selected_response_action", ""),
                "changedRoute": parse_bool(row.get("changed_route")),
                "formalRouteChanged": parse_bool(row.get("formal_route_changed")),
                "preliminaryAdjustment": parse_bool(row.get("preliminary_adjustment")),
                "usesClaimInPlan": parse_bool(row.get("uses_claim_in_plan")),
                "supportLevel": row.get("policy_support_level", ""),
                "rationale": row.get("rationale_summary", ""),
            }
        )

    claim_rows = read_csv(run_dir / "claim_timeline.csv")
    events = []
    for row in claim_rows:
        claim_id = row.get("claim_id", "")
        events.append(
            {
                "id": claim_id,
                "time": row.get("claim_visible_from") or row.get("event_time", ""),
                "sourceType": row.get("claim_source_type") or row.get("source_type", ""),
                "status": row.get("claim_status") or row.get("status", ""),
                "messageId": row.get("message_id", ""),
                "routeId": row.get("route_id") or row.get("related_route_id", ""),
                "proposition": row.get("proposition", ""),
                "supports": row.get("supports_or_supported_by", ""),
                "responses": responses_by_claim.get(claim_id, []),
            }
        )
    return events


def build_scripted_chapters(experiment: dict[str, Any]) -> list[dict[str, str]]:
    if experiment["kind"] == "routine":
        return [
            {
                "id": "routine_morning",
                "title": "Morning school drop-off and commute",
                "startTime": "2026-05-04T07:20:00",
                "endTime": "2026-05-04T09:00:00",
                "summary": "Families leave home, children are escorted to School, and adults continue to work locations.",
            },
            {
                "id": "routine_evening",
                "title": "Pickup and return-home rhythm",
                "startTime": "2026-05-04T16:30:00",
                "endTime": "2026-05-04T19:30:00",
                "summary": "After-school pickup and work return trips bring agents back to residential clusters.",
            },
        ]
    if experiment["kind"] == "route_disruption":
        return [
            {
                "id": "branch_a_disruption",
                "title": "Route disruption enters the graph",
                "startTime": "2026-05-11T07:10:00",
                "endTime": "2026-05-11T08:45:00",
                "summary": "The South Homes to School route is down-weighted and affected agents evaluate detours.",
            },
            {
                "id": "branch_a_recovery",
                "title": "Expired constraint becomes history",
                "startTime": "2026-05-11T08:45:00",
                "endTime": "2026-05-11T10:00:00",
                "summary": "The disruption is preserved as trace evidence without forcing later mechanical avoidance.",
            },
        ]
    if experiment["kind"] == "caregiver_handoff":
        return [
            {
                "id": "branch_b_private_dm",
                "title": "Mei requests backup pickup",
                "startTime": "2026-05-11T16:40:00",
                "endTime": "2026-05-11T16:55:00",
                "summary": "Mei is constrained at Community Clinic and sends a private pickup request to Jun.",
            },
            {
                "id": "branch_b_handoff",
                "title": "Jun accepts and escorts Ava home",
                "startTime": "2026-05-11T16:55:00",
                "endTime": "2026-05-11T17:25:00",
                "summary": "Jun commits the delegated task, picks up Ava from School, and escorts her home.",
            },
        ]
    return [
        {
            "id": "branch_c_public_claim",
            "title": "Public witness claim",
            "startTime": "2026-05-11T07:30:00",
            "endTime": "2026-05-11T07:40:00",
            "summary": "Diego posts a tentative public claim; agents treat it according to source relation and task relevance.",
        },
        {
            "id": "branch_c_official_confirmation",
            "title": "Official confirmation changes planning evidence",
            "startTime": "2026-05-11T07:40:00",
            "endTime": "2026-05-11T09:30:00",
            "summary": "The official update confirms the affected route and route-relevant agents revise or avoid candidates.",
        },
    ]


def build_experiment_bundle(
    experiment_id: str,
    *,
    run_dir: Path,
    calibration_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    experiments = load_experiments()
    if experiment_id not in experiments:
        raise KeyError(f"Unknown experiment id: {experiment_id}")

    experiment = experiments[experiment_id]
    run_dir = Path(run_dir)
    calibration_path = Path(calibration_path)
    output_path = Path(output_path)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    if not calibration_path.is_file():
        raise FileNotFoundError(f"Calibration file not found: {calibration_path}")

    calibration = normalized_calibration(calibration_path)
    scenario = read_yaml(run_dir / "scenario_snapshot.yaml")

    location_rows = read_csv(get_trace_path(run_dir, "agent_location_trace.csv"))
    travel_rows = read_csv(get_trace_path(run_dir, "travel_progress_trace.csv"))
    message_rows = read_csv(get_trace_path(run_dir, "communication_trace.csv"))
    coordination_rows = read_csv(get_trace_path(run_dir, "coordination_trace.csv"))

    frames = build_frames(location_rows)
    agents = build_agents(scenario)
    travel_segments = build_travel_segments(travel_rows, calibration)
    messages = build_messages(message_rows) + build_coordination_response_messages(coordination_rows)
    messages.sort(key=lambda item: (item["time"], item["id"]))
    coordination_events = build_coordination_events(coordination_rows)
    route_events = build_route_events(experiment, run_dir)
    claim_events = build_claim_events(experiment, run_dir)

    start_time = experiment.get("defaultStartTime") or (frames[0]["time"] if frames else "")
    end_time = experiment.get("defaultEndTime") or (frames[-1]["time"] if frames else "")

    bundle = {
        "version": 1,
        "metadata": {
            "id": experiment_id,
            "label": experiment["label"],
            "kind": experiment["kind"],
            "startTime": frames[0]["time"] if frames else start_time,
            "endTime": frames[-1]["time"] if frames else end_time,
            "defaultStartTime": start_time,
            "defaultEndTime": end_time,
            "frameCount": len(frames),
            "agentCount": len(agents),
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "sourceFiles": [
                "scenario_snapshot.yaml",
                "traces/agent_location_trace.csv",
                "traces/travel_progress_trace.csv",
                "traces/communication_trace.csv",
                "traces/coordination_trace.csv",
            ],
        },
        "map": calibration["image"],
        "places": calibration["places"],
        "routes": calibration["routes"],
        "agents": agents,
        "frames": frames,
        "travelSegments": travel_segments,
        "messages": messages,
        "coordinationEvents": coordination_events,
        "routeEvents": route_events,
        "claimEvents": claim_events,
        "scriptedChapters": build_scripted_chapters(experiment),
    }

    write_json(output_path, bundle)
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Build KGC-ABM animation viewer bundles.")
    parser.add_argument("--experiment", required=True, help="Experiment id from viewer/experiments.json.")
    parser.add_argument("--run-dir", required=True, help="Simulation output directory for this experiment.")
    parser.add_argument(
        "--calibration",
        default=str(DEFAULT_CALIBRATION_PATH),
        help="Map calibration JSON. Defaults to viewer/assets/map_calibration.json.",
    )
    parser.add_argument("--output", required=True, help="Animation bundle output JSON path.")
    args = parser.parse_args()

    output_path = Path(args.output)
    bundle = build_experiment_bundle(
        args.experiment,
        run_dir=Path(args.run_dir),
        calibration_path=Path(args.calibration),
        output_path=output_path,
    )
    print(
        f"built {args.experiment}: {len(bundle['frames'])} frames, "
        f"{len(bundle['travelSegments'])} travels -> {output_path}"
    )


if __name__ == "__main__":
    main()
