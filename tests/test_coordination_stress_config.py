from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _scenario_route_ids() -> set[str]:
    payload = yaml.safe_load((ROOT / "data" / "scenarios" / "community_layout_v4_strict_format_only_fixed.yaml").read_text(encoding="utf-8"))
    return {route["id"] for route in payload["routes"]}


def test_coordination_stress_examples_use_real_route_ids_and_pickup_windows() -> None:
    route_ids = _scenario_route_ids()
    pickup = json.loads((ROOT / "examples" / "inject_pickup_coordination_stress.json").read_text(encoding="utf-8"))
    childcare = json.loads((ROOT / "examples" / "inject_childcare_pickup_stress.json").read_text(encoding="utf-8"))
    after_work = json.loads((ROOT / "examples" / "inject_after_work_connector_stress.json").read_text(encoding="utf-8"))

    for payload in [pickup, childcare, after_work]:
        for event in payload["events"]:
            for route_id in event.get("route_ids", []):
                assert route_id in route_ids

    assert pickup["expected_focus"]["responsibility_id"] == "resp_leo_pickup"
    assert pickup["expected_focus"]["time_window"] == "15:20-15:50"
    assert any(event.get("end_at", "") >= "2026-05-04T16:20:00" for event in pickup["events"])
    assert childcare["expected_focus"]["continue_until"] == "18:30"
