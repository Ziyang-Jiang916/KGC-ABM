import csv
import importlib.util
import json
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
BUILDER_PATH = ROOT / "viewer" / "tools" / "build_animation_bundle.py"


def load_builder():
    spec = importlib.util.spec_from_file_location("viewer_bundle_builder", BUILDER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_run_directory(tmp_path: Path) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    scenario = {
        "agents": [
            {
                "id": "agent_a",
                "name": "Alex",
                "household_id": "household_a",
                "home_place": "place_home",
                "work_place": "place_work",
                "archetype": "worker",
                "role_tags": ["adult"],
            }
        ]
    }
    (run_dir / "scenario_snapshot.yaml").write_text(
        yaml.safe_dump(scenario, sort_keys=False),
        encoding="utf-8",
    )
    write_csv(
        run_dir / "traces" / "agent_location_trace.csv",
        [
            "time",
            "day",
            "round",
            "agent_id",
            "current_place",
            "traveling",
            "travel_origin_place",
            "travel_destination_place",
            "travel_arrival_time",
            "travel_departure_time",
            "travel_route_ids",
            "active_task_id",
            "current_guardian",
            "escort_group_id",
            "unavailable_from",
            "unavailable_until",
            "unavailable_reason",
        ],
        [
            {
                "time": "2026-05-04T06:00:00",
                "day": "1",
                "round": "0",
                "agent_id": "agent_a",
                "current_place": "place_home",
                "traveling": "False",
                "travel_origin_place": "",
                "travel_destination_place": "",
                "travel_arrival_time": "",
                "travel_departure_time": "",
                "travel_route_ids": "[]",
                "active_task_id": "",
                "current_guardian": "",
                "escort_group_id": "",
                "unavailable_from": "",
                "unavailable_until": "",
                "unavailable_reason": "",
            }
        ],
    )
    write_csv(
        run_dir / "traces" / "travel_progress_trace.csv",
        [
            "agent_id",
            "child_id",
            "child_attached",
            "origin_place",
            "destination_place",
            "route_ids",
            "travel_started_at",
            "estimated_arrival_at",
            "task_name",
            "task_id",
            "escort_group_id",
        ],
        [],
    )
    write_csv(
        run_dir / "traces" / "communication_trace.csv",
        ["time", "message_id", "sender_id", "recipient_ids", "text", "channel"],
        [],
    )
    write_csv(
        run_dir / "traces" / "coordination_trace.csv",
        ["time", "coordination_id", "sender_id", "recipient_id", "status"],
        [],
    )
    return run_dir


def make_calibration(tmp_path: Path) -> Path:
    calibration_path = tmp_path / "map_calibration.json"
    calibration_path.write_text(
        json.dumps(
            {
                "image": {"path": "private-map-path.png", "width": 100, "height": 80},
                "places": {
                    "place_home": {
                        "label": "Home",
                        "stop": [10, 10],
                        "entry": [15, 15],
                        "spread_radius": 4,
                    },
                    "place_work": {
                        "label": "Work",
                        "stop": [90, 70],
                        "entry": [85, 65],
                        "spread_radius": 4,
                    },
                },
                "routes": {
                    "route_home_work": {
                        "source": "place_home",
                        "target": "place_work",
                        "polyline": [[15, 15], [50, 40], [85, 65]],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return calibration_path


def test_parse_route_list_accepts_python_list_and_pipe_values():
    builder = load_builder()

    assert builder.parse_route_list("['route_a', 'route_b']") == ["route_a", "route_b"]
    assert builder.parse_route_list("route_a|route_b") == ["route_a", "route_b"]
    assert builder.parse_route_list("") == []


def test_route_polyline_reverses_for_opposite_travel_direction():
    builder = load_builder()
    calibration = {
        "routes": {
            "route_home_work": {
                "source": "place_home",
                "target": "place_work",
                "polyline": [[10, 10], [20, 20], [30, 30]],
            }
        }
    }

    reverse = builder.route_polyline(
        calibration,
        "route_home_work",
        "place_work",
        "place_home",
    )

    assert reverse == [[30, 30], [20, 20], [10, 10]]


def test_build_bundle_uses_explicit_portable_inputs(tmp_path):
    builder = load_builder()
    run_dir = make_run_directory(tmp_path)
    calibration_path = make_calibration(tmp_path)
    output_path = tmp_path / "routine.json"

    bundle = builder.build_experiment_bundle(
        "routine",
        run_dir=run_dir,
        calibration_path=calibration_path,
        output_path=output_path,
    )
    written = json.loads(output_path.read_text(encoding="utf-8"))

    assert bundle["metadata"]["id"] == "routine"
    assert bundle["metadata"]["frameCount"] == 1
    assert "runDir" not in bundle["metadata"]
    assert bundle["map"]["path"] == "assets/community_map.png"
    assert bundle == written


def test_builder_source_has_no_external_project_dependencies():
    source = BUILDER_PATH.read_text(encoding="utf-8")

    assert "kgc_abm_map_annotator" not in source
    assert "chutu" not in source
    assert "PROJECT_ROOT" not in source
