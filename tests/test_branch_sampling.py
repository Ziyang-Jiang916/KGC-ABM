from __future__ import annotations

import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SCENARIO = ROOT / "data" / "scenarios" / "community_layout_v4_strict_format_only_fixed_clean_schedule_v2.yaml"


def _scenario_ids() -> tuple[set[str], set[str], set[str]]:
    payload = yaml.safe_load(SCENARIO.read_text(encoding="utf-8"))
    routes = {str(item["id"]) for item in payload["routes"]}
    agents = {str(item["id"]) for item in payload["agents"]}
    responsibilities = {str(item["id"]) for item in payload["responsibilities"]}
    return routes, agents, responsibilities


def test_seeded_branch_selection_is_deterministic() -> None:
    from kgc_abm.experiments.branch_sampling import generate_branch_selection

    first = generate_branch_selection(
        scenario_path=SCENARIO,
        branches=[
            "A_route_disruption",
            "B_caregiver_unavailable",
            "C_public_claim_confirmation",
        ],
        seed=7,
        branch_day_label="DAY8",
    )
    second = generate_branch_selection(
        scenario_path=SCENARIO,
        branches=[
            "A_route_disruption",
            "B_caregiver_unavailable",
            "C_public_claim_confirmation",
        ],
        seed=7,
        branch_day_label="DAY8",
    )

    assert first["seed"] == 7
    assert first["selection_mode"] == "seeded-random"
    assert first["payloads"] == second["payloads"]
    assert first["selected"] == second["selected"]
    assert set(first["payloads"]) == {
        "A_route_disruption",
        "B_caregiver_unavailable",
        "C_public_claim_confirmation",
    }


def test_seeded_branch_selection_exposes_real_candidate_pools() -> None:
    from kgc_abm.experiments.branch_sampling import generate_branch_selection

    manifest = generate_branch_selection(
        scenario_path=SCENARIO,
        branches=[
            "A_route_disruption",
            "B_caregiver_unavailable",
            "C_public_claim_confirmation",
        ],
        seed=3,
    )

    assert len(manifest["candidate_pools"]["A_route_disruption"]) > 1
    assert len(manifest["candidate_pools"]["B_caregiver_unavailable"]) > 1
    assert len(manifest["candidate_pools"]["C_public_claim_confirmation"]["routes"]) > 1
    assert len(manifest["candidate_pools"]["C_public_claim_confirmation"]["public_sources"]) > 1


def test_generated_branch_payloads_reference_scenario_objects() -> None:
    from kgc_abm.experiments.branch_sampling import generate_branch_selection

    routes, agents, responsibilities = _scenario_ids()
    manifest = generate_branch_selection(
        scenario_path=SCENARIO,
        branches=[
            "A_route_disruption",
            "B_caregiver_unavailable",
            "C_public_claim_confirmation",
        ],
        seed=11,
    )
    payloads = manifest["payloads"]

    branch_a = payloads["A_route_disruption"]
    assert branch_a["route_id"] in routes
    assert set(branch_a["detour_routes"]).issubset(routes)

    branch_b = payloads["B_caregiver_unavailable"]
    assert branch_b["agent_id"] in agents
    assert branch_b["target_child_id"] in agents
    assert branch_b["target_responsibility_id"] in responsibilities
    assert branch_b["preferred_backup_agent_id"] in agents
    assert branch_b["target_child_name"] in branch_b["private_dm_text"]

    branch_c = payloads["C_public_claim_confirmation"]
    public = [event for event in branch_c["events"] if event["event_type"] == "public_post"][0]
    official = [
        event
        for event in branch_c["events"]
        if event["event_type"] == "official_post_and_route_disruption"
    ][0]
    assert public["sender_id"] in agents
    assert public["related_route_id"] in routes
    assert official["related_route_id"] == public["related_route_id"]
    assert official["route_disruption"]["route_id"] == public["related_route_id"]
    assert branch_c["affected_agent_id"] in agents
    assert set(branch_c["alternative_route_ids"]).issubset(routes)


def test_write_branch_selection_manifest(tmp_path: Path) -> None:
    from kgc_abm.experiments.branch_sampling import (
        generate_branch_selection,
        write_branch_selection_manifest,
    )

    manifest = generate_branch_selection(
        scenario_path=SCENARIO,
        branches=["A_route_disruption"],
        seed=5,
    )

    path = write_branch_selection_manifest(manifest, tmp_path)

    assert path == tmp_path / "branch_selection_manifest.json"
    assert json.loads(path.read_text(encoding="utf-8"))["seed"] == 5


def test_branch_b_message_context_uses_sampled_names() -> None:
    from kgc_abm.experiments.day4_branches import _branch_b_message_context

    context = _branch_b_message_context(
        {
            "agent_id": "agent_layla",
            "agent_name": "Layla",
            "target_child_id": "agent_yusuf",
            "target_child_name": "Yusuf",
        }
    )

    assert context["requester_name"] == "Layla"
    assert context["child_name"] == "Yusuf"
    assert context["pickup_place_name"] == "School"
