import argparse
import json
import sys
from pathlib import Path

import pytest

from kgc_abm.cli import build_parser
from kgc_abm.config import RuntimeConfig


ROOT = Path(__file__).resolve().parents[1]


def _command_names(parser: argparse.ArgumentParser) -> set[str]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return set(action.choices)
    return set()


def test_formal_7day_reproduction_config_is_public_and_loadable() -> None:
    config_path = ROOT / "configs" / "formal_7day_llm_clean_schedule_v2_highbudget.yaml"
    assert config_path.is_file()

    config = RuntimeConfig.from_yaml(config_path)

    assert config.simulation.days == 7
    assert config.simulation.run_name == "formal_7day_llm_clean_schedule_v2_highbudget"
    assert config.llm.enabled is True
    assert config.llm.provider == "openai_compatible"
    assert (ROOT / config.scenario_path).is_file()


def test_public_cli_exposes_day8_reproduction_without_ablation_or_figure_commands() -> None:
    commands = _command_names(build_parser())

    assert "run-day8-branches" in commands
    assert "build-branchc-social-trust-evidence-pack" in commands
    assert "run-ablation" not in commands
    assert "run-ablation-interview-probes" not in commands
    assert "render-figure1-event-impact" not in commands
    assert "render-figure2-consensus" not in commands
    assert "render-figure3-overlay" not in commands


def test_day8_branch_parser_defaults_match_public_reproduction_contract() -> None:
    args = build_parser().parse_args(
        [
            "run-day8-branches",
            "--base-checkpoint",
            "outputs/rc3_4_step5_real_base/checkpoints/checkpoint_day_07_end.json",
            "--config",
            "configs/formal_7day_llm_clean_schedule_v2_highbudget.yaml",
            "--out",
            "outputs/reproduction_branches",
        ]
    )

    assert args.command == "run-day8-branches"
    assert args.branch_day_label == "DAY8"
    assert args.branch_output_prefix == "day8"
    assert args.selection_mode == "fixed"
    assert args.selection_seed is None
    assert args.branch_payloads is None
    assert args.branches == [
        "A_route_disruption",
        "B_caregiver_unavailable",
        "C_public_claim_confirmation",
    ]


def test_day8_branch_parser_rejects_internal_c2_branch_names() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            [
                "run-day8-branches",
                "--base-checkpoint",
                "outputs/base/checkpoints/checkpoint_day_07_end.json",
                "--config",
                "configs/formal_7day_llm_clean_schedule_v2_highbudget.yaml",
                "--out",
                "outputs/reproduction_branches",
                "--branches",
                "C2_public_official_claim_interview_response",
            ]
        )


def test_day8_branch_parser_accepts_seeded_random_selection() -> None:
    args = build_parser().parse_args(
        [
            "run-day8-branches",
            "--base-checkpoint",
            "outputs/base/checkpoints/checkpoint_day_07_end.json",
            "--config",
            "configs/formal_7day_llm_clean_schedule_v2_highbudget.yaml",
            "--out",
            "outputs/reproduction_branches",
            "--branches",
            "A_route_disruption",
            "C_public_claim_confirmation",
            "--selection-mode",
            "seeded-random",
            "--selection-seed",
            "13",
        ]
    )

    assert args.selection_mode == "seeded-random"
    assert args.selection_seed == 13
    assert args.branches == ["A_route_disruption", "C_public_claim_confirmation"]


def test_day8_branch_cli_generates_seeded_random_payloads(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import kgc_abm.experiments.day4_branches as day4_branches
    from kgc_abm.cli import main

    captured: dict[str, object] = {}

    def fake_run_day4_branches(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {
            "branches": [
                {
                    "branch": "A_route_disruption",
                    "branch_dir": str(tmp_path / "day8_A_route_disruption"),
                }
            ]
        }

    monkeypatch.setattr(day4_branches, "run_day4_branches", fake_run_day4_branches)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kgc-abm",
            "run-day8-branches",
            "--base-checkpoint",
            "outputs/base/checkpoints/checkpoint_day_07_end.json",
            "--config",
            "configs/formal_7day_llm_clean_schedule_v2_highbudget.yaml",
            "--out",
            str(tmp_path),
            "--branches",
            "A_route_disruption",
            "--selection-mode",
            "seeded-random",
            "--selection-seed",
            "17",
            "--skip-branchc-evidence-pack",
        ],
    )

    main()

    branch_payloads = captured["branch_payloads"]
    assert isinstance(branch_payloads, dict)
    assert branch_payloads["A_route_disruption"]["route_id"].startswith("route_")
    manifest_path = tmp_path / "branch_selection_manifest.json"
    assert manifest_path.is_file()
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["seed"] == 17


def test_canonical_branch_c_maps_to_rc35_social_trust_runtime() -> None:
    from kgc_abm.experiments.branchc2_public_official import (
        branchc_formal_social_trust_payload,
    )
    from kgc_abm.experiments.day4_branches import default_branch_payloads

    payload = default_branch_payloads()["C_public_claim_confirmation"]
    formal = branchc_formal_social_trust_payload(payload)

    assert formal["branch_id"] == "day4_C_public_claim_confirmation"
    assert formal["formal_public_claim_id"] == "claim_day4_C_tree_public"
    assert formal["formal_official_claim_id"] == "claim_day4_C_tree_official"
    assert formal["affected_route_id"] == "route_north_office"
    assert formal["alternative_route_ids"] == [
        "route_north_school",
        "route_school_market",
        "route_office_market",
    ]


def test_branch_c_formal_mapper_respects_sampled_payload_fields() -> None:
    from kgc_abm.experiments.branchc2_public_official import (
        branchc_formal_social_trust_payload,
    )
    from kgc_abm.experiments.day4_branches import default_branch_payloads

    payload = default_branch_payloads()["C_public_claim_confirmation"]
    payload["affected_agent_id"] = "agent_fiona"
    payload["preferred_control_agent_id"] = "agent_nora"
    payload["alternative_route_ids"] = ["route_north_school", "route_school_market"]
    payload["events"][0]["sender_id"] = "agent_marta"

    formal = branchc_formal_social_trust_payload(payload)

    assert formal["source_agent_id"] == "agent_marta"
    assert formal["affected_agent_id"] == "agent_fiona"
    assert formal["preferred_control_agent_id"] == "agent_nora"
    assert formal["alternative_route_ids"] == ["route_north_school", "route_school_market"]
    assert formal["execution_check"]["agent_id"] == "agent_fiona"
    assert any(
        item["agent_id"] == "agent_fiona" and "Marta" in item["question"]
        for item in formal["interviews"]
    )


def test_branch_c_formal_apply_injects_sampled_runtime_focus(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import kgc_abm.experiments.branchc2_public_official as branchc
    from kgc_abm.experiments.day4_branches import default_branch_payloads

    payload = default_branch_payloads()["C_public_claim_confirmation"]
    payload["affected_agent_id"] = "agent_fiona"
    payload["alternative_route_ids"] = ["route_north_school", "route_school_market"]

    captured: dict[str, object] = {}

    def fake_runtime(simulation: object, formal_payload: dict[str, object], branch_day_start: object, branch_dir: object) -> dict[str, object]:
        captured["payload"] = formal_payload
        captured["focal_agent_id"] = branchc.FOCAL_AGENT_ID
        captured["alternative_route_ids"] = list(branchc.OMAR_ALT_ROUTE)
        return {}

    monkeypatch.setattr(branchc, "apply_branchc2_public_official_claim_response", fake_runtime)

    branchc.apply_branchc_formal_social_trust_claim_response(
        simulation=object(),
        payload=payload,
        branch_day_start=object(),
        branch_dir=tmp_path,
    )

    assert captured["focal_agent_id"] == "agent_fiona"
    assert captured["alternative_route_ids"] == ["route_north_school", "route_school_market"]
    assert branchc.FOCAL_AGENT_ID == "agent_omar"
    assert branchc.OMAR_ALT_ROUTE == ["route_north_school", "route_school_market", "route_office_market"]


def test_branchc_evidence_pack_target_uses_branch_output_directory(tmp_path: Path) -> None:
    from kgc_abm.cli import _branchc_evidence_pack_targets

    branch_c_dir = tmp_path / "day8_C_public_claim_confirmation"
    manifest = {
        "branches": [
            {
                "branch": "A_route_disruption",
                "branch_dir": str(tmp_path / "day8_A_route_disruption"),
            },
            {
                "branch": "C_public_claim_confirmation",
                "branch_dir": str(branch_c_dir),
            },
        ]
    }

    assert _branchc_evidence_pack_targets(manifest) == [
        (branch_c_dir, branch_c_dir / "final_evidence_pack")
    ]


def test_branchc_evidence_pack_uses_randomized_branch_context(tmp_path: Path, monkeypatch) -> None:
    import kgc_abm.experiments.branchc2_public_official as branchc

    run_dir = tmp_path / "day8_C_public_claim_confirmation"
    out_dir = run_dir / "final_evidence_pack"
    run_dir.mkdir()
    (run_dir / "branch_manifest.json").write_text(
        json.dumps(
            {
                "applied_payload": {
                    "branch_id": "day4_C_public_claim_confirmation",
                    "affected_agent_id": "agent_daniel",
                    "preferred_control_agent_id": "agent_riya",
                    "affected_route_id": "route_school_market",
                    "alternative_route_ids": [
                        "route_north_office",
                        "route_north_school",
                        "route_south_school",
                    ],
                    "events": [
                        {
                            "event_id": "day4_C_public_claim_route_school_market",
                            "event_type": "public_post",
                            "sender_id": "agent_fiona",
                            "claim_id": "claim_day4_C_route_school_market_public",
                            "related_route_id": "route_school_market",
                        },
                        {
                            "event_id": "day4_C_official_confirmation_route_school_market",
                            "event_type": "official_post_and_route_disruption",
                            "claim_id": "claim_day4_C_route_school_market_official",
                            "related_route_id": "route_school_market",
                            "route_disruption": {"route_id": "route_school_market"},
                        },
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    captured = {}

    def fake_build(run_dir_arg, out_dir_arg):
        Path(out_dir_arg).mkdir(parents=True, exist_ok=True)
        captured["affected_route_id"] = branchc.AFFECTED_ROUTE_ID
        captured["focal_agent_id"] = branchc.FOCAL_AGENT_ID
        captured["public_source_agent_id"] = branchc.PUBLIC_SOURCE_AGENT_ID
        captured["alternative_route_ids"] = list(branchc.OMAR_ALT_ROUTE)
        return {"blocking_issues": []}

    monkeypatch.setattr(branchc, "build_branchc2_final_evidence_pack", fake_build)

    manifest = branchc.build_branchc_formal_social_trust_evidence_pack(run_dir, out_dir)

    assert captured == {
        "affected_route_id": "route_school_market",
        "focal_agent_id": "agent_daniel",
        "public_source_agent_id": "agent_fiona",
        "alternative_route_ids": [
            "route_north_office",
            "route_north_school",
            "route_south_school",
        ],
    }
    assert manifest["branch_name"] == "C_public_claim_confirmation"
    assert branchc.FOCAL_AGENT_ID == "agent_omar"
    assert branchc.AFFECTED_ROUTE_ID == "route_north_office"


def test_branchc_packet_summary_uses_focal_agent_not_omar(tmp_path: Path, monkeypatch) -> None:
    import kgc_abm.experiments.branchc2_public_official as branchc

    monkeypatch.setattr(branchc, "FOCAL_AGENT_ID", "agent_daniel")
    monkeypatch.setattr(branchc, "AFFECTED_ROUTE_ID", "route_school_market")
    monkeypatch.setattr(
        branchc,
        "OMAR_ALT_ROUTE",
        ["route_north_office", "route_north_school", "route_south_school"],
    )
    packet_dir = tmp_path / "interview_packets"
    trace_dir = tmp_path / "traces"
    packet_dir.mkdir()
    trace_dir.mkdir()
    for phase, official_visible in [
        ("public_only_pre_official", False),
        ("post_official_confirmation", True),
    ]:
        (packet_dir / f"agent_daniel_{phase}.json").write_text(
            json.dumps(
                {
                    "agent_id": "agent_daniel",
                    "phase": phase,
                    "as_of_time": "2026-05-11T07:50:00",
                    "output": {
                        "public_claim_visible": True,
                        "official_claim_visible": official_visible,
                        "uses_claim_in_plan": official_visible,
                        "would_change_route": official_visible,
                    },
                }
            ),
            encoding="utf-8",
        )
    (trace_dir / "travel_progress_trace.csv").write_text(
        "\n".join(
            [
                "time,agent_id,event,selected_route_ids,affected_route_avoided",
                "2026-05-11T08:00:00,agent_daniel,branchC_route_execution_verified,route_north_office|route_north_school|route_south_school,true",
            ]
        ),
        encoding="utf-8",
    )

    focal_summary, _, _ = branchc._summaries_from_packets(tmp_path, "agent_riya")

    assert focal_summary["agent_id"] == "agent_daniel"
    assert focal_summary["official_stage_official_claim_visible"] is True
    assert focal_summary["affected_route_avoided"] is True


def test_branchc_social_trust_audit_counts_focal_actual_reroute(tmp_path: Path, monkeypatch) -> None:
    import kgc_abm.experiments.branchc2_public_official as branchc

    monkeypatch.setattr(branchc, "FOCAL_AGENT_ID", "agent_daniel")
    (tmp_path / "social_trust_evidence_trace.csv").write_text("", encoding="utf-8")
    (tmp_path / "all_adult_claim_exposure_response_trace.csv").write_text(
        "\n".join(
            [
                "time,stage,agent_id,agent_name,claim_id,claim_visible_to_agent,source_type,claim_status,route_task_relevance,affected_route_id,candidate_route_ids,selected_route_ids,used_claim_in_plan,official_claim_used,preliminary_adjustment,official_adoption,changed_route,selected_response_action",
                "2026-05-11T07:50:00,official,agent_daniel,Daniel,claim_day4_C_route_school_market_official,true,official,supported,direct_route_affected,route_school_market,route_school_market|route_north_office,route_north_office|route_north_school|route_south_school,true,true,false,true,true,adopt_and_revise_route_after_official_confirmation",
            ]
        ),
        encoding="utf-8",
    )

    counts = branchc._build_all_adult_social_trust_response_audit(tmp_path)

    assert counts["actual_reroute_verified_count"] == 1


def test_branch_event_templates_for_reproduction_are_public() -> None:
    for name in [
        "day4_A_south_school_congestion.json",
        "day4_B_mei_clinic_late_shift.json",
        "day4_C_public_claim_confirmation.json",
    ]:
        assert (ROOT / "examples" / name).is_file()


def test_branch_c_example_matches_formal_default_sender() -> None:
    payload = json.loads(
        (ROOT / "examples" / "day4_C_public_claim_confirmation.json").read_text(
            encoding="utf-8"
        )
    )
    official = [
        event
        for event in payload["events"]
        if event["event_type"] == "official_post_and_route_disruption"
    ][0]

    assert official["sender_id"] == "system_official"
    assert payload["template_usage"] == "branch_payload_template"
