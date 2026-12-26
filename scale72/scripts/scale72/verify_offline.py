"""API-free 72-resident smoke checks for each isolated system source tree."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml


REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=("kgc_abm",), default="kgc_abm")
    args = parser.parse_args()
    package_root = REPO
    sys.path.insert(0, str(package_root))
    from kgc_abm.sim.engine import KGCSimulation
    from kgc_abm.experiments.day4_branches import default_branch_payloads, _apply_branch, _write_day4_c_claim_response_summary
    from kgc_abm.experiments.branchc2_public_official import (
        _complete_adult_stage,
        _expected_adults_from_run_config,
        apply_branchc_formal_social_trust_claim_response,
    )

    config = REPO / "configs/scale72" / "kgc_abm_72_7day.yaml"
    scenario = yaml.safe_load((REPO / "data/scenarios/community_layout_72_scale_v1.yaml").read_text(encoding="utf-8"))
    expected_adults = {agent["id"] for agent in scenario["agents"] if "child" not in agent.get("role_tags", [])}
    assert len(expected_adults) == 48
    day8 = datetime.fromisoformat("2026-05-11T06:00:00")
    payloads = default_branch_payloads()

    with TemporaryDirectory() as directory:
        root = Path(directory)
        config_snapshot_dir = root / "config_snapshot_test"
        config_snapshot_dir.mkdir()
        (config_snapshot_dir / "config_snapshot.yaml").write_text(config.read_text(encoding="utf-8"), encoding="utf-8")
        assert _expected_adults_from_run_config(config_snapshot_dir) == expected_adults
        fake_rows = [{"agent_id": aid, "message_delivered": True} for aid in sorted(expected_adults)]
        assert _complete_adult_stage(fake_rows, expected_adults, "message_delivered")
        assert not _complete_adult_stage(fake_rows[:16], expected_adults, "message_delivered")

        for branch in ("A_route_disruption", "B_caregiver_unavailable"):
            sim = KGCSimulation.from_config(config, root / branch / "run")
            assert len(sim.agents) == len(sim.scenario_runtime.agents_raw) == 72
            restored_payload = sim.to_dict()
            restored_payload["output_dir"] = str(root / branch / "restored")
            restored = KGCSimulation.from_dict(restored_payload)
            assert set(restored.agents) == set(restored.scenario_runtime.agents_raw)
            assert len(restored.agents) == 72
            _apply_branch(branch, restored, payloads[branch], day8, root / branch / "event")

        sim = KGCSimulation.from_config(config, root / "C" / "run")
        payload = payloads["C_public_claim_confirmation"]
        applied = apply_branchc_formal_social_trust_claim_response(sim, payload, day8, root / "C" / "event")
        rows = sim.all_adult_claim_exposure_response_trace
        assert len(rows) == 96
        assert {row["agent_id"] for row in rows} == expected_adults
        social_audit = json.loads((root / "C" / "event/all_adult_social_trust_response_audit_summary.json").read_text(encoding="utf-8"))
        assert social_audit["adult_count"] == 48
        assert social_audit["all_adults_have_social_trust_rows"] is True
        _write_day4_c_claim_response_summary(root / "C" / "event", payload=payload, applied=applied, simulation=sim)
        with (root / "C" / "event/day4_c_claim_response_summary.csv").open("r", encoding="utf-8", newline="") as handle:
            response_rows = list(csv.DictReader(handle))
        assert len(response_rows) == 48
        assert {row["agent_id"] for row in response_rows} == expected_adults

    print(f"PASS {args.system}: 72 active and checkpoint-restored agents; A/B events; C has 48 adult responses; 16-row false pass rejected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
