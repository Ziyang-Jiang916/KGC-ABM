"""Tests for the audit-bundle generator.

v5.1 repair coverage:

* ``trace_status`` distinguishes ``missing`` / ``empty`` / ``not_applicable``
  / ``present`` for every trace file the bundle inspects.
* For the ``control`` branch, an empty ``claim_response_trace.csv`` is
  reported as ``not_applicable``, not as ``missing``.
* For the ``C_public_claim_confirmation`` branch, an empty
  ``claim_response_trace.csv`` is still reported as ``empty`` so the
  audit fails loudly.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.experiments.audit_bundle import build_audit_bundle
from kgc_abm.sim.engine import KGCSimulation


def _seed_run(out_dir: Path) -> Path:
    cfg = RuntimeConfig.from_yaml("configs/smoke_schedule_v2_1day.yaml")
    cfg.simulation.end_time = "07:30"
    cfg.simulation.end_hour = 9
    sim = KGCSimulation(config=cfg, output_dir=out_dir)
    sim.run()
    return out_dir


def _seed_synthetic_run(out_dir: Path, *, with_empty_claims: bool = True, with_data_claims: bool = False) -> Path:
    """Materialise a minimal run directory layout so we can probe the
    audit bundle's status logic without launching a real simulation.
    """

    out_dir = Path(out_dir)
    traces = out_dir / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    # decision_trace with a single row.
    (traces / "decision_trace.csv").write_text(
        "decision_id,agent_id,selected_action,fallback_used,validation_status,time\n"
        "dec_1,agent_a,travel,false,attempted_success,2026-05-04T07:00:00\n",
        encoding="utf-8",
    )
    # task_trace empty (header only).
    (traces / "task_trace.csv").write_text("task_id,status\n", encoding="utf-8")
    # task_timing_trace empty (header only).
    (traces / "task_timing_trace.csv").write_text("task_id,status\n", encoding="utf-8")
    # coordination/communication empty.
    (traces / "coordination_trace.csv").write_text("coordination_id,outcome\n", encoding="utf-8")
    (traces / "communication_trace.csv").write_text("message_id,visibility\n", encoding="utf-8")
    if with_data_claims:
        (traces / "claim_response_trace.csv").write_text(
            "agent_id,claim_id,received\n"
            "agent_diego,claim_public_tree_official,true\n",
            encoding="utf-8",
        )
    elif with_empty_claims:
        (traces / "claim_response_trace.csv").write_text("agent_id,claim_id,received\n", encoding="utf-8")
    # run_summary minimal.
    (out_dir / "run_summary.json").write_text(
        json.dumps({"branch_id": "synthetic"}, ensure_ascii=False),
        encoding="utf-8",
    )
    # raw_trace_manifest minimal.
    (out_dir / "raw_trace_manifest.json").write_text("{}", encoding="utf-8")
    return out_dir


class AuditBundleTests(unittest.TestCase):
    def test_bundle_handles_missing_optional_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _seed_run(Path(tmp) / "run")
            bundle_dir = Path(tmp) / "bundle"
            result = build_audit_bundle(run_dir, bundle_dir)
            self.assertIn("metrics", result)
            self.assertGreater(result["metrics"]["total_decisions"], 0)
            for name in [
                "fallback_details.csv",
                "invalid_decision_details.csv",
                "deadline_constraint_rejections.csv",
                "near_late_details.csv",
                "coordination_events.csv",
                "communication_events.csv",
                "claim_response_summary.csv",
                "summary_key_metrics.md",
                "audit_summary.json",
                "interview_audit_summary.md",
                "prompt_logging_summary.md",
            ]:
                self.assertTrue((bundle_dir / name).exists(), f"missing {name}")
            payload = json.loads((bundle_dir / "audit_summary.json").read_text("utf-8"))
            self.assertIsInstance(payload.get("missing"), list)
            self.assertIn("trace_status", payload)


class AuditBundleTraceStatusTests(unittest.TestCase):
    def test_empty_claim_trace_for_control_is_not_applicable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _seed_synthetic_run(Path(tmp) / "run", with_empty_claims=True)
            bundle_dir = Path(tmp) / "bundle"
            result = build_audit_bundle(
                run_dir, bundle_dir, include_prompts=False, include_interviews=False, branch="control",
            )
            status = result["trace_status"]
            self.assertEqual(status["traces/claim_response_trace.csv"], "not_applicable")
            self.assertNotIn("traces/claim_response_trace.csv", result["missing"])
            self.assertNotIn("traces/claim_response_trace.csv", result["empty"])

    def test_empty_claim_trace_for_C_branch_is_empty_not_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _seed_synthetic_run(Path(tmp) / "run", with_empty_claims=True)
            bundle_dir = Path(tmp) / "bundle"
            result = build_audit_bundle(
                run_dir, bundle_dir, include_prompts=False, include_interviews=False,
                branch="C_public_claim_confirmation",
            )
            status = result["trace_status"]
            self.assertEqual(status["traces/claim_response_trace.csv"], "empty")
            # File exists, so missing list does NOT include it.
            self.assertNotIn("traces/claim_response_trace.csv", result["missing"])
            self.assertIn("traces/claim_response_trace.csv", result["empty"])

    def test_truly_missing_file_is_reported_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _seed_synthetic_run(Path(tmp) / "run", with_empty_claims=False, with_data_claims=False)
            # delete the claim_response_trace file entirely
            target = run_dir / "traces" / "claim_response_trace.csv"
            if target.exists():
                target.unlink()
            bundle_dir = Path(tmp) / "bundle"
            result = build_audit_bundle(
                run_dir, bundle_dir, include_prompts=False, include_interviews=False,
                branch="C_public_claim_confirmation",
            )
            status = result["trace_status"]
            self.assertEqual(status["traces/claim_response_trace.csv"], "missing")
            self.assertIn("traces/claim_response_trace.csv", result["missing"])

    def test_present_trace_with_data_for_C_branch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _seed_synthetic_run(Path(tmp) / "run", with_empty_claims=False, with_data_claims=True)
            bundle_dir = Path(tmp) / "bundle"
            result = build_audit_bundle(
                run_dir, bundle_dir, include_prompts=False, include_interviews=False,
                branch="C_public_claim_confirmation",
            )
            status = result["trace_status"]
            self.assertEqual(status["traces/claim_response_trace.csv"], "present")


if __name__ == "__main__":
    unittest.main()
