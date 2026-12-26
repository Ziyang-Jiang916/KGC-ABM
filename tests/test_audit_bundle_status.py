"""Tests for the v5.1 audit-bundle missing/empty/not_applicable triage."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from kgc_abm.experiments.audit_bundle import (
    _file_status,
    _per_branch_not_applicable,
    build_audit_bundle,
)


class FileStatusTests(unittest.TestCase):
    def test_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(_file_status(Path(tmp) / "nope.csv", has_data=False), "missing")

    def test_zero_byte_file_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "f.csv"
            p.write_text("", encoding="utf-8")
            self.assertEqual(_file_status(p, has_data=False), "empty")

    def test_header_only_csv_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "f.csv"
            p.write_text("a,b,c\n", encoding="utf-8")
            # File has bytes but the caller (audit_bundle) discovered no data
            # rows when reading it. _file_status reports empty in that case.
            self.assertEqual(_file_status(p, has_data=False), "empty")

    def test_present_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "f.csv"
            p.write_text("a\n1\n", encoding="utf-8")
            self.assertEqual(_file_status(p, has_data=True), "present")


class PerBranchNotApplicableTests(unittest.TestCase):
    def test_control_marks_claim_response_not_applicable(self) -> None:
        self.assertIn("claim_response_trace", _per_branch_not_applicable("control"))

    def test_branch_a_marks_claim_response_not_applicable(self) -> None:
        self.assertIn("claim_response_trace", _per_branch_not_applicable("A_route_disruption"))

    def test_branch_b_marks_claim_response_not_applicable(self) -> None:
        self.assertIn("claim_response_trace", _per_branch_not_applicable("B_caregiver_unavailable"))

    def test_branch_c_requires_claim_response(self) -> None:
        self.assertNotIn("claim_response_trace", _per_branch_not_applicable("C_public_claim_confirmation"))


class BuildAuditBundleTriageTests(unittest.TestCase):
    """End-to-end shape test: control branch produces a trace_status with
    not_applicable, missing, and present entries simultaneously."""

    def _seed(self, run_dir: Path, *, populate_coordination: bool, drop_claim: bool) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        traces = run_dir / "traces"
        traces.mkdir(exist_ok=True)
        # run_summary
        (run_dir / "run_summary.json").write_text(
            json.dumps({"branch_id": "control", "experiment_mode": "test"}),
            encoding="utf-8",
        )
        # branch_manifest
        (run_dir / "branch_manifest.json").write_text(
            json.dumps({"branch_id": "control", "branch": "control"}),
            encoding="utf-8",
        )
        # raw_trace_manifest
        (run_dir / "raw_trace_manifest.json").write_text(
            json.dumps({"files": []}),
            encoding="utf-8",
        )
        # decision_trace.csv: header + one row
        with (traces / "decision_trace.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["time", "agent_id", "selected_action", "fallback_used"])
            w.writeheader()
            w.writerow({"time": "2026-05-07T07:00:00", "agent_id": "agent_a", "selected_action": "stay", "fallback_used": "false"})
        # task_trace.csv: header only (empty)
        with (traces / "task_trace.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["time", "task_id", "status"])
            w.writeheader()
        # task_timing_trace.csv: header only (empty)
        with (traces / "task_timing_trace.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["time", "task_id", "status"])
            w.writeheader()
        # coordination_trace.csv
        if populate_coordination:
            with (traces / "coordination_trace.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["time", "coordination_id", "task_id"])
                w.writeheader()
                w.writerow({"time": "2026-05-07T07:00:00", "coordination_id": "coord_1", "task_id": "task_1"})
        else:
            with (traces / "coordination_trace.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["time", "coordination_id", "task_id"])
                w.writeheader()
        # communication_trace.csv: empty header-only
        with (traces / "communication_trace.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["time", "message_id"])
            w.writeheader()
        # claim_response_trace.csv: drop entirely if requested
        if not drop_claim:
            with (traces / "claim_response_trace.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["time", "claim_id", "agent_id"])
                w.writeheader()

    def test_control_branch_marks_claim_response_not_applicable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            out_dir = Path(tmp) / "audit"
            self._seed(run_dir, populate_coordination=True, drop_claim=True)
            result = build_audit_bundle(
                run_dir,
                out_dir,
                include_prompts=False,
                include_interviews=False,
                branch="control",
            )
            status = result.get("trace_status", {})
            self.assertEqual(status.get("traces/claim_response_trace.csv"), "not_applicable")
            self.assertEqual(status.get("traces/decision_trace.csv"), "present")
            # Empty header-only files are reported as empty, not missing.
            self.assertEqual(status.get("traces/task_trace.csv"), "empty")
            self.assertEqual(status.get("traces/communication_trace.csv"), "empty")
            self.assertNotIn("traces/claim_response_trace.csv", result.get("missing", []))
            self.assertIn("claim_response_trace", result.get("not_applicable", []))

    def test_branch_c_requires_claim_response(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            out_dir = Path(tmp) / "audit"
            self._seed(run_dir, populate_coordination=True, drop_claim=True)
            result = build_audit_bundle(
                run_dir,
                out_dir,
                include_prompts=False,
                include_interviews=False,
                branch="C_public_claim_confirmation",
            )
            status = result.get("trace_status", {})
            # claim_response is genuinely missing, not not_applicable.
            self.assertEqual(status.get("traces/claim_response_trace.csv"), "missing")
            self.assertNotIn("claim_response_trace", result.get("not_applicable", []))


if __name__ == "__main__":
    unittest.main()
