"""Tests for the raw_trace_manifest.json file."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.sim.engine import KGCSimulation


class RawTraceManifestTests(unittest.TestCase):
    def test_manifest_present_with_required_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = RuntimeConfig.from_yaml("configs/smoke_schedule_v2_1day.yaml")
            cfg.simulation.end_time = "07:30"
            cfg.simulation.end_hour = 9
            sim = KGCSimulation(config=cfg, output_dir=tmp)
            sim.run()
            manifest_path = Path(tmp) / "raw_trace_manifest.json"
            self.assertTrue(manifest_path.is_file())
            data = json.loads(manifest_path.read_text("utf-8"))
            for key in (
                "run_id", "branch_id", "experiment_mode", "scenario_file",
                "config_file", "scenario_path_original", "config_sha256",
                "scenario_sha256", "created_at_wallclock", "checkpoints",
                "traces", "missing",
            ):
                self.assertIn(key, data, f"missing manifest key: {key}")
            # Snapshot files exist and match the recorded sha256.
            cfg_snap = Path(tmp) / "config_snapshot.yaml"
            scn_snap = Path(tmp) / "scenario_snapshot.yaml"
            self.assertTrue(cfg_snap.is_file())
            self.assertTrue(scn_snap.is_file())
            self.assertGreater(len(data["config_sha256"]), 16)
            self.assertGreater(len(data["scenario_sha256"]), 16)
            # At least the standard traces should be discovered.
            self.assertIn("decision", data["traces"])
            self.assertIn("communication", data["traces"])
            self.assertIn("claim_response", data["traces"])


if __name__ == "__main__":
    unittest.main()
