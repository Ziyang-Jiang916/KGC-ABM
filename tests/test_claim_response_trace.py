"""Tests for the claim_response_trace emission."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.sim.engine import KGCSimulation


class ClaimResponseTraceTests(unittest.TestCase):
    def test_claim_response_trace_file_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = RuntimeConfig.from_yaml("configs/smoke_schedule_v2_1day.yaml")
            cfg.simulation.end_time = "07:30"
            cfg.simulation.end_hour = 9
            sim = KGCSimulation(config=cfg, output_dir=tmp)
            sim.run()
            path = Path(tmp) / "traces" / "claim_response_trace.csv"
            self.assertTrue(path.is_file())
            text = path.read_text(encoding="utf-8")
            # File always contains header (or rows).
            self.assertTrue(text.startswith("time,") or len(text) > 0)


if __name__ == "__main__":
    unittest.main()
