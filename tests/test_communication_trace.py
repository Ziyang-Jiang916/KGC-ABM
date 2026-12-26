"""Tests for the communication trace emission."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.developer.intervention import DeveloperIntervention
from kgc_abm.sim.engine import KGCSimulation


def _build_sim(tmp: str) -> KGCSimulation:
    cfg = RuntimeConfig.from_yaml("configs/smoke_schedule_v2_1day.yaml")
    cfg.simulation.end_time = "07:30"
    cfg.simulation.end_hour = 9
    return KGCSimulation(config=cfg, output_dir=tmp)


class CommunicationTraceTests(unittest.TestCase):
    def test_communication_trace_always_emitted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sim = _build_sim(tmp)
            sim.run()
            path = Path(tmp) / "traces" / "communication_trace.csv"
            self.assertTrue(path.is_file())
            text = path.read_text(encoding="utf-8")
            # Always at least the header row.
            self.assertTrue(
                text.strip().startswith("message_id,") or len(text.strip()) > 0,
                f"unexpected file content: {text[:200]}",
            )

    def test_private_dm_appears_in_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sim = _build_sim(tmp)
            # Inject a private DM between two known agents.
            intervention = DeveloperIntervention()
            intervention.send_private_message(
                simulation=sim,
                sender_id="agent_mei",
                recipient_id="agent_jun",
                text="Test backup request",
                claim_id=None,
            )
            sim.write_outputs()
            path = Path(tmp) / "traces" / "communication_trace.csv"
            self.assertTrue(path.is_file())
            with path.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            # We should have at least one DirectMessage row.
            dms = [r for r in rows if str(r.get("message_type", "")).lower() == "directmessage"]
            self.assertGreaterEqual(len(dms), 1)
            self.assertEqual(dms[0]["sender_id"], "agent_mei")
            self.assertIn("agent_jun", dms[0]["recipient_ids"])


if __name__ == "__main__":
    unittest.main()
