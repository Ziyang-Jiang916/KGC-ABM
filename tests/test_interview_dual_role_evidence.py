"""Dedicated dual-role evidence tests."""

from __future__ import annotations

import tempfile
import unittest

from kgc_abm.config import RuntimeConfig
from kgc_abm.developer.interview_audit import InterviewAuditor
from kgc_abm.sim.engine import KGCSimulation


def _build_sim() -> KGCSimulation:
    cfg = RuntimeConfig.from_yaml("configs/smoke_schedule_v2_1day.yaml")
    cfg.simulation.end_time = "07:30"
    cfg.simulation.end_hour = 9
    return KGCSimulation(config=cfg, output_dir=tempfile.mkdtemp())


class DualRoleAuditTests(unittest.TestCase):
    def test_dual_role_question_yields_typed_cards(self) -> None:
        sim = _build_sim()
        auditor = InterviewAuditor(memory_mode="graph")
        rec = auditor.audit(
            sim,
            "agent_riya",
            "At the school today, what role and duty do you have?",
        )
        self.assertEqual(rec.question_type, "staff_role")
        self.assertGreaterEqual(len(rec.evidence_cards), 1)


if __name__ == "__main__":
    unittest.main()
