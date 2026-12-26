"""Tests for backup, dual-role, and staff-role evidence collectors."""

from __future__ import annotations

import tempfile
import unittest

from kgc_abm.config import RuntimeConfig
from kgc_abm.developer.interview_audit import (
    InterviewAuditor,
    collect_backup_role_evidence,
    collect_dual_role_evidence,
    collect_staff_role_evidence,
)
from kgc_abm.sim.engine import KGCSimulation


def _build_sim(end_time: str = "07:30") -> KGCSimulation:
    cfg = RuntimeConfig.from_yaml("configs/smoke_schedule_v2_1day.yaml")
    cfg.simulation.end_time = end_time
    cfg.simulation.end_hour = 9
    return KGCSimulation(config=cfg, output_dir=tempfile.mkdtemp())


class BackupEvidenceTests(unittest.TestCase):
    def test_jun_is_backup_for_ava_pickup(self) -> None:
        sim = _build_sim()
        cards = collect_backup_role_evidence(sim, "agent_jun")
        self.assertTrue(
            any("resp_ava_pickup" in (c.card_id + " ".join(c.node_ids)) for c in cards),
            f"no resp_ava_pickup card found in {[c.card_id for c in cards]}",
        )

    def test_grace_is_secondary_backup(self) -> None:
        sim = _build_sim()
        cards = collect_backup_role_evidence(sim, "agent_grace")
        self.assertTrue(
            any("resp_ava_pickup" in (c.card_id + " ".join(c.node_ids)) for c in cards),
            f"no resp_ava_pickup card found in {[c.card_id for c in cards]}",
        )


class DualRoleEvidenceTests(unittest.TestCase):
    def test_dual_role_combines_staff_and_family(self) -> None:
        sim = _build_sim()
        cards = collect_dual_role_evidence(sim, "agent_riya")
        types = {c.evidence_type for c in cards}
        self.assertIn("staff_role", types | {"household_relation"})


class StaffEvidenceTests(unittest.TestCase):
    def test_staff_role_evidence_picks_up_facility(self) -> None:
        sim = _build_sim()
        any_staff_with_facility = False
        for aid in ["agent_riya", "agent_marta", "agent_mei", "agent_paulo"]:
            cards = collect_staff_role_evidence(sim, aid)
            if any(c.evidence_type == "staff_role" for c in cards):
                any_staff_with_facility = True
                break
        self.assertTrue(any_staff_with_facility)


class AuditorIntegrationTests(unittest.TestCase):
    def test_graph_mode_grounds_backup_question(self) -> None:
        sim = _build_sim()
        auditor = InterviewAuditor(memory_mode="graph")
        rec = auditor.audit(sim, "agent_jun", "Are you backup for Ava pickup today?")
        self.assertEqual(rec.question_type, "backup_role")
        self.assertIn(rec.grounding_status, {"grounded", "partially_grounded"})
        self.assertGreater(len(rec.evidence_cards), 0)

    def test_text_mode_is_not_available_in_core_package(self) -> None:
        with self.assertRaises(ValueError):
            InterviewAuditor(memory_mode="text")


if __name__ == "__main__":
    unittest.main()
