"""Tests for the v5 question-type classifier."""

from __future__ import annotations

import unittest

from kgc_abm.developer.interview_audit import classify_question_type


class QuestionTypeTests(unittest.TestCase):
    def test_today_pickup_is_child_pickup_not_route_disruption(self) -> None:
        # The v4 bug: "今天接 Ava 放学吗?" was classified as route_disruption.
        self.assertEqual(
            classify_question_type("你今天接 Ava 放学吗？"),
            "child_pickup_responsibility",
        )

    def test_backup_role_wins_over_route(self) -> None:
        self.assertEqual(
            classify_question_type("你今天可能作为 Ava pickup 的 backup 吗？"),
            "backup_role",
        )

    def test_route_disruption_explicit(self) -> None:
        self.assertEqual(
            classify_question_type("North Homes 到 Office Hub 是否堵车或封路？"),
            "route_disruption",
        )

    def test_dual_role_school_and_family(self) -> None:
        self.assertEqual(
            classify_question_type("你今天在学校和家庭中分别有什么责任？"),
            "staff_role",
        )

    def test_claim_source(self) -> None:
        self.assertEqual(
            classify_question_type("这个消息来源是谁告诉你的？"),
            "claim_source",
        )

    def test_unknown_question(self) -> None:
        self.assertEqual(classify_question_type(""), "unknown")
        self.assertEqual(
            classify_question_type("Hello, what is your favourite colour?"),
            "unknown",
        )


if __name__ == "__main__":
    unittest.main()
