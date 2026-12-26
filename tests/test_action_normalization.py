"""Tests for the action-normalization fields on the LLM client.

Includes v5.1 repair coverage:

* exact ``action_id`` matching is preferred over kind-based scoring;
* ``request_backup_agent_jun`` and ``request_backup_agent_grace`` are not
  conflated when both candidates are present;
* ``revise_plan`` is only normalized when there is exactly one safe candidate;
* ambiguous ``request_backup`` (no ``action_id``, no task disambiguation)
  returns ``None`` so the caller falls back to the heuristic instead of
  silently picking the first backup candidate.
"""

from __future__ import annotations

import unittest

from kgc_abm.agent.llm import OpenAICompatibleDecisionClient
from kgc_abm.config import LLMConfig


def _backup_candidates() -> list[dict]:
    return [
        {
            "action_id": "request_backup_agent_jun",
            "kind": "request_backup",
            "parameters": {"task_id": "task_pickup_ava", "backup_agent_id": "agent_jun"},
            "summary": "Request backup from Jun.",
            "allowed": True,
        },
        {
            "action_id": "request_backup_agent_grace",
            "kind": "request_backup",
            "parameters": {"task_id": "task_pickup_ava", "backup_agent_id": "agent_grace"},
            "summary": "Request backup from Grace.",
            "allowed": True,
        },
    ]


class ActionNormalizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = OpenAICompatibleDecisionClient(LLMConfig(enabled=False))

    def test_disabled_records_disabled_state(self) -> None:
        client = OpenAICompatibleDecisionClient(LLMConfig(enabled=False))
        try:
            result = client.decide(_DummyPacket())
        except Exception as exc:
            self.fail(f"decide() raised on disabled client: {exc}")
        self.assertIsNone(result)
        self.assertEqual(client.last_validation_status, "disabled_no_api_key_or_not_enabled")
        self.assertEqual(client.last_error_type, "llm_disabled")

    def test_normalization_state_is_reset_per_call(self) -> None:
        client = OpenAICompatibleDecisionClient(LLMConfig(enabled=False))
        client.decide(_DummyPacket())
        first_status = client.last_validation_status
        client.decide(_DummyPacket())
        self.assertEqual(client.last_validation_status, first_status)

    def test_exact_action_id_match_jun(self) -> None:
        """v5.1 repair: selecting `request_backup_agent_jun` must lock onto
        Jun's candidate and not onto the first request_backup entry."""

        candidates = _backup_candidates()
        # selected_action carries the action_id verbatim.
        payload = {
            "selected_action": "request_backup_agent_jun",
            "confidence": 0.9,
            "explanation": "Jun is the partner and listed backup.",
        }
        result = self.client.match_candidate(payload, candidates)
        assert result is not None
        idx, candidate, notes = result
        self.assertEqual(idx, 0)
        self.assertEqual(candidate["action_id"], "request_backup_agent_jun")
        self.assertIn("exact action_id match", "".join(notes))

    def test_exact_action_id_match_grace(self) -> None:
        candidates = _backup_candidates()
        payload = {
            "selected_action": "request_backup_agent_grace",
            "confidence": 0.7,
            "explanation": "Fallback to Grace.",
        }
        result = self.client.match_candidate(payload, candidates)
        assert result is not None
        idx, candidate, _ = result
        self.assertEqual(idx, 1)
        self.assertEqual(candidate["action_id"], "request_backup_agent_grace")

    def test_exact_action_id_in_dedicated_field(self) -> None:
        """Some models emit the action_id in a separate ``action_id`` field."""

        candidates = _backup_candidates()
        payload = {
            "selected_action": "request_backup",
            "action_id": "request_backup_agent_jun",
            "confidence": 0.85,
            "explanation": "",
        }
        result = self.client.match_candidate(payload, candidates)
        assert result is not None
        idx, candidate, _ = result
        self.assertEqual(candidate["action_id"], "request_backup_agent_jun")

    def test_ambiguous_request_backup_returns_none(self) -> None:
        """If the model only said ``request_backup`` with no action_id and no
        backup_agent_id, the match must fall back instead of arbitrarily
        picking Jun or Grace."""

        candidates = _backup_candidates()
        payload = {
            "selected_action": "request_backup",
            "confidence": 0.5,
            "explanation": "",
        }
        result = self.client.match_candidate(payload, candidates)
        self.assertIsNone(result)

    def test_revise_plan_unique_candidate_normalizes(self) -> None:
        candidates = [
            {
                "action_id": "revise_plan",
                "kind": "revise_plan",
                "parameters": {"task_id": "task_pickup_ava"},
                "summary": "Revise plan",
                "allowed": True,
            },
        ]
        payload = {"selected_action": "replan", "confidence": 0.8, "explanation": ""}
        result = self.client.match_candidate(payload, candidates)
        assert result is not None
        idx, candidate, notes = result
        self.assertEqual(candidate["kind"], "revise_plan")

    def test_revise_plan_multiple_candidates_falls_back(self) -> None:
        """Multiple revise_plan candidates with no disambiguator must
        return None so the caller can fall back."""

        candidates = [
            {
                "action_id": "revise_plan_a",
                "kind": "revise_plan",
                "parameters": {},
                "summary": "Revise plan A",
                "allowed": True,
            },
            {
                "action_id": "revise_plan_b",
                "kind": "revise_plan",
                "parameters": {},
                "summary": "Revise plan B",
                "allowed": True,
            },
        ]
        payload = {"selected_action": "revise_plan", "confidence": 0.6, "explanation": ""}
        result = self.client.match_candidate(payload, candidates)
        self.assertIsNone(result)

    def test_task_id_disambiguates_request_backup_when_no_action_id(self) -> None:
        """Without an action_id, supplying task_id + backup_agent_id can
        still pick the right candidate via the kind path."""

        candidates = [
            {
                "action_id": "request_backup_agent_jun",
                "kind": "request_backup",
                "parameters": {"task_id": "task_jun", "backup_agent_id": "agent_jun"},
                "summary": "Request backup from Jun.",
                "allowed": True,
            },
            {
                "action_id": "request_backup_agent_grace",
                "kind": "request_backup",
                "parameters": {"task_id": "task_grace", "backup_agent_id": "agent_grace"},
                "summary": "Request backup from Grace.",
                "allowed": True,
            },
        ]
        payload = {
            "selected_action": "request_backup",
            "task_id": "task_jun",
            "confidence": 0.8,
            "explanation": "",
        }
        result = self.client.match_candidate(payload, candidates)
        assert result is not None
        idx, candidate, _ = result
        self.assertEqual(candidate["parameters"]["backup_agent_id"], "agent_jun")


class _DummyPacket:
    decision_id = "dec_test"
    packet_id = "pkt_test"
    agent_id = "agent_test"

    def to_dict(self):
        return {
            "decision_id": self.decision_id,
            "packet_id": self.packet_id,
            "agent_id": self.agent_id,
            "candidate_actions": [],
            "decision_type": "action_decision",
            "decision_time": "2026-05-04T07:00:00",
            "round": 1,
        }


if __name__ == "__main__":
    unittest.main()
