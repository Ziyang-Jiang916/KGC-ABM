"""Unit tests for the agent unavailability time-window helper.

The legacy helper treated any agent whose ``unavailable_until`` was in the
future as unavailable for the entire day. These tests pin the real
``[unavailable_from, unavailable_until)`` window so that regression cannot
return.
"""
from __future__ import annotations

import unittest
from dataclasses import dataclass

from kgc_abm.utils import is_agent_unavailable


@dataclass
class _StubAgent:
    """Minimal stand-in for AgentState; only the fields the helper reads."""

    unavailable_from: str | None = None
    unavailable_until: str | None = None
    unavailable_reason: str | None = None


class UnavailabilityWindowTests(unittest.TestCase):
    """Window semantics: ``unavailable_from <= now < unavailable_until``."""

    BEFORE = "2026-05-07T14:00:00"   # before Mei's window
    INSIDE = "2026-05-07T17:00:00"   # inside Mei's clinic window
    AT_END = "2026-05-07T18:10:00"   # exactly at boundary -> available
    AFTER = "2026-05-07T19:00:00"    # after Mei's window
    MORNING = "2026-05-07T08:00:00"  # the Ava drop-off slot

    FROM = "2026-05-07T16:40:00"
    UNTIL = "2026-05-07T18:10:00"

    def _agent(self) -> _StubAgent:
        return _StubAgent(
            unavailable_from=self.FROM,
            unavailable_until=self.UNTIL,
            unavailable_reason="clinic late shift",
        )

    # ------------------------------------------------------------------
    # Window semantics
    # ------------------------------------------------------------------

    def test_before_window_agent_is_available(self) -> None:
        agent = self._agent()
        self.assertFalse(is_agent_unavailable(agent, self.MORNING))
        self.assertFalse(is_agent_unavailable(agent, self.BEFORE))

    def test_inside_window_agent_is_unavailable(self) -> None:
        agent = self._agent()
        self.assertTrue(is_agent_unavailable(agent, self.INSIDE))
        self.assertTrue(is_agent_unavailable(agent, self.FROM))  # inclusive lower

    def test_at_or_after_until_agent_is_available_again(self) -> None:
        agent = self._agent()
        # `until` is exclusive: at 18:10 sharp the agent is back.
        self.assertFalse(is_agent_unavailable(agent, self.AT_END))
        self.assertFalse(is_agent_unavailable(agent, self.AFTER))

    # ------------------------------------------------------------------
    # Backwards compatibility with the v5.1 single-field semantics.
    # ------------------------------------------------------------------

    def test_legacy_only_unavailable_until_falls_back_to_old_semantics(self) -> None:
        """If only ``unavailable_until`` is set we fall back to the v5.1
        behaviour (entire leading window counted as unavailable). This
        keeps every existing test/checkpoint that has not migrated."""

        agent = _StubAgent(unavailable_until=self.UNTIL)
        # No ``from`` - everything before ``until`` is treated as unavailable.
        self.assertTrue(is_agent_unavailable(agent, self.MORNING))
        self.assertTrue(is_agent_unavailable(agent, self.INSIDE))
        # Strict inequality at the boundary still applies.
        self.assertFalse(is_agent_unavailable(agent, self.AT_END))
        self.assertFalse(is_agent_unavailable(agent, self.AFTER))

    def test_no_fields_set_means_available(self) -> None:
        agent = _StubAgent()
        self.assertFalse(is_agent_unavailable(agent, self.MORNING))
        self.assertFalse(is_agent_unavailable(agent, self.INSIDE))

    def test_empty_string_until_means_available(self) -> None:
        agent = _StubAgent(unavailable_until="")
        self.assertFalse(is_agent_unavailable(agent, self.INSIDE))

    def test_malformed_strings_do_not_blow_up(self) -> None:
        agent = _StubAgent(
            unavailable_from="not-a-date",
            unavailable_until="also-not-a-date",
        )
        # Helper must be defensive - we never want a crash here to take
        # down the simulation. False is the safer default.
        self.assertFalse(is_agent_unavailable(agent, self.INSIDE))


class WindowFollowsAgentStateMutationTests(unittest.TestCase):
    """When the engine flips the window after time passes, the helper
    should reflect the new state (no caching of the previous answer)."""

    def test_changing_until_re_enables_agent(self) -> None:
        agent = _StubAgent(
            unavailable_from="2026-05-07T16:40:00",
            unavailable_until="2026-05-07T18:10:00",
        )
        # Inside the window.
        self.assertTrue(is_agent_unavailable(agent, "2026-05-07T17:30:00"))
        # Engine clears the window after expiry.
        agent.unavailable_from = None
        agent.unavailable_until = None
        self.assertFalse(is_agent_unavailable(agent, "2026-05-07T17:30:00"))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
