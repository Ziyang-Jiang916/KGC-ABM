"""Tests for the prompt-logging subsystem."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from kgc_abm.observability.prompt_logging import (
    LLMPromptRecord,
    PromptLogger,
    PromptLoggingConfig,
    coerce_evidence,
    summarize_subgraph,
)


class PromptLoggerTests(unittest.TestCase):
    def test_disabled_logger_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PromptLoggingConfig(enabled=False)
            logger = PromptLogger(cfg, output_dir=Path(tmp), run_id="r", branch_id="b", scenario_name="s")
            logger.record_kwargs(call_id="x", agent_id="a", validation_status="accepted")
            logger.flush_summary()
            files = list(Path(tmp).rglob("*.jsonl"))
            self.assertEqual(files, [])

    def test_enabled_logger_writes_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PromptLoggingConfig(
                enabled=True, log_full_prompt=True, log_raw_response=True, redact_secrets=True
            )
            logger = PromptLogger(cfg, output_dir=Path(tmp), run_id="r", branch_id="b", scenario_name="s")
            logger.record_kwargs(
                call_id=logger.make_call_id("action_decision"),
                agent_id="agent_mei",
                decision_type="action_decision",
                llm_call_type="action_decision",
                system_prompt="please act on plan with sk-test1234567890ABCD",
                user_prompt="Bearer xyzlivetokenABC1234567890 do this",
                raw_response="{\"selected_action\":\"travel\"}",
                validation_status="accepted",
            )
            logger.flush_summary()
            jsonl = Path(tmp) / "traces" / "llm_prompt_records.jsonl"
            self.assertTrue(jsonl.is_file())
            payload = json.loads(jsonl.read_text(encoding="utf-8").strip().splitlines()[0])
            self.assertEqual(payload["agent_id"], "agent_mei")
            # secrets redacted in both prompts
            combined = (payload.get("system_prompt") or "") + (payload.get("user_prompt") or "")
            self.assertNotIn("sk-test1234567890ABCD", combined)
            self.assertNotIn("xyzlivetokenABC1234567890", combined)
            self.assertIn("redacted", combined.lower())
            summary = Path(tmp) / "traces" / "llm_prompt_records_summary.csv"
            self.assertTrue(summary.is_file())
            self.assertGreater(summary.stat().st_size, 0)

    def test_truncates_oversize_prompts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PromptLoggingConfig(
                enabled=True, log_full_prompt=True, max_prompt_chars=64
            )
            logger = PromptLogger(cfg, output_dir=Path(tmp), run_id="r", branch_id="", scenario_name="s")
            logger.record_kwargs(
                call_id=logger.make_call_id("x"),
                agent_id="a",
                system_prompt="x" * 1000,
                user_prompt="y" * 1000,
                validation_status="accepted",
            )
            jsonl = Path(tmp) / "traces" / "llm_prompt_records.jsonl"
            payload = json.loads(jsonl.read_text(encoding="utf-8").strip().splitlines()[0])
            sp = payload.get("system_prompt") or ""
            up = payload.get("user_prompt") or ""
            self.assertLessEqual(len(sp), 64 + 80)
            self.assertLessEqual(len(up), 64 + 80)

    def test_helpers(self) -> None:
        self.assertEqual(coerce_evidence(None), [])
        self.assertEqual(coerce_evidence([{"id": "f1"}, "raw"])[0]["id"], "f1")
        # summarize_subgraph returns a dict view of the active subgraph.
        summary = summarize_subgraph({
            "type": "ego",
            "selected_node_ids": ["a", "b", "c", "d", "e"],
            "selected_edge_ids": list(range(10)),
        })
        self.assertEqual(summary["node_count"], 5)
        self.assertEqual(summary["edge_count"], 10)
        # Empty/None inputs return an empty dict.
        self.assertEqual(summarize_subgraph(None), {})
        self.assertEqual(summarize_subgraph({}), {})


if __name__ == "__main__":
    unittest.main()
