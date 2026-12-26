import json
import subprocess
import sys
from pathlib import Path


def test_rc18_validate_visibility_cli_detects_old_style_prompt_leak(tmp_path: Path):
    run = tmp_path / "run"
    traces = run / "traces"
    traces.mkdir(parents=True)
    record = {
        "agent_id": "agent_mei",
        "packet_id": "packet_test",
        "user_prompt": json.dumps({"ranked_nodes": [{"node_id": "habit_agent_marta_private"}], "candidate_actions": []}),
    }
    (traces / "llm_prompt_records.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    cp = subprocess.run([sys.executable, "-m", "kgc_abm.cli", "validate-visibility", "--run", str(run), "--out", str(out)], text=True, capture_output=True, check=True)
    report = json.loads((out / "visibility_validation_report.json").read_text())
    assert report["passed"] is False
    assert report["prompt_violation_count"] > 0
    assert report["other_agent_private_habit_in_prompt"] == 1


def test_rc18_validate_visibility_cli_allows_sanitized_prompt(tmp_path: Path):
    run = tmp_path / "run"
    traces = run / "traces"
    traces.mkdir(parents=True)
    record = {"agent_id": "agent_mei", "packet_id": "packet_ok", "user_prompt": json.dumps({"agent_id": "agent_mei", "prompt_visible_node_ids": ["agent_mei"], "candidate_actions": []})}
    (traces / "llm_prompt_records.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    subprocess.run([sys.executable, "-m", "kgc_abm.cli", "validate-visibility", "--run", str(run), "--out", str(out)], text=True, capture_output=True, check=True)
    report = json.loads((out / "visibility_validation_report.json").read_text())
    assert report["passed"] is True
    assert report["prompt_violation_count"] == 0
