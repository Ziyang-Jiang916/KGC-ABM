import json
from pathlib import Path
from types import SimpleNamespace

try:  # pragma: no cover - environment-dependent
    import pytest  # type: ignore[import]
except ImportError:  # pragma: no cover - graceful unittest discovery
    import unittest

    raise unittest.SkipTest("pytest is not installed; skipping pytest-style suite")

from kgc_abm.agent.llm import LLMResponseParseError, extract_chat_content
from kgc_abm.config import RuntimeConfig
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]
ACTION_JSON = '{"selected_action":"travel","confidence":0.8,"explanation":"go"}'


def _sim(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 1
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    return KGCSimulation(config=config, output_dir=tmp_path / "llm_response_parser")


def _row(**overrides):
    row = {
        "decision_mode": "heuristic",
        "validation_status": "attempted_response_parse_error",
        "accepted": True,
        "fallback_used": True,
        "fallback_reason": "response_parse_error",
        "llm_attempted": True,
        "llm_error_type": "response_parse_error",
        "normalization_applied": False,
    }
    row.update(overrides)
    return row


def test_extract_chat_content_from_sdk_like_object() -> None:
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=ACTION_JSON))])
    assert extract_chat_content(response) == ACTION_JSON


def test_extract_chat_content_from_dict_response() -> None:
    response = {"choices": [{"message": {"content": ACTION_JSON}}]}
    assert extract_chat_content(response) == ACTION_JSON


def test_extract_chat_content_from_dict_text_response() -> None:
    response = {"choices": [{"text": ACTION_JSON}]}
    assert extract_chat_content(response) == ACTION_JSON


def test_extract_chat_content_from_json_string_response() -> None:
    response = json.dumps({"choices": [{"message": {"content": ACTION_JSON}}]})
    assert extract_chat_content(response) == ACTION_JSON


def test_extract_chat_content_from_plain_json_action_string() -> None:
    assert extract_chat_content(ACTION_JSON) == ACTION_JSON


@pytest.mark.parametrize("response", ["not JSON", {"unexpected": "shape"}, {"choices": []}, "{"])
def test_malformed_response_raises_structured_parse_error(response) -> None:
    with pytest.raises(LLMResponseParseError):
        extract_chat_content(response)


def test_response_parse_error_fallback_is_not_invalid_action(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    sim.decision_trace = [_row()]
    summary = sim._build_summary()
    assert summary["response_parse_error_count"] == 1
    assert summary["fallback_due_to_response_parse_error_count"] == 1
    assert summary["invalid_action_count"] == 0
    assert summary["invalid_decision_count"] == 0
