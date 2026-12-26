from pathlib import Path

from kgc_abm.agent.llm import classify_llm_error
from kgc_abm.config import RuntimeConfig
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]


class APITimeoutError(Exception):
    pass


class InternalServerError(Exception):
    pass


class APIConnectionError(Exception):
    pass


def _sim(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 1
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    return KGCSimulation(config=config, output_dir=tmp_path / "llm_error_classification")


def _row(**overrides):
    row = {
        "decision_mode": "heuristic",
        "validation_status": "attempted_timeout",
        "accepted": True,
        "fallback_used": True,
        "fallback_reason": "timeout",
        "llm_attempted": True,
        "llm_error_type": "timeout",
        "normalization_applied": False,
    }
    row.update(overrides)
    return row


def test_timeout_error_is_classified_separately_from_api_error() -> None:
    assert classify_llm_error(TimeoutError("Request timed out.")) == "timeout"
    assert classify_llm_error(APITimeoutError("request exceeded timeout")) == "timeout"


def test_connection_and_server_errors_get_distinct_buckets() -> None:
    assert classify_llm_error(APIConnectionError("connection refused")) == "connection_error"
    assert classify_llm_error(InternalServerError("500 server exploded")) == "api_error"


def test_timeout_fallback_summary_is_not_api_error_or_invalid(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    sim.decision_trace = [_row()]
    summary = sim._build_summary()
    assert summary["timeout_count"] == 1
    assert summary["fallback_due_to_timeout_count"] == 1
    assert summary["api_error_count"] == 0
    assert summary["fallback_due_to_api_error_count"] == 0
    assert summary["invalid_decision_count"] == 0
    assert summary["invalid_action_count"] == 0
