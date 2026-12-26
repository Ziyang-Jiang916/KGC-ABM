from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]


def _sim(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 1
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    return KGCSimulation(config=config, output_dir=tmp_path / "quality_summary")


def _row(**overrides):
    row = {
        "decision_mode": "heuristic",
        "validation_status": "heuristic",
        "accepted": True,
        "fallback_used": False,
        "fallback_reason": "none",
        "llm_attempted": False,
        "llm_error_type": "none",
        "normalization_applied": False,
    }
    row.update(overrides)
    return row


def test_heuristic_accepted_is_not_invalid(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    sim.decision_trace = [_row(validation_status="disabled_no_api_key_or_not_enabled")]
    summary = sim._build_summary()
    assert summary["invalid_decision_count"] == 0
    assert summary["fallback_count"] == 0


def test_llm_attempted_success_is_not_invalid(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    sim.decision_trace = [_row(decision_mode="llm", validation_status="attempted_success", llm_attempted=True)]
    summary = sim._build_summary()
    assert summary["llm_decision_count"] == 1
    assert summary["llm_success_count"] == 1
    assert summary["invalid_decision_count"] == 0


def test_api_error_fallback_is_not_invalid_action(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    sim.decision_trace = [_row(validation_status="attempted_api_error", fallback_used=True, fallback_reason="api_error", llm_attempted=True, llm_error_type="api_error")]
    summary = sim._build_summary()
    assert summary["api_error_count"] == 1
    assert summary["fallback_due_to_api_error_count"] == 1
    assert summary["invalid_action_count"] == 0
    assert summary["invalid_decision_count"] == 0


def test_invalid_action_fallback_counts_invalid(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    sim.decision_trace = [_row(validation_status="attempted_invalid_action", fallback_used=True, fallback_reason="invalid_action", llm_attempted=True, llm_error_type="invalid_action")]
    summary = sim._build_summary()
    assert summary["invalid_action_count"] == 1
    assert summary["fallback_due_to_invalid_output_count"] == 1
    assert summary["invalid_decision_count"] == 1


def test_repaired_success_counts_normalization_not_invalid(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    sim.decision_trace = [_row(decision_mode="llm", validation_status="repaired_success", llm_attempted=True, normalization_applied=True)]
    summary = sim._build_summary()
    assert summary["normalization_applied_count"] == 1
    assert summary["normalization_success_count"] == 1
    assert summary["invalid_decision_count"] == 0
