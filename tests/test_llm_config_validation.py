from pathlib import Path

from kgc_abm.agent.llm import OpenAICompatibleDecisionClient, llm_base_url_warning
from kgc_abm.config import LLMConfig, RuntimeConfig
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]


def _sim(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 1
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    return KGCSimulation(config=config, output_dir=tmp_path / "llm_config_validation")


def test_openai_compatible_base_url_with_v1_has_no_warning(monkeypatch) -> None:
    monkeypatch.setenv("KGC_ABM_BASE_URL", "https://your-openai-compatible-endpoint/v1")
    config = LLMConfig(provider="openai_compatible", base_url_env="KGC_ABM_BASE_URL")
    assert llm_base_url_warning(config) is None


def test_openai_compatible_base_url_without_v1_warns(monkeypatch, caplog) -> None:
    monkeypatch.setenv("KGC_ABM_BASE_URL", "https://your-openai-compatible-endpoint")
    config = LLMConfig(provider="openai_compatible", base_url_env="KGC_ABM_BASE_URL")
    assert "does not end with /v1" in (llm_base_url_warning(config) or "")
    OpenAICompatibleDecisionClient(config)
    assert "does not end with /v1" in caplog.text


def test_runtime_config_accepts_generic_llm_env_aliases(monkeypatch) -> None:
    monkeypatch.delenv("KGC_ABM_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example.test/v1")
    monkeypatch.setenv("LLM_MODEL_NAME", "example-model")

    config = RuntimeConfig.from_yaml(ROOT / "configs" / "formal_7day_llm_clean_schedule_v2_highbudget.yaml")

    assert config.llm.base_url() == "https://llm.example.test/v1"
    assert config.llm.model == "example-model"


def test_cli_env_loader_falls_back_when_python_dotenv_missing(monkeypatch, tmp_path: Path) -> None:
    import kgc_abm.cli as cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "load_dotenv", None)
    monkeypatch.delenv("KGC_ABM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    (tmp_path / ".env").write_text(
        "KGC_ABM_API_KEY=secret-value\nLLM_BASE_URL=http://example.test/v1\n",
        encoding="utf-8",
    )

    cli._load_env_if_possible()

    assert bool(LLMConfig(api_key_env="KGC_ABM_API_KEY").api_key()) is True
    assert LLMConfig(base_url_env="LLM_BASE_URL").base_url() == "http://example.test/v1"


def test_missing_api_key_llm_disabled_fallback_is_not_invalid(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("KGC_ABM_API_KEY", raising=False)
    client = OpenAICompatibleDecisionClient(LLMConfig(provider="openai_compatible", enabled=True, api_key_env="KGC_ABM_API_KEY"))
    assert client.enabled() is False
    sim = _sim(tmp_path)
    sim.decision_trace = [
        {
            "decision_mode": "heuristic",
            "validation_status": "disabled_no_api_key_or_not_enabled",
            "accepted": True,
            "fallback_used": True,
            "fallback_reason": "llm_disabled",
            "llm_attempted": False,
            "llm_error_type": "llm_disabled",
            "normalization_applied": False,
        }
    ]
    summary = sim._build_summary()
    assert summary["llm_disabled_count"] == 1
    assert summary["invalid_decision_count"] == 0
