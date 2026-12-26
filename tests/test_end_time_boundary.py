from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path: Path) -> RuntimeConfig:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 1
    config.simulation.days = 1
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    config.export.export_decision_packets = False
    config.export.export_activated_subgraphs = False
    return config


def test_end_hour_24_midnight_boundary(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.simulation.start_datetime = "2026-05-04T23:40:00"
    config.simulation.end_time = None
    config.simulation.end_hour = 24
    sim = KGCSimulation(config=config, output_dir=tmp_path / "midnight_end_hour")
    assert sim._current_day_end_dt().isoformat() == "2026-05-05T00:00:00"


def test_end_time_2400_midnight_boundary(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.simulation.start_datetime = "2026-05-04T23:40:00"
    config.simulation.end_time = "24:00"
    config.simulation.end_hour = 24
    sim = KGCSimulation(config=config, output_dir=tmp_path / "midnight_end_time")
    assert sim._current_day_end_dt().isoformat() == "2026-05-05T00:00:00"
