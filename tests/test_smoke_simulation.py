from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.sim.engine import KGCSimulation


ROOT = Path(__file__).resolve().parents[1]


def test_short_smoke_simulation(tmp_path: Path) -> None:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 4
    config.simulation.end_time = "07:00"
    config.simulation.end_hour = 24
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    sim = KGCSimulation(config=config, output_dir=tmp_path / "smoke_run")
    sim._start_day_if_needed(1)
    day_end = sim._current_day_end_dt(1)
    while sim.world.current_dt < day_end:
        sim.step()
    sim.end_day(1)
    sim.write_outputs()
    summary = sim._build_summary()

    assert summary["days"] == 1
    assert summary["graph_stats"]["node_count"] > 50
    assert (tmp_path / "smoke_run" / "traces" / "decision_trace.csv").exists()
    assert (tmp_path / "smoke_run" / "traces" / "subgraph_activation_trace.csv").exists()
    assert (tmp_path / "smoke_run" / "traces" / "maintenance_trace.csv").exists()
