from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.sim.engine import KGCSimulation


ROOT = Path(__file__).resolve().parents[1]


def test_export_neo4j_from_checkpoint(tmp_path: Path) -> None:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 2
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    sim = KGCSimulation(config=config, output_dir=tmp_path / "neo4j_source")
    sim._start_day_if_needed(1)
    sim.step()
    restored = KGCSimulation.from_dict(sim.to_dict())
    out_dir = tmp_path / "neo4j_export"
    result = restored.neo4j_exporter.export_global(out_dir)

    assert Path(result["nodes_csv"]).exists()
    assert Path(result["relationships_csv"]).exists()
    assert Path(result["import_cypher"]).exists()
    assert Path(result["graph_cypher"]).exists()
    assert Path(result["graph_audit_json"]).exists()
    assert Path(result["graph_audit_csv"]).exists()
