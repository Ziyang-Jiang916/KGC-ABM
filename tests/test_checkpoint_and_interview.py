from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.developer.interview import AgentInterviewer
from kgc_abm.sim.engine import KGCSimulation


ROOT = Path(__file__).resolve().parents[1]


def _small_sim(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 4
    config.simulation.end_time = "07:00"
    config.simulation.end_hour = 24
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    sim = KGCSimulation(config=config, output_dir=tmp_path / "checkpoint_live")
    sim._start_day_if_needed(1)
    for _ in range(2):
        sim.step()
    return sim


def test_checkpoint_roundtrip_and_interview(tmp_path: Path) -> None:
    sim = _small_sim(tmp_path)

    assert len(sim.agents) == 4
    assert sim.graph.stats()["node_count"] > 50

    restored = KGCSimulation.from_dict(sim.to_dict())
    assert restored.world.current_round == sim.world.current_round
    assert restored.graph.stats()["edge_count"] == sim.graph.stats()["edge_count"]

    interviewer = AgentInterviewer()
    result = interviewer.interview(restored, "agent_diego", "你相不相信某个 claim？")
    assert result["agent_id"] == "agent_diego"
    assert "answer" in result
    assert isinstance(result["belief_summary"], list)
    assert "timeline_evidence" in result
