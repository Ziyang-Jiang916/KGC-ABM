from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from kgc_abm.config import RuntimeConfig
from kgc_abm.developer.intervention import DeveloperIntervention
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]


def test_route_candidate_trace_records_downweighted_event_route(tmp_path: Path) -> None:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 6
    sim = KGCSimulation(config=config, output_dir=tmp_path / "route_trace")
    sim._start_day_if_needed(1)
    DeveloperIntervention().inject_route_event(
        sim,
        event_id="dev_trace_route_closure",
        name="Road maintenance on north school route",
        route_id="route_north_school",
        severity="high",
        start_at=sim.world.current_time_iso(),
        end_at="2026-05-04T09:30:00",
        reliability=0.25,
        travel_time_multiplier=2.5,
        description="Road maintenance reduces reliability on the north school route.",
    )
    sim.event_manager.poll(sim)
    task = sim.agents["agent_diego"].daily_tasks[0]
    route_result = sim._build_route_result_for_decision("agent_diego", task)
    packet = SimpleNamespace(
        agent_id="agent_diego",
        current_place=sim.agents["agent_diego"].current_place,
        route_candidates=route_result["route_candidates"],
        route_candidate_reason=route_result["route_candidate_reason"],
    )

    sim._append_route_candidate_trace("decision_route_test", packet, task)

    assert sim.route_candidate_trace
    row = sim.route_candidate_trace[-1]
    assert "route_north_school" in row["excluded_or_downweighted_route_ids"]
    assert "dev_trace_route_closure" in str(row["candidate_affected_by_event_ids"])
    assert row["selected_route_ids"] == route_result["selected_route_ids"]


def test_route_registry_uses_scenario_order_aliases(tmp_path: Path) -> None:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 2
    sim = KGCSimulation(config=config, output_dir=tmp_path / "route_registry")
    analysis_dir = tmp_path / "analysis"
    analysis_dir.mkdir()

    sim._write_route_registry(analysis_dir)

    first_line = (analysis_dir / "route_registry.csv").read_text(encoding="utf-8").splitlines()[1]
    assert "R01" in first_line
    assert "route_north_office" in first_line
    assert sim.graph.nodes["route_north_office"].properties["route_no"] == "R01"
