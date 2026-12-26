from __future__ import annotations

from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.developer.intervention import DeveloperIntervention
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]


def _sim_with_route_event(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 6
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    sim = KGCSimulation(config=config, output_dir=tmp_path / "event_link")
    sim._start_day_if_needed(1)
    DeveloperIntervention().inject_route_event(
        sim,
        event_id="dev_unit_route_closure",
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
    return sim


def test_route_event_materializes_info_claim_belief_chain(tmp_path: Path) -> None:
    sim = _sim_with_route_event(tmp_path)
    claim_id = "claim_dev_unit_route_closure_route_north_school_disrupted"
    info_id = "info_dev_unit_route_closure_official"
    belief_id = "route_belief_dev_unit_route_closure_route_north_school"

    assert "dev_unit_route_closure" in sim.graph.nodes
    assert info_id in sim.graph.nodes
    assert claim_id in sim.graph.nodes
    assert belief_id in sim.graph.nodes
    assert sim.graph.find_edges(edge_type="AFFECTS", source="dev_unit_route_closure", target="route_north_school")
    assert sim.graph.find_edges(edge_type="ASSERTS", source=info_id, target=claim_id)
    assert sim.graph.find_edges(edge_type="REFERS_TO_EVENT", source=claim_id, target="dev_unit_route_closure")
    assert sim.graph.find_edges(edge_type="REFERS_TO_ROUTE", source=claim_id, target="route_north_school")
    assert sim.graph.find_edges(edge_type="BELIEVES", source="agent_diego", target=claim_id)
    assert claim_id in sim.agents["agent_diego"].known_claim_ids
