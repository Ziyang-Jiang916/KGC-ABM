from __future__ import annotations

from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.developer.intervention import DeveloperIntervention
from kgc_abm.sim.engine import KGCSimulation
from kgc_abm.utils import parse_dt

ROOT = Path(__file__).resolve().parents[1]


def _sim(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 6
    sim = KGCSimulation(config=config, output_dir=tmp_path / "resolver")
    sim._start_day_if_needed(1)
    DeveloperIntervention().inject_route_event(
        sim,
        event_id="resolver_route_south_school_disruption",
        name="Resolver route disruption",
        route_id="route_south_school",
        severity="high",
        start_at="2026-05-04T07:10:00",
        end_at="2026-05-04T08:45:00",
        reliability=0.25,
        travel_time_multiplier=4.0,
        description="Time-scoped route disruption.",
    )
    return sim


def _direct_candidate(sim: KGCSimulation) -> dict:
    candidates = sim.world.route_candidates("place_south_homes", "place_school", max_candidates=6)
    for candidate in candidates:
        if candidate.get("route_ids") == ["route_south_school"]:
            return candidate
    raise AssertionError(f"direct route_south_school candidate not found: {candidates}")


def test_route_candidate_generation_uses_active_state_at_0730(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    sim.world.current_dt = parse_dt("2026-05-04T07:30:00")
    sim.event_manager.poll(sim)

    candidate = _direct_candidate(sim)
    route_state = candidate["route_states"][0]
    assert route_state["route_id"] == "route_south_school"
    assert route_state["temporal_status"] == "disrupted"
    assert route_state["effective_reliability"] == 0.25
    assert route_state["active_event_ids"] == ["resolver_route_south_school_disruption"]
    assert candidate["affected"] is True


def test_route_candidate_generation_returns_baseline_at_1730(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    sim.world.current_dt = parse_dt("2026-05-04T07:30:00")
    sim.event_manager.poll(sim)
    sim.world.current_dt = parse_dt("2026-05-04T17:30:00")
    sim.event_manager.poll(sim)

    candidate = _direct_candidate(sim)
    route_state = candidate["route_states"][0]
    assert route_state["route_id"] == "route_south_school"
    assert route_state["temporal_status"] == "baseline"
    assert route_state["effective_reliability"] == 0.96
    assert route_state["active_event_ids"] == []
    assert "resolver_route_south_school_disruption" in route_state["historical_event_ids"]
    assert candidate.get("affected") is not True
