from __future__ import annotations

from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.developer.intervention import DeveloperIntervention
from kgc_abm.developer.interview import AgentInterviewer
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]


def test_llm_graph_state_interview_uses_event_claim_route_cards(tmp_path: Path) -> None:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 6
    sim = KGCSimulation(config=config, output_dir=tmp_path / "interview")
    sim._start_day_if_needed(1)
    DeveloperIntervention().inject_route_event(
        sim,
        event_id="dev_interview_route_closure",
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

    answer = AgentInterviewer().interview_llm(sim, "agent_diego", "你知道哪些关键消息？")

    assert answer["question_type"] == "key_messages"
    assert not answer["hallucination_flags"]
    assert "route_north_school" in answer["llm_graph_state_answer"]
    assert any("Known claim" in card["text"] for card in answer["evidence_cards"])
    assert any("Affected route" in card["text"] for card in answer["evidence_cards"])
