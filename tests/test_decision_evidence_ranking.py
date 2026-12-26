from __future__ import annotations

from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.model.enums import DecisionType
from kgc_abm.model.records import DecisionPacket
from kgc_abm.sim.engine import KGCSimulation

ROOT = Path(__file__).resolve().parents[1]


def _sim(tmp_path: Path) -> KGCSimulation:
    config = RuntimeConfig.from_yaml(ROOT / "configs" / "smoke_test.yaml")
    config.scenario_path = str((ROOT / config.scenario_path).resolve())
    config.simulation.default_agent_count = 2
    config.export.export_neo4j_every_day = False
    config.export.export_subgraphs = False
    config.decision_evidence.supporting_evidence_score_threshold = 0.0
    config.decision_evidence.min_supporting_evidence_to_materialize = 3
    config.decision_evidence.max_supporting_evidence_to_materialize = 3
    return KGCSimulation(config=config, output_dir=tmp_path / "evidence_rank")


def test_selected_decision_evidence_uses_ranked_support_not_sorted_node_ids(tmp_path: Path) -> None:
    sim = _sim(tmp_path)
    # The alphabetically first node is a generic Agent.  The ranked evidence should
    # prefer task/route/event evidence and should not regress to sorted(node_id)[:k].
    sim.graph.add_node(["Agent"], {"name": "Alphabetical noise"}, node_id="aaa_agent_noise")
    sim.graph.add_node(["Task"], {"name": "Critical task", "priority_level": 9}, node_id="zzz_task_top")
    sim.graph.add_node(["Route"], {"name": "Ranked route"}, node_id="mmm_route_second")
    sim.graph.add_node(["Event"], {"name": "Ranked event", "severity": "high"}, node_id="nnn_event_third")
    packet = DecisionPacket(
        agent_id="agent_diego",
        decision_type=DecisionType.PLAN_REVISION,
        trigger="unit_test",
        current_problem="test ranking",
        current_time=sim.world.current_time_iso(),
        agent_role_summary="tester",
        active_subgraph_types=["ego"],
        top_facts=[],
        hard_constraints=[],
        soft_preferences=[],
        candidate_actions=[],
        ranked_nodes=[
            {"node_id": "mmm_route_second", "labels": ["Route"], "score": 0.90, "importance": 0.9, "recency": 0.8, "trust": 0.8},
            {"node_id": "nnn_event_third", "labels": ["Event"], "score": 0.85, "importance": 0.9, "recency": 0.8, "trust": 0.8},
            {"node_id": "zzz_task_top", "labels": ["Task"], "score": 0.80, "importance": 0.9, "recency": 0.8, "trust": 0.8},
            {"node_id": "aaa_agent_noise", "labels": ["Agent"], "score": 0.20, "importance": 0.1, "recency": 0.1, "trust": 0.1},
        ],
        ranked_node_ids=["mmm_route_second", "nnn_event_third", "zzz_task_top", "aaa_agent_noise"],
        evidence_node_ids=["mmm_route_second", "nnn_event_third", "zzz_task_top"],
    )

    selected = sim._select_decision_evidence(packet, active_task=None, parameters={})

    assert selected["supporting_evidence_node_ids"] == ["mmm_route_second", "nnn_event_third", "zzz_task_top"]
    assert "aaa_agent_noise" not in selected["supporting_evidence_node_ids"]
    assert selected["used_node_ids"][0] == "agent_diego"
