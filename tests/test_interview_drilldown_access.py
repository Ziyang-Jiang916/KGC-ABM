from types import SimpleNamespace
from kgc_abm.developer.interview import AgentInterviewer
from kgc_abm.graph.property_graph import PropertyGraph


def test_interview_why_cards_include_decision_drilldown():
    graph = PropertyGraph()
    graph.add_node(node_id="agent_a", labels=["Agent"], properties={"name": "Agent A"})
    graph.add_node(node_id="decision_1", labels=["DecisionEpisode", "Event"], properties={
        "episode_shell": {"decision_id": "decision_1", "selected_action": "travel", "task_name": "pickup", "selected_route_ids": ["route_a"]},
        "full_evidence_node_ids": ["agent_a"],
        "full_evidence_edge_ids": [],
        "evidence_facts": [{"kind": "node", "id": "agent_a"}],
        "evidence_detail_available": True,
    })
    agent = SimpleNamespace(name="Agent A", current_place="home", known_claim_ids=[])
    sim = SimpleNamespace(
        agents={"agent_a": agent},
        graph=graph,
        world=SimpleNamespace(current_time_iso=lambda: "2026-05-05T09:00:00"),
        decision_trace=[{"agent_id": "agent_a", "decision_id": "decision_1", "selected_action": "travel", "accepted": True, "used_node_ids": ["agent_a"], "used_edge_ids": [], "explanation": "route was reliable"}],
        route_candidate_trace=[],
        next_relevant_task=lambda agent_id: None,
        available_backups_for_task=lambda task: [],
    )
    cards = AgentInterviewer().collect_evidence_cards(sim, "agent_a", "为什么这么做", "why_decision")
    assert any(card["card_id"].startswith("card_decision_drilldown_") for card in cards)
