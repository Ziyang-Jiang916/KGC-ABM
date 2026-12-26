import json
from kgc_abm.agent.llm import OpenAICompatibleDecisionClient
from kgc_abm.config import LLMConfig
from kgc_abm.model.enums import DecisionType
from kgc_abm.model.records import DecisionPacket


def test_rc18_llm_prompt_uses_sanitized_packet_not_audit_ranked_payload():
    packet = DecisionPacket(
        agent_id="agent_mei",
        decision_type=DecisionType.DAILY_PLANNING,
        trigger="test",
        current_problem="test",
        current_time="2026-05-11T16:45:00",
        agent_role_summary="Mei",
        active_subgraph_types=["ego"],
        top_facts=[{"id": "agent_mei"}],
        hard_constraints=[],
        soft_preferences=[],
        candidate_actions=[{"action_id": "wait_next_tick", "kind": "wait", "allowed": True}],
        ranked_nodes=[{"node_id": "habit_agent_marta_private", "labels": ["Habit"]}],
        ranked_edges=[{"edge_id": "edge_private"}],
        selected_node_ids=["habit_agent_marta_private"],
        full_evidence_node_ids=["habit_agent_marta_private"],
        prompt_visible_node_ids=["agent_mei"],
        audit_full_node_ids=["habit_agent_marta_private"],
        filtered_from_prompt_node_ids=["habit_agent_marta_private"],
        filtered_from_prompt_reasons=[{"kind": "node", "node_id": "habit_agent_marta_private", "reason": "other_agent_private_habit"}],
        llm_prompt_packet={"agent_id": "agent_mei", "current_time": "2026-05-11T16:45:00", "candidate_actions": [{"action_id": "wait_next_tick"}], "prompt_visible_node_ids": ["agent_mei"], "audit_full_node_ids": ["habit_agent_marta_private"], "filtered_from_prompt_node_ids": ["habit_agent_marta_private"]},
    )
    prompt = OpenAICompatibleDecisionClient(LLMConfig())._prompt(packet)
    assert "ranked_nodes" not in prompt
    assert "ranked_edges" not in prompt
    assert "selected_node_ids" not in prompt
    assert "full_evidence_node_ids" not in prompt
    assert "audit_full_node_ids" not in prompt
    assert "habit_agent_marta_private" not in prompt  # audit-only IDs are not LLM-visible
    data = json.loads(prompt)
    assert data["prompt_visible_node_ids"] == ["agent_mei"]
