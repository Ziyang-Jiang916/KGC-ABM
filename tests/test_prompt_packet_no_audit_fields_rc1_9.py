from kgc_abm.agent.llm import OpenAICompatibleDecisionClient
from kgc_abm.config import LLMConfig
from kgc_abm.model.enums import DecisionType
from kgc_abm.model.records import DecisionPacket


def test_rc19_prompt_payload_never_serializes_audit_packet_fields():
    packet = DecisionPacket(
        agent_id="agent_mei",
        decision_type=DecisionType.COORDINATION_REQUEST,
        trigger="caregiver unavailable",
        current_problem="Need backup pickup",
        current_time="2026-05-11T16:30:00",
        agent_role_summary="Mei",
        active_subgraph_types=["coordination"],
        top_facts=[],
        hard_constraints=[],
        soft_preferences=[],
        candidate_actions=[],
        packet_id="packet_prompt",
        audit_full_node_ids=["habit_agent_jun_private"],
        full_evidence_node_ids=["habit_agent_jun_private"],
        ranked_nodes=[{"node_id": "habit_agent_jun_private"}],
        selected_node_ids=["habit_agent_jun_private"],
        filtered_from_prompt_node_ids=["habit_agent_jun_private"],
        llm_prompt_packet={
            "agent_id": "agent_mei",
            "prompt_visible_node_ids": ["agent_mei", "agent_jun"],
            "ranked_nodes": [{"node_id": "habit_agent_jun_private"}],
            "selected_node_ids": ["habit_agent_jun_private"],
            "full_evidence_node_ids": ["habit_agent_jun_private"],
            "audit_full_node_ids": ["habit_agent_jun_private"],
            "filtered_from_prompt_node_ids": ["habit_agent_jun_private"],
        },
    )
    client = OpenAICompatibleDecisionClient(LLMConfig(enabled=False))
    prompt = client._prompt(packet)
    assert "ranked_nodes" not in prompt
    assert "selected_node_ids" not in prompt
    assert "full_evidence_node_ids" not in prompt
    assert "audit_full_node_ids" not in prompt
    assert "filtered_from_prompt_node_ids" not in prompt
    assert "habit_agent_jun_private" not in prompt
