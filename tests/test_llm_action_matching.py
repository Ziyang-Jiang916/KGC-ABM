from kgc_abm.agent.llm import OpenAICompatibleDecisionClient
from kgc_abm.config import LLMConfig
from kgc_abm.model.enums import ActionKind, DecisionType
from kgc_abm.model.records import DecisionPacket


def test_llm_structured_output_normalizes_to_candidate_action() -> None:
    packet = DecisionPacket(
        agent_id="agent_a",
        decision_type=DecisionType.PLAN_REVISION,
        trigger="deadline",
        current_problem="go to school",
        current_time="2026-05-04T07:30:00",
        agent_role_summary="tester",
        active_subgraph_types=["ego"],
        top_facts=[],
        hard_constraints=[],
        soft_preferences=[],
        candidate_actions=[
            {"kind": "wait", "parameters": {}, "summary": "Wait."},
            {"kind": "travel", "parameters": {"task_id": "task_abc", "destination_place": "place_school", "route_ids": ["route_north_school"]}, "summary": "Travel to school."},
        ],
    )
    client = OpenAICompatibleDecisionClient(LLMConfig(enabled=False))
    decision = client._validate_and_convert(
        {"action": "go", "task": "TASK_ABC", "route": "route_north_school", "confidence": "0.8", "explanation": "Need to depart."},
        packet,
    )
    assert decision is not None
    assert decision.kind == ActionKind.TRAVEL
    assert client.last_normalization_applied is True
    assert client.last_validation_status in {"attempted_success", "repaired_success"}


def test_invalid_action_selected_from_llm_is_rejected() -> None:
    packet = DecisionPacket(
        agent_id="agent_a",
        decision_type=DecisionType.PLAN_REVISION,
        trigger="deadline",
        current_problem="go to school",
        current_time="2026-05-04T07:30:00",
        agent_role_summary="tester",
        active_subgraph_types=["ego"],
        top_facts=[],
        hard_constraints=[],
        soft_preferences=[],
        candidate_actions=[{"kind": "wait", "parameters": {}, "summary": "Wait."}],
    )
    client = OpenAICompatibleDecisionClient(LLMConfig(enabled=False))
    decision = client._validate_and_convert({"selected_action": "teleport", "confidence": 0.2, "explanation": "bad"}, packet)
    assert decision is None
    assert client.last_validation_status in {"attempted_invalid_action", "attempted_invalid_action_kind"}
