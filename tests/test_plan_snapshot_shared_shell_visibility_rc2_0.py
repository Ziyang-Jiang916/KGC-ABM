from kgc_abm.graph.property_graph import PropertyGraph
from kgc_abm.graph.visibility import make_visibility_metadata, node_visibility_reason
from kgc_abm.maintenance.graph_revision import GraphRevisionEngine
from kgc_abm.model.records import TaskState


def _base_graph():
    graph = PropertyGraph()
    for aid in ["agent_mei", "agent_jun", "agent_ava"]:
        graph.add_node(["Agent"], {"name": aid, **make_visibility_metadata(scope="world", visibility_reason="public agent shell")}, node_id=aid)
    graph.add_node(["Place"], {"name": "School", **make_visibility_metadata(scope="world", visibility_reason="public place")}, node_id="school")
    return graph


def test_rc20_full_plan_snapshot_private_by_owner_but_shell_visible_to_participant():
    graph = _base_graph()
    revision = GraphRevisionEngine(graph)
    task = TaskState(
        task_id="task_ava_pickup",
        name="Pick up Ava",
        task_type="school_pickup",
        destination_place="school",
        earliest_start="17:00",
        latest_finish="17:45",
        priority_level=9,
        deadline_rigidity=1.0,
        failure_cost=1.0,
        beneficiary_id="agent_ava",
        assigned_to="agent_mei",
    )
    revision.sync_task(task, "agent_mei", 8)
    snapshot = revision.create_plan_snapshot("agent_jun", 8, ["task_ava_pickup"], "2026-05-11T16:30:00", "Jun private schedule")
    shells = revision.materialize_coordination_plan_shells(task_id="task_ava_pickup", requester_id="agent_mei", delegate_agent_id="agent_jun", beneficiary_id="agent_ava", coordination_id="coord_test")

    plan_node = graph.nodes[snapshot.plan_id].to_dict()
    shell_node = graph.nodes[shells["plan_commitment_id"]].to_dict()
    ok_plan_mei, reason_plan_mei = node_visibility_reason(plan_node, "agent_mei", {"agent_id": "agent_mei", "current_task_ids": ["task_ava_pickup"], "visible_agent_ids": ["agent_jun"], "beneficiary_ids": ["agent_ava"], "strict_graph_semantic": True})
    ok_plan_jun, _ = node_visibility_reason(plan_node, "agent_jun", {"agent_id": "agent_jun", "strict_graph_semantic": True})
    ok_shell_mei, _ = node_visibility_reason(shell_node, "agent_mei", {"agent_id": "agent_mei", "current_task_ids": ["task_ava_pickup"], "visible_agent_ids": ["agent_jun"], "beneficiary_ids": ["agent_ava"], "strict_graph_semantic": True})

    assert ok_plan_mei is False
    assert "PlanSnapshot" in reason_plan_mei or "private" in reason_plan_mei
    assert ok_plan_jun is True
    assert ok_shell_mei is True
    assert graph.nodes[snapshot.plan_id].properties["private_by_owner"] is True
    assert graph.nodes[snapshot.plan_id].properties["prompt_visible_to_other_agent"] is False


def test_rc20_malicious_shared_shell_with_private_fields_is_blocked():
    node = {
        "node_id": "coordination_plan_shell_bad",
        "labels": ["CoordinationPlanShell"],
        "properties": {
            "visibility_scope": "coordination_visible",
            "visibility_reason": "bad shell",
            "allowed_agent_ids": ["agent_mei", "agent_jun"],
            "participants": ["agent_mei", "agent_jun"],
            "task_id": "task_ava_pickup",
            "future_schedule": "Jun private schedule detail",
            "prompt_visible": True,
            "audit_only": False,
        },
    }
    ok, reason = node_visibility_reason(node, "agent_mei", {"agent_id": "agent_mei", "current_task_ids": ["task_ava_pickup"], "visible_agent_ids": ["agent_jun"], "strict_graph_semantic": True})
    assert ok is False
    assert "shared_shell_contains_forbidden_private_fields" in reason
