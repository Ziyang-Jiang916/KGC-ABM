import json
from pathlib import Path

from kgc_abm.experiments.visibility_metadata_migration import migrate_visibility_metadata


def test_rc20_migrate_visibility_metadata_conservative_defaults(tmp_path: Path):
    checkpoint = tmp_path / "legacy_checkpoint.json"
    payload = {
        "graph": {
            "nodes": [
                {"id": "agent_mei", "labels": ["Agent"], "properties": {"name": "Mei"}},
                {"id": "route_school", "labels": ["Route"], "properties": {"name": "School route"}},
                {"id": "plan_snapshot_agent_jun_private", "labels": ["PlanSnapshot"], "properties": {"summary": "private"}},
                {"id": "task_pattern_unknown_private", "labels": ["TaskPattern"], "properties": {"name": "unknown owner pattern"}},
                {"id": "coordination_plan_shell_test", "labels": ["CoordinationPlanShell"], "properties": {"requester_id": "agent_mei", "assigned_to": "agent_jun", "task_id": "task_ava_pickup"}},
            ],
            "edges": [
                {"id": "edge_public", "source": "agent_mei", "target": "route_school", "type": "USES_ROUTE", "properties": {}},
                {"id": "edge_private", "source": "agent_jun", "target": "plan_snapshot_agent_jun_private", "type": "USES_IN_PLAN", "properties": {}},
            ],
        }
    }
    checkpoint.write_text(json.dumps(payload), encoding="utf-8")
    out = tmp_path / "migrated.json"
    report = migrate_visibility_metadata(checkpoint, out, tmp_path / "migration_report")

    migrated = json.loads(out.read_text(encoding="utf-8"))
    nodes = {n["id"]: n for n in migrated["graph"]["nodes"]}
    assert nodes["agent_mei"]["properties"]["visibility_scope"] == "world"
    assert nodes["route_school"]["properties"]["visibility_scope"] == "world"
    assert nodes["plan_snapshot_agent_jun_private"]["properties"]["visibility_scope"] == "agent_private"
    assert nodes["plan_snapshot_agent_jun_private"]["properties"]["owner_agent_id"] == "agent_jun"
    assert nodes["task_pattern_unknown_private"]["properties"]["visibility_scope"] == "audit_only"
    assert nodes["task_pattern_unknown_private"]["properties"]["prompt_visible"] is False
    assert nodes["coordination_plan_shell_test"]["properties"]["visibility_scope"] == "coordination_visible"
    assert report["audit_only_default_count"] >= 1
    assert report["unresolved_sensitive_count"] >= 1
    assert (tmp_path / "migration_report" / "visibility_metadata_migration_report.json").exists()
    assert (tmp_path / "migration_report" / "visibility_metadata_unresolved.csv").exists()
