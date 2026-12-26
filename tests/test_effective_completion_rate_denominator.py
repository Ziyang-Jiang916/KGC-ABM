from __future__ import annotations

from kgc_abm.experiments.baseline_report import compute_effective_task_completion_metrics, is_superseded_original_task_row


def test_delegated_source_completed_replacement_denominator() -> None:
    rows = [
        {
            "task_id": "pickup_src",
            "task_type": "childcare_pickup",
            "status": "delegated",
            "delegated_task_id": "pickup_src__delegated_to_agent_jun",
            "resolved_by": "handoff",
        },
        {
            "task_id": "pickup_src__delegated_to_agent_jun",
            "task_type": "childcare_pickup",
            "status": "completed",
            "source_task_id": "pickup_src",
            "resolved_by": "handoff",
        },
    ]
    metrics = compute_effective_task_completion_metrics(rows)
    assert metrics["task_count"] == 2
    assert metrics["completed_task_count"] == 1
    assert metrics["superseded_original_task_count"] == 1
    assert metrics["effective_task_denominator_excluding_superseded"] == 1
    assert metrics["effective_task_completion_rate_excluding_superseded"] == 1.0
    assert metrics["effective_task_completion_rate_excluding_superseded"] <= 1.0


def test_replacement_with_handoff_metadata_is_not_superseded_original() -> None:
    replacement = {
        "task_id": "pickup_src__delegated_to_agent_jun",
        "task_type": "childcare_pickup",
        "status": "completed",
        "source_task_id": "pickup_src",
        "resolved_by": "handoff",
    }
    assert not is_superseded_original_task_row(replacement)
