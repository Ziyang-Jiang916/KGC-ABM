from __future__ import annotations

import json
from pathlib import Path

from kgc_abm.experiments.graph_report import build_graph_report


def _checkpoint(path: Path, day: int) -> None:
    nodes = [
        {"id": "agent_a", "labels": ["Agent"]},
        {"id": "place_school", "labels": ["Place"]},
        {"id": f"decision_{day}", "labels": ["DecisionEpisode"]},
    ]
    edges = [
        {"source": "agent_a", "target": "place_school", "type": "LOCATED_AT"},
        {"source": "agent_a", "target": f"decision_{day}", "type": "USES_IN_DECISION"},
    ]
    path.write_text(json.dumps({"graph": {"nodes": nodes, "edges": edges}}), encoding="utf-8")


def test_full_raw_graph_fixed_radial_outputs(tmp_path: Path) -> None:
    run = tmp_path / "run"
    cps = run / "checkpoints"
    cps.mkdir(parents=True)
    for day in [1, 3, 5, 7]:
        _checkpoint(cps / f"checkpoint_day_{day:02d}_end.json", day)
    out = tmp_path / "graph_report"
    result = build_graph_report(run, out, checkpoints=["day1", "day3", "day5", "day7"], modes=["full", "aggregate"])
    assert result["full_raw_graph_layout"] == "fixed_radial"
    assert (out / "kgc_full_raw_graph_key_days_radial.png").is_file()
    assert (out / "kgc_full_raw_graph_key_days_radial.svg").is_file()
    assert (out / "kgc_full_raw_graph_all_days_radial.png").is_file()
    assert (out / "kgc_label_aggregate_radial_by_day.csv").is_file()
    manifest = json.loads((out / "graph_report_manifest.json").read_text(encoding="utf-8"))
    assert manifest["full_raw_graph_layout"] == "fixed_radial"
    assert manifest["label_aggregate_layout"] == "fixed_radial"
