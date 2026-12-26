from __future__ import annotations

import json
from pathlib import Path

from kgc_abm.experiments.baseline_report import build_kgc_endofday_growth_stabilization


def _checkpoint(path: Path, n_nodes: int, n_edges: int) -> None:
    nodes = [{"id": f"n{i}", "labels": ["DecisionEpisode"]} for i in range(n_nodes)]
    edges = [{"source": f"n{i}", "target": f"n{i+1}", "type": "RELATED_TO"} for i in range(n_edges)]
    path.write_text(json.dumps({"graph": {"nodes": nodes, "edges": edges}}), encoding="utf-8")


def test_kgc_endofday_growth_uses_checkpoint_true_counts(tmp_path: Path) -> None:
    cp = tmp_path / "checkpoints"
    cp.mkdir()
    _checkpoint(cp / "checkpoint_day_01_end.json", 10, 20)
    _checkpoint(cp / "checkpoint_day_02_end.json", 13, 25)
    rows = build_kgc_endofday_growth_stabilization(cp, {"graph_initial_node_count": 7, "graph_initial_edge_count": 11}, expected_days=2)
    assert rows[0]["end_node_count"] == 10
    assert rows[0]["end_edge_count"] == 20
    assert rows[0]["net_new_nodes"] == 3
    assert rows[0]["net_new_edges"] == 9
    assert rows[1]["previous_end_node_count"] == 10
    assert rows[1]["net_new_nodes"] == 3
    assert rows[1]["net_new_edges"] == 5
