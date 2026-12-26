from __future__ import annotations

import csv
from pathlib import Path

from kgc_abm.experiments.baseline_report import build_baseline_report
from tests.report_fixtures import seed_minimal_report_run


def test_kgc_daily_delta_outputs(tmp_path: Path, monkeypatch) -> None:

    def fake_render(rows, png_path, svg_path):
        png_path.parent.mkdir(parents=True, exist_ok=True)
        png_path.write_bytes(b"PNG")
        svg_path.write_text("<svg />", encoding="utf-8")
        return True
    monkeypatch.setattr("kgc_abm.experiments.baseline_report._try_render_heatmap", fake_render)
    monkeypatch.setattr("kgc_abm.experiments.baseline_report._try_render_kgc_growth", fake_render)
    monkeypatch.setattr("kgc_abm.experiments.baseline_report._try_render_key_facility_heatmap", fake_render)
    monkeypatch.setattr("kgc_abm.experiments.baseline_report._try_render_performance_summary", fake_render)
    monkeypatch.setattr("kgc_abm.experiments.baseline_report._try_render_daily_delta", fake_render)
    monkeypatch.setattr("kgc_abm.experiments.baseline_report._try_render_memory_regulation", fake_render)
    run_dir = seed_minimal_report_run(tmp_path / "run")
    out_dir = tmp_path / "baseline_report"
    build_baseline_report(run_dir, out_dir)
    for name in ["kgc_daily_dynamic_delta.png", "kgc_daily_dynamic_delta.svg", "kgc_daily_dynamic_delta.csv"]:
        assert (out_dir / name).is_file(), name
    rows = list(csv.DictReader((out_dir / "kgc_daily_dynamic_delta.csv").open("r", encoding="utf-8")))
    assert rows
    assert {"day", "node_delta", "edge_delta", "before_node_count", "after_node_count", "before_edge_count", "after_edge_count", "source", "notes"}.issubset(rows[0])
