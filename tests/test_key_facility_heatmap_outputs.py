from __future__ import annotations

import csv
from pathlib import Path

from kgc_abm.experiments.baseline_report import build_baseline_report
from tests.report_fixtures import seed_minimal_report_run


def test_key_facility_heatmap_outputs(tmp_path: Path, monkeypatch) -> None:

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
    for name in ["key_facility_occupancy_heatmap.png", "key_facility_occupancy_heatmap.svg", "key_facility_occupancy_heatmap.csv"]:
        assert (out_dir / name).is_file(), name
    rows = list(csv.DictReader((out_dir / "key_facility_occupancy_heatmap.csv").open("r", encoding="utf-8")))
    assert rows
    assert {"day", "bin_start", "bin_end", "facility", "mean_occupancy", "unique_agent_count", "agent_tick_count"}.issubset(rows[0])
    facilities = {r["facility"] for r in rows}
    assert "In Transit" not in facilities
    assert "Library" not in facilities
    assert "Neighborhood Park" not in facilities
