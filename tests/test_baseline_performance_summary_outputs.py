from __future__ import annotations

import csv
from pathlib import Path

from kgc_abm.experiments.baseline_report import build_baseline_report
from tests.report_fixtures import seed_minimal_report_run


def test_baseline_performance_summary_outputs(tmp_path: Path, monkeypatch) -> None:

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
    for name in ["baseline_performance_summary.png", "baseline_performance_summary.svg", "baseline_performance_summary.csv"]:
        assert (out_dir / name).is_file(), name
    rows = list(csv.DictReader((out_dir / "baseline_performance_summary.csv").open("r", encoding="utf-8")))
    metrics = [r["metric"] for r in rows]
    assert "LLM success rate" in metrics
    assert "Pickup/dropoff on-time rate (transfer-aware)" in metrics
    for row in rows:
        if row["rate"]:
            assert 0.0 <= float(row["rate"]) <= 1.0
    pickup_row = next(r for r in rows if r["metric"] == "Pickup/dropoff on-time rate (transfer-aware)")
    assert pickup_row["denominator"] == "3"
    assert pickup_row["rate"] == "1.0"
