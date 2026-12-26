from __future__ import annotations

import csv
from pathlib import Path

from kgc_abm.experiments.baseline_report import build_baseline_report
from kgc_abm.experiments.graph_report import build_graph_report
from tests.report_fixtures import seed_minimal_report_run


def _patch_graph_renderers(monkeypatch) -> None:
    def fake_full(out_dir, checkpoint_payloads, maintenance, *, seed, skip_figures):
        if skip_figures:
            return {"full_graph_outputs": []}
        outputs = []
        for idx, _payload in enumerate(checkpoint_payloads, start=1):
            for ext in ("png", "svg"):
                p = out_dir / f"kgc_full_graph_overview_day{idx}.{ext}"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"PNG" if ext == "png" else b"<svg />")
                outputs.append(str(p))
        for ext in ("png", "svg"):
            p = out_dir / f"kgc_full_graph_overview_by_day.{ext}"
            p.write_bytes(b"PNG" if ext == "png" else b"<svg />")
            outputs.append(str(p))
        for stem in ("kgc_full_raw_graph_key_days_radial", "kgc_full_raw_graph_all_days_radial"):
            for ext in ("png", "svg"):
                p = out_dir / f"{stem}.{ext}"
                p.write_bytes(b"PNG" if ext == "png" else b"<svg />")
                outputs.append(str(p))
        return {"full_graph_outputs": outputs, "full_raw_graph_layout": "fixed_radial"}

    def fake_aggregate(out_dir, checkpoint_payloads, maintenance, *, seed, skip_figures):
        csv_path = out_dir / "kgc_label_aggregate_by_day.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["day", "source_category", "target_category", "edge_count", "source_node_count", "target_node_count", "total_nodes", "total_edges"])
            writer.writeheader()
            writer.writerow({"day": 1, "source_category": "Agent", "target_category": "Task/Responsibility", "edge_count": 1, "source_node_count": 1, "target_node_count": 1, "total_nodes": 2, "total_edges": 1})
        outputs = [str(csv_path)]
        if not skip_figures:
            for idx, _payload in enumerate(checkpoint_payloads, start=1):
                for ext in ("png", "svg"):
                    p = out_dir / f"kgc_label_aggregate_day{idx}.{ext}"
                    p.write_bytes(b"PNG" if ext == "png" else b"<svg />")
                    outputs.append(str(p))
            for ext in ("png", "svg"):
                p = out_dir / f"kgc_label_aggregate_by_day.{ext}"
                p.write_bytes(b"PNG" if ext == "png" else b"<svg />")
                outputs.append(str(p))
        csv_radial = out_dir / "kgc_label_aggregate_radial_by_day.csv"
        csv_radial.write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
        outputs.append(str(csv_radial))
        if not skip_figures:
            for ext in ("png", "svg"):
                p = out_dir / f"kgc_label_aggregate_radial_by_day.{ext}"
                p.write_bytes(b"PNG" if ext == "png" else b"<svg />")
                outputs.append(str(p))
        return {"aggregate_outputs": outputs, "aggregate_csv_rows": 1, "label_aggregate_layout": "fixed_radial"}

    monkeypatch.setattr("kgc_abm.experiments.graph_report._render_full_graphs", fake_full)
    monkeypatch.setattr("kgc_abm.experiments.graph_report._render_aggregate_graphs", fake_aggregate)


def _patch_baseline_renderers(monkeypatch) -> None:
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
    monkeypatch.setattr("kgc_abm.experiments.baseline_report._try_render_key_facility_revised", fake_render)
    monkeypatch.setattr("kgc_abm.experiments.baseline_report._try_render_kgc_endofday_growth", fake_render)


def test_graph_report_full_and_aggregate_outputs(tmp_path: Path, monkeypatch) -> None:
    _patch_graph_renderers(monkeypatch)
    run_dir = seed_minimal_report_run(tmp_path / "run")
    out_dir = tmp_path / "graph_report"
    result = build_graph_report(run_dir, out_dir, checkpoints=["day1", "day2", "day3"], modes=["full", "aggregate"])
    assert result["checkpoints_loaded"] == 3
    for name in [
        "kgc_full_graph_overview_day1.png",
        "kgc_full_graph_overview_day1.svg",
        "kgc_full_graph_overview_day2.png",
        "kgc_full_graph_overview_day2.svg",
        "kgc_full_graph_overview_day3.png",
        "kgc_full_graph_overview_day3.svg",
        "kgc_full_graph_overview_by_day.png",
        "kgc_full_graph_overview_by_day.svg",
        "kgc_label_aggregate_day1.png",
        "kgc_label_aggregate_day1.svg",
        "kgc_label_aggregate_day2.png",
        "kgc_label_aggregate_day2.svg",
        "kgc_label_aggregate_day3.png",
        "kgc_label_aggregate_day3.svg",
        "kgc_label_aggregate_by_day.png",
        "kgc_label_aggregate_by_day.svg",
        "kgc_label_aggregate_by_day.csv",
    ]:
        assert (out_dir / name).is_file(), name
    rows = list(csv.DictReader((out_dir / "kgc_label_aggregate_by_day.csv").open("r", encoding="utf-8")))
    assert rows
    assert {"day", "source_category", "target_category", "edge_count", "source_node_count", "target_node_count", "total_nodes", "total_edges"}.issubset(rows[0])


def test_baseline_report_include_graph_viz(tmp_path: Path, monkeypatch) -> None:
    _patch_graph_renderers(monkeypatch)
    _patch_baseline_renderers(monkeypatch)
    run_dir = seed_minimal_report_run(tmp_path / "run")
    out_dir = tmp_path / "baseline_report"
    result = build_baseline_report(run_dir, out_dir, include_graph_viz=True)
    assert result["graph_report"]
    assert (out_dir / "kgc_full_graph_overview_by_day.png").is_file()
    assert (out_dir / "kgc_label_aggregate_by_day.csv").is_file()
