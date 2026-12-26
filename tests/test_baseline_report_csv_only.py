"""v5.2 regression: ``baseline-report --csv-only`` and ``--no-figures``
must produce CSV/MD without invoking matplotlib at all.

This test asserts that:

1. Calling ``build_baseline_report(skip_figures=True)`` returns
   ``figures_rendered`` with all entries False.
2. The four canonical CSV / MD outputs are written.
3. No PNG / SVG figures are written when ``skip_figures=True``.
4. The CLI parser accepts the ``--csv-only`` and ``--no-figures``
   options.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from kgc_abm.cli import build_parser
from kgc_abm.config import RuntimeConfig
from kgc_abm.experiments.baseline_report import build_baseline_report
from kgc_abm.sim.engine import KGCSimulation


ROOT = Path(__file__).resolve().parents[1]


def _seed_run(out_dir: Path) -> Path:
    cfg = RuntimeConfig.from_yaml(str(ROOT / "configs" / "smoke_schedule_v2_1day.yaml"))
    cfg.simulation.end_time = "07:30"
    cfg.simulation.end_hour = 9
    sim = KGCSimulation(config=cfg, output_dir=out_dir)
    sim.run()
    return out_dir


class CsvOnlyBaselineReportTests(unittest.TestCase):
    REQUIRED_OUTPUTS = (
        "baseline_facility_occupancy.csv",
        "baseline_summary_table.csv",
        "baseline_summary_table.md",
        "kgc_dynamic_growth_by_day.csv",
        "baseline_report_summary.md",
    )

    FIGURE_OUTPUTS = (
        "facility_occupancy_heatmap.png",
        "facility_occupancy_heatmap.svg",
        "kgc_dynamic_growth.png",
        "kgc_dynamic_growth.svg",
    )

    def test_csv_only_skips_figures_but_writes_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _seed_run(Path(tmp) / "run")
            out_dir = Path(tmp) / "baseline_csv_only"
            result = build_baseline_report(run_dir, out_dir, skip_figures=True)

            self.assertTrue(result["skip_figures"])
            self.assertFalse(result["figures_rendered"]["facility_occupancy"])
            self.assertFalse(result["figures_rendered"]["kgc_dynamic_growth"])
            self.assertGreater(result["summary_rows"], 0)

            for fname in self.REQUIRED_OUTPUTS:
                p = out_dir / fname
                self.assertTrue(p.is_file(), f"missing required output {p}")
            for fname in self.FIGURE_OUTPUTS:
                p = out_dir / fname
                self.assertFalse(
                    p.is_file(),
                    f"figure file should not exist when skip_figures=True: {p}",
                )

            warnings = result.get("figures_warnings") or []
            self.assertTrue(
                any("matplotlib was not imported" in w for w in warnings),
                f"expected a 'not imported' warning, got {warnings}",
            )

    def test_csv_only_does_not_import_matplotlib(self) -> None:
        """If matplotlib was not already imported at test start, a
        ``--csv-only`` run should keep it out of ``sys.modules``."""

        # Hard to fully guarantee since pytest's collector may import
        # matplotlib transitively, but we can at least confirm that
        # build_baseline_report itself does not pull it in by deleting
        # any cached module first.
        for mod_name in [k for k in list(sys.modules.keys()) if k.startswith("matplotlib")]:
            sys.modules.pop(mod_name, None)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _seed_run(Path(tmp) / "run")
            out_dir = Path(tmp) / "baseline_csv_only_2"
            build_baseline_report(run_dir, out_dir, skip_figures=True)

            # matplotlib must not have been imported by us.
            self.assertFalse(
                any(k.startswith("matplotlib") for k in sys.modules),
                "build_baseline_report imported matplotlib despite skip_figures=True",
            )


class CliFlagAcceptanceTests(unittest.TestCase):
    """Both ``--csv-only`` and ``--no-figures`` are accepted by the CLI parser."""

    def test_csv_only_flag_parses(self) -> None:
        parser = build_parser()
        ns = parser.parse_args([
            "baseline-report",
            "--run-dir", "/tmp/rundir",
            "--out", "/tmp/outdir",
            "--csv-only",
        ])
        self.assertTrue(getattr(ns, "csv_only"))

    def test_no_figures_flag_parses(self) -> None:
        parser = build_parser()
        ns = parser.parse_args([
            "baseline-report",
            "--run-dir", "/tmp/rundir",
            "--out", "/tmp/outdir",
            "--no-figures",
        ])
        self.assertTrue(getattr(ns, "no_figures"))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
