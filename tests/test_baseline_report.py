"""Tests for the baseline-report builder.

v5.2.1 follow-up: the original ``test_full_pipeline`` test triggered the
matplotlib figure pipeline which would block the default ``pytest -q``
run while matplotlib built its font cache (and could hang indefinitely
in containerised CI environments). The full-figure pipeline test is now
gated behind ``KGC_ABM_RUN_INTEGRATION=1``; the default test path uses
``skip_figures=True`` so that no matplotlib import is required.
"""

from __future__ import annotations

import csv
import os
import tempfile
import unittest
from pathlib import Path

try:
    import pytest  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - pytest is the standard runner
    pytest = None  # type: ignore[assignment]

from kgc_abm.config import RuntimeConfig
from kgc_abm.experiments.baseline_report import (
    build_baseline_report,
    build_baseline_summary,
    build_facility_occupancy,
    build_kgc_growth,
    categorize_node_type,
)
from kgc_abm.sim.engine import KGCSimulation


def _seed_run(out_dir: Path) -> Path:
    cfg = RuntimeConfig.from_yaml("configs/smoke_schedule_v2_1day.yaml")
    cfg.simulation.end_time = "07:30"
    cfg.simulation.end_hour = 9
    sim = KGCSimulation(config=cfg, output_dir=out_dir)
    sim.run()
    return out_dir


class CategorizeTests(unittest.TestCase):
    def test_categorize_known_types(self) -> None:
        self.assertEqual(categorize_node_type("Task"), "Task / Responsibility-related")
        self.assertEqual(categorize_node_type("DecisionEpisode"), "Decision / Planning-related")
        self.assertEqual(categorize_node_type("DirectMessage"), "Communication / Social-related")
        self.assertEqual(categorize_node_type("Claim"), "Event / Claim / Memory-related")


class OccupancyTests(unittest.TestCase):
    def test_empty_input_returns_empty(self) -> None:
        self.assertEqual(build_facility_occupancy([]), [])

    def test_basic_grid(self) -> None:
        rows = [
            {"time": "2026-05-04T07:05:00", "agent_id": "agent_a", "current_place": "School", "traveling": "false"},
            {"time": "2026-05-04T07:35:00", "agent_id": "agent_a", "current_place": "School", "traveling": "false"},
            {"time": "2026-05-04T07:35:00", "agent_id": "agent_b", "current_place": "", "traveling": "true"},
        ]
        out = build_facility_occupancy(rows, bin_minutes=30)
        # All output rows include day_index 1.
        self.assertTrue(out)
        # School at 07:00 should have agent_a; In Transit at 07:30 should have agent_b.
        school_0700 = [r for r in out if r["facility_name"] == "School" and r["time_bin_start"] == "07:00" and r["day_index"] == 1]
        self.assertEqual(school_0700[0]["agent_count"], 1)
        transit_0730 = [r for r in out if r["facility_name"] == "In Transit" and r["time_bin_start"] == "07:30" and r["day_index"] == 1]
        self.assertEqual(transit_0730[0]["agent_count"], 1)

    def test_unique_counting_does_not_inflate_with_repeated_ticks(self) -> None:
        """v5.1 repair: three 10-minute ticks of the same agent in a 30-min
        bin must count as 1 unique agent, not 3."""

        rows = [
            # Same agent, same facility, three consecutive ticks inside the
            # 07:00-07:30 bin.
            {"time": "2026-05-04T07:00:00", "agent_id": "agent_a", "current_place": "North Homes", "traveling": "false"},
            {"time": "2026-05-04T07:10:00", "agent_id": "agent_a", "current_place": "North Homes", "traveling": "false"},
            {"time": "2026-05-04T07:20:00", "agent_id": "agent_a", "current_place": "North Homes", "traveling": "false"},
        ]
        out = build_facility_occupancy(rows, bin_minutes=30)
        nh_bin = [r for r in out if r["facility_name"] == "North Homes" and r["time_bin_start"] == "07:00" and r["day_index"] == 1]
        self.assertEqual(len(nh_bin), 1)
        cell = nh_bin[0]
        self.assertEqual(cell["unique_agent_count"], 1)
        self.assertEqual(cell["agent_count"], 1)  # unique-by-default
        self.assertEqual(cell["agent_tick_count"], 3)
        # mean_occupancy = 3 ticks / 3 ticks-per-bin = 1.0
        self.assertAlmostEqual(float(cell["mean_occupancy"]), 1.0, places=2)
        # agent_ids must be deduplicated.
        self.assertEqual(cell["agent_ids"], "agent_a")

    def test_missing_days_are_marked_not_applicable(self) -> None:
        """1-day smoke run: Day2/Day3 cells are status=not_applicable, not 0."""

        rows = [
            {"time": "2026-05-04T07:05:00", "agent_id": "agent_a", "current_place": "School", "traveling": "false"},
        ]
        out = build_facility_occupancy(rows, bin_minutes=30, expected_days=3)
        days = sorted({r["day_index"] for r in out})
        self.assertEqual(days, [1, 2, 3])
        day2_cells = [r for r in out if r["day_index"] == 2]
        self.assertTrue(day2_cells)
        for c in day2_cells:
            self.assertEqual(c["status"], "not_applicable")
            self.assertEqual(c["agent_count"], "")
            self.assertEqual(c["unique_agent_count"], "")


class SummaryTableTests(unittest.TestCase):
    def test_summary_table_has_four_metrics(self) -> None:
        rows = build_baseline_summary([], [], [])
        names = [r["metric"] for r in rows]
        self.assertEqual(names, [
            "work_shift_completion_rate",
            "school_pickup_dropoff_on_time_rate_raw",
            "school_pickup_dropoff_on_time_rate_transfer_aware",
            "average_lateness_deadline_tasks",
            "fallback_rate",
        ])


class KGCGrowthTests(unittest.TestCase):
    def test_kgc_growth_categorises_rows(self) -> None:
        rows = [
            {"day_index": "1", "node_delta": "2", "edge_delta": "3", "action_type": "task_create"},
            {"day_index": "1", "node_delta": "1", "edge_delta": "0", "action_type": "decision_episode_create"},
            {"day_index": "2", "node_delta": "1", "edge_delta": "1", "action_type": "directmessage_send"},
        ]
        growth = build_kgc_growth(rows)
        self.assertGreater(len(growth), 0)
        cats = {r["node_category"] for r in growth}
        self.assertIn("Task / Responsibility-related", cats)


class BuildBaselineReportTests(unittest.TestCase):
    """Default test: CSV/MD outputs only, no matplotlib invocation.

    The previous v5.2 implementation called ``build_baseline_report`` with the
    default (``skip_figures=False``) which triggered matplotlib's figure
    pipeline. Under the project's default ``pytest -q`` execution this would
    cause matplotlib to build its font cache during test collection, often
    blocking past the test timeout. v5.2.1 follow-up: the default test path
    asserts the CSV/MD outputs via ``skip_figures=True`` (no matplotlib),
    matching the documented ``baseline-report --csv-only`` mode. The full
    figure pipeline retains coverage via the integration test below.
    """

    REQUIRED_CSV_OUTPUTS = (
        "baseline_facility_occupancy.csv",
        "baseline_summary_table.csv",
        "baseline_summary_table.md",
        "kgc_dynamic_growth_by_day.csv",
        "baseline_report_summary.md",
    )

    def test_full_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _seed_run(Path(tmp) / "run")
            out_dir = Path(tmp) / "baseline"
            # v5.2.1: default test path uses skip_figures=True so the test
            # never needs matplotlib's font cache. The figure pipeline is
            # exercised in the gated integration test below.
            result = build_baseline_report(run_dir, out_dir, skip_figures=True)
            self.assertGreater(result["occupancy_rows"], 0)
            self.assertEqual(result["summary_rows"], 5)
            for name in self.REQUIRED_CSV_OUTPUTS:
                self.assertTrue((out_dir / name).is_file())


_integration_mark = pytest.mark.integration if pytest is not None else (lambda x: x)
_figure_pipeline_mark = (
    pytest.mark.figure_pipeline if pytest is not None else (lambda x: x)
)


@_integration_mark
@_figure_pipeline_mark
@unittest.skipUnless(
    os.getenv("KGC_ABM_RUN_INTEGRATION") == "1"
    or os.getenv("KGC_ABM_RUN_FIGURE_PIPELINE") == "1",
    "figure pipeline integration test - set KGC_ABM_RUN_INTEGRATION=1 "
    "or KGC_ABM_RUN_FIGURE_PIPELINE=1 to run",
)
class BuildBaselineReportFullFigureTests(unittest.TestCase):
    """Integration test: exercises the full matplotlib figure pipeline.

    This test is skipped by default because matplotlib's font cache build
    can block ``pytest -q`` for long periods on first invocation. Run with
    ``KGC_ABM_RUN_INTEGRATION=1 pytest -q`` to include it.
    """

    def test_full_pipeline_with_figures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _seed_run(Path(tmp) / "run")
            out_dir = Path(tmp) / "baseline"
            result = build_baseline_report(run_dir, out_dir)
            self.assertGreater(result["occupancy_rows"], 0)
            self.assertEqual(result["summary_rows"], 5)
            for name in [
                "baseline_facility_occupancy.csv",
                "baseline_summary_table.csv",
                "baseline_summary_table.md",
                "kgc_dynamic_growth_by_day.csv",
                "baseline_report_summary.md",
            ]:
                self.assertTrue((out_dir / name).is_file())


if __name__ == "__main__":
    unittest.main()
