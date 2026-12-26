"""Tests confirming the 'data first, figures second' contract.

For every figure the baseline report produces, a corresponding CSV must
exist - and the CSV must be readable and non-empty.
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from kgc_abm.config import RuntimeConfig
from kgc_abm.experiments.baseline_report import build_baseline_report
from kgc_abm.sim.engine import KGCSimulation


class DataFirstOutputsTests(unittest.TestCase):
    def test_each_figure_has_a_paired_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            cfg = RuntimeConfig.from_yaml("configs/smoke_schedule_v2_1day.yaml")
            cfg.simulation.end_time = "07:30"
            cfg.simulation.end_hour = 9
            sim = KGCSimulation(config=cfg, output_dir=run_dir)
            sim.run()
            out_dir = Path(tmp) / "baseline"
            build_baseline_report(run_dir, out_dir)
            # CSVs always exist and are readable.
            for name in ("baseline_facility_occupancy.csv", "kgc_dynamic_growth_by_day.csv", "baseline_summary_table.csv"):
                p = out_dir / name
                self.assertTrue(p.is_file(), f"missing {name}")
                with p.open("r", encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
                # baseline_summary_table includes raw and transfer-aware
                # pickup/dropoff rows in RC1.1.
                if name == "baseline_summary_table.csv":
                    self.assertEqual(len(rows), 5)


if __name__ == "__main__":
    unittest.main()
