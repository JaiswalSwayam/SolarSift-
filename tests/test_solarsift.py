"""Unit tests for SolarSift 2.0 (stdlib tests always run; pandas tests run when installed)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from datetime import date
from pathlib import Path

from generate_demo_data import generate_demo_dataset
from preview_engine import compute_preview

HAS_PANDAS = importlib.util.find_spec("pandas") is not None


class DemoAndPreviewTests(unittest.TestCase):
    def test_demo_generator_creates_four_csv_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            counts = generate_demo_dataset(tmp, days=5)
            self.assertEqual(len(counts), 4)
            for name, rows in counts.items():
                self.assertTrue((Path(tmp) / name).exists())
                self.assertGreater(rows, 0)

    def test_preview_engine_surfaces_flag_and_missing_day(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            generate_demo_dataset(tmp, days=21)
            result = compute_preview(Path(tmp), threshold=70.0, min_readings=48)
            summary = result["summary"]
            self.assertEqual(summary["plant_count"], 2)
            self.assertEqual(summary["inverter_count"], 12)
            self.assertEqual(summary["date_count"], 21)
            self.assertGreaterEqual(summary["flagged_inverter_days"], 1)
            self.assertEqual(summary["missing_inverter_days"], 1)
            self.assertAlmostEqual(summary["weather_coverage_pct"], 100.0, places=1)
            self.assertTrue(any(f["inverter"] == "INV_1C" for f in result["flags"]))


@unittest.skipUnless(HAS_PANDAS, "pandas not installed in this environment")
class PandasPipelineTests(unittest.TestCase):
    def test_end_to_end_loader_and_analysis(self) -> None:
        from analysis import build_analysis
        from app_helpers import build_impact_snapshot, preset_date_window, resolve_date_range
        from data_loader import load_from_directory
        from export_utils import analysis_bundle_zip, csv_bytes

        with tempfile.TemporaryDirectory() as tmp:
            generate_demo_dataset(tmp, days=18)
            df = load_from_directory(tmp)
            result = build_analysis(df, deviation_threshold=70.0, min_readings=48)

            self.assertFalse(result["rpi_matrix"].empty)
            self.assertFalse(result["plant_comparison"].empty)
            self.assertGreaterEqual(result["summary"]["flagged_inverter_days"], 1)
            self.assertEqual(result["summary"]["inverter_days_without_readings"], 1)

            snapshot = build_impact_snapshot(result)
            self.assertEqual(snapshot["records_analysed"], result["summary"]["record_count"])
            self.assertEqual(resolve_date_range((date(2026, 5, 1),)), (date(2026, 5, 1), date(2026, 5, 1)))
            start, end = preset_date_window(date(2026, 5, 1), date(2026, 5, 21), "Last 7 days")
            self.assertEqual((start, end), (date(2026, 5, 15), date(2026, 5, 21)))

            payload = csv_bytes(result["screening_flags"])
            self.assertTrue(payload.startswith(b"\xef\xbb\xbf"))
            bundle = analysis_bundle_zip(result, "unit-test")
            self.assertGreater(len(bundle), 500)


if __name__ == "__main__":
    unittest.main()
