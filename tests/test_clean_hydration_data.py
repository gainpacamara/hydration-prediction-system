"""Unit tests for HPSND-22 dataset cleaning and transformation pipeline."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from clean_hydration_data import (  # noqa: E402
    CLEAN_COLUMNS,
    RAW_TO_CLEAN_MAP,
    clean_dataset,
    write_cleaned_outputs,
)


def _write_raw(path: Path, rows: list[list[str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(list(RAW_TO_CLEAN_MAP.keys()))
        writer.writerows(rows)


class CleanHydrationDataTests(unittest.TestCase):
    def test_deduplicates_normalizes_units_and_drops_bad_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_path = Path(tmp) / "raw.csv"
            rows = [
                # Standard valid row
                ["25", "Male", "70", "2.50", "Moderate", "Normal", "Good"],
                # Exact duplicate after normalization (" male ", "70 kg", "2500 ml")
                ["25 yrs", " male ", "70 kg", "2500 ml", "moderate", " normal ", "good"],
                # Distinct valid row with lbs conversion (154.32 lbs ~= 70.0 kg)
                ["30", "f", "154.32 lbs", "2.10 L", "High", "Hot", "Good"],
                # Missing age -> dropped
                ["NA", "Male", "70", "2.50", "Low", "Cold", "Good"],
                # Out-of-range weight -> dropped
                ["40", "Female", "500", "2.00", "Low", "Normal", "Poor"],
                # Invalid category -> dropped
                ["35", "Male", "75", "2.40", "Extreme", "Hot", "Good"],
            ]
            _write_raw(raw_path, rows)

            cleaned, log = clean_dataset(raw_path)
            self.assertEqual(log["summary"]["raw_rows"], 6)
            self.assertEqual(log["summary"]["dropped_missing_rows"], 1)
            self.assertEqual(log["summary"]["dropped_invalid_rows"], 2)
            self.assertEqual(log["summary"]["exact_duplicates_removed"], 1)
            self.assertEqual(log["summary"]["cleaned_rows"], 2)

            # Check snake_case columns and unit conversions
            self.assertEqual(tuple(cleaned[0].keys()), CLEAN_COLUMNS)
            self.assertEqual(cleaned[1]["gender"], "Female")
            self.assertAlmostEqual(cleaned[1]["weight_kg"], 70.0, places=1)
            self.assertAlmostEqual(cleaned[1]["daily_water_intake_liters"], 2.1, places=2)

    def test_write_cleaned_outputs_writes_csv_and_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_path = tmp_path / "raw.csv"
            out_csv = tmp_path / "cleaned.csv"
            out_log = tmp_path / "cleaning_log.json"

            _write_raw(
                raw_path,
                [
                    ["22", "Female", "60", "2.00", "Low", "Normal", "Good"],
                    ["45", "Male", "90", "2.20", "Low", "Cold", "Poor"],
                ],
            )
            cleaned, log = clean_dataset(raw_path)
            write_cleaned_outputs(cleaned, log, out_csv, out_log)

            self.assertTrue(out_csv.is_file())
            self.assertTrue(out_log.is_file())
            saved_log = json.loads(out_log.read_text(encoding="utf-8"))
            self.assertEqual(saved_log["summary"]["cleaned_rows"], 2)
            self.assertIn("output_sha256", saved_log)


if __name__ == "__main__":
    unittest.main()
