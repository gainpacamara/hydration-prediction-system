"""Unit tests for the HPSND-21 hydration data validation workflow."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from validate_hydration_data import (  # noqa: E402
    REQUIRED_COLUMNS,
    validate_dataset,
    write_outputs,
)


def _write_csv(path: Path, headers: list[str], rows: list[list[str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


class ValidateHydrationDataTests(unittest.TestCase):
    def test_clean_dataset_passes_and_stratifies_sample(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "clean.csv"
            rows = [
                ["25", "Male", "70", "2.50", "Moderate", "Normal", "Good"],
                ["19", "Female", "67", "2.01", "Low", "Normal", "Good"],
                ["40", "Male", "80", "2.80", "Low", "Cold", "Good"],
                ["22", "Female", "65", "1.60", "Low", "Normal", "Poor"],
            ]
            _write_csv(csv_path, list(REQUIRED_COLUMNS), rows)

            report, sample = validate_dataset(csv_path, sample_size=2, seed=42)
            self.assertEqual(report["status"], "PASSED")
            self.assertEqual(report["summary"]["total_rows"], 4)
            self.assertEqual(report["summary"]["valid_rows"], 4)
            self.assertEqual(report["summary"]["invalid_rows"], 0)
            self.assertEqual(report["summary"]["exact_duplicate_rows"], 0)
            self.assertEqual(len(sample), 2)
            self.assertTrue(report["leakage_and_target_audit"]["exact_deterministic_rule"])

    def test_missing_required_column_fails_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "bad_schema.csv"
            headers = [c for c in REQUIRED_COLUMNS if c != "Weather"]
            _write_csv(csv_path, headers, [["25", "Male", "70", "2.50", "Low", "Good"]])

            report, sample = validate_dataset(csv_path)
            self.assertFalse(report["schema_valid"])
            self.assertEqual(report["status"], "FAILED_SCHEMA")
            self.assertEqual(report["missing_columns"], ["Weather"])
            self.assertEqual(sample, [])

    def test_detects_missing_range_unit_category_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "dirty.csv"
            rows = [
                # Valid row
                ["28", "Male", "70", "2.40", "Moderate", "Hot", "Good"],
                # Exact duplicate of row 1
                ["28", "Male", "70", "2.40", "Moderate", "Hot", "Good"],
                # Missing age + unknown category
                ["", "Male", "70", "2.40", "Extreme", "Hot", "Good"],
                # Embedded unit suffix on weight ("70 kg")
                ["31", "Female", "70 kg", "2.40", "Low", "Cold", "Good"],
                # Out-of-range water intake in mL ("2500") -> range + unit warning
                ["35", "Male", "75", "2500", "High", "Hot", "Good"],
                # Casing/whitespace drift on Gender (" female ")
                ["29", " female ", "62", "2.10", "Moderate", "Normal", "Good"],
            ]
            _write_csv(csv_path, list(REQUIRED_COLUMNS), rows)

            report, sample = validate_dataset(csv_path, sample_size=10, seed=42)
            self.assertEqual(report["status"], "PASSED_WITH_INVALID_ROWS")
            self.assertEqual(report["summary"]["total_rows"], 6)
            self.assertEqual(report["summary"]["valid_rows"], 2)
            self.assertEqual(report["summary"]["valid_unique_rows"], 1)
            self.assertEqual(report["summary"]["invalid_rows"], 4)
            self.assertEqual(report["summary"]["exact_duplicate_rows"], 1)
            self.assertEqual(report["checks"]["missing_values_by_column"]["Age"], 1)
            self.assertEqual(report["checks"]["invalid_category_by_column"]["Physical Activity Level"], 1)
            self.assertEqual(report["checks"]["inconsistent_units_by_column"]["Weight (kg)"], 1)
            self.assertEqual(report["checks"]["out_of_range_by_column"]["Daily Water Intake (liters)"], 1)
            self.assertEqual(report["checks"]["inconsistent_units_by_column"]["Daily Water Intake (liters)"], 1)
            self.assertEqual(report["checks"]["whitespace_or_case_by_column"]["Gender"], 1)
            # Sample contains only the 1 valid deduplicated row
            self.assertEqual(len(sample), 1)

    def test_write_outputs_creates_all_deliverables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "clean.csv"
            out_dir = tmp_path / "out"
            rows = [
                ["25", "Male", "70", "2.50", "Moderate", "Normal", "Good"],
                ["22", "Female", "65", "1.60", "Low", "Normal", "Poor"],
            ]
            _write_csv(csv_path, list(REQUIRED_COLUMNS), rows)

            report, sample = validate_dataset(csv_path, sample_size=2, seed=42)
            paths = write_outputs(out_dir, report, sample)

            for path in paths.values():
                self.assertTrue(path.is_file(), f"Expected deliverable missing: {path}")

            with paths["validated_sample_csv"].open("r", encoding="utf-8") as f:
                exported = list(csv.DictReader(f))
            self.assertEqual(len(exported), 2)


if __name__ == "__main__":
    unittest.main()
