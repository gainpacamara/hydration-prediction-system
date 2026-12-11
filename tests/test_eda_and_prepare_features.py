"""Unit tests for HPSND-23 EDA and leak-free feature preparation pipeline."""

from __future__ import annotations

import csv
import json
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eda_and_prepare_features import (  # noqa: E402
    REGRESSION_FEATURES,
    fit_scaler,
    run_pipeline,
    stratified_split,
    transform_rows,
)


def _make_sample_cleaned_rows(n: int = 40) -> list[dict[str, object]]:
    rows = []
    acts = ["Low", "Moderate", "High"]
    weas = ["Cold", "Normal", "Hot"]
    for i in range(n):
        age = 20 + (i % 45)
        weight = 55.0 + (i % 40)
        act = acts[i % 3]
        wea = weas[(i // 3) % 3]
        # 80% Good, 20% Poor
        is_good = (i % 5) != 0
        intake = round(weight * (0.036 if is_good else 0.024), 2)
        rows.append(
            {
                "age": age,
                "gender": "Male" if i % 2 == 0 else "Female",
                "weight_kg": weight,
                "daily_water_intake_liters": intake,
                "physical_activity_level": act,
                "weather": wea,
                "hydration_level": "Good" if is_good else "Poor",
            }
        )
    return rows


class EdaAndFeaturePrepTests(unittest.TestCase):
    def test_stratified_split_has_no_overlap_and_preserves_counts(self) -> None:
        rows = _make_sample_cleaned_rows(60)
        train, val, test = stratified_split(rows, train_ratio=0.70, val_ratio=0.15, seed=42)
        self.assertEqual(len(train) + len(val) + len(test), 60)
        self.assertGreater(len(train), len(val))
        self.assertGreater(len(val), 0)
        self.assertGreater(len(test), 0)

        # Verify no exact row appears in multiple splits
        key = lambda r: (r["age"], r["gender"], r["weight_kg"], r["daily_water_intake_liters"], r["physical_activity_level"], r["weather"])
        s_tr, s_va, s_te = {key(r) for r in train}, {key(r) for r in val}, {key(r) for r in test}
        self.assertTrue(s_tr.isdisjoint(s_va))
        self.assertTrue(s_tr.isdisjoint(s_te))
        self.assertTrue(s_va.isdisjoint(s_te))

    def test_scaler_fits_strictly_on_train_not_test(self) -> None:
        train_rows = _make_sample_cleaned_rows(30)
        # Create a test split shifted strongly upward in age & weight
        test_rows = [
            {
                "age": 68,
                "gender": "Male",
                "weight_kg": 108.0,
                "daily_water_intake_liters": 4.2,
                "physical_activity_level": "High",
                "weather": "Hot",
                "hydration_level": "Good",
            }
            for _ in range(5)
        ]

        params = fit_scaler(train_rows)
        train_scaled = transform_rows(train_rows, params)
        test_scaled = transform_rows(test_rows, params)

        # Train standardized age mean should be ~0.0
        train_age_mean = statistics.mean(r["age_scaled"] for r in train_scaled)
        self.assertAlmostEqual(train_age_mean, 0.0, places=4)

        # Test shifted age (68) must transform using train's mean/std -> strongly positive, NOT 0.0
        test_age_mean = statistics.mean(r["age_scaled"] for r in test_scaled)
        self.assertGreater(test_age_mean, 1.5)

    def test_no_target_leakage_in_regression_features(self) -> None:
        for feat in REGRESSION_FEATURES:
            self.assertNotIn("hydration", feat.lower())
            self.assertNotIn("intake", feat.lower())
            self.assertNotIn("target", feat.lower())

    def test_end_to_end_pipeline_creates_all_artifacts(self) -> None:
        rows = _make_sample_cleaned_rows(50)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cleaned_csv = tmp_path / "hydration_cleaned.csv"
            out_dir = tmp_path / "processed"
            eda_md = tmp_path / "eda_report.md"

            with cleaned_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

            run_pipeline(cleaned_csv, out_dir, eda_md, seed=42)

            for fname in (
                "model_ready_train.csv",
                "model_ready_val.csv",
                "model_ready_test.csv",
                "preprocessing_params.json",
                "feature_manifest.json",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"Missing {fname}")
            self.assertTrue(eda_md.is_file())

            manifest = json.loads((out_dir / "feature_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["targets"]["regression"], "target_daily_water_intake_liters")
            self.assertNotIn("target_hydration_level_good", manifest["regression_features"])


if __name__ == "__main__":
    unittest.main()
