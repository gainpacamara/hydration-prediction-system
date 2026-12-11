"""Unit tests for the HPSND-24 baseline ML training and evaluation script."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_baseline_model import (  # noqa: E402
    fit_ridge_regression,
    load_manifest,
    predict_linear,
    regression_metrics,
)


class TrainBaselineModelTests(unittest.TestCase):
    def test_ridge_recovers_linear_relationship(self) -> None:
        # y = 2.0 + 0.8*x1 - 0.5*x2
        X = [[float(i), float((i * 3) % 7)] for i in range(-10, 15)]
        y = [2.0 + 0.8 * r[0] - 0.5 * r[1] for r in X]

        intercept, weights = fit_ridge_regression(X, y, alpha=1e-6)
        preds = predict_linear(X, intercept, weights)
        m = regression_metrics(y, preds)

        self.assertAlmostEqual(intercept, 2.0, places=3)
        self.assertAlmostEqual(weights[0], 0.8, places=3)
        self.assertAlmostEqual(weights[1], -0.5, places=3)
        self.assertGreater(m["r2"], 0.999)
        self.assertLess(m["rmse"], 0.01)

    def test_manifest_rejects_leaky_feature(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "manifest.json"
            p.write_text(
                json.dumps(
                    {
                        "regression_features": ["age_scaled", "target_hydration_level_good"],
                        "targets": {"regression": "target_daily_water_intake_liters"},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_manifest(p)


if __name__ == "__main__":
    unittest.main()
