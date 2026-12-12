"""Unit tests for HydrationPredictor and Discord AI bot helper functions."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from discord_ai_bot import (  # noqa: E402
    chunk_discord_message,
    format_prediction_summary,
    load_project_context,
)
from hydration_predictor import HydrationPredictor  # noqa: E402


class HydrationPredictorAndBotTests(unittest.TestCase):
    def test_predictor_monotonic_activity_weather_and_weight(self) -> None:
        predictor = HydrationPredictor()
        low_cold = predictor.predict(age=25, gender="Male", weight_kg=60, activity_level="Low", weather="Cold")
        high_hot = predictor.predict(age=25, gender="Male", weight_kg=60, activity_level="High", weather="Hot")
        heavier = predictor.predict(age=25, gender="Male", weight_kg=95, activity_level="High", weather="Hot")

        self.assertGreater(high_hot.predicted_liters_per_day, low_cold.predicted_liters_per_day)
        self.assertGreater(heavier.predicted_liters_per_day, high_hot.predicted_liters_per_day)
        self.assertAlmostEqual(low_cold.guideline_30ml_per_kg_liters, 1.80, places=2)

        summary = format_prediction_summary(high_hot)
        self.assertIn("L/day", summary)
        self.assertIn("High", summary)
        self.assertIn("Hot", summary)

    def test_predictor_rejects_invalid_inputs(self) -> None:
        predictor = HydrationPredictor()
        with self.assertRaises(ValueError):
            predictor.predict(age=0, gender="Male", weight_kg=70, activity_level="Low", weather="Cold")
        with self.assertRaises(ValueError):
            predictor.predict(age=25, gender="Male", weight_kg=10, activity_level="Low", weather="Cold")
        with self.assertRaises(ValueError):
            predictor.predict(age=25, gender="Male", weight_kg=70, activity_level="Extreme", weather="Cold")

    def test_project_context_loads_hpsnd_docs(self) -> None:
        ctx = load_project_context()
        self.assertIn("Hydration Prediction System", ctx)
        self.assertIn("0.3072", ctx)

    def test_chunk_discord_message_respects_limit(self) -> None:
        long_text = ("Line of hydration analysis text.\n" * 120).strip()
        chunks = chunk_discord_message(long_text, limit=500)
        self.assertGreater(len(chunks), 1)
        for ch in chunks:
            self.assertLessEqual(len(ch), 500)


if __name__ == "__main__":
    unittest.main()
