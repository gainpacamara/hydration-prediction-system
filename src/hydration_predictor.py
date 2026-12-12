"""Reusable Hydration Prediction inference engine (HPSND-24 / HPSND-27).

Loads the train-only preprocessing parameters (`data/processed/preprocessing_params.json`)
and learned Ridge regression weights (`data/processed/baseline_model_metrics.json`)
to generate daily water intake predictions from user & environmental inputs with
zero external dependencies.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

CANONICAL_GENDER = {"male": "Male", "m": "Male", "female": "Female", "f": "Female"}
CANONICAL_ACTIVITY = {"low": "Low", "moderate": "Moderate", "medium": "Moderate", "high": "High"}
CANONICAL_WEATHER = {"cold": "Cold", "normal": "Normal", "hot": "Hot"}


@dataclass(frozen=True)
class HydrationPrediction:
    age: int
    gender: str
    weight_kg: float
    activity_level: str
    weather: str
    predicted_liters_per_day: float
    predicted_glasses_250ml: float
    guideline_30ml_per_kg_liters: float
    model_name: str
    test_rmse_liters: float


class HydrationPredictor:
    """Inference wrapper around the HPSND-24 Ridge linear regression baseline."""

    def __init__(self, processed_dir: Path = DEFAULT_PROCESSED_DIR) -> None:
        params_path = processed_dir / "preprocessing_params.json"
        metrics_path = processed_dir / "baseline_model_metrics.json"
        if not params_path.is_file():
            raise FileNotFoundError(f"Missing preprocessing params: {params_path}")
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Missing baseline model metrics: {metrics_path}")

        self.params: dict[str, Any] = json.loads(params_path.read_text(encoding="utf-8"))
        self.metrics: dict[str, Any] = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.scaler: dict[str, dict[str, float]] = self.params["zscore_scaler_train_only"]
        self.activity_map: dict[str, int] = self.params["ordinal_maps"]["physical_activity_level"]
        self.weather_map: dict[str, int] = self.params["ordinal_maps"]["weather"]
        self.intercept: float = float(self.metrics["model_weights"]["intercept"])
        self.coefficients: dict[str, float] = {
            k: float(v) for k, v in self.metrics["model_weights"]["coefficients"].items()
        }
        self.test_rmse: float = float(self.metrics["ridge_linear_baseline"]["test"]["rmse"])
        self.selected_alpha: float = float(self.metrics["selected_alpha"])

    def _scale(self, name: str, value: float) -> float:
        p = self.scaler[name]
        return (value - float(p["mean"])) / float(p["std"])

    def predict(
        self,
        age: int,
        gender: str,
        weight_kg: float,
        activity_level: str,
        weather: str,
    ) -> HydrationPrediction:
        if not (1 <= age <= 120):
            raise ValueError("age must be between 1 and 120 years.")
        if not (20.0 <= weight_kg <= 250.0):
            raise ValueError("weight_kg must be between 20 and 250 kg.")

        g = CANONICAL_GENDER.get(gender.strip().lower())
        if g is None:
            raise ValueError("gender must be Male or Female.")
        act = CANONICAL_ACTIVITY.get(activity_level.strip().lower())
        if act is None:
            raise ValueError("activity_level must be Low, Moderate, or High.")
        wea = CANONICAL_WEATHER.get(weather.strip().lower())
        if wea is None:
            raise ValueError("weather must be Cold, Normal, or Hot.")

        act_ord = self.activity_map[act]
        wea_ord = self.weather_map[wea]

        features = {
            "age_scaled": self._scale("age", float(age)),
            "weight_kg_scaled": self._scale("weight_kg", float(weight_kg)),
            "gender_female": 1.0 if g == "Female" else 0.0,
            "gender_male": 1.0 if g == "Male" else 0.0,
            "activity_ordinal": float(act_ord),
            "weather_ordinal": float(wea_ord),
            "weight_x_activity_scaled": self._scale("weight_x_activity", float(weight_kg) * (act_ord + 1)),
            "weight_x_weather_scaled": self._scale("weight_x_weather", float(weight_kg) * (wea_ord + 1)),
            "activity_x_weather": float(act_ord * wea_ord),
        }

        raw_pred = self.intercept + sum(
            self.coefficients[k] * features[k] for k in self.coefficients
        )
        clamped = round(max(1.0, min(8.0, raw_pred)), 2)
        glasses = round(clamped / 0.25, 1)
        guideline = round(0.03 * float(weight_kg), 2)

        return HydrationPrediction(
            age=int(age),
            gender=g,
            weight_kg=round(float(weight_kg), 1),
            activity_level=act,
            weather=wea,
            predicted_liters_per_day=clamped,
            predicted_glasses_250ml=glasses,
            guideline_30ml_per_kg_liters=guideline,
            model_name=f"Ridge Linear Regression (alpha={self.selected_alpha})",
            test_rmse_liters=self.test_rmse,
        )
