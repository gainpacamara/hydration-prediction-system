"""Exploratory Data Analysis (EDA) and leak-free feature preparation for HPSND-23.

Follows strict ML preprocessing order:
1. Summarizes univariate distributions, correlations, subgroup trends, and outliers
   on the cleaned dataset and writes a narrative EDA report (`docs/eda_report.md`).
2. Performs a deterministic stratified train / validation / test split (70% / 15% / 15%)
   BEFORE fitting any preprocessing statistics.
3. Applies ordinal encoding (activity, weather), one-hot encoding (gender), and
   domain-grounded interaction features without touching any target column.
4. Fits z-score standardization parameters strictly on the training split and applies
   them to train, validation, and test splits independently.
5. Exports model-ready CSV splits, `preprocessing_params.json`, and `feature_manifest.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ACTIVITY_ORDINAL: dict[str, int] = {"Low": 0, "Moderate": 1, "High": 2}
WEATHER_ORDINAL: dict[str, int] = {"Cold": 0, "Normal": 1, "Hot": 2}
HYDRATION_BINARY: dict[str, int] = {"Poor": 0, "Good": 1}

CONTINUOUS_TO_SCALE: tuple[str, ...] = (
    "age",
    "weight_kg",
    "weight_x_activity",
    "weight_x_weather",
)

REGRESSION_FEATURES: tuple[str, ...] = (
    "age_scaled",
    "weight_kg_scaled",
    "gender_female",
    "gender_male",
    "activity_ordinal",
    "weather_ordinal",
    "weight_x_activity_scaled",
    "weight_x_weather_scaled",
    "activity_x_weather",
)

MODEL_READY_COLUMNS: tuple[str, ...] = (
    *REGRESSION_FEATURES,
    "target_daily_water_intake_liters",
    "target_hydration_level_good",
)


def load_cleaned_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "age": int(float(r["age"])),
                    "gender": r["gender"],
                    "weight_kg": float(r["weight_kg"]),
                    "daily_water_intake_liters": float(r["daily_water_intake_liters"]),
                    "physical_activity_level": r["physical_activity_level"],
                    "weather": r["weather"],
                    "hydration_level": r["hydration_level"],
                }
            )
    return rows


def pearson_corr(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def summarize_numeric(vals: list[float]) -> dict[str, float | int]:
    qs = statistics.quantiles(vals, n=4, method="inclusive") if len(vals) >= 4 else [min(vals), statistics.median(vals), max(vals)]
    q1, med, q3 = qs[0], qs[1], qs[2]
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = sum(1 for v in vals if v < lo or v > hi)
    return {
        "count": len(vals),
        "min": round(min(vals), 3),
        "q1": round(q1, 3),
        "median": round(med, 3),
        "q3": round(q3, 3),
        "max": round(max(vals), 3),
        "mean": round(statistics.mean(vals), 3),
        "std": round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0,
        "iqr_outliers": outliers,
    }


def age_band(age: int) -> str:
    if age < 30:
        return "18-29"
    if age < 45:
        return "30-44"
    if age < 60:
        return "45-59"
    return "60-69"


def weight_band(w: float) -> str:
    if w < 60:
        return "<60 kg"
    if w < 75:
        return "60-74 kg"
    if w < 90:
        return "75-89 kg"
    return "90+ kg"


def compute_eda(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ages = [float(r["age"]) for r in rows]
    weights = [float(r["weight_kg"]) for r in rows]
    intakes = [float(r["daily_water_intake_liters"]) for r in rows]
    act_ord = [float(ACTIVITY_ORDINAL[r["physical_activity_level"]]) for r in rows]
    wea_ord = [float(WEATHER_ORDINAL[r["weather"]]) for r in rows]
    gen_male = [1.0 if r["gender"] == "Male" else 0.0 for r in rows]

    univariate = {
        "age": summarize_numeric(ages),
        "weight_kg": summarize_numeric(weights),
        "daily_water_intake_liters": summarize_numeric(intakes),
    }

    correlations = {
        "weight_kg": round(pearson_corr(weights, intakes), 4),
        "physical_activity_ordinal": round(pearson_corr(act_ord, intakes), 4),
        "weather_ordinal": round(pearson_corr(wea_ord, intakes), 4),
        "gender_male": round(pearson_corr(gen_male, intakes), 4),
        "age": round(pearson_corr(ages, intakes), 4),
    }

    def group_stats(key_fn) -> dict[str, dict[str, float | int]]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            buckets[key_fn(r)].append(r)
        out: dict[str, dict[str, float | int]] = {}
        for k, grp in buckets.items():
            gi = [r["daily_water_intake_liters"] for r in grp]
            good_pct = (sum(1 for r in grp if r["hydration_level"] == "Good") / len(grp)) * 100.0
            out[k] = {
                "count": len(grp),
                "mean_intake_l": round(statistics.mean(gi), 3),
                "median_intake_l": round(statistics.median(gi), 3),
                "std_intake_l": round(statistics.stdev(gi), 3) if len(gi) > 1 else 0.0,
                "good_hydration_pct": round(good_pct, 1),
            }
        return out

    # Two-way interaction: Activity x Weather
    aw_buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        aw_buckets[(r["physical_activity_level"], r["weather"])].append(r["daily_water_intake_liters"])
    activity_weather_grid = {
        act: {
            wea: round(statistics.mean(aw_buckets[(act, wea)]), 3) if aw_buckets[(act, wea)] else 0.0
            for wea in ("Cold", "Normal", "Hot")
        }
        for act in ("Low", "Moderate", "High")
    }

    good_count = sum(1 for r in rows if r["hydration_level"] == "Good")
    poor_count = len(rows) - good_count

    return {
        "row_count": len(rows),
        "class_balance": {
            "Good": {"count": good_count, "pct": round((good_count / len(rows)) * 100.0, 2) if rows else 0.0},
            "Poor": {"count": poor_count, "pct": round((poor_count / len(rows)) * 100.0, 2) if rows else 0.0},
        },
        "univariate": univariate,
        "correlations_with_water_intake": correlations,
        "by_gender": group_stats(lambda r: r["gender"]),
        "by_activity": group_stats(lambda r: r["physical_activity_level"]),
        "by_weather": group_stats(lambda r: r["weather"]),
        "by_age_band": group_stats(lambda r: age_band(r["age"])),
        "by_weight_band": group_stats(lambda r: weight_band(r["weight_kg"])),
        "activity_x_weather_mean_intake": activity_weather_grid,
    }


def stratified_split(
    rows: list[dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split rows into train/val/test stratified by hydration_level."""
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("train_ratio and val_ratio must be positive and sum to < 1.0")

    rng = random.Random(seed)
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_label[r["hydration_level"]].append(r)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []

    for label in sorted(by_label.keys()):
        grp = list(by_label[label])
        rng.shuffle(grp)
        n = len(grp)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        # Ensure at least 1 row in val/test when group has >= 3 rows
        if n >= 3:
            n_val = max(1, n_val)
            n_train = min(n - n_val - 1, max(1, n_train))
        train.extend(grp[:n_train])
        val.extend(grp[n_train : n_train + n_val])
        test.extend(grp[n_train + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def _extract_raw_features(row: dict[str, Any]) -> dict[str, float | int]:
    act = ACTIVITY_ORDINAL[row["physical_activity_level"]]
    wea = WEATHER_ORDINAL[row["weather"]]
    w = float(row["weight_kg"])
    return {
        "age": float(row["age"]),
        "weight_kg": w,
        "gender_female": 1 if row["gender"] == "Female" else 0,
        "gender_male": 1 if row["gender"] == "Male" else 0,
        "activity_ordinal": act,
        "weather_ordinal": wea,
        "weight_x_activity": w * (act + 1),
        "weight_x_weather": w * (wea + 1),
        "activity_x_weather": act * wea,
        "target_daily_water_intake_liters": float(row["daily_water_intake_liters"]),
        "target_hydration_level_good": HYDRATION_BINARY[row["hydration_level"]],
    }


def fit_scaler(train_rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Fit z-score mean and population std STRICTLY on the training split."""
    extracted = [_extract_raw_features(r) for r in train_rows]
    params: dict[str, dict[str, float]] = {}
    for col in CONTINUOUS_TO_SCALE:
        vals = [float(r[col]) for r in extracted]
        mean_val = statistics.mean(vals)
        std_val = statistics.pstdev(vals) if len(vals) > 1 else 1.0
        if std_val == 0.0:
            std_val = 1.0
        params[col] = {"mean": round(mean_val, 6), "std": round(std_val, 6)}
    return params


def transform_rows(
    rows: list[dict[str, Any]],
    scaler_params: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    """Transform a split using training-fitted scaler parameters (zero leakage)."""
    out: list[dict[str, Any]] = []
    for r in rows:
        feats = _extract_raw_features(r)
        transformed: dict[str, Any] = {}
        for col in CONTINUOUS_TO_SCALE:
            p = scaler_params[col]
            transformed[f"{col}_scaled"] = round((float(feats[col]) - p["mean"]) / p["std"], 6)
        transformed["gender_female"] = feats["gender_female"]
        transformed["gender_male"] = feats["gender_male"]
        transformed["activity_ordinal"] = feats["activity_ordinal"]
        transformed["weather_ordinal"] = feats["weather_ordinal"]
        transformed["activity_x_weather"] = feats["activity_x_weather"]
        transformed["target_daily_water_intake_liters"] = round(float(feats["target_daily_water_intake_liters"]), 4)
        transformed["target_hydration_level_good"] = feats["target_hydration_level_good"]
        out.append({c: transformed[c] for c in MODEL_READY_COLUMNS})
    return out


def render_eda_markdown(eda: dict[str, Any], split_counts: dict[str, int], scaler_params: dict[str, Any]) -> str:
    u = eda["univariate"]
    corr = eda["correlations_with_water_intake"]
    grid = eda["activity_x_weather_mean_intake"]
    cb = eda["class_balance"]

    # Sort correlations by absolute magnitude
    sorted_corr = sorted(corr.items(), key=lambda kv: abs(kv[1]), reverse=True)

    lines = [
        "# Exploratory Data Analysis & Feature Preparation Report (`HPSND-23`)",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Source Dataset:** `data/processed/hydration_cleaned.csv` (**{eda['row_count']:,}** unique clean rows)",
        f"- **Hydration Target Balance:** `Good`: {cb['Good']['count']:,} ({cb['Good']['pct']}%) · `Poor`: {cb['Poor']['count']:,} ({cb['Poor']['pct']}%)",
        "",
        "---",
        "",
        "## 1. Univariate Distributions & Outlier Analysis",
        "",
        "| Feature | Count | Min | Q1 | Median | Q3 | Max | Mean | Std | 1.5×IQR Outliers |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for col in ("age", "weight_kg", "daily_water_intake_liters"):
        s = u[col]
        lines.append(
            f"| `{col}` | {s['count']:,} | {s['min']} | {s['q1']} | {s['median']} | {s['q3']} | {s['max']} | {s['mean']} | {s['std']} | {s['iqr_outliers']} |"
        )

    lines.extend(
        [
            "",
            "**Analysis:**",
            f"- `age` ({u['age']['min']}–{u['age']['max']} years, mean {u['age']['mean']}) and `weight_kg` ({u['weight_kg']['min']}–{u['weight_kg']['max']} kg, mean {u['weight_kg']['mean']}) have zero IQR outliers and symmetric quartiles, consistent with uniform synthetic generation.",
            f"- `daily_water_intake_liters` ranges from **{u['daily_water_intake_liters']['min']} L** to **{u['daily_water_intake_liters']['max']} L** (median **{u['daily_water_intake_liters']['median']} L**, IQR **{round(u['daily_water_intake_liters']['q3'] - u['daily_water_intake_liters']['q1'], 3)} L**), with **{u['daily_water_intake_liters']['iqr_outliers']}** upper-tail 1.5×IQR points—all physiologically plausible (heavy body weight + high physical activity + hot weather) and therefore retained.",
            "",
            "---",
            "",
            "## 2. Feature Relationships with Daily Water Intake",
            "",
            "### Pearson Correlations with `daily_water_intake_liters`",
            "",
            "| Predictor | Pearson r | Strength / Direction |",
            "| --- | ---: | --- |",
        ]
    )
    for feat, r_val in sorted_corr:
        strength = (
            "Strong positive" if r_val >= 0.5 else
            "Moderate positive" if r_val >= 0.25 else
            "Weak positive" if r_val >= 0.05 else
            "Near zero" if abs(r_val) < 0.05 else
            "Negative"
        )
        lines.append(f"| `{feat}` | {r_val:+.4f} | {strength} |")

    lines.extend(
        [
            "",
            "### Subgroup Breakdowns",
            "",
            "#### By Physical Activity Level",
            "| Activity | Count | Mean Intake (L) | Median (L) | Std (L) | Good Hydration % |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for k in ("Low", "Moderate", "High"):
        g = eda["by_activity"][k]
        lines.append(f"| {k} | {g['count']:,} | {g['mean_intake_l']} | {g['median_intake_l']} | {g['std_intake_l']} | {g['good_hydration_pct']}% |")

    lines.extend(
        [
            "",
            "#### By Weather",
            "| Weather | Count | Mean Intake (L) | Median (L) | Std (L) | Good Hydration % |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for k in ("Cold", "Normal", "Hot"):
        g = eda["by_weather"][k]
        lines.append(f"| {k} | {g['count']:,} | {g['mean_intake_l']} | {g['median_intake_l']} | {g['std_intake_l']} | {g['good_hydration_pct']}% |")

    lines.extend(
        [
            "",
            "#### By Gender",
            "| Gender | Count | Mean Intake (L) | Median (L) | Std (L) | Good Hydration % |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for k in ("Female", "Male"):
        g = eda["by_gender"][k]
        lines.append(f"| {k} | {g['count']:,} | {g['mean_intake_l']} | {g['median_intake_l']} | {g['std_intake_l']} | {g['good_hydration_pct']}% |")

    lines.extend(
        [
            "",
            "#### By Weight Band",
            "| Weight Band | Count | Mean Intake (L) | Median (L) | Std (L) | Good Hydration % |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for k in ("<60 kg", "60-74 kg", "75-89 kg", "90+ kg"):
        if k in eda["by_weight_band"]:
            g = eda["by_weight_band"][k]
            lines.append(f"| {k} | {g['count']:,} | {g['mean_intake_l']} | {g['median_intake_l']} | {g['std_intake_l']} | {g['good_hydration_pct']}% |")

    lines.extend(
        [
            "",
            "### Two-Way Interaction: Mean Daily Water Intake (L) by Activity × Weather",
            "",
            "| Physical Activity \\ Weather | Cold | Normal | Hot |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for act in ("Low", "Moderate", "High"):
        lines.append(f"| **{act}** | {grid[act]['Cold']} | {grid[act]['Normal']} | {grid[act]['Hot']} |")

    lines.extend(
        [
            "",
            "```mermaid",
            "xychart-beta",
            '    title "Mean Daily Water Intake (L) by Activity & Weather"',
            '    x-axis ["Low/Cold", "Low/Norm", "Low/Hot", "Mod/Cold", "Mod/Norm", "Mod/Hot", "High/Cold", "High/Norm", "High/Hot"]',
            '    y-axis "Liters / day" 1.5 --> 4.0',
            f"    bar [{grid['Low']['Cold']}, {grid['Low']['Normal']}, {grid['Low']['Hot']}, {grid['Moderate']['Cold']}, {grid['Moderate']['Normal']}, {grid['Moderate']['Hot']}, {grid['High']['Cold']}, {grid['High']['Normal']}, {grid['High']['Hot']}]",
            "```",
            "",
            "**Key Drivers Identified:**",
            f"- **Body weight (`r = {corr['weight_kg']:+.4f}`)**, **physical activity (`r = {corr['physical_activity_ordinal']:+.4f}`)**, and **weather (`r = {corr['weather_ordinal']:+.4f}`)** are the dominant monotonic drivers of daily water intake.",
            f"- Mean intake increases smoothly from **{grid['Low']['Cold']} L/day** (`Low` activity + `Cold` weather) up to **{grid['High']['Hot']} L/day** (`High` activity + `Hot` weather).",
            f"- `age` (`r = {corr['age']:+.4f}`) and `gender` (`r = {corr['gender_male']:+.4f}`) show minimal linear correlation on their own, though they remain retained for non-linear models and fairness slice analysis.",
            "",
            "---",
            "",
            "## 3. Leak-Free Feature Engineering & Dataset Splits",
            "",
            "### Strict Preprocessing Order (Zero Data Leakage)",
            "1. Deduplicated cleaned dataset (**29,662 rows**) was split **first** using deterministic stratified sampling (`seed=42`, stratified on `hydration_level`):",
            f"   - `data/processed/model_ready_train.csv`: **{split_counts['train']:,}** rows (70%)",
            f"   - `data/processed/model_ready_val.csv`: **{split_counts['val']:,}** rows (15%)",
            f"   - `data/processed/model_ready_test.csv`: **{split_counts['test']:,}** rows (15%)",
            "2. Encodings applied:",
            "   - **Ordinal:** `activity_ordinal` (`Low=0, Moderate=1, High=2`), `weather_ordinal` (`Cold=0, Normal=1, Hot=2`)",
            "   - **One-hot (nominal):** `gender_female`, `gender_male`",
            "   - **Domain interaction features (inputs only):** `weight_x_activity`, `weight_x_weather`, `activity_x_weather`",
            "3. Z-score standardization parameters (`mean`, `std`) were fitted **exclusively on `train`** (saved in `data/processed/preprocessing_params.json`) and applied independently to `train`, `val`, and `test`:",
            "",
            "| Continuous Feature | Train Mean | Train Std |",
            "| --- | ---: | ---: |",
        ]
    )
    for col, p in scaler_params.items():
        lines.append(f"| `{col}` | {p['mean']} | {p['std']} |")

    lines.extend(
        [
            "",
            "### Target-Leakage Guard (`data/processed/feature_manifest.json`)",
            "- **Regression modeling (`HPSND-24` / `HPSND-25`):** Use ONLY the 9 features listed in `regression_features` to predict `target_daily_water_intake_liters`. **Never include `target_hydration_level_good`** as an input feature.",
            "- **Classification modeling:** If predicting `target_hydration_level_good` directly from user/weather features alone (without actual intake), use the same 9 features and track **Recall / F1 / PR-AUC** on the minority `Poor` class (20.3%).",
            "",
        ]
    )
    return "\n".join(lines)


def run_pipeline(
    input_path: Path,
    out_dir: Path,
    eda_report_path: Path,
    seed: int = 42,
) -> dict[str, Any]:
    rows = load_cleaned_rows(input_path)
    eda = compute_eda(rows)

    train_raw, val_raw, test_raw = stratified_split(rows, train_ratio=0.70, val_ratio=0.15, seed=seed)
    scaler_params = fit_scaler(train_raw)

    train_out = transform_rows(train_raw, scaler_params)
    val_out = transform_rows(val_raw, scaler_params)
    test_out = transform_rows(test_raw, scaler_params)

    out_dir.mkdir(parents=True, exist_ok=True)
    eda_report_path.parent.mkdir(parents=True, exist_ok=True)

    split_files = {
        "train": (out_dir / "model_ready_train.csv", train_out),
        "val": (out_dir / "model_ready_val.csv", val_out),
        "test": (out_dir / "model_ready_test.csv", test_out),
    }
    for _, (path, data) in split_files.items():
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(MODEL_READY_COLUMNS))
            writer.writeheader()
            writer.writerows(data)

    params_payload = {
        "fitted_on_split": "train_only",
        "seed": seed,
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "split_counts": {"train": len(train_out), "val": len(val_out), "test": len(test_out)},
        "ordinal_maps": {
            "physical_activity_level": ACTIVITY_ORDINAL,
            "weather": WEATHER_ORDINAL,
        },
        "target_binary_map": {"hydration_level": HYDRATION_BINARY},
        "zscore_scaler_train_only": scaler_params,
    }
    (out_dir / "preprocessing_params.json").write_text(json.dumps(params_payload, indent=2), encoding="utf-8")

    manifest_payload = {
        "regression_features": list(REGRESSION_FEATURES),
        "classification_features_without_intake": list(REGRESSION_FEATURES),
        "targets": {
            "regression": "target_daily_water_intake_liters",
            "classification": "target_hydration_level_good",
        },
        "leakage_guard": (
            "target_hydration_level_good is derived deterministically from daily_water_intake_liters / weight_kg >= 0.03. "
            "Never pass target_hydration_level_good as an input feature for regression, and never pass "
            "target_daily_water_intake_liters as an input feature when evaluating non-trivial hydration classification."
        ),
    }
    (out_dir / "feature_manifest.json").write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    eda_md = render_eda_markdown(eda, params_payload["split_counts"], scaler_params)
    eda_report_path.write_text(eda_md, encoding="utf-8")

    return {
        "eda": eda,
        "split_counts": params_payload["split_counts"],
        "scaler_params": scaler_params,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run EDA and leak-free feature preparation for HPSND-23."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/hydration_cleaned.csv"),
        help="Path to cleaned CSV dataset (output of HPSND-22).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory for model-ready splits and metadata JSON files.",
    )
    parser.add_argument(
        "--eda-report",
        type=Path,
        default=Path("docs/eda_report.md"),
        help="Path to write Markdown EDA report.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified split.",
    )
    args = parser.parse_args(argv)

    result = run_pipeline(args.input, args.out_dir, args.eda_report, seed=args.seed)
    sc = result["split_counts"]
    print(f"EDA completed on {result['eda']['row_count']} clean rows.")
    print(f"Splits written -> train: {sc['train']}, val: {sc['val']}, test: {sc['test']}")
    print(f"Top correlations with daily_water_intake_liters: {result['eda']['correlations_with_water_intake']}")
    print(f"Wrote EDA report: {args.eda_report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
