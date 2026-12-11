"""Dataset cleaning and transformation pipeline for HPSND-22.

Applies documented, reproducible rules to the immutable raw hydration dataset:
1. Standardizes whitespace, casing, and embedded unit strings (e.g., kg, ml, L).
2. Handles missing values (drops rows missing targets or unrecoverable inputs; logs counts).
3. Enforces physiological/domain validity bounds.
4. Removes exact duplicate rows (preserving first occurrence).
5. Audits numeric outliers via the 1.5x IQR rule (logs outliers; retains physiologically valid records).
6. Standardizes column names to clean snake_case and exports the cleaned CSV + JSON cleaning log.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CLEAN_COLUMNS: tuple[str, ...] = (
    "age",
    "gender",
    "weight_kg",
    "daily_water_intake_liters",
    "physical_activity_level",
    "weather",
    "hydration_level",
)

RAW_TO_CLEAN_MAP: dict[str, str] = {
    "Age": "age",
    "Gender": "gender",
    "Weight (kg)": "weight_kg",
    "Daily Water Intake (liters)": "daily_water_intake_liters",
    "Physical Activity Level": "physical_activity_level",
    "Weather": "weather",
    "Hydration Level": "hydration_level",
}

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "age": (1.0, 120.0),
    "weight_kg": (20.0, 250.0),
    "daily_water_intake_liters": (0.2, 15.0),
}

CANONICAL_CATEGORIES: dict[str, dict[str, str]] = {
    "gender": {"male": "Male", "m": "Male", "female": "Female", "f": "Female"},
    "physical_activity_level": {"low": "Low", "moderate": "Moderate", "medium": "Moderate", "high": "High"},
    "weather": {"cold": "Cold", "normal": "Normal", "moderate": "Normal", "hot": "Hot"},
    "hydration_level": {"good": "Good", "poor": "Poor"},
}

MISSING_SENTINELS: set[str] = {"", "na", "n/a", "nan", "null", "none", "-"}

NUM_UNIT_RE = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?)\s*([a-zA-Z]*)\s*$")


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_numeric_with_unit(raw: str | None, clean_col: str) -> tuple[float | None, bool, str | None]:
    """Parse numeric value, normalizing safe unit variants (e.g. ml->L, lbs->kg).

    Returns (value, was_normalized, error_reason).
    """
    if raw is None or raw.strip().lower() in MISSING_SENTINELS:
        return None, False, "missing"

    stripped = raw.strip()
    m = NUM_UNIT_RE.match(stripped)
    if not m:
        return None, False, "unparseable_numeric"

    val = float(m.group(1))
    unit = m.group(2).lower()
    normalized = (raw != stripped) or bool(unit)

    if not math.isfinite(val):
        return None, False, "non_finite"

    if clean_col == "age":
        if unit in ("", "yr", "yrs", "year", "years"):
            val = round(val)
        else:
            return None, False, f"unsupported_unit:{unit}"
    elif clean_col == "weight_kg":
        if unit in ("", "kg", "kgs"):
            pass
        elif unit in ("lb", "lbs"):
            val = round(val * 0.45359237, 2)
            normalized = True
        elif unit == "g":
            val = round(val / 1000.0, 2)
            normalized = True
        else:
            return None, False, f"unsupported_unit:{unit}"
    elif clean_col == "daily_water_intake_liters":
        if unit in ("", "l", "liter", "liters", "litre", "litres"):
            if unit == "" and 200.0 <= val <= 15000.0:
                # Implausible liter figure in mL range -> convert mL to L
                val = round(val / 1000.0, 2)
                normalized = True
        elif unit == "ml":
            val = round(val / 1000.0, 2)
            normalized = True
        elif unit == "oz":
            val = round(val * 0.0295735, 2)
            normalized = True
        else:
            return None, False, f"unsupported_unit:{unit}"

    lo, hi = NUMERIC_BOUNDS[clean_col]
    if val < lo or val > hi:
        return None, False, f"out_of_range:[{lo},{hi}]"

    return val, normalized, None


def normalize_category(raw: str | None, clean_col: str) -> tuple[str | None, bool, str | None]:
    if raw is None or raw.strip().lower() in MISSING_SENTINELS:
        return None, False, "missing"

    stripped = raw.strip()
    canonical = CANONICAL_CATEGORIES[clean_col].get(stripped.lower())
    if canonical is None:
        return None, False, f"invalid_category:{stripped}"

    normalized = raw != canonical
    return canonical, normalized, None


def compute_iqr_outliers(values: list[float]) -> dict[str, Any]:
    if len(values) < 4:
        return {"q1": None, "q3": None, "iqr": None, "lower_fence": None, "upper_fence": None, "outlier_count": 0}
    qs = statistics.quantiles(values, n=4, method="inclusive")
    q1, q3 = qs[0], qs[2]
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = [v for v in values if v < lower or v > upper]
    return {
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower_fence": round(lower, 4),
        "upper_fence": round(upper, 4),
        "outlier_count": len(outliers),
        "outlier_min": round(min(outliers), 4) if outliers else None,
        "outlier_max": round(max(outliers), 4) if outliers else None,
    }


def clean_dataset(input_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Raw dataset not found: {input_path}")

    input_sha256 = compute_sha256(input_path)

    total_rows = 0
    dropped_missing = 0
    dropped_invalid = 0
    duplicates_removed = 0
    normalized_fields: Counter[str] = Counter()
    drop_reasons: Counter[str] = Counter()

    seen_clean_keys: set[tuple[Any, ...]] = set()
    cleaned_rows: list[dict[str, Any]] = []

    with input_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        missing_headers = [c for c in RAW_TO_CLEAN_MAP if c not in fieldnames]
        if missing_headers:
            raise ValueError(f"Missing required columns in raw CSV: {missing_headers}")

        for row in reader:
            total_rows += 1
            out_row: dict[str, Any] = {}
            row_missing = False
            row_invalid = False

            for raw_col, clean_col in RAW_TO_CLEAN_MAP.items():
                raw_val = row.get(raw_col)
                if clean_col in NUMERIC_BOUNDS:
                    parsed, was_norm, err = parse_numeric_with_unit(raw_val, clean_col)
                    if err is not None:
                        if err == "missing":
                            row_missing = True
                        else:
                            row_invalid = True
                        drop_reasons[f"{clean_col}:{err}"] += 1
                    else:
                        if was_norm:
                            normalized_fields[clean_col] += 1
                        out_row[clean_col] = int(parsed) if clean_col == "age" else round(float(parsed), 4)
                else:
                    parsed_cat, was_norm, err = normalize_category(raw_val, clean_col)
                    if err is not None:
                        if err == "missing":
                            row_missing = True
                        else:
                            row_invalid = True
                        drop_reasons[f"{clean_col}:{err}"] += 1
                    else:
                        if was_norm:
                            normalized_fields[clean_col] += 1
                        out_row[clean_col] = parsed_cat

            if row_missing:
                dropped_missing += 1
                continue
            if row_invalid:
                dropped_invalid += 1
                continue

            row_key = tuple(out_row[c] for c in CLEAN_COLUMNS)
            if row_key in seen_clean_keys:
                duplicates_removed += 1
                continue
            seen_clean_keys.add(row_key)
            cleaned_rows.append(out_row)

    # Audit outliers on cleaned numeric columns (retained because all values are within physiological bounds)
    outlier_audit = {
        col: compute_iqr_outliers([float(r[col]) for r in cleaned_rows])
        for col in NUMERIC_BOUNDS
    }

    log: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(input_path),
        "input_sha256": input_sha256,
        "summary": {
            "raw_rows": total_rows,
            "dropped_missing_rows": dropped_missing,
            "dropped_invalid_rows": dropped_invalid,
            "exact_duplicates_removed": duplicates_removed,
            "cleaned_rows": len(cleaned_rows),
            "retention_rate_pct": round((len(cleaned_rows) / total_rows) * 100, 3) if total_rows else 0.0,
        },
        "normalizations_applied": dict(normalized_fields),
        "drop_reasons": dict(drop_reasons),
        "outlier_audit_iqr": outlier_audit,
        "outlier_policy": (
            "Physiologically valid outliers within domain bounds are documented and retained "
            "(not dropped) so legitimate high-activity / hot-weather hydration records remain represented."
        ),
        "output_columns": list(CLEAN_COLUMNS),
    }

    return cleaned_rows, log


def write_cleaned_outputs(
    cleaned_rows: list[dict[str, Any]],
    log: dict[str, Any],
    output_csv: Path,
    output_log: Path,
) -> dict[str, Path]:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_log.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(CLEAN_COLUMNS))
        writer.writeheader()
        writer.writerows(cleaned_rows)

    log["output_file"] = str(output_csv)
    log["output_sha256"] = compute_sha256(output_csv)
    output_log.write_text(json.dumps(log, indent=2), encoding="utf-8")

    return {"cleaned_csv": output_csv, "cleaning_log_json": output_log}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Clean and transform raw hydration dataset (HPSND-22)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/Daily_Water_Intake.csv"),
        help="Path to raw immutable CSV dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/hydration_cleaned.csv"),
        help="Path to write cleaned CSV dataset.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=Path("data/processed/cleaning_log.json"),
        help="Path to write JSON cleaning audit log.",
    )
    args = parser.parse_args(argv)

    cleaned_rows, log = clean_dataset(args.input)
    paths = write_cleaned_outputs(cleaned_rows, log, args.output, args.log)

    s = log["summary"]
    print(f"Raw rows: {s['raw_rows']}")
    print(f"Dropped (missing): {s['dropped_missing_rows']}")
    print(f"Dropped (invalid): {s['dropped_invalid_rows']}")
    print(f"Exact duplicates removed: {s['exact_duplicates_removed']}")
    print(f"Cleaned rows written: {s['cleaned_rows']} ({s['retention_rate_pct']}%)")
    for k, p in paths.items():
        print(f"Wrote {k}: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
