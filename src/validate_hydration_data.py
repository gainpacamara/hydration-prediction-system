"""Data collection and validation workflow for HPSND-21.

Validates raw hydration CSV datasets against schema, missing-value,
numeric-range, unit-consistency, categorical-domain, and duplicate checks,
and exports a deterministic stratified validated sample plus JSON and
Markdown validation logs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Age",
    "Gender",
    "Weight (kg)",
    "Daily Water Intake (liters)",
    "Physical Activity Level",
    "Weather",
    "Hydration Level",
)

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "Age": (1.0, 120.0),
    "Weight (kg)": (20.0, 250.0),
    "Daily Water Intake (liters)": (0.2, 15.0),
}

CATEGORICAL_DOMAINS: dict[str, set[str]] = {
    "Gender": {"Male", "Female"},
    "Physical Activity Level": {"Low", "Moderate", "High"},
    "Weather": {"Cold", "Normal", "Hot"},
    "Hydration Level": {"Good", "Poor"},
}

MISSING_SENTINELS: set[str] = {"", "na", "n/a", "nan", "null", "none", "-"}

# Detects numbers carrying embedded unit strings such as "70 kg", "2500 ml", "2.5L", "18 yrs"
UNIT_SUFFIX_RE = re.compile(
    r"^\s*[-+]?\d+(?:\.\d+)?\s*(?:kg|kgs|g|lb|lbs|l|liter|liters|litre|litres|ml|oz|yr|yrs|year|years)\s*$",
    re.IGNORECASE,
)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_missing(raw_value: str | None) -> bool:
    if raw_value is None:
        return True
    return raw_value.strip().lower() in MISSING_SENTINELS


def validate_dataset(
    input_path: Path,
    sample_size: int = 1000,
    seed: int = 42,
    max_issue_examples: int = 25,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Validate a hydration CSV file and return (report_dict, validated_sample_rows)."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")

    sha256 = compute_sha256(input_path)
    file_size_bytes = input_path.stat().st_size

    with input_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])

        missing_columns = [c for c in REQUIRED_COLUMNS if c not in fieldnames]
        extra_columns = [c for c in fieldnames if c not in REQUIRED_COLUMNS]

        schema_valid = len(missing_columns) == 0
        if not schema_valid:
            report: dict[str, Any] = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "input_file": str(input_path),
                "file_size_bytes": file_size_bytes,
                "sha256": sha256,
                "schema_valid": False,
                "missing_columns": missing_columns,
                "extra_columns": extra_columns,
                "status": "FAILED_SCHEMA",
                "summary": {
                    "total_rows": 0,
                    "valid_rows": 0,
                    "valid_unique_rows": 0,
                    "invalid_rows": 0,
                    "exact_duplicate_rows": 0,
                    "validated_sample_rows": 0,
                },
            }
            return report, []

        missing_by_col: Counter[str] = Counter()
        unit_issues_by_col: Counter[str] = Counter()
        parse_errors_by_col: Counter[str] = Counter()
        range_errors_by_col: Counter[str] = Counter()
        category_errors_by_col: Counter[str] = Counter()
        whitespace_or_case_issues_by_col: Counter[str] = Counter()

        numeric_values: dict[str, list[float]] = defaultdict(list)
        categorical_counts: dict[str, Counter[str]] = {
            c: Counter() for c in CATEGORICAL_DOMAINS
        }

        issue_examples: list[dict[str, Any]] = []
        duplicate_row_numbers: list[int] = []
        seen_rows: set[tuple[str, ...]] = set()

        total_rows = 0
        valid_rows_count = 0
        invalid_rows_count = 0
        exact_duplicate_rows = 0
        rule_mismatches = 0

        valid_unique_rows: list[dict[str, str]] = []

        def record_example(row_num: int, column: str, issue_type: str, value: Any, detail: str) -> None:
            if len(issue_examples) < max_issue_examples:
                issue_examples.append(
                    {
                        "row_number": row_num,
                        "column": column,
                        "issue_type": issue_type,
                        "value": value,
                        "detail": detail,
                    }
                )

        for idx, row in enumerate(reader, start=2):  # 1-based line number (header is line 1)
            total_rows += 1
            row_has_error = False

            # Check exact duplicate across required columns before stripping/cleaning
            raw_key = tuple((row.get(c) or "") for c in REQUIRED_COLUMNS)
            is_duplicate = raw_key in seen_rows
            if is_duplicate:
                exact_duplicate_rows += 1
                if len(duplicate_row_numbers) < max_issue_examples:
                    duplicate_row_numbers.append(idx)
            else:
                seen_rows.add(raw_key)

            parsed_nums: dict[str, float] = {}

            # Validate numeric columns
            for col, (lo, hi) in NUMERIC_BOUNDS.items():
                raw_val = row.get(col)
                if is_missing(raw_val):
                    missing_by_col[col] += 1
                    row_has_error = True
                    record_example(idx, col, "missing_value", raw_val, "Blank or null sentinel")
                    continue

                assert raw_val is not None
                if raw_val != raw_val.strip():
                    whitespace_or_case_issues_by_col[col] += 1
                    row_has_error = True
                    record_example(idx, col, "whitespace_format", raw_val, "Leading or trailing whitespace")

                stripped = raw_val.strip()
                if UNIT_SUFFIX_RE.match(stripped):
                    unit_issues_by_col[col] += 1
                    row_has_error = True
                    record_example(idx, col, "inconsistent_unit", raw_val, "Embedded unit suffix in numeric field")
                    continue

                try:
                    num = float(stripped)
                    if not math.isfinite(num):
                        raise ValueError("Non-finite float")
                except ValueError:
                    parse_errors_by_col[col] += 1
                    row_has_error = True
                    record_example(idx, col, "invalid_numeric", raw_val, "Value is not a valid number")
                    continue

                if num < lo or num > hi:
                    range_errors_by_col[col] += 1
                    row_has_error = True
                    unit_hint = ""
                    if col == "Daily Water Intake (liters)" and num >= 200:
                        unit_hint = " (possible mL instead of L)"
                        unit_issues_by_col[col] += 1
                    record_example(
                        idx,
                        col,
                        "out_of_range",
                        raw_val,
                        f"Expected value in [{lo}, {hi}]{unit_hint}",
                    )
                    continue

                parsed_nums[col] = num
                numeric_values[col].append(num)

            # Validate categorical columns
            for col, allowed in CATEGORICAL_DOMAINS.items():
                raw_val = row.get(col)
                if is_missing(raw_val):
                    missing_by_col[col] += 1
                    row_has_error = True
                    record_example(idx, col, "missing_value", raw_val, "Blank or null sentinel")
                    continue

                assert raw_val is not None
                if raw_val in allowed:
                    categorical_counts[col][raw_val] += 1
                else:
                    stripped = raw_val.strip()
                    lower_map = {a.lower(): a for a in allowed}
                    if stripped.lower() in lower_map:
                        whitespace_or_case_issues_by_col[col] += 1
                        row_has_error = True
                        record_example(
                            idx,
                            col,
                            "inconsistent_casing_or_whitespace",
                            raw_val,
                            f"Expected exact canonical value '{lower_map[stripped.lower()]}'",
                        )
                    else:
                        category_errors_by_col[col] += 1
                        row_has_error = True
                        record_example(
                            idx,
                            col,
                            "invalid_category",
                            raw_val,
                            f"Allowed values: {sorted(allowed)}",
                        )

            # Check target rule consistency (0.03 L/kg threshold) when row is valid
            if not row_has_error:
                valid_rows_count += 1
                intake = parsed_nums["Daily Water Intake (liters)"]
                weight = parsed_nums["Weight (kg)"]
                expected_label = "Good" if (intake + 1e-9) >= (0.03 * weight) else "Poor"
                if row["Hydration Level"] != expected_label:
                    rule_mismatches += 1
                if not is_duplicate:
                    valid_unique_rows.append({c: row[c] for c in REQUIRED_COLUMNS})
            else:
                invalid_rows_count += 1

    sample_rows = create_stratified_sample(
        valid_unique_rows,
        target_col="Hydration Level",
        sample_size=sample_size,
        seed=seed,
    )

    numeric_summary: dict[str, dict[str, float | int]] = {}
    for col, vals in numeric_values.items():
        if vals:
            numeric_summary[col] = {
                "count": len(vals),
                "min": round(min(vals), 4),
                "max": round(max(vals), 4),
                "mean": round(statistics.mean(vals), 4),
                "median": round(statistics.median(vals), 4),
            }

    total_field_errors = (
        sum(missing_by_col.values())
        + sum(unit_issues_by_col.values())
        + sum(parse_errors_by_col.values())
        + sum(range_errors_by_col.values())
        + sum(category_errors_by_col.values())
        + sum(whitespace_or_case_issues_by_col.values())
    )

    if invalid_rows_count > 0:
        overall_status = "PASSED_WITH_INVALID_ROWS"
    elif exact_duplicate_rows > 0:
        overall_status = "PASSED_WITH_DUPLICATES"
    else:
        overall_status = "PASSED"

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(input_path),
        "file_size_bytes": file_size_bytes,
        "sha256": sha256,
        "schema_valid": True,
        "missing_columns": missing_columns,
        "extra_columns": extra_columns,
        "status": overall_status,
        "summary": {
            "total_rows": total_rows,
            "valid_rows": valid_rows_count,
            "valid_unique_rows": len(valid_unique_rows),
            "invalid_rows": invalid_rows_count,
            "exact_duplicate_rows": exact_duplicate_rows,
            "duplicate_rate_pct": round((exact_duplicate_rows / total_rows) * 100, 3) if total_rows else 0.0,
            "total_field_errors": total_field_errors,
            "validated_sample_rows": len(sample_rows),
            "sample_seed": seed,
        },
        "checks": {
            "missing_values_by_column": dict(missing_by_col),
            "inconsistent_units_by_column": dict(unit_issues_by_col),
            "invalid_numeric_by_column": dict(parse_errors_by_col),
            "out_of_range_by_column": dict(range_errors_by_col),
            "invalid_category_by_column": dict(category_errors_by_col),
            "whitespace_or_case_by_column": dict(whitespace_or_case_issues_by_col),
            "duplicate_row_line_examples": duplicate_row_numbers,
        },
        "distributions": {
            "numeric": numeric_summary,
            "categorical": {c: dict(cnt) for c, cnt in categorical_counts.items()},
        },
        "leakage_and_target_audit": {
            "rule_checked": "Daily Water Intake (liters) / Weight (kg) >= 0.03 => Good else Poor",
            "rule_mismatches_on_valid_rows": rule_mismatches,
            "exact_deterministic_rule": valid_rows_count > 0 and rule_mismatches == 0,
            "guidance": (
                "Exclude Hydration Level from input features when predicting Daily Water Intake (regression). "
                "Do not train a Hydration Level classifier with both Daily Water Intake and Weight as raw features without noting deterministic separability."
            ),
        },
        "issue_examples": issue_examples,
    }

    return report, sample_rows


def create_stratified_sample(
    rows: list[dict[str, str]],
    target_col: str,
    sample_size: int,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Return a deterministic stratified sample preserving target_col proportions."""
    if sample_size <= 0 or not rows:
        return []
    if len(rows) <= sample_size:
        return list(rows)

    rng = random.Random(seed)
    by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_label[r[target_col]].append(r)

    total = len(rows)
    allocations: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    allocated = 0

    for label in sorted(by_label.keys()):
        exact = (len(by_label[label]) / total) * sample_size
        base = min(len(by_label[label]), int(math.floor(exact)))
        allocations[label] = base
        allocated += base
        remainders.append((exact - base, label))

    remainders.sort(key=lambda x: (-x[0], x[1]))
    remaining = sample_size - allocated
    for _, label in remainders:
        if remaining <= 0:
            break
        if allocations[label] < len(by_label[label]):
            allocations[label] += 1
            remaining -= 1

    sampled: list[dict[str, str]] = []
    for label in sorted(by_label.keys()):
        group = list(by_label[label])
        rng.shuffle(group)
        sampled.extend(group[: allocations[label]])

    rng.shuffle(sampled)
    return sampled


def render_markdown_report(report: dict[str, Any]) -> str:
    s = report["summary"]
    checks = report.get("checks", {})
    audit = report.get("leakage_and_target_audit", {})

    lines = [
        "# Hydration Dataset Validation Report (`HPSND-21`)",
        "",
        f"- **Generated (UTC):** `{report['timestamp_utc']}`",
        f"- **Input File:** `{report['input_file']}`",
        f"- **SHA-256:** `{report['sha256']}`",
        f"- **Overall Status:** **`{report['status']}`**",
        "",
        "## Summary Counts",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total input rows | {s['total_rows']:,} |",
        f"| Valid rows (passed all field checks) | {s['valid_rows']:,} |",
        f"| Valid unique rows (after deduplication) | {s['valid_unique_rows']:,} |",
        f"| Invalid rows (field/range/unit/domain errors) | {s['invalid_rows']:,} |",
        f"| Exact duplicate rows detected | {s['exact_duplicate_rows']:,} ({s['duplicate_rate_pct']}%) |",
        f"| Validated sample exported (`seed={s.get('sample_seed', 42)}`) | {s['validated_sample_rows']:,} |",
        "",
        "## Check Breakdown",
        "",
        f"- **Schema check:** `{'PASS' if report['schema_valid'] else 'FAIL'}` (missing columns: `{report['missing_columns']}`, extra columns: `{report['extra_columns']}`)",
        f"- **Missing values:** `{checks.get('missing_values_by_column', {}) or 'None (0)'}`",
        f"- **Inconsistent units:** `{checks.get('inconsistent_units_by_column', {}) or 'None (0)'}`",
        f"- **Invalid numeric parses:** `{checks.get('invalid_numeric_by_column', {}) or 'None (0)'}`",
        f"- **Out-of-range values:** `{checks.get('out_of_range_by_column', {}) or 'None (0)'}`",
        f"- **Invalid categories:** `{checks.get('invalid_category_by_column', {}) or 'None (0)'}`",
        f"- **Whitespace / casing drift:** `{checks.get('whitespace_or_case_by_column', {}) or 'None (0)'}`",
        f"- **Duplicate row line examples (1-based CSV lines):** `{checks.get('duplicate_row_line_examples', [])[:10]}`",
        "",
    ]

    if "distributions" in report:
        lines.extend(
            [
                "## Observed Distributions (Valid Rows)",
                "",
                "### Numeric Columns",
                "",
                "| Column | Count | Min | Max | Mean | Median |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for col, stats in report["distributions"]["numeric"].items():
            lines.append(
                f"| `{col}` | {stats['count']:,} | {stats['min']} | {stats['max']} | {stats['mean']} | {stats['median']} |"
            )

        lines.extend(["", "### Categorical Columns", ""])
        for col, counts in report["distributions"]["categorical"].items():
            parts = ", ".join(f"`{k}`: {v:,}" for k, v in sorted(counts.items()))
            lines.append(f"- **`{col}`:** {parts}")
        lines.append("")

    if audit:
        lines.extend(
            [
                "## Target Rule & Leakage Audit",
                "",
                f"- **Rule Checked:** `{audit['rule_checked']}`",
                f"- **Mismatches on valid rows:** `{audit['rule_mismatches_on_valid_rows']}` (deterministic: `{audit['exact_deterministic_rule']}`)",
                f"- **Modeling Guidance:** {audit['guidance']}",
                "",
            ]
        )

    lines.extend(
        [
            "## Handoff Notes for `HPSND-22` & `HPSND-39`",
            "",
            f"- Remove the **{s['exact_duplicate_rows']:,} exact duplicate rows** during dataset cleaning (`HPSND-22`) prior to train/validation/test splitting.",
            "- Keep `data/raw/Daily_Water_Intake.csv` immutable and write cleaned outputs under `data/processed/`.",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(
    out_dir: Path,
    report: dict[str, Any],
    sample_rows: list[dict[str, str]],
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "validation_log.json"
    md_path = out_dir / "validation_report.md"
    sample_path = out_dir / "hydration_validated_sample.csv"

    log_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    with sample_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(REQUIRED_COLUMNS))
        writer.writeheader()
        writer.writerows(sample_rows)

    return {
        "validation_log_json": log_path,
        "validation_report_md": md_path,
        "validated_sample_csv": sample_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate hydration dataset and export validated sample + logs (HPSND-21)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/Daily_Water_Intake.csv"),
        help="Path to raw CSV dataset.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/validated"),
        help="Output directory for validated sample and validation logs.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=1000,
        help="Number of stratified valid unique rows to export into the validated sample CSV.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic stratified sampling.",
    )
    args = parser.parse_args(argv)

    report, sample_rows = validate_dataset(
        input_path=args.input,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    paths = write_outputs(args.out_dir, report, sample_rows)

    print(f"Status: {report['status']}")
    print(f"Total rows: {report['summary']['total_rows']}")
    print(f"Valid rows: {report['summary']['valid_rows']}")
    print(f"Invalid rows: {report['summary']['invalid_rows']}")
    print(f"Exact duplicates: {report['summary']['exact_duplicate_rows']}")
    print(f"Validated sample rows written: {report['summary']['validated_sample_rows']}")
    for label, p in paths.items():
        print(f"Wrote {label}: {p}")

    return 0 if report["schema_valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
