# Hydration Dataset Validation Report (`HPSND-21`)

- **Generated (UTC):** `2026-12-11T13:43:45.014957+00:00`
- **Input File:** `data\raw\Daily_Water_Intake.csv`
- **SHA-256:** `d788c51479a3705604c3b8b4b39fe4daecec55aaa93675cd49c15bf9dc63da56`
- **Overall Status:** **`PASSED_WITH_DUPLICATES`**

## Summary Counts

| Metric | Value |
| --- | ---: |
| Total input rows | 30,000 |
| Valid rows (passed all field checks) | 30,000 |
| Valid unique rows (after deduplication) | 29,662 |
| Invalid rows (field/range/unit/domain errors) | 0 |
| Exact duplicate rows detected | 338 (1.127%) |
| Validated sample exported (`seed=42`) | 1,000 |

## Check Breakdown

- **Schema check:** `PASS` (missing columns: `[]`, extra columns: `[]`)
- **Missing values:** `None (0)`
- **Inconsistent units:** `None (0)`
- **Invalid numeric parses:** `None (0)`
- **Out-of-range values:** `None (0)`
- **Invalid categories:** `None (0)`
- **Whitespace / casing drift:** `None (0)`
- **Duplicate row line examples (1-based CSV lines):** `[1693, 3697, 3976, 4252, 4327, 4636, 5185, 5260, 5429, 5863]`

## Observed Distributions (Valid Rows)

### Numeric Columns

| Column | Count | Min | Max | Mean | Median |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Age` | 30,000 | 18.0 | 69.0 | 43.4677 | 43.0 |
| `Weight (kg)` | 30,000 | 45.0 | 109.0 | 76.8486 | 77.0 |
| `Daily Water Intake (liters)` | 30,000 | 1.5 | 5.43 | 2.8524 | 2.83 |

### Categorical Columns

- **`Gender`:** `Female`: 14,968, `Male`: 15,032
- **`Physical Activity Level`:** `High`: 10,069, `Low`: 10,011, `Moderate`: 9,920
- **`Weather`:** `Cold`: 10,012, `Hot`: 10,081, `Normal`: 9,907
- **`Hydration Level`:** `Good`: 23,915, `Poor`: 6,085

## Target Rule & Leakage Audit

- **Rule Checked:** `Daily Water Intake (liters) / Weight (kg) >= 0.03 => Good else Poor`
- **Mismatches on valid rows:** `0` (deterministic: `True`)
- **Modeling Guidance:** Exclude Hydration Level from input features when predicting Daily Water Intake (regression). Do not train a Hydration Level classifier with both Daily Water Intake and Weight as raw features without noting deterministic separability.

## Handoff Notes for `HPSND-22` & `HPSND-39`

- Remove the **338 exact duplicate rows** during dataset cleaning (`HPSND-22`) prior to train/validation/test splitting.
- Keep `data/raw/Daily_Water_Intake.csv` immutable and write cleaned outputs under `data/processed/`.
