# Hydration Prediction System – New Development (`HPSND`)

Data foundation, variable catalogue, validation, cleaning, EDA, and leak-free feature preparation pipeline for **Hydration Prediction System – New Development** (`student-hydration.atlassian.net`).

## Project Structure

```text
hydration-prediction-system/
├── README.md
├── data/
│   ├── raw/
│   │   ├── Daily_Water_Intake.csv             # Unmodified Kaggle source dataset (30,000 rows, CC0)
│   │   └── PROVENANCE.md                      # Source URL, license, checksum, and access notes
│   ├── validated/
│   │   ├── hydration_validated_sample.csv     # Stratified validated & deduplicated sample (1,000 rows)
│   │   ├── validation_log.json                # Machine-readable validation log (HPSND-21)
│   │   └── validation_report.md               # Human-readable validation report (HPSND-21 / HPSND-39)
│   └── processed/
│       ├── hydration_cleaned.csv              # Deduplicated, standardized clean dataset (29,662 rows, HPSND-22)
│       ├── cleaning_log.json                  # Cleaning audit & IQR outlier report (HPSND-22)
│       ├── model_ready_train.csv              # Leak-free training split (20,763 rows, 70%, HPSND-23)
│       ├── model_ready_val.csv                # Leak-free validation split (4,450 rows, 15%, HPSND-23)
│       ├── model_ready_test.csv               # Leak-free test split (4,449 rows, 15%, HPSND-23)
│       ├── preprocessing_params.json          # Train-only scaler parameters & encoding maps (HPSND-23)
│       └── feature_manifest.json              # Feature vs. target contract & leakage guard (HPSND-23)
├── docs/
│   ├── data_source_and_variable_catalogue.md  # Deliverable for HPSND-38 & HPSND-20
│   ├── variable_catalogue.csv                 # Machine-readable variable dictionary
│   ├── cleaning_rules.md                      # Documented cleaning rules (HPSND-22)
│   └── eda_report.md                          # Exploratory Data Analysis & feature report (HPSND-23)
├── src/
│   ├── validate_hydration_data.py             # HPSND-21 validation workflow (pure Python 3.11 stdlib)
│   ├── clean_hydration_data.py                # HPSND-22 cleaning & transformation pipeline
│   └── eda_and_prepare_features.py            # HPSND-23 EDA & leak-free feature preparation
└── tests/
    ├── test_validate_hydration_data.py
    ├── test_clean_hydration_data.py
    └── test_eda_and_prepare_features.py
```

## Quick Start (Python 3.11+, Zero External Dependencies)

Run all unit tests:

```powershell
python -m unittest discover -s tests -v
```

Run the full data pipeline end-to-end:

```powershell
python src/validate_hydration_data.py --input data/raw/Daily_Water_Intake.csv --out-dir data/validated --sample-size 1000
python src/clean_hydration_data.py --input data/raw/Daily_Water_Intake.csv --output data/processed/hydration_cleaned.csv --log data/processed/cleaning_log.json
python src/eda_and_prepare_features.py --input data/processed/hydration_cleaned.csv --out-dir data/processed --eda-report docs/eda_report.md --seed 42
```

## Related Jira Items
- **HPSND-38** — Identify hydration data sources and required variables *(Sprint 1 Subtask)*
- **HPSND-20** — Identify hydration data sources and variables *(Task)*
- **HPSND-21** — Build data collection and validation workflow *(Task)*
- **HPSND-22** — Clean and transform the collected dataset *(Task)*
- **HPSND-23** — Perform exploratory data analysis and prepare features *(Task)*
