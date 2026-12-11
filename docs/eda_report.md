# Exploratory Data Analysis & Feature Preparation Report (`HPSND-23`)

- **Generated (UTC):** `2026-12-11T13:48:42.529896+00:00`
- **Source Dataset:** `data/processed/hydration_cleaned.csv` (**29,662** unique clean rows)
- **Hydration Target Balance:** `Good`: 23,730 (80.0%) · `Poor`: 5,932 (20.0%)

---

## 1. Univariate Distributions & Outlier Analysis

| Feature | Count | Min | Q1 | Median | Q3 | Max | Mean | Std | 1.5×IQR Outliers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `age` | 29,662 | 18.0 | 30.0 | 43.0 | 56.0 | 69.0 | 43.408 | 14.99 | 0 |
| `weight_kg` | 29,662 | 45.0 | 61.0 | 77.0 | 93.0 | 109.0 | 77.065 | 18.678 | 0 |
| `daily_water_intake_liters` | 29,662 | 1.5 | 2.23 | 2.84 | 3.45 | 5.43 | 2.864 | 0.83 | 23 |

**Analysis:**
- `age` (18.0–69.0 years, mean 43.408) and `weight_kg` (45.0–109.0 kg, mean 77.065) have zero IQR outliers and symmetric quartiles, consistent with uniform synthetic generation.
- `daily_water_intake_liters` ranges from **1.5 L** to **5.43 L** (median **2.84 L**, IQR **1.22 L**), with **23** upper-tail 1.5×IQR points—all physiologically plausible (heavy body weight + high physical activity + hot weather) and therefore retained.

---

## 2. Feature Relationships with Daily Water Intake

### Pearson Correlations with `daily_water_intake_liters`

| Predictor | Pearson r | Strength / Direction |
| --- | ---: | --- |
| `weight_kg` | +0.6395 | Strong positive |
| `weather_ordinal` | +0.4666 | Moderate positive |
| `physical_activity_ordinal` | +0.4456 | Moderate positive |
| `age` | -0.1255 | Negative |
| `gender_male` | -0.0051 | Near zero |

### Subgroup Breakdowns

#### By Physical Activity Level
| Activity | Count | Mean Intake (L) | Median (L) | Std (L) | Good Hydration % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low | 9,756 | 2.419 | 2.36 | 0.694 | 56.2% |
| Moderate | 9,860 | 2.838 | 2.83 | 0.757 | 84.2% |
| High | 10,046 | 3.323 | 3.31 | 0.774 | 99.0% |

#### By Weather
| Weather | Count | Mean Intake (L) | Median (L) | Std (L) | Good Hydration % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold | 9,798 | 2.459 | 2.41 | 0.685 | 61.9% |
| Normal | 9,811 | 2.717 | 2.69 | 0.729 | 78.6% |
| Hot | 10,053 | 3.403 | 3.41 | 0.764 | 99.0% |

#### By Gender
| Gender | Count | Mean Intake (L) | Median (L) | Std (L) | Good Hydration % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Female | 14,805 | 2.869 | 2.85 | 0.827 | 80.1% |
| Male | 14,857 | 2.86 | 2.83 | 0.832 | 79.9% |

#### By Weight Band
| Weight Band | Count | Mean Intake (L) | Median (L) | Std (L) | Good Hydration % |
| --- | ---: | ---: | ---: | ---: | ---: |
| <60 kg | 6,714 | 2.177 | 2.09 | 0.576 | 87.7% |
| 60-74 kg | 7,027 | 2.556 | 2.53 | 0.645 | 78.3% |
| 75-89 kg | 6,847 | 2.986 | 2.97 | 0.685 | 76.8% |
| 90+ kg | 9,074 | 3.52 | 3.5 | 0.681 | 78.0% |

### Two-Way Interaction: Mean Daily Water Intake (L) by Activity × Weather

| Physical Activity \ Weather | Cold | Normal | Hot |
| --- | ---: | ---: | ---: |
| **Low** | 2.035 | 2.267 | 2.909 |
| **Moderate** | 2.426 | 2.691 | 3.407 |
| **High** | 2.878 | 3.188 | 3.901 |

```mermaid
xychart-beta
    title "Mean Daily Water Intake (L) by Activity & Weather"
    x-axis ["Low/Cold", "Low/Norm", "Low/Hot", "Mod/Cold", "Mod/Norm", "Mod/Hot", "High/Cold", "High/Norm", "High/Hot"]
    y-axis "Liters / day" 1.5 --> 4.0
    bar [2.035, 2.267, 2.909, 2.426, 2.691, 3.407, 2.878, 3.188, 3.901]
```

**Key Drivers Identified:**
- **Body weight (`r = +0.6395`)**, **physical activity (`r = +0.4456`)**, and **weather (`r = +0.4666`)** are the dominant monotonic drivers of daily water intake.
- Mean intake increases smoothly from **2.035 L/day** (`Low` activity + `Cold` weather) up to **3.901 L/day** (`High` activity + `Hot` weather).
- `age` (`r = -0.1255`) and `gender` (`r = -0.0051`) show minimal linear correlation on their own, though they remain retained for non-linear models and fairness slice analysis.

---

## 3. Leak-Free Feature Engineering & Dataset Splits

### Strict Preprocessing Order (Zero Data Leakage)
1. Deduplicated cleaned dataset (**29,662 rows**) was split **first** using deterministic stratified sampling (`seed=42`, stratified on `hydration_level`):
   - `data/processed/model_ready_train.csv`: **20,763** rows (70%)
   - `data/processed/model_ready_val.csv`: **4,450** rows (15%)
   - `data/processed/model_ready_test.csv`: **4,449** rows (15%)
2. Encodings applied:
   - **Ordinal:** `activity_ordinal` (`Low=0, Moderate=1, High=2`), `weather_ordinal` (`Cold=0, Normal=1, Hot=2`)
   - **One-hot (nominal):** `gender_female`, `gender_male`
   - **Domain interaction features (inputs only):** `weight_x_activity`, `weight_x_weather`, `activity_x_weather`
3. Z-score standardization parameters (`mean`, `std`) were fitted **exclusively on `train`** (saved in `data/processed/preprocessing_params.json`) and applied independently to `train`, `val`, and `test`:

| Continuous Feature | Train Mean | Train Std |
| --- | ---: | ---: |
| `age` | 43.531137 | 15.029504 |
| `weight_kg` | 77.120455 | 18.636777 |
| `weight_x_activity` | 154.778259 | 74.203064 |
| `weight_x_weather` | 154.591726 | 74.930024 |

### Target-Leakage Guard (`data/processed/feature_manifest.json`)
- **Regression modeling (`HPSND-24` / `HPSND-25`):** Use ONLY the 9 features listed in `regression_features` to predict `target_daily_water_intake_liters`. **Never include `target_hydration_level_good`** as an input feature.
- **Classification modeling:** If predicting `target_hydration_level_good` directly from user/weather features alone (without actual intake), use the same 9 features and track **Recall / F1 / PR-AUC** on the minority `Poor` class (20.3%).
