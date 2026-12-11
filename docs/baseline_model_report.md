# Baseline Hydration Prediction Model Report (`HPSND-24`)

- **Generated (UTC):** `2026-12-11T16:23:08.297393+00:00`
- **Target:** `target_daily_water_intake_liters` (L/day — regression)
- **Features Used (9):** `age_scaled`, `weight_kg_scaled`, `gender_female`, `gender_male`, `activity_ordinal`, `weather_ordinal`, `weight_x_activity_scaled`, `weight_x_weather_scaled`, `activity_x_weather`
- **Leakage Check:** `target_hydration_level_good` excluded from input features.
- **Best Ridge Alpha (selected on validation RMSE):** `0.01`

---

## 1. Naive vs. Ridge Linear Regression Baseline

| Model | Split | MAE (L/day) | RMSE (L/day) | R² |
| --- | --- | ---: | ---: | ---: |
| Naive (Train Mean = `2.862 L`) | Train | 0.6818 | 0.8263 | -0.0 |
| Naive (Train Mean = `2.862 L`) | Validation | 0.6864 | 0.8342 | -0.0002 |
| Naive (Train Mean = `2.862 L`) | Test | 0.6899 | 0.8399 | -0.0 |
| **Ridge Linear Regression** (`alpha=0.01`) | **Train** | **0.2597** | **0.3091** | **0.86** |
| **Ridge Linear Regression** (`alpha=0.01`) | **Validation** | **0.2613** | **0.3093** | **0.8625** |
| **Ridge Linear Regression** (`alpha=0.01`) | **Test** | **0.2588** | **0.3072** | **0.8662** |

### Test Split 95% Bootstrap Confidence Intervals (`n=300`)
- **MAE:** `0.2588 L/day` (95% CI: `[0.2538, 0.2633]`) — **62.49%** error reduction vs. naive mean baseline
- **RMSE:** `0.3072 L/day` (95% CI: `[0.3027, 0.3115]`)
- **R²:** `0.8662` (95% CI: `[0.8602, 0.8714]`)

---

## 2. Learned Linear Coefficients (Standardized Continuous Features)

- **Intercept:** `+2.142576`

| Feature | Coefficient |
| --- | ---: |
| `weight_kg_scaled` | +0.435819 |
| `activity_ordinal` | +0.349187 |
| `weather_ordinal` | +0.337183 |
| `age_scaled` | -0.113981 |
| `weight_x_weather_scaled` | +0.107740 |
| `weight_x_activity_scaled` | +0.093556 |
| `activity_x_weather` | +0.027733 |
| `gender_female` | -0.001351 |
| `gender_male` | +0.001351 |

---

## 3. Test-Set Slice Error Analysis

### By Gender
| Slice | Count | MAE (L) | RMSE (L) | R² |
| --- | ---: | ---: | ---: | ---: |
| Female | 2,276 | 0.2549 | 0.3038 | 0.8693 |
| Male | 2,173 | 0.2627 | 0.3107 | 0.863 |

### By Activity
| Slice | Count | MAE (L) | RMSE (L) | R² |
| --- | ---: | ---: | ---: | ---: |
| High | 1,519 | 0.262 | 0.3101 | 0.8464 |
| Low | 1,480 | 0.2498 | 0.2982 | 0.8164 |
| Moderate | 1,450 | 0.2645 | 0.313 | 0.8232 |

### By Weather
| Slice | Count | MAE (L) | RMSE (L) | R² |
| --- | ---: | ---: | ---: | ---: |
| Cold | 1,431 | 0.2528 | 0.298 | 0.8131 |
| Hot | 1,533 | 0.2608 | 0.3081 | 0.8412 |
| Normal | 1,485 | 0.2624 | 0.3148 | 0.8189 |

---

## 4. Next Steps for `HPSND-25` (Candidate Model Comparison)
- Benchmark non-linear models (**Random Forest**, **Gradient Boosting / XGBoost**, **MLP**) against this Ridge baseline using the exact same `model_ready_{train,val,test}.csv` splits.
- Compare whether non-linear models improve upon this baseline's test RMSE/MAE, especially on the `Low` activity / `Cold` weather floor (`1.50 L` clipping effect) and `High` activity / `Hot` weather upper tail.
