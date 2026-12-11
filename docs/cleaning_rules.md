# Dataset Cleaning & Transformation Rules (`HPSND-22`)

**Jira Reference:** [HPSND-22](https://student-hydration.atlassian.net/browse/HPSND-22)  
**Script:** `src/clean_hydration_data.py`  
**Input:** `data/raw/Daily_Water_Intake.csv` *(immutable raw source)*  
**Output:** `data/processed/hydration_cleaned.csv` & `data/processed/cleaning_log.json`

---

## Documented Rules

| Category | Rule Applied | Rationale |
| --- | --- | --- |
| **Schema & Column Names** | Map raw headers to canonical `snake_case`: `age`, `gender`, `weight_kg`, `daily_water_intake_liters`, `physical_activity_level`, `weather`, `hydration_level`. | Prevents downstream quoting/spacing bugs in Python, SQL, and ML pipelines. |
| **Whitespace & Casing** | Trim leading/trailing whitespace and map case-insensitive aliases (`"male"` / `"M"` → `"Male"`, `"medium"` → `"Moderate"`, etc.) to canonical values. | Standardizes human/form input without unnecessarily losing valid rows. |
| **Unit Normalization** | Convert safe embedded unit strings to standard units: `lbs`/`g` → `kg` for weight; `ml`/`oz` → `L` for water intake (and flag/convert bare numeric water intakes in `[200, 15000]` as `mL → L`). Reject unrecognized units. | Ensures consistent SI units (`years`, `kg`, `L/day`) across future ingestion batches. |
| **Missing Values** | Detect blank strings and sentinels (`na`, `n/a`, `nan`, `null`, `none`, `-`). Drop incomplete rows and log per-column drop reasons. | Zero missing values occur in the Kaggle baseline; dropping prevents introducing artificial bias if future batches omit targets or key inputs. |
| **Range & Domain Bounds** | Enforce `age` ∈ `[1, 120]`, `weight_kg` ∈ `[20, 250]`, `daily_water_intake_liters` ∈ `[0.2, 15.0]`, and canonical categorical sets. | Eliminates physiologically impossible entries and corrupt values. |
| **Duplicates** | Deduplicate exact matching rows across all 7 cleaned columns (keeping first occurrence). | Removes the **338 exact duplicate rows** in the raw Kaggle dataset so identical records cannot leak across train/validation/test splits. |
| **Outliers (1.5× IQR)** | Audit all numeric columns using 1.5× IQR fences and record outlier counts in `cleaning_log.json`, **retaining** physiologically plausible values within domain bounds. | High water intake (e.g., 4.5–5.4 L/day) is realistic for heavier users with high physical activity in hot weather; blindly dropping valid tails hurts model generalization. |
