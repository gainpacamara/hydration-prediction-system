# Data-Source & Variable Catalogue — Hydration Prediction System (`HPSND`)

**Jira References:** [HPSND-38](https://student-hydration.atlassian.net/browse/HPSND-38), [HPSND-20](https://student-hydration.atlassian.net/browse/HPSND-20), Parent Story [HPSND-10](https://student-hydration.atlassian.net/browse/HPSND-10)  
**Author / Owner:** `b032410320` (`b032410320@student.utem.edu.my`)  
**Date:** `2026-12-11`  
**Status:** Ready for Team Review

---

## 1. Candidate Data Sources Evaluation

| # | Source Name | Platform / Provider | License & Permitted Use | Format & Size | Key Variables Included | Suitability & Selection Decision |
| --- | --- | --- | --- | --- | --- | --- |
| **1 (Selected Primary)** | **Daily Water Intake & Hydration Patterns Dataset** (`sonalshinde123/daily-water-intake-and-hydration-patterns-dataset`) | Kaggle (Sonal Shinde) | **CC0: Public Domain** — free for academic, development, modification, and redistribution | CSV (`Daily_Water_Intake.csv`), 30,000 rows × 7 columns (~1.03 MB) | Age, Gender, Weight (kg), Physical Activity Level, Weather, Daily Water Intake (liters), Hydration Level | **Selected for Sprint 1 baseline & pipeline development.** Clean tabular schema, large sample size, public-domain license, zero PII, supports both regression (`Daily Water Intake`) and classification (`Hydration Level`). |
| **2 (Secondary Alternative)** | **Personalised Water intake** (`Water_Intake_Dataset.csv`) | Kaggle (Krishna Shil) | **CC BY 4.0** — permitted with attribution | CSV, 10 columns | Age, Gender, Weight_kg, Height_cm, Temperature_C, Humidity, Activity_Level, Exercise_Duration_min, Health_Condition, Water_Intake_L | **Strong secondary option** if the team later requires numeric weather inputs (`Temperature_C`, `Humidity`), height/BMI, or health-condition flags. Requires CC BY 4.0 attribution. |
| **3 (Real-World Reference)** | **CDC NHANES Dietary & Total Water Intake Datasets** | U.S. CDC (National Health and Nutrition Examination Survey) | **U.S. Public Domain** — permitted for research/academic use with citation | SAS/XPT & CSV tables (multi-table join required) | Demographics, BMI/weight, 24-hour dietary & plain water recall, activity questionnaires | **High clinical realism**, but requires multi-table linkage, survey-weight handling, and lacks local ambient temperature/humidity. Recommended as a real-world benchmark or future validation reference. |
| **4 (Optional Primary Collection)** | **UTeM Student Hydration Survey / Wearable Export** | Project Team (Primary) | **Institutional / Informed Consent Required** | Form/CSV export (small sample, e.g., 50–200 responses) | User demographics, daily fluid logs, local Malaysian weather context, perceived thirst/hydration | **Best local domain relevance**, but requires ethics/consent forms, privacy safeguards, and manual collection time. Recommended as an optional real-world test set after Sprint 1. |

---

## 2. Selected Primary Source: Required Variables & Units

Source file: `data/raw/Daily_Water_Intake.csv` (see `data/raw/PROVENANCE.md` for SHA-256 checksum).  
Machine-readable mirror: `docs/variable_catalogue.csv`.

| Column Name | Data Type | Unit | Observed / Allowed Values | Valid Domain Bounds (Validation) | Collection Frequency | Modeling Role | Consent & Privacy Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Age` | Numeric (Integer) | years | `18` – `69` (mean `43.47`, median `43`) | `1` – `120` years | Per user profile (static / updated periodically) | Input feature (user demographic) | Anonymized public record; in production app, collect with user notice |
| `Gender` | Categorical (Nominal) | N/A | `Male` (15,032), `Female` (14,968) | `{Male, Female}` | Per user profile (static) | Input feature (user demographic) | Anonymized; consider optional / inclusive options in production UI |
| `Weight (kg)` | Numeric (Float/Int) | kg | `45` – `109` (mean `76.85`, median `77`) | `20.0` – `250.0` kg | Per user profile / weekly check-in | Input feature (user anthropometric) | Sensitive health attribute in production; encrypt and obtain consent |
| `Physical Activity Level` | Categorical (Ordinal) | N/A | `Low` (10,011), `Moderate` (9,920), `High` (10,069) | `{Low, Moderate, High}` | Daily (self-reported or wearable-derived) | Input feature (contextual / behavioral) | Non-identifying behavioral input |
| `Weather` | Categorical (Ordinal) | N/A | `Cold` (10,012), `Normal` (9,907), `Hot` (10,081) | `{Cold, Normal, Hot}` | Daily (user input or weather API mapping) | Input feature (environmental context) | Public environmental data; avoid storing precise GPS without consent |
| `Daily Water Intake (liters)` | Numeric (Float) | L/day | `1.50` – `5.43` (mean `2.85`, median `2.83`) | `0.20` – `15.00` L/day | Daily aggregate | **Target (Regression)** — or Input if classifying status | Anonymized; treat as personal wellness log in production |
| `Hydration Level` | Categorical (Binary) | N/A | `Good` (23,915 · 79.7%), `Poor` (6,085 · 20.3%) | `{Good, Poor}` | Daily assessment | **Target (Classification)** — **EXCLUDE if predicting intake** | Derived wellness label; non-clinical disclaimer required in UI |

---

## 3. Data Availability, Permissions & Privacy Considerations

- **Availability:** Publicly downloadable from Kaggle with no paywall or institutional gating (`CC0: Public Domain`). Stored immutably in `data/raw/Daily_Water_Intake.csv` with SHA-256 verification.
- **Permissions:** CC0 waives copyright restrictions; no special licensing approval is required for coursework, repository storage, or model training.
- **Privacy & Consent:**
  - The Kaggle training dataset is fully anonymized and synthetic, containing **no names, emails, user IDs, or medical records (no PII)**.
  - For the live **Hydration Prediction System** application (and any optional future student survey), the team must apply data minimization, obtain explicit user consent before storing body weight or daily intake logs, and avoid persisting raw GPS coordinates when fetching weather conditions.

---

## 4. Known Limitations & Modeling Guardrails

1. **Synthetic Data Distribution:** `Gender` (~50/50), `Physical Activity Level` (~33/33/33), and `Weather` (~33/33/33) are almost perfectly uniform, and `Age` (18–69) / `Weight` (45–109 kg) have crisp uniform bounds. This confirms the dataset is **synthetic**, so model behavior should be documented as a proof-of-concept trained on synthetic data rather than clinical ground truth.
2. **Coarse Environmental & Health Features:** Weather is represented only as `Cold` / `Normal` / `Hot` (no numeric ambient temperature in °C or relative humidity in %), and key physiological factors (height/BMI, sweat rate, caffeine/alcohol intake, pregnancy, renal/medical conditions) are absent.
3. **Exact Duplicate Rows:** Initial inspection identified **338 exact duplicate rows** (1.13% of 30,000 rows). These are flagged by the validation workflow (`HPSND-21`) and must be removed before train/test splitting in cleaning (`HPSND-22`) to prevent train-test leakage.
4. **Class Imbalance (`Hydration Level`):** `Good` represents **79.7%** (23,915) vs. `Poor` at **20.3%** (6,085) — roughly a **4:1 imbalance**. Classification evaluation (`HPSND-24` / `HPSND-25`) must track **Precision, Recall, F1-score, and PR-AUC** for the `Poor` class rather than relying solely on accuracy.
5. **Deterministic Target Rule & Data-Leakage Guard (`HPSND-23` / `HPSND-24`):**
   - Direct inspection confirms `Hydration Level` is determined by an exact rule:
     - `Daily Water Intake (liters) / Weight (kg) >= 0.03` (30 mL/kg) → **`Good`**
     - `Daily Water Intake (liters) / Weight (kg) < 0.03` → **`Poor`**
   - **Guardrail A (Regression — Recommended Primary Goal):** When predicting recommended **`Daily Water Intake (liters)`** from `Age`, `Gender`, `Weight (kg)`, `Physical Activity Level`, and `Weather`, **drop `Hydration Level`** from the input features (otherwise it leaks target information).
   - **Guardrail B (Classification):** If predicting **`Hydration Level`** directly while supplying both `Daily Water Intake (liters)` and `Weight (kg)`, models will trivially achieve ~100% accuracy by rediscovering the `0.03 L/kg` formula. If the system needs both outputs, predict recommended daily water intake via ML regression and derive/explain hydration status clearly against the predicted target or clinical guideline.
