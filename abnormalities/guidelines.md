# Endocrine & Clinical Diagnosis Prediction (`guidelines.md`)

## 1. Project Overview & Goal
This workflow builds a leak-free, reproducible machine learning pipeline on the open-access **Endocrine & Clinical Dataset of Women with Amenorrhea & Delayed Menstruation** (Mendeley Data, CC-BY 4.0, direct `.xlsx` download—no credentialing wait).

**Core Goal:** Predict clinical endocrine diagnoses (e.g., PCOS, Ovarian Insufficiency / POI, Hypoestrogenism, Thyroid Dysfunction, or Healthy/Normal baseline) from **clinical serum hormone panels** (`LH`, `FSH`, `Estradiol`, `Testosterone`, `AMH`, `TSH`, `Prolactin`) and **demographic features** (`Age`), using the same modular, leak-free engineering standards as `mcPHASES`.

---

## 2. Coding & Architecture Standards (Mirrors `project.md`)
* **Simplicity First:** Clean, readable Python functions without deep class hierarchies or unnecessary abstractions.
* **Strict File Separation:**
  * `methods.py`: All data loading, harmonization, feature engineering, LOPO CV, model training, metric calculation, and result-saving helpers.
  * `main.py`: Clean top-level orchestrator running Steps 0–4 sequentially.
* **Zero Data Leakage:** All imputation, scaling, and feature ratio statistics must be fit **strictly inside each LOPO training fold** before transforming the held-out participant.

```text
endocrine_diagnosis/
├── guidelines.md           # This pipeline specification
├── data/                   # Drop the downloaded Mendeley .xlsx file here
├── results/                # Saved metrics CSVs, confusion matrices, and plots
├── main.py                 # Entry point executing Steps 0–4 sequentially
└── methods.py              # Modular functions for loading, cleaning, LOPO, and models
```

---

## 3. Step-by-Step Pipeline

### Step 0: Download & Load the Mendeley `.xlsx` Dataset
* **Dataset Source:** Search Mendeley Data (`data.mendeley.com`) for *"Endocrine and Clinical Dataset of Women with Amenorrhea and Delayed Menstruation"* (CC-BY 4.0) and place the `.xlsx` file into `data/` (e.g., `data/endocrine_dataset.xlsx`).
* **Method (`load_endocrine_dataset` in `methods.py`):**
  * Read the `.xlsx` workbook via `openpyxl` / `pandas.read_excel()`, inspect sheet names, and standardize column names to `snake_case` (e.g., `participant_id`, `age`, `lh`, `fsh`, `estradiol`, `testosterone`, `amh`, `tsh`, `prolactin`, `diagnosis`).
  * Ensure one unique row per participant (`participant_id`); if duplicate records exist, retain the primary clinical baseline visit.

### Step 1: Data Cleaning, Harmonization & Domain Feature Engineering
* **Method (`clean_and_harmonize_data` in `methods.py`):**
  1. **Unit & Type Harmonization:** Strip string artifacts (e.g., `< 0.1`, `> 200`, commas as decimals) and coerce all serum markers and `age` to `float64`.
  2. **Quality Filtering (Aligned with `project.md` 20% Rule):** Drop participants missing $> 20\%$ of core serum panel features or missing a confirmed `diagnosis` target label. Log dropped rows transparently.
  3. **Target Harmonization:** Standardize diagnosis labels (clean whitespace/typos, consolidate rare classes $< 5$ samples into `Other` or evaluate both **Binary: Pathology vs. Normal** and **Multi-Class: PCOS vs. Ovarian Insufficiency vs. Other/Normal**).
  4. **Clinically Grounded Feature Engineering (Computed Causally / Row-Wise):**
     * `lh_fsh_ratio`: $\text{LH} / (\text{FSH} + \epsilon)$ — primary diagnostic marker for PCOS ($> 2.0$) vs. Ovarian Insufficiency (high FSH, lower ratio).
     * `estradiol_fsh_ratio`: $\text{Estradiol} / (\text{FSH} + \epsilon)$ — captures ovarian reserve / hypoestrogenic feedback.
     * `log_hormones`: $\log(1 + x)$ transforms for right-skewed serum concentrations (`AMH`, `LH`, `FSH`, `Prolactin`, `Estradiol`) to stabilize linear and kernel models.
     * `age_amh_interaction`: $\text{Age} \times \log(1 + \text{AMH})$ — accounts for normal age-related AMH decline.

### Step 2: Leakage-Free Leave-One-Participant-Out (LOPO) Validation
* **Method (`run_lopo_evaluation` in `methods.py`):**
  * Use `sklearn.model_selection.LeaveOneGroupOut()` grouped by `participant_id` ($N$ folds, where each participant is held out once as the test set).
  * **Inside each fold (fit on $N-1$ training participants only):**
    * Impute remaining `NaN` values (`SimpleImputer(strategy="median")` + binary missingness flags `is_missing_*` for linear/MLP models; native `NaN` handling for LightGBM).
    * Scale continuous features with `RobustScaler()` (resistant to extreme clinical hormone outliers).
    * Handle class imbalance via `class_weight="balanced"` (or `is_unbalance=True` in LightGBM).

### Step 3: Train & Compare 3 Complementary Models
Small-to-medium clinical tabular datasets ($N \approx 240$) require models with strong regularization and complementary inductive biases. Train and compare these three models in `methods.py`:

1. **Regularized Multinomial / Binary Logistic Regression (`train_logistic_model`):**
   * *Why:* Serves as a transparent, clinically interpretable baseline; directly models log-odds of diagnostic ratios (`LH:FSH`, `log_AMH`, `Age`) with $L_2$ regularization (`C=1.0`, `class_weight="balanced"`).
2. **LightGBM Classifier (`train_lightgbm_model`):**
   * *Why:* Captures non-linear clinical threshold rules (e.g., $\text{LH:FSH} > 2$ *and* elevated $\text{AMH}$ *and* $\text{Age} < 35$) while natively handling missing lab values (`NaN`) and tuning shallow trees (`max_depth=3`, `num_leaves=7`, `min_child_samples=10`) to prevent overfitting on ~240 patients.
3. **Calibrated Random Forest / Tabular MLP (`train_calibrated_rf_model`):**
   * *Why:* An ensemble of shallow, balanced decision trees (`RandomForestClassifier(n_estimators=300, max_depth=5, class_weight="balanced")`) wrapped in probability calibration (`CalibratedClassifierCV`) delivers low-variance probability estimates on small clinical cohorts without sensitivity to extreme hormone outliers.

### Step 4: Clinical Screening Metrics & Saving Results
Because missing a true endocrine pathology (false negative) carries a high clinical cost—and clinical datasets often have class imbalance—evaluate every model across all aggregated LOPO out-of-fold predictions using:

* **$F_2$ Score (Primary Metric, $\beta = 2$):** Weights recall (sensitivity) $2\times$ higher than precision to penalize missed diagnoses (`fbeta_score(..., beta=2, average="macro")` for multi-class, `average="binary"` for binary pathology screening).
* **Macro & Per-Class Recall (Sensitivity) and Precision:** Ensures rare conditions (like Premature Ovarian Insufficiency) are not masked by majority classes.
* **PR-AUC (Average Precision) & ROC-AUC (One-vs-Rest):** Evaluates threshold-independent ranking quality across imbalanced diagnostic classes.
* **Balanced Accuracy & Matthews Correlation Coefficient (MCC):** Robust summary metrics under unequal class sizes.
* **Brier Score Loss:** Measures probability calibration reliability (critical for clinical risk scoring).

**Method (`save_results` in `methods.py`):**
Save all artifacts automatically to `results/`:
1. `results/lopo_model_comparison.csv`: Summary table comparing Logistic Regression, LightGBM, and Calibrated Random Forest across $F_2$, PR-AUC, ROC-AUC, Balanced Accuracy, MCC, and Brier Score.
2. `results/per_class_metrics.csv`: Precision, Recall, $F_1$, and $F_2$ broken down by individual diagnosis.
3. `results/oof_predictions.csv`: Participant-level out-of-fold predicted probabilities and predicted labels for error analysis.
4. `results/confusion_matrices.png` & `results/feature_importance.png`: Side-by-side confusion matrices and top serum biomarker importances.

---

## 4. Cursor Execution Checklist
* [ ] Download the Mendeley `.xlsx` dataset into `data/` and inspect sheet/column names.
* [ ] Implement `load_endocrine_dataset` and `clean_and_harmonize_data` in `methods.py` (with unit cleaning, 20% missingness filtering, and `LH:FSH` / `log` ratio features).
* [ ] Implement `run_lopo_evaluation` in `methods.py` with leak-free fold preprocessing (`RobustScaler`, median imputation + missing flags).
* [ ] Implement the 3 models (Regularized Logistic Regression, shallow LightGBM, Calibrated Random Forest) in `methods.py`.
* [ ] Implement metric computation ($F_2$, PR-AUC, ROC-AUC, MCC, Brier Score) and `save_results` writing CSVs and plots to `results/`.
* [ ] Wire Steps 0–4 cleanly inside `main.py` and run end-to-end verification.