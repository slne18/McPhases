# TILES-2019: Separating Physiological Arousal from Burnout via Wearable & Cortisol Sensing

## 1. Project Overview & Scientific Hypothesis

This project uses the **TILES-2019 (Tracking Individual Performance with Sensors)** dataset (200+ hospital workers tracked over 10 weeks via Fitbit, salivary cortisol, psychological stress/burnout surveys, and shift-work schedules) to test a core multimodal hypothesis:

**Core Hypothesis:** Passive wearable signals alone (heart rate, HRV, steps, sleep) struggle to distinguish **benign/healthy physiological arousal** (high physical exertion, active hospital shifts, or natural circadian/hormonal shifts) from **maladaptive psychological stress, circadian disruption, and chronic burnout**. Adding **salivary cortisol dynamics** (specifically diurnal cortisol slope flattening and Cortisol Awakening Response) resolves this ambiguity and significantly reduces false alarms on active-but-healthy days.

## 2. Coding & Architecture Standards (Mirrors `project.md`)

* **Simplicity First:** Clean, well-documented Python functions without complex class hierarchies.
* **Strict File Separation:**
  * `methods.py`: All loading, daily/shift alignment, causal feature engineering, LOPO cross-validation, model training, evaluation metrics, and plotting helpers.
  * `main.py`: Clean sequential runner executing Steps 0–5 end-to-end.
* **Strict Causality:** Features on day $t$ must only use data up to day $t$ ($1 \dots t$). Never backfill missing cortisol samples or use full-study participant averages.

```
tiles_stress_burnout/
├── tiles_guidelines.md     # This pipeline specification
├── data/                   # TILES-2019 Fitbit, salivary cortisol, shift logs, and EMA surveys
├── results/                # Ablation tables, arousal-vs-stress confusion plots, and ROC/PR curves
├── main.py                 # Entry point executing Steps 0–5 sequentially
└── methods.py              # Modular functions for loading, alignment, LOPO, and models
```

## 3. Step-by-Step Pipeline

### Step 0: Access, Import & Align TILES-2019 Multimodal Streams

* **Dataset Access:** Download from OSF / USC (`tiles-data.isi.edu`, quick data-use agreement) into `data/`.
* **Method (`load_tiles_dataset` in `methods.py`):**
  1. **Fitbit Time-Series (`fitbit/`):** Aggregate intraday heart rate, step counts, sleep stages/efficiency, and overnight HRV (`rmssd`) into daily/shift-level summaries indexed by `(participant_id, study_day)`.
  2. **Salivary Cortisol (`biospecimens/`):** Load waking, +30 min post-waking, and evening salivary cortisol concentrations ($\text{nmol/L}$). Deduplicate any repeated samples on the same timestamp by taking the mean.
  3. **Shift Logs & Ecological Momentary Assessments (`surveys/`):** Merge daily work-shift indicators (day shift vs. night shift vs. off-duty) and validated stress/anxiety/burnout scores (e.g., STAI anxiety, PSS perceived stress, Maslach/burnout items).
  4. **Quality Filtering (Aligned with `project.md` 20% Rule):** Drop participant-weeks or participants with $> 20\%$ missing core Fitbit wear-time days or zero valid cortisol collection days.

### Step 1: Physiological Feature Engineering & Causal Baseline Normalization

* **Method (`engineer_causal_features` in `methods.py`):**
  1. **Causal Within-Subject Wearable Normalization:** Compute expanding-window z-scores ($1 \dots t$) for resting HR, overnight HRV (`rmssd`), sleep duration, and daily step/exertion load so models track deviations from each worker's personal baseline.
  2. **Diurnal Cortisol Biomarkers (The Endocrine Signal):**
     * **Diurnal Cortisol Slope ($\Delta_{\text{cort}}$):** $(\text{Cortisol}_{\text{evening}} - \text{Cortisol}_{\text{waking}}) / \Delta t_{\text{hours}}$ — healthy individuals show a steep negative slope; chronic stress and shift disruption flatten this slope toward zero or invert it.
     * **Cortisol Awakening Response ($\text{CAR}$):** $\text{Cortisol}_{+30\text{min}} - \text{Cortisol}_{\text{waking}}$ — blunted $\text{CAR}$ flags HPA-axis exhaustion and burnout.
     * **Evening Cortisol Elevation:** Ratio of evening cortisol to the worker's trailing baseline (flags failure to down-regulate after a shift).
  3. **Exertion-to-Autonomic Decoupling Feature:** Ratio of daytime step/activity load to overnight HRV recovery (captures high physical exertion vs. unrecovered autonomic strain).

### Step 2: Defining Ground-Truth States (Separating Arousal from Distress)

To explicitly test whether models confuse healthy physical exertion with psychological stress/burnout, construct two complementary evaluation targets from the surveys and activity logs:

1. **Primary Binary Target (`high_stress_burnout`):** Days/windows exceeding validated high-stress/burnout thresholds (e.g., top tertile / clinical cutoff on STAI/PSS burnout scales).
2. **4-State Diagnostic Quadrant (For Error Analysis):**
   * **State 0 — Calm / Recovered:** Low physical exertion + Low psychological stress.
   * **State 1 — Healthy Physiological Arousal (The Trap Class):** High physical exertion / active hospital shift + Low psychological stress (elevated HR/steps, normal cortisol slope). *Wearable-only models frequently misclassify this state as stress.*
   * **State 2 — Acute Psychological Stress:** Low-to-moderate exertion + High anxiety/stress (suppressed HRV + elevated evening cortisol).
   * **State 3 — Chronic Burnout / Circadian Disruption:** Night-shift misalignment or multi-day strain + flattened diurnal cortisol slope + suppressed overnight HRV.

### Step 3: Leakage-Free LOPO Validation & Multimodal Ablation

* **Method (`run_lopo_ablation` in `methods.py`):**
  * Use `LeaveOneGroupOut()` grouped by `participant_id` so every worker is evaluated strictly out-of-sample.
  * Run a head-to-head ablation comparing **Feature Set A (Passive Wearables + Shift Schedule Only)** against **Feature Set B (Passive Wearables + Salivary Cortisol Dynamics)** across three distinct model families:

1. **Temporal Convolutional / 1D-CNN or GRU Sequence Model (`train_temporal_gru`):**
   * *Why:* Processes rolling 7-day windows of wearable + cortisol trajectories to capture multi-day accumulation of sleep debt, night shifts, and progressive cortisol slope flattening.
2. **CatBoost Classifier (`train_catboost_model`):**
   * *Why:* Handles sparse salivary cortisol sampling days (`NaN` on non-collection days) natively alongside categorical shift types (`Day`, `Night`, `Off`) without requiring artificial imputation of hormone days.
3. **Bayesian / Hierarchical Ridge Classifier (`train_bayesian_ridge`):**
   * *Why:* Provides calibrated uncertainty estimates and directly quantifies the posterior weight shift when diurnal cortisol slope is added to resting HR and HRV.

### Step 4: Specialized Metrics (Measuring Arousal-vs.-Burnout Separation)

Standard accuracy hides whether a model panics every time a nurse walks 12,000 steps on a busy shift. Evaluate **Wearable-Only** vs. **Wearable + Cortisol** using:

* **False Positive Rate on Healthy Arousal Days ($\text{FPR}_{\text{arousal}}$ — Primary Diagnostic Metric):** Proportion of **State 1 (High Exertion, Low Stress)** days falsely flagged as burnout/stress. Quantifies the exact reduction in false alarms gained by adding cortisol.
* **$F_{1.5}$ / $F_2$ Score & PR-AUC:** Balances high sensitivity for true burnout/distress states against precision under imbalanced stress prevalence.
* **Matthews Correlation Coefficient (MCC):** Measures overall classification quality across imbalanced shift-work days.
* **Expected Calibration Error (ECE) & Brier Score:** Verifies whether predicted stress probabilities are well-calibrated before and after adding hormone signals.
* **Net Reclassification Improvement (NRI):** Directly measures the percentage of misclassified wearable-only days corrected once salivary cortisol features are introduced.

### Step 5: Visualization & Saved Outputs (`results/`)

* **Method (`save_tiles_results` in `methods.py`):**
  1. `results/ablation_comparison.csv`: Side-by-side table of **Wearable-Only** vs. **Wearable + Cortisol** across GRU, CatBoost, and Bayesian Ridge ($\text{FPR}_{\text{arousal}}$, $F_2$, PR-AUC, MCC, Brier, and NRI).
  2. `results/arousal_vs_burnout_confusion.png`: 4-quadrant confusion matrix showing how **State 1 (Healthy Arousal)** false positives drop when cortisol slope features are added.
  3. `results/circadian_cortisol_trajectory.png`: Multi-day timeline plot comparing a recovered worker vs. a burned-out night-shift worker (plotting overnight HRV, diurnal cortisol slope, and predicted risk score).

## 4. Cursor Execution Checklist

* [ ] Download TILES-2019 data files into `data/` and verify subject/timestamp join keys.
* [ ] Implement `load_tiles_dataset` and `engineer_causal_features` in `methods.py` (causal wearable z-scores + diurnal cortisol slope & CAR).
* [ ] Define the binary burnout target and 4-state arousal-vs.-distress evaluation labels in `methods.py`.
* [ ] Implement LOPO cross-validation and the 3 models (Rolling GRU, CatBoost, Bayesian Ridge) comparing Wearable-Only vs. Wearable + Cortisol.
* [ ] Compute $\text{FPR}_{\text{arousal}}$, $F_2$, PR-AUC, MCC, Brier Score, and NRI, saving all CSVs and plots to `results/`.
* [ ] Wire Steps 0–5 cleanly inside `main.py`.