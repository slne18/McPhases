# mcPHASES: Multimodal Fertile-Window Prediction

## 1. Project Overview

This project investigates whether passive wearable signals alone (BBT, RHR, HRV, sleep) can reliably detect the fertile window, and quantifies the accuracy gain achieved by adding longitudinal urinary hormone biomarkers (**E3G**, **LH**, and **PdG**).

**Core Goal:** Demonstrate the technical advantage of direct, non-invasive hormone sensing over temperature/HRV-only wearables using a clean, leakage-free pipeline and an interactive cycle-forecasting UI.

## 2. Coding Guidelines for Cursor

* **Simplicity First:** Write straightforward, self-documenting Python code. Avoid unnecessary abstractions, deep class hierarchies, or complex design patterns.

* **Strict File Separation:** Keep all dataset importing, preprocessing, modeling, evaluation, and UI helper functions isolated in `methods.py`, and reserve `main.py` strictly for orchestrating Steps 0–5 sequentially.

* **Type Hints & Docstrings:** Use clear function signatures and brief 1-line docstrings so each method's inputs and outputs are immediately obvious.

* **Strict Causality:** Never let features or scalers at day $t$ peek at future observations ($t+1 \dots N$). Never use linear interpolation or full-cycle mean imputation.

## 3. Recommended File Structure

Keep the codebase minimal—only separate helper methods from the main runner:

```
mcphases/
├── project.md              # Project blueprint and step-by-step workflow
├── generate_mock_data.py   # Temporary generator for mock mcPHASES CSVs in data/
├── data/                   # Holds mcPHASES CSVs (mock now, PhysioNet files later)
├── main.py                 # Clean entry point executing Steps 0–5 sequentially
└── methods.py              # All helper functions (import, preprocessing, models, metrics, UI)

```

## 4. Physiological, Data-Cleaning & Ground-Truth Definitions

* **Daily Granularity & Deduplication (1 Row per `(id, day_in_study)`):**
  * **Wearables:** Fitbit metrics (`resting_heart_rate`, `nightly_temperature`, `hrv`) represent daily/overnight summaries. Remove exact duplicate rows (`drop_duplicates(subset=['id', 'day_in_study'])`), keeping the primary/main sleep summary.
  * **Hormones (`e3g`, `lh`, `pdg`):** Participants occasionally re-test on peak days. Aggregate duplicate same-day readings using `.max()` for `lh` and `e3g` (to avoid diluting an acute surge with dilute afternoon urine) and `.mean()` for `pdg`.

* **Quality Filtering & Causal `NaN` Handling:**
  * **Cycle-Level Quality Filter:** Filter at the **cycle level** rather than discarding entire participants. Drop individual cycles with **$> 20\%$ missing days** in core wearable/hormone signals (or missing mid-cycle hormone readings needed to anchor ovulation). Only drop a participant if zero valid cycles remain.
  * **No Future-Leaking Imputation:** Never backfill or linearly interpolate missing days (`NaN`). Handle remaining `NaN`s causally per model:
    * *Logistic Regression:* Forward-fill (`ffill(limit=2)`) using past days only, paired with binary missingness indicators (`is_missing_*`).
    * *LightGBM:* Pass `NaN`s natively so tree splits handle missingness directly.
    * *Causal State-Space Filter:* Skip the observation update on missing days and propagate only the forward time-update step.

* **Biochemical Ovulation ($O$) & Ground Truth (Offline Labels Only):**
  1. **LH Surge:** Identify the mid-cycle LH peak ($\ge 15\text{–}20\text{ mIU/mL}$ or $>2.5\times$ follicular baseline); ovulation $O$ occurs ~24 hours later ($\text{Day}_{\text{LH\_peak}} + 1$).
  2. **PdG Confirmation:** Verify sustained post-ovulatory $\text{PdG} \ge 5\text{ }\mu\text{g/mL}$ for 2–3 consecutive days; cycles lacking an LH surge + PdG rise are flagged as anovulatory (`fertile = 0` throughout).
  3. **6-Day Fertile Window:** Defined retroactively as $[O - 5, O]$ (`1` = fertile, `0` = non-fertile).

## 5. Step-by-Step Pipeline

### Step 0: Import, Deduplicate & Filter the mcPHASES Dataset

* **Method (`load_mcphases_dataset`):** Load `hormones_and_selfreport.csv`, `resting_heart_rate.csv`, and `computed_temperature.csv` (plus sleep/HRV if present) from `data/` into a unified DataFrame indexed by `(participant_id, cycle_id, cycle_day)`.

* **Cleaning & Ground Truth:** Deduplicate same-day tests (`max` for `lh`/`e3g`, `mean` for `pdg`; main sleep summary for wearables), drop cycles exceeding the $20\%$ `NaN` threshold, preserve remaining `NaN`s, and compute offline ground-truth fertile window labels $[O - 5, O]$.

### Step 1: Causal Within-Subject Normalization

* **Method (`normalize_per_participant`):** Normalize wearable baselines per participant using **expanding causal windows** (observations $1 \dots t$ only) so models learn cyclical shifts without future leakage or inter-individual baseline bias.

* **Hormone Roles:**
  * `E3G`: Early rise opens the fertile window ($O-5$ to $O-1$).
  * `LH`: Acute surge marks peak fertility ($O-1$).
  * `PdG`: Post-ovulatory rise ($O+1$ onward) confirms ovulation and closes the fertile window.

### Step 2: Leakage-Free Validation Split

* **Method (`get_lopo_splits`):** Implement **Leave-One-Participant-Out (LOPO)** cross-validation. Ensure any global scaling or missingness-indicator parameters are fit strictly on training participants before transforming the held-out test participant.

### Step 3: Model Progression (Causal & Multimodal)

Train and compare two feature sets (**Wearable-Only** vs. **Wearable + Hormones**) across three progressive models in `methods.py`:

1. **Regularized Logistic Regression (`train_logistic_baseline`):** Interpretable linear baseline using causal `ffill(limit=2)` and binary missingness flags.
2. **LightGBM (`train_lightgbm`):** Captures non-linear interactions between wearable signals and hormone trajectories while natively handling missing morning hormone tests (`NaN`).
3. **Causal State-Space Filter (`apply_causal_filter`):** Smooths daily predicted probabilities sequentially from Day $1 \to t$ using only past and current observations ($x_{1:t}$), skipping observation updates on `NaN` days and widening uncertainty bands smoothly.

### Step 4: Asymmetric Safety-Driven Evaluation

* **Method (`evaluate_asymmetric_metrics`):** Evaluate predictions using sensitivity-weighted metrics ($F_\beta$ score with $\beta = 2$, false-negative rate inside $[O-5, O]$, Brier calibration score, and fertile-window onset lead time in days) to reflect the high real-world cost of missing a fertile day.

### Step 5: Interactive Cycle Visualization UI

* **Method (`launch_cycle_dashboard`):** Build a clean interactive Streamlit dashboard with a **Participant/Cycle Selector** and a **Current Cycle Day Scrubber ($t$):**
  * **Observed Window (Days $1 \dots t$):** Plot solid lines for observed hormones (`E3G`, `LH`, `PdG`), normalized wearable signals, and real-time causal fertile-window probability.
  * **Forecasted Window (Days $t+1 \dots N$):** Plot dashed lines showing expected hormone trajectories and projected fertile days based on the causal state-space model.
  * **Post-Fertile Window Mode (when $t$ is past ovulation / PdG confirmation):** Display solid observed curves up to day $t$, overlay both the **Predicted Fertile Window** (Wearable-Only vs. Multimodal) and the **Actual Ground-Truth Fertile Window** $[O-5, O]$, and show remaining cycle days in dashed lines.

## 6. Execution Checklist

* [ ] Run `generate_mock_data.py` to populate `data/` with realistic mcPHASES-schema CSVs (or drop real PhysioNet CSVs into `data/`).
* [ ] Implement `load_mcphases_dataset` in `methods.py` with same-day deduplication, cycle-level 20% `NaN` filtering, and biochemical ground-truth labeling.
* [ ] Implement causal per-participant normalization in `methods.py`.
* [ ] Implement LOPO cross-validation generator in `methods.py`.
* [ ] Implement Logistic Regression, LightGBM, and Causal State-Space Filter in `methods.py` with causal `NaN` handling.
* [ ] Implement asymmetric safety metrics and Wearable-Only vs. Multimodal comparison table in `methods.py`.
* [ ] Build the Day-Scrubber UI supporting pre-fertile and post-fertile window states.
* [ ] Wire Steps 0–5 cleanly inside `main.py`.