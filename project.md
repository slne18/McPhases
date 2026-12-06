# mcPHASES pipeline

Passive wearable signals (nightly skin temperature, resting heart rate, HRV, sleep) are compared with the same signals plus urinary hormones (E3G, LH, PdG) for fertile-window detection.

`methods.py` holds every helper. `main.py` runs the steps in order.

## Steps

0. **Import** — `load_mcphases_dataset` builds one row per observed day, indexed by `(participant_id, cycle_id, cycle_day)`. Same-day urine tests keep the max LH and E3G and the mean PdG. Cycles with more than 20% missing core days are dropped. The fertile window is labeled from the LH surge and a PdG rise as days `O-5` through `O`. A cycle with neither is kept and marked not fertile.
1. **Normalize** — `normalize_per_participant` z-scores each wearable with an expanding window that ends on the current day.
2. **Split** — `get_lopo_splits` holds out one participant at a time. Hormone means and standard deviations are fit on the other participants, then applied to the held-out person. Missing-day flags are added per day and do not use that person's other rows.
3. **Model** — `train_logistic_baseline`, `train_lightgbm`, and `apply_causal_filter`, each on wearable z-scores alone and again with scaled hormones. Logistic regression forward-fills at most two past days. LightGBM keeps missing hormone tests as missing. The filter smooths the LightGBM probabilities from cycle day 1 through today and skips a day when every feature is missing.
4. **Evaluate** — `evaluate_asymmetric_metrics` scores each model with an F2 score, the share of fertile days missed at probability 0.5, a Brier score, and the median number of days between the first alert and the true window start.
5. **Dashboard** — `launch_cycle_dashboard` opens a Streamlit scrubber. Solid lines are measurements through the selected day. Dashed lines are the median for that cycle day among other participants. The fertile probability holds at today's causal-filter estimate and the band widens by the filter's process noise. The true window `[O-5, O]` appears only after the scrubber passes ovulation.

## Data

Place the original PhysioNet tables in `data/`:

- `hormones_and_selfreport.csv`
- `computed_temperature.csv` (or `wrist_temperature.csv`)
- `resting_heart_rate.csv`
- `heart_rate_variability_details.csv`
- `sleep.csv`

The dataset is restricted. Do not commit `data/`.

Step 3 writes `results/predictions.csv` (one probability per person, day, model, and feature set) and `results/separation.csv` (mean probability on fertile days versus other days). Step 4 writes `results/metrics.csv`. Step 5 writes `results/cycle_view.csv` and reads it together with `predictions.csv`.
