# mcPHASES

Compares wearable signals with the same signals plus urinary E3G, LH, and PdG for fertile-window detection.

Wearables are nightly skin temperature, resting heart rate, HRV, and sleep. Each day is scored with only the information available through that day. Models are logistic regression, LightGBM, and a causal filter, trained leave-one-participant-out on wearables alone and again with hormones.

## Run

```bash
pip install -r requirements.txt
python generate_mock_data.py   # or place PhysioNet CSVs in data/
python main.py
```

`main.py` trains the models, writes `results/`, and opens the dashboard at http://localhost:8501. Moving the scrubber reads those files and does not retrain. To reopen the page later:

```bash
python -m streamlit run dashboard.py
```

## Dashboard

The page asks whether the selected day is a fertile day. The whole cycle stays on the chart, and a cursor marks that day. Each day's score uses only measurements collected through that day. A score of 0.5 or higher counts as fertile. Wearables only, the true window, and wearables plus hormones are drawn on separate rows.

## Data

`data/` is gitignored. The real PhysioNet tables are restricted. Expected files:

- `hormones_and_selfreport.csv`
- `computed_temperature.csv`
- `resting_heart_rate.csv`
- `heart_rate_variability_details.csv`
- `sleep.csv`
