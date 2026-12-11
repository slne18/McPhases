"""Run the mcPHASES pipeline, one step at a time."""

from pathlib import Path

from methods import (
    compare_model_predictions,
    evaluate_asymmetric_metrics,
    get_past_cycle_splits,
    load_mcphases_dataset,
    normalize_per_participant,
    launch_cycle_dashboard,
    save_cycle_view,
    save_model_results,
)


def main() -> None:
    """Execute Steps 0–5. The dashboard reads saved files and does not retrain."""
    data_dir = Path(__file__).resolve().parent / "data"
    dataset = load_mcphases_dataset(data_dir)
    report = dataset.attrs["schema_report"]

    print("Step 0 — dataset imported and labeled")
    print(f"Rows: {report['n_rows']}")
    print(f"Participants: {report['n_participants']}")
    print(
        f"Cycles kept: {report['n_cycles']} "
        f"({report['n_ovulatory']} ovulatory, {report['n_anovulatory']} anovulatory)"
    )
    print(f"Cycles dropped for missing data: {report['n_dropped_cycles']}")
    print(f"Index: {list(dataset.index.names)}")
    print("Missing fraction by column:")
    for column, rate in report["missing_rate"].items():
        print(f"  {column}: {rate:.1%}")

    normalized = normalize_per_participant(dataset)
    flat = normalized.reset_index()
    ovulatory = flat.dropna(subset=["ovulation_day"])
    before = ovulatory[ovulatory["cycle_day"] < ovulatory["ovulation_day"] - 5]
    after = ovulatory[
        (ovulatory["cycle_day"] >= ovulatory["ovulation_day"] + 1)
        & (ovulatory["cycle_day"] <= ovulatory["ovulation_day"] + 3)
    ]
    print("Step 1 — wearable z-scores use only days up through today")
    print(f"Mean skin_temp_z before the fertile window: {before['skin_temp_z'].mean():.2f}")
    print(f"Mean skin_temp_z on the three days after ovulation: {after['skin_temp_z'].mean():.2f}")

    folds = list(get_past_cycle_splits(normalized))
    with_past = 0
    for train, test in folds:
        person = test.attrs["held_out"]
        if person in set(train.index.get_level_values("participant_id")):
            with_past += 1
    train, test = folds[0]
    held_out = test.attrs["held_out"]
    scaler_mean = train.attrs["hormone_scaler"]["e3g"]["mean"]
    print("Step 2 — one cycle held out; earlier cycles of that woman stay in training")
    print(f"Folds: {len(folds)}. Folds with her own earlier cycle in training: {with_past}.")
    print(f"First held-out participant: {held_out}, cycle {test.attrs['held_out_cycle']}")
    print(f"Training rows: {len(train)}")
    print(f"Test rows: {len(test)}")
    print(f"E3G training mean used to scale that fold: {scaler_mean:.2f}")
    print(f"E3G mean of the held-out cycle, not used in the scaler: {test['e3g'].mean():.2f}")
    predictions = compare_model_predictions(normalized)
    print("Step 3 — mean predicted probability on fertile days and on other days")
    print(f"{'model':<16} {'features':<12} {'fertile':>8} {'other':>8}")
    grouped = predictions.groupby(["model", "feature_set"], sort=False)
    for (model, feature_set), group in grouped:
        fertile = group.loc[group["fertile_window"] == 1, "probability"].mean()
        other = group.loc[group["fertile_window"] == 0, "probability"].mean()
        print(f"{model:<16} {feature_set:<12} {fertile:8.3f} {other:8.3f}")
    metrics = evaluate_asymmetric_metrics(predictions)
    print("Step 4 — F2 and Brier are the unweighted mean across women. Miss rate, lead, and no-alert stay pooled.")
    print(f"{'model':<16} {'features':<12} {'F2':>6} {'miss':>6} {'Brier':>7} {'lead':>6} {'no alert':>8}")
    for row in metrics.itertuples(index=False):
        print(
            f"{row.model:<16} {row.feature_set:<12} {row.f2:6.3f} {row.false_negative_rate:6.3f} "
            f"{row.brier:7.3f} {row.median_onset_lead_days:6.1f} {row.cycles_without_alert:8.0f}"
        )
    results_dir = Path(__file__).resolve().parent / "results"
    prediction_path, summary_path, metrics_path = save_model_results(predictions, results_dir, metrics)
    view_path = save_cycle_view(normalized, results_dir)
    print(f"Saved day-level probabilities to {prediction_path}")
    print(f"Saved the summary table to {summary_path}")
    print(f"Saved the safety metrics to {metrics_path}")
    print(f"Saved the plotted cycle days to {view_path}")
    print("Step 5 — cycle-day dashboard")
    print("The page reads these files. Moving the scrubber does not retrain the models.")
    print("Leave this process running and open http://localhost:8501")
    launch_cycle_dashboard(results_dir)


if __name__ == "__main__":
    main()
