"""Run the endocrine diagnosis pipeline through the saved leave-one-out scores."""

from pathlib import Path

import pandas as pd

from methods import (
    MODEL_FEATURES,
    clean_and_harmonize_data,
    fit_linear_preprocessor,
    iter_lopo_splits,
    load_endocrine_dataset,
    run_lopo_evaluation,
    save_results,
    score_oof_predictions,
    train_calibrated_rf_model,
    train_lightgbm_model,
    train_logistic_model,
    transform_linear_fold,
)


def main() -> None:
    """Load the workbook, harmonize the labels and ratios, and stop before cross-validation."""
    loaded = load_endocrine_dataset(Path(__file__).resolve().parent / "data")
    print(f"Step 0 rows: {len(loaded)}. Unique ids: {loaded['participant_id'].nunique()}.")
    frame = clean_and_harmonize_data(loaded)
    print(f"Step 1 rows: {len(frame)}.")
    print("Model labels:")
    print(frame["diagnosis_label"].value_counts(dropna=False).to_string())
    print("Engineered features with a value:")
    for column in (
        "lh_fsh_ratio",
        "estradiol_fsh_ratio",
        "log_amh",
        "log_lh",
        "log_fsh",
        "log_prolactin",
        "log_estradiol",
        "age_amh_interaction",
    ):
        print(f"  {column:<24} {int(frame[column].notna().sum())}")
    print("Model features:", ", ".join(MODEL_FEATURES))
    print("T3 and T4 stay out of the model.")
    _check_lopo(frame)
    _check_models(frame)
    predictions, importances = run_lopo_evaluation(frame)
    comparison, per_class = score_oof_predictions(predictions)
    save_results(Path(__file__).resolve().parent / "results", comparison, per_class, predictions, importances)
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("Saved results/lopo_model_comparison.csv, per_class_metrics.csv, oof_predictions.csv,")
    print("confusion_matrices.png, and feature_importance.png.")


def _check_lopo(frame: pd.DataFrame) -> None:
    """Confirm each person is a test fold once, and the training median ignores that person."""
    seen: list[str] = []
    for train, test in iter_lopo_splits(frame):
        held_out = test["participant_id"].tolist()
        if len(held_out) != 1 or held_out[0] in set(train["participant_id"]):
            raise RuntimeError(f"Fold for {held_out} is not one held-out participant.")
        seen.extend(held_out)
    if seen != sorted(frame["participant_id"].tolist(), key=seen.index):
        raise RuntimeError("Leave-one-participant-out did not cover each id once.")
    print(f"Leave-one-participant-out folds: {len(seen)}. Each test fold is one person.")
    held = frame.loc[frame["prolactin"].idxmax()]
    train = frame.loc[frame["participant_id"] != held["participant_id"]]
    test = frame.loc[frame["participant_id"] == held["participant_id"]]
    preprocessor = fit_linear_preprocessor(train)
    train_median = float(train["prolactin"].median())
    full_median = float(frame["prolactin"].median())
    if train_median == full_median:
        raise RuntimeError("Holding out the highest prolactin did not change the training median.")
    transformed = transform_linear_fold(test, preprocessor)
    if float(transformed["is_missing_log_lh"].iloc[0]) != 1.0:
        raise RuntimeError("A lab that was never measured was not flagged missing.")
    filled_lh = test["log_lh"].fillna(preprocessor["medians"]["log_lh"])
    if not pd.isna(test["log_lh"].iloc[0]) or float(filled_lh.iloc[0]) != float(preprocessor["medians"]["log_lh"]):
        raise RuntimeError("The held-out row was filled with something other than the training median.")
    print(
        f"Held out {held['participant_id']} prolactin {held['prolactin']:.1f}. "
        f"Training median {train_median:.2f}, median if that row were included {full_median:.2f}."
    )
    print(f"Linear features after scaling: {len(MODEL_FEATURES)} labs plus {transformed.shape[1] - len(MODEL_FEATURES)} missingness flags.")


def _check_models(frame: pd.DataFrame) -> None:
    """Fit each model on the held-out person with the highest prolactin."""
    checks = [
        frame.loc[frame["prolactin"].idxmax(), "participant_id"],
    ]
    trainers = (train_logistic_model, train_lightgbm_model, train_calibrated_rf_model)
    for participant_id in checks:
        train = frame.loc[frame["participant_id"] != participant_id]
        test = frame.loc[frame["participant_id"] == participant_id]
        print(f"Held out {participant_id}, true label {test['diagnosis_label'].iloc[0]}.")
        for trainer in trainers:
            prediction = trainer(train, test)
            top = prediction["probabilities"][prediction["predicted_label"]]
            note = ""
            if "calibrated" in prediction:
                note = " calibrated" if prediction["calibrated"] else " not calibrated (a training class has one row)"
            print(f"  {prediction['model']:<16} predicts {prediction['predicted_label']} ({top:.2f}){note}")


if __name__ == "__main__":
    main()
