"""Import, label, and normalize the mcPHASES dataset."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

# Mira labels the fertile window as its own phase. Published tables use
# "Fertility"; the paper also describes that same phase as "ovulation".
PHASE_ALIASES = {
    "menstrual": "menstrual",
    "menstruation": "menstrual",
    "follicular": "follicular",
    "late-follicular": "follicular",
    "late follicular": "follicular",
    "fertility": "fertile",
    "fertile": "fertile",
    "ovulation": "fertile",
    "luteal": "luteal",
}
CANONICAL_PHASES = ("menstrual", "follicular", "fertile", "luteal")

# Interval 2 resumes near study day 905, so a gap this large is a new recording,
# not a skipped day inside one cycle.
CYCLE_GAP_DAYS = 700

INDEX_NAMES = ["participant_id", "cycle_id", "cycle_day"]
# A cycle is dropped when any of these columns is missing on more than this
# fraction of its days. Ground truth is labeled only after that filter.
MISSING_DAY_LIMIT = 0.20
LH_SURGE_FLOOR = 15.0
LH_SURGE_ABSOLUTE = 20.0
LH_BASELINE_MULTIPLE = 2.5
PDG_CONFIRM_LEVEL = 5.0
PDG_CONFIRM_DAYS = 2
DECISION_THRESHOLD = 0.5
F_BETA = 2.0
FILTER_PROCESS_NOISE = 0.04
FILTER_OBSERVATION_NOISE = 0.10
CYCLE_VIEW_COLUMNS = [
    "participant_id",
    "cycle_id",
    "cycle_day",
    "e3g",
    "lh",
    "pdg",
    "skin_temp_z",
    "rhr_z",
    "hrv_z",
    "ovulation_day",
    "fertile_window",
    "age",
]
CORE_COLUMNS = ["skin_temp", "rhr", "hrv", "e3g", "lh", "pdg"]
HORMONE_COLUMNS = ["e3g", "lh", "pdg"]
WEARABLE_COLUMNS = [
    "skin_temp",
    "rhr",
    "hrv",
    "sleep_deep_min",
    "sleep_light_min",
    "sleep_rem_min",
    "sleep_wake_min",
]
SIGNAL_COLUMNS = [
    "skin_temp",
    "rhr",
    "hrv",
    "sleep_deep_min",
    "sleep_light_min",
    "sleep_rem_min",
    "sleep_wake_min",
    "e3g",
    "lh",
    "pdg",
    "phase",
    "fertile_window",
]


def load_mcphases_dataset(data_dir: str | Path) -> pd.DataFrame:
    """Load mcPHASES into a frame indexed by participant, cycle, and cycle day."""
    root = Path(data_dir)
    hormones = _read_table(root, "hormones_and_selfreport")
    temperature = _read_temperature(root)
    resting_hr = _read_table(root, "resting_heart_rate")
    hrv = _read_table(root, "heart_rate_variability_details")
    sleep = _read_table(root, "sleep")

    daily = _prepare_hormones(hormones)
    daily = daily.merge(_daily_skin_temp(temperature), on=["participant_id", "day_in_study"], how="left")
    daily = daily.merge(_daily_rhr(resting_hr), on=["participant_id", "day_in_study"], how="left")
    daily = daily.merge(_daily_hrv(hrv), on=["participant_id", "day_in_study"], how="left")
    daily = daily.merge(_daily_sleep(sleep), on=["participant_id", "day_in_study"], how="left")
    daily = daily.merge(_participant_ages(hormones, root), on="participant_id", how="left")
    if daily["age"].isna().any():
        raise RuntimeError("A participant in the daily table has no age in demographic.csv.")

    cycled = _assign_cycles(daily)
    n_assigned = int(cycled.groupby(["participant_id", "cycle_id"]).ngroups)
    cycled = _drop_low_quality_cycles(cycled)
    cycled = _label_fertile_windows(cycled)
    frame = cycled.set_index(INDEX_NAMES).sort_index()
    frame.attrs["schema_report"] = _validate_schema(frame)
    frame.attrs["schema_report"]["n_dropped_cycles"] = n_assigned - frame.attrs["schema_report"]["n_cycles"]
    frame.attrs["schema_report"]["sleep_columns"] = list(sleep.columns)
    return frame


def normalize_per_participant(frame: pd.DataFrame) -> pd.DataFrame:
    """Z-score each wearable using only that participant's days up through today."""
    ordered = frame.reset_index().sort_values(["participant_id", "day_in_study"])
    for column in WEARABLE_COLUMNS:
        if column not in ordered.columns:
            continue
        ordered[f"{column}_z"] = ordered.groupby("participant_id", sort=False)[column].transform(_expanding_z)
    return ordered.set_index(INDEX_NAMES).sort_index()


def add_hormone_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Mean of each hormone on this person's earlier days. Today is not included."""
    ordered = frame.reset_index().sort_values(["participant_id", "day_in_study", "cycle_day"])
    for column in HORMONE_COLUMNS:
        ordered[f"{column}_history"] = ordered.groupby("participant_id", sort=False)[column].transform(_past_mean)
    return ordered.set_index(INDEX_NAMES).sort_index()


def get_past_cycle_splits(frame: pd.DataFrame) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Score one cycle at a time. Training keeps the other women and this woman's earlier cycles."""
    if not any(column.endswith("_history") for column in frame.columns):
        frame = add_hormone_history(frame)
    flat = frame.reset_index()
    cycle_start = flat.groupby(["participant_id", "cycle_id"], sort=False)["day_in_study"].min()
    for (participant_id, cycle_id), start in cycle_start.items():
        same_person = flat["participant_id"] == participant_id
        this_cycle = same_person & (flat["cycle_id"] == cycle_id)
        earlier_cycle = same_person & (flat["day_in_study"] < start)
        if bool(this_cycle.any() and earlier_cycle.any() and (flat.loc[this_cycle, "day_in_study"] < start).any()):
            raise RuntimeError(f"Cycle {participant_id}/{cycle_id} overlaps an earlier cycle.")
        train = flat.loc[~same_person | earlier_cycle].set_index(INDEX_NAMES).sort_index()
        test = flat.loc[this_cycle].set_index(INDEX_NAMES).sort_index()
        if train.empty or test.empty:
            raise RuntimeError(f"Cycle {participant_id}/{cycle_id} has no train or test rows.")
        scaler = _fit_hormone_scaler(train)
        train = _apply_hormone_scaler(train, scaler)
        test = _apply_hormone_scaler(test, scaler)
        age_scaler = _fit_age_scaler(train)
        train = _apply_age_scaler(train, age_scaler)
        test = _apply_age_scaler(test, age_scaler)
        train = _add_missingness_indicators(train)
        test = _add_missingness_indicators(test)
        train.attrs["held_out"] = participant_id
        test.attrs["held_out"] = participant_id
        train.attrs["held_out_cycle"] = cycle_id
        test.attrs["held_out_cycle"] = cycle_id
        train.attrs["hormone_scaler"] = scaler
        test.attrs["hormone_scaler"] = scaler
        yield train, test


def train_logistic_baseline(train: pd.DataFrame, test: pd.DataFrame, feature_set: str) -> pd.Series:
    """Fit an L2 logistic regression after a two-day forward fill. Return test probabilities."""
    from sklearn.linear_model import LogisticRegression

    features, indicators = _logistic_columns(feature_set)
    train_x = _forward_filled(train, features)
    test_x = _forward_filled(test, features)
    columns = [*features, *indicators]
    model = LogisticRegression(C=1.0, max_iter=1000)
    model.fit(train_x[columns], train["fertile_window"].astype(int))
    probabilities = model.predict_proba(test_x[columns])[:, 1]
    return pd.Series(probabilities, index=test.index, name="probability")


def train_lightgbm(train: pd.DataFrame, test: pd.DataFrame, feature_set: str) -> pd.Series:
    """Fit LightGBM with missing values left as NaN. Return test probabilities."""
    from lightgbm import LGBMClassifier

    features = [
        column
        for column in _model_features(feature_set)
        if column in train.columns and train[column].notna().any()
    ]
    model = LGBMClassifier(
        n_estimators=80,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=15,
        reg_lambda=1.0,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=7,
        verbosity=-1,
        n_jobs=1,
    )
    model.fit(train[features], train["fertile_window"].astype(int))
    probabilities = model.predict_proba(test[features])[:, 1]
    return pd.Series(probabilities, index=test.index, name="probability")


def apply_causal_filter(
    probabilities: pd.Series,
    observed: pd.Series,
    base_rate: float,
    process_noise: float = FILTER_PROCESS_NOISE,
    observation_noise: float = FILTER_OBSERVATION_NOISE,
) -> pd.DataFrame:
    """Walk each cycle from day 1 to today, updating only on days that were observed."""
    aligned = pd.DataFrame(
        {
            "probability": probabilities,
            "observed": observed.reindex(probabilities.index).fillna(False).astype(bool),
        }
    )
    aligned = aligned.reset_index().sort_values(["participant_id", "cycle_id", "cycle_day"])
    smoothed: list[float] = []
    variances: list[float] = []
    for _, cycle in aligned.groupby(["participant_id", "cycle_id"], sort=False):
        state = float(base_rate)
        variance = float(observation_noise)
        for probability, is_observed in zip(cycle["probability"], cycle["observed"]):
            variance += process_noise
            if bool(is_observed) and pd.notna(probability):
                gain = variance / (variance + observation_noise)
                state = float(np.clip(state + gain * (float(probability) - state), 0.0, 1.0))
                variance = (1.0 - gain) * variance
            smoothed.append(state)
            variances.append(variance)
    aligned["probability"] = smoothed
    aligned["probability_std"] = np.sqrt(variances)
    return aligned.set_index(INDEX_NAMES)[["probability", "probability_std"]].loc[probabilities.index]


def compare_model_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    """Train each model on the other women plus this woman's finished cycles, then score the next cycle."""
    pieces: list[pd.DataFrame] = []
    for train, test in get_past_cycle_splits(frame):
        base_rate = float(train["fertile_window"].mean())
        for feature_set in ("wearable", "multimodal"):
            logistic = train_logistic_baseline(train, test, feature_set)
            boosted = train_lightgbm(train, test, feature_set)
            filtered = apply_causal_filter(boosted, _day_is_observed(test, feature_set), base_rate)
            pieces.append(_prediction_frame(test, "logistic", feature_set, logistic))
            pieces.append(_prediction_frame(test, "lightgbm", feature_set, boosted))
            pieces.append(
                _prediction_frame(test, "causal_filter", feature_set, filtered["probability"], filtered["probability_std"])
            )
    return pd.concat(pieces, ignore_index=True)


def evaluate_asymmetric_metrics(
    predictions: pd.DataFrame,
    threshold: float = DECISION_THRESHOLD,
) -> pd.DataFrame:
    """Macro F2 and Brier across women. A day is called fertile at probability 0.5."""
    rows = [
        _score_predictions(group, model, feature_set, threshold)
        for (model, feature_set), group in predictions.groupby(["model", "feature_set"], sort=False)
    ]
    return pd.DataFrame(rows)


def save_model_results(
    predictions: pd.DataFrame,
    results_dir: str | Path,
    metrics: pd.DataFrame | None = None,
) -> tuple[Path, Path, Path | None]:
    """Write day-level probabilities, the separation summary, and Step 4 metrics when provided."""
    directory = Path(results_dir)
    directory.mkdir(parents=True, exist_ok=True)
    prediction_path = directory / "predictions.csv"
    summary_path = directory / "separation.csv"
    predictions.to_csv(prediction_path, index=False)
    rows = []
    grouped = predictions.groupby(["model", "feature_set"], sort=False)
    for (model, feature_set), group in grouped:
        fertile = group.loc[group["fertile_window"] == 1, "probability"]
        other = group.loc[group["fertile_window"] == 0, "probability"]
        rows.append(
            {
                "model": model,
                "feature_set": feature_set,
                "mean_probability_fertile": float(fertile.mean()),
                "mean_probability_other": float(other.mean()),
                "n_fertile_days": int(fertile.shape[0]),
                "n_other_days": int(other.shape[0]),
            }
        )
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    metrics_path = None
    if metrics is not None:
        metrics_path = directory / "metrics.csv"
        metrics.to_csv(metrics_path, index=False)
    per_woman_metrics(predictions, DECISION_THRESHOLD).to_csv(directory / "per_woman_metrics.csv", index=False)
    return prediction_path, summary_path, metrics_path


def save_cycle_view(frame: pd.DataFrame, results_dir: str | Path) -> Path:
    """Write the hormone, wearable, and label columns the dashboard plots."""
    directory = Path(results_dir)
    directory.mkdir(parents=True, exist_ok=True)
    view = frame.reset_index()
    for column in CYCLE_VIEW_COLUMNS:
        if column not in view.columns:
            view[column] = np.nan
    path = directory / "cycle_view.csv"
    view[CYCLE_VIEW_COLUMNS].to_csv(path, index=False)
    return path


def launch_cycle_dashboard(results_dir: str | Path | None = None) -> None:
    """Open the cycle-day scrubber. Widget changes read saved files and do not retrain."""
    from ui_methods import launch_cycle_dashboard as open_dashboard

    open_dashboard(results_dir, start_server=True)


def _participant_ages(hormones: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Age in the participant's first study year, from demographic.csv."""
    demographic = _read_table(data_dir, "demographic")
    ages = demographic[["participant_id", "year_of_birth"]].drop_duplicates("participant_id").copy()
    ages["year_of_birth"] = pd.to_numeric(ages["year_of_birth"], errors="coerce")
    if "study_interval" in hormones.columns:
        study_year = hormones.groupby("participant_id")["study_interval"].min().rename("study_year")
        ages = ages.merge(study_year, on="participant_id", how="left")
    else:
        ages["study_year"] = 2022
    ages["age"] = ages["study_year"].fillna(2022) - ages["year_of_birth"]
    return ages[["participant_id", "age"]]


def _fit_age_scaler(train: pd.DataFrame) -> dict[str, float]:
    """Mean and spread of age, using one value per training participant."""
    ages = train.reset_index().drop_duplicates("participant_id")["age"].astype(float)
    spread = float(ages.std(ddof=0))
    return {"mean": float(ages.mean()), "std": spread if spread > 1e-6 else 1.0}


def _apply_age_scaler(frame: pd.DataFrame, scaler: dict[str, float]) -> pd.DataFrame:
    """Scale age with the training participants. The same age is used on every day."""
    scaled = frame.copy()
    scaled["age_scaled"] = (scaled["age"].astype(float) - scaler["mean"]) / scaler["std"]
    return scaled


def _fit_hormone_scaler(train: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Mean and standard deviation of each hormone, using training rows only."""
    scaler: dict[str, dict[str, float]] = {}
    for column in HORMONE_COLUMNS:
        values = pd.to_numeric(train[column], errors="coerce")
        scaler[column] = {"mean": float(values.mean()), "std": float(values.std(ddof=0))}
    return scaler


def _apply_hormone_scaler(frame: pd.DataFrame, scaler: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Scale hormones, and the past-cycle mean, with the training mean and spread. Missing values stay missing."""
    scaled = frame.copy()
    for column, params in scaler.items():
        std = params["std"]
        values = pd.to_numeric(scaled[column], errors="coerce")
        if std == 0 or pd.isna(std):
            scaled[f"{column}_scaled"] = np.nan
        else:
            scaled[f"{column}_scaled"] = (values - params["mean"]) / std
        history = f"{column}_history"
        if history not in scaled.columns:
            continue
        past = pd.to_numeric(scaled[history], errors="coerce")
        if std == 0 or pd.isna(std):
            scaled[f"{column}_history_scaled"] = np.nan
        else:
            scaled[f"{column}_history_scaled"] = (past - params["mean"]) / std
    return scaled


def _add_missingness_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    """Add a 1/0 flag for each hormone and wearable z-score that is missing today."""
    flagged = frame.copy()
    candidates = [*HORMONE_COLUMNS, "rhr", *[f"{name}_z" for name in WEARABLE_COLUMNS]]
    candidates.extend(f"{column}_history" for column in HORMONE_COLUMNS)
    columns = [column for column in candidates if column in flagged.columns]
    for column in columns:
        flagged[f"is_missing_{column}"] = flagged[column].isna().astype(int)
    return flagged


def _model_features(feature_set: str) -> list[str]:
    """Wearable z-scores and age, plus scaled hormones when the feature set is multimodal."""
    wearable = [f"{column}_z" for column in WEARABLE_COLUMNS] + ["age_scaled"]
    if feature_set == "wearable":
        return wearable
    if feature_set == "multimodal":
        history = [f"{column}_history_scaled" for column in HORMONE_COLUMNS]
        return [*wearable, *[f"{column}_scaled" for column in HORMONE_COLUMNS], *history]
    raise ValueError(f"Unknown feature set {feature_set!r}.")


def _logistic_columns(feature_set: str) -> tuple[list[str], list[str]]:
    """Value columns and the missingness flags that were computed before any fill."""
    features = _model_features(feature_set)
    indicators = []
    for feature in features:
        if feature == "age_scaled":
            continue
        source = feature.removesuffix("_scaled")
        indicators.append(f"is_missing_{source}")
    return features, indicators


def _forward_filled(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Copy the last observed value at most two days forward, then use 0 for anything still missing."""
    ordered = frame.reset_index().sort_values(["participant_id", "day_in_study"])
    ordered[features] = ordered.groupby("participant_id", sort=False)[features].ffill(limit=2)
    ordered[features] = ordered[features].fillna(0.0)
    return ordered.set_index(INDEX_NAMES).loc[frame.index]


def _day_is_observed(frame: pd.DataFrame, feature_set: str) -> pd.Series:
    """True when at least one wearable or hormone in the set was measured today, before any fill."""
    columns = [
        column
        for column in _model_features(feature_set)
        if column != "age_scaled" and "_history" not in column and column in frame.columns
    ]
    return frame[columns].notna().any(axis=1)


def _prediction_frame(
    test: pd.DataFrame,
    model: str,
    feature_set: str,
    probability: pd.Series,
    probability_std: pd.Series | None = None,
) -> pd.DataFrame:
    """Stack one model's test-day probabilities under the original cycle index."""
    piece = test[["fertile_window", "ovulation_day"]].reset_index()
    piece["model"] = model
    piece["feature_set"] = feature_set
    piece["probability"] = probability.to_numpy()
    piece["probability_std"] = np.nan if probability_std is None else probability_std.to_numpy()
    return piece


def _binary_counts(label: pd.Series, called: pd.Series) -> tuple[int, int, int]:
    """True positives, false positives, and false negatives for one set of days."""
    true_positive = int((called & label.eq(1)).sum())
    false_positive = int((called & label.eq(0)).sum())
    false_negative = int((~called & label.eq(1)).sum())
    return true_positive, false_positive, false_negative


def _f2_from_counts(true_positive: int, false_positive: int, false_negative: int) -> float:
    """F2 from counts. Misses weigh more than extra alerts. No positives and no fertile days scores 0."""
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    beta_squared = F_BETA ** 2
    denominator = beta_squared * precision + recall
    if denominator == 0:
        return 0.0
    return (1 + beta_squared) * precision * recall / denominator


def _woman_scores(group: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """F2 and Brier for each woman, using only her held-out days."""
    rows: list[dict[str, object]] = []
    for participant_id, woman in group.groupby("participant_id", sort=False):
        label = woman["fertile_window"].astype(int)
        called = woman["probability"] >= threshold
        true_positive, false_positive, false_negative = _binary_counts(label, called)
        rows.append(
            {
                "participant_id": participant_id,
                "n_days": int(len(woman)),
                "n_fertile_days": int(label.sum()),
                "f2": _f2_from_counts(true_positive, false_positive, false_negative),
                "brier": float(((woman["probability"] - label) ** 2).mean()),
            }
        )
    return pd.DataFrame(rows)


def per_woman_metrics(
    predictions: pd.DataFrame,
    threshold: float = DECISION_THRESHOLD,
) -> pd.DataFrame:
    """One F2 and one Brier per held-out woman, for each model and feature set."""
    frames: list[pd.DataFrame] = []
    grouped = predictions.groupby(["model", "feature_set"], sort=False)
    for (model, feature_set), group in grouped:
        women = _woman_scores(group, threshold)
        women.insert(0, "model", model)
        women.insert(1, "feature_set", feature_set)
        women.insert(2, "threshold", threshold)
        frames.append(women)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _score_predictions(group: pd.DataFrame, model: str, feature_set: str, threshold: float) -> dict[str, object]:
    """Macro F2 and Brier across women. Miss rate, lead, and no-alert stay pooled by day or cycle."""
    label = group["fertile_window"].astype(int)
    called = group["probability"] >= threshold
    true_positive, false_positive, false_negative = _binary_counts(label, called)
    women = _woman_scores(group, threshold)
    leads = _onset_lead_times(group, threshold)
    detected = leads.dropna()
    return {
        "model": model,
        "feature_set": feature_set,
        "threshold": threshold,
        "f2": float(women["f2"].mean()) if len(women) else float("nan"),
        "false_negative_rate": false_negative / (true_positive + false_negative) if true_positive + false_negative else float("nan"),
        "brier": float(women["brier"].mean()) if len(women) else float("nan"),
        "n_women": int(len(women)),
        "median_onset_lead_days": float(detected.median()) if len(detected) else float("nan"),
        "ovulatory_cycles": int(len(leads)),
        "cycles_without_alert": int(leads.isna().sum()),
    }


def _onset_lead_times(group: pd.DataFrame, threshold: float) -> pd.Series:
    """Days from the first alert to the true window start. Positive means the alert came first."""
    leads: list[float] = []
    labeled = group.dropna(subset=["ovulation_day"])
    for _, cycle in labeled.groupby(["participant_id", "cycle_id"], sort=False):
        onset = int(cycle["ovulation_day"].iloc[0]) - 5
        alerts = cycle.loc[cycle["probability"] >= threshold, "cycle_day"]
        leads.append(float("nan") if alerts.empty else float(onset - int(alerts.min())))
    return pd.Series(leads, dtype="float64")


def _read_table(data_dir: Path, stem: str) -> pd.DataFrame:
    """Read one mcPHASES table from CSV or Parquet."""
    csv_path = data_dir / f"{stem}.csv"
    parquet_path = data_dir / f"{stem}.parquet"
    if csv_path.exists():
        frame = pd.read_csv(csv_path, low_memory=False)
    elif parquet_path.exists():
        frame = pd.read_parquet(parquet_path)
    else:
        raise FileNotFoundError(
            f"Missing {stem}.csv or {stem}.parquet in {data_dir}. "
            "Download mcPHASES from https://physionet.org/content/mcphases/ and "
            "place the original tables in the data/ folder."
        )
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    if "id" in frame.columns:
        frame = frame.rename(columns={"id": "participant_id"})
    if "participant_id" in frame.columns:
        frame["participant_id"] = frame["participant_id"].astype("string")
    return frame


def _read_temperature(data_dir: Path) -> pd.DataFrame:
    """Load nightly skin temperature, preferring the computed-temperature table."""
    for stem in ("computed_temperature", "wrist_temperature"):
        try:
            return _read_table(data_dir, stem)
        except FileNotFoundError:
            continue
    raise FileNotFoundError(
        f"Missing computed_temperature or wrist_temperature in {data_dir}."
    )


def _prepare_hormones(hormones: pd.DataFrame) -> pd.DataFrame:
    """Collapse same-day urine tests: max LH and E3G, mean PdG."""
    frame = hormones.copy()
    _require_columns(frame, ["participant_id", "day_in_study", "phase"], "hormones_and_selfreport")
    frame["day_in_study"] = pd.to_numeric(frame["day_in_study"], errors="coerce")
    frame = frame.dropna(subset=["participant_id", "day_in_study"])
    frame["day_in_study"] = frame["day_in_study"].astype(int)
    frame["phase"] = _canonicalize_phase(frame["phase"])
    frame["e3g"] = _numeric_alias(frame, ("e3g", "estrogen", "estrone"))
    frame["lh"] = _numeric_alias(frame, ("lh", "luteinizing"))
    frame["pdg"] = _numeric_alias(frame, ("pdg", "pregnanediol"))

    keep = ["participant_id", "day_in_study", "phase", "e3g", "lh", "pdg"]
    aggregations = {"phase": "first", "e3g": "max", "lh": "max", "pdg": "mean"}
    if "study_interval" in frame.columns:
        keep.append("study_interval")
        aggregations["study_interval"] = "first"
    grouped = frame[keep].groupby(["participant_id", "day_in_study"], as_index=False).agg(aggregations)
    return grouped.sort_values(["participant_id", "day_in_study"]).reset_index(drop=True)


def _canonicalize_phase(phases: pd.Series) -> pd.Series:
    """Map published phase strings onto menstrual, follicular, fertile, and luteal."""

    def _one(value: object) -> object:
        if pd.isna(value):
            return pd.NA
        key = " ".join(str(value).strip().lower().replace("_", " ").split())
        key = key.replace("late follicular", "late-follicular")
        if key not in PHASE_ALIASES:
            raise ValueError(f"Unrecognized phase label {value!r}. Expected one of {CANONICAL_PHASES}.")
        return PHASE_ALIASES[key]

    return phases.map(_one).astype("string")


def _assign_cycles(frame: pd.DataFrame, gap_days: int = CYCLE_GAP_DAYS) -> pd.DataFrame:
    """Number each menstrual cycle, including cycles that never ovulate."""
    kept: list[pd.DataFrame] = []
    for participant_id, group in frame.groupby("participant_id", sort=True):
        group = group.sort_values("day_in_study").drop_duplicates("day_in_study")
        days = group["day_in_study"].to_numpy()
        segment_ids: list[int] = []
        segment_id = 0
        for index, day in enumerate(days):
            if index and int(day) - int(days[index - 1]) > gap_days:
                segment_id += 1
            segment_ids.append(segment_id)
        group = group.copy()
        group["_segment"] = segment_ids
        next_cycle_id = 1
        for _, segment in group.groupby("_segment", sort=True):
            local_ids: list[int] = []
            current = 0
            previous: object = None
            for phase in segment["phase"].tolist():
                is_menstrual = (not pd.isna(phase)) and phase == "menstrual"
                starts_new_cycle = (
                    is_menstrual
                    and previous not in (None, "menstrual")
                    and len(local_ids) > 0
                )
                if starts_new_cycle:
                    current += 1
                local_ids.append(current)
                if pd.notna(phase):
                    previous = phase
            segment = segment.copy()
            segment["_local_cycle"] = local_ids
            for _, cycle in segment.groupby("_local_cycle", sort=True):
                if cycle["phase"].dropna().empty:
                    continue
                start_day = int(cycle["day_in_study"].iloc[0])
                cycle = cycle.copy()
                cycle["participant_id"] = participant_id
                cycle["cycle_id"] = next_cycle_id
                cycle["cycle_day"] = cycle["day_in_study"].astype(int) - start_day + 1
                next_cycle_id += 1
                kept.append(cycle)
    if not kept:
        raise ValueError("No menstrual cycles were found.")
    columns = [name for name in kept[0].columns if not name.startswith("_")]
    return pd.concat(kept, ignore_index=True)[columns]


def _drop_low_quality_cycles(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop cycles with too many missing core days or no mid-cycle hormone readings."""
    kept = [cycle for _, cycle in frame.groupby(["participant_id", "cycle_id"], sort=False) if not _cycle_is_too_incomplete(cycle)]
    if not kept:
        raise ValueError("Every cycle exceeded the missing-day limit.")
    return pd.concat(kept, ignore_index=True)


def _cycle_is_too_incomplete(cycle: pd.DataFrame) -> bool:
    """Return whether a cycle is too sparse to label or to model."""
    for column in CORE_COLUMNS:
        if column in cycle.columns and float(cycle[column].isna().mean()) > MISSING_DAY_LIMIT:
            return True
    length = int(cycle["cycle_day"].max())
    start = max(1, int(round(length * 0.3)))
    end = max(start, int(round(length * 0.7)))
    middle = cycle[(cycle["cycle_day"] >= start) & (cycle["cycle_day"] <= end)]
    if middle.empty:
        return True
    hormones_missing = middle[["e3g", "lh", "pdg"]].isna().all(axis=1).mean()
    return float(hormones_missing) > 0.5


def _label_fertile_windows(frame: pd.DataFrame) -> pd.DataFrame:
    """Label [O-5, O] from the LH surge plus a PdG rise. These labels use the whole cycle."""
    pieces: list[pd.DataFrame] = []
    for _, cycle in frame.groupby(["participant_id", "cycle_id"], sort=False):
        labeled = cycle.sort_values("cycle_day").copy()
        ovulation = _confirmed_ovulation_day(labeled)
        labeled["ovulation_day"] = ovulation if ovulation is not None else pd.NA
        day = labeled["cycle_day"].astype(int)
        if ovulation is None:
            labeled["fertile_window"] = 0
        else:
            labeled["fertile_window"] = ((day >= ovulation - 5) & (day <= ovulation)).astype(int)
        pieces.append(labeled)
    labeled_frame = pd.concat(pieces, ignore_index=True)
    labeled_frame["ovulation_day"] = labeled_frame["ovulation_day"].astype("Int64")
    labeled_frame["fertile_window"] = labeled_frame["fertile_window"].astype(int)
    return labeled_frame


def _confirmed_ovulation_day(cycle: pd.DataFrame) -> int | None:
    """Return O when an LH surge is followed by at least two high-PdG days."""
    baseline = _follicular_lh_baseline(cycle)
    peak_day: int | None = None
    peak_value = -1.0
    for day, value in zip(cycle["cycle_day"].astype(int), cycle["lh"]):
        if pd.isna(value):
            continue
        reading = float(value)
        above_baseline = pd.notna(baseline) and float(baseline) > 0 and reading > LH_BASELINE_MULTIPLE * float(baseline)
        is_surge = reading >= LH_SURGE_ABSOLUTE or (reading >= LH_SURGE_FLOOR and above_baseline)
        if is_surge and reading > peak_value:
            peak_value = reading
            peak_day = int(day)
    if peak_day is None:
        return None
    ovulation = peak_day + 1
    if ovulation > int(cycle["cycle_day"].max()):
        return None
    if not _pdg_confirms(cycle, ovulation):
        return None
    return ovulation


def _follicular_lh_baseline(cycle: pd.DataFrame) -> float:
    """Median LH before the fertile phase, used only to judge whether a peak is a surge."""
    follicular = cycle["phase"].isin(["menstrual", "follicular"])
    values = cycle.loc[follicular, "lh"].dropna()
    if len(values) < 3:
        values = cycle["lh"].dropna()
        if values.empty:
            return float("nan")
        values = values.nsmallest(max(1, len(values) // 2))
    return float(values.median())


def _pdg_confirms(cycle: pd.DataFrame, ovulation: int) -> bool:
    """Return whether PdG stays at or above 5 for two consecutive days after ovulation."""
    run = 0
    previous: int | None = None
    after = cycle[cycle["cycle_day"].astype(int) >= ovulation + 1].sort_values("cycle_day")
    for day, value in zip(after["cycle_day"].astype(int), after["pdg"]):
        high = pd.notna(value) and float(value) >= PDG_CONFIRM_LEVEL
        adjacent = previous is not None and int(day) == previous + 1
        if high and adjacent:
            run += 1
        elif high:
            run = 1
        else:
            run = 0
        if run >= PDG_CONFIRM_DAYS:
            return True
        previous = int(day)
    return False


def _past_mean(values: pd.Series) -> pd.Series:
    """Mean of the earlier values in this series. The current row is excluded."""
    return values.shift(1).expanding(min_periods=1).mean()


def _expanding_z(values: pd.Series) -> pd.Series:
    """Z-score from the expanding mean and standard deviation, skipping missing days."""
    window = values.expanding(min_periods=2)
    scale = window.std(ddof=0)
    scored = (values - window.mean()) / scale.where(scale > 0)
    return scored.replace([np.inf, -np.inf], np.nan)


def _daily_skin_temp(temperature: pd.DataFrame) -> pd.DataFrame:
    """First nightly skin-temperature summary on the wake-up study day."""
    day = _study_day(temperature, ("sleep_end_day_in_study", "day_in_study", "sleep_start_day_in_study"))
    value = _numeric_alias(
        temperature,
        ("nightly_temperature", "temperature_diff_from_baseline", "wrist_temperature", "value"),
    )
    return _daily_first(temperature["participant_id"], day, value, "skin_temp")


def _daily_rhr(resting_hr: pd.DataFrame) -> pd.DataFrame:
    """First positive resting-heart-rate summary per participant-day."""
    _require_columns(resting_hr, ["participant_id", "day_in_study"], "resting_heart_rate")
    value = _numeric_alias(resting_hr, ("value", "resting_heart_rate", "rhr"))
    valid = value.where(value > 0)
    return _daily_first(resting_hr["participant_id"], resting_hr["day_in_study"], valid, "rhr")


def _daily_hrv(hrv: pd.DataFrame) -> pd.DataFrame:
    """First RMSSD summary per participant-day. RMSSD is the HRV feature used downstream."""
    day = _study_day(hrv, ("day_in_study", "sleep_end_day_in_study", "sleep_start_day_in_study"))
    value = _numeric_alias(hrv, ("rmssd", "rmssd_mean", "hrv"))
    return _daily_first(hrv["participant_id"], day, value, "hrv")


def _daily_sleep(sleep: pd.DataFrame) -> pd.DataFrame:
    """Stage minutes per participant-day, summed when the file is a stage log."""
    day = _study_day(sleep, ("sleep_end_day_in_study", "day_in_study", "sleep_start_day_in_study"))
    level_column = _column_name(sleep, ("level", "stage", "sleep_stage"))
    duration_column = _column_name(sleep, ("seconds", "minutes", "duration"))
    if level_column and duration_column:
        return _sleep_from_stage_log(sleep, day, level_column, duration_column)
    mapped = pd.DataFrame({"participant_id": sleep["participant_id"], "day_in_study": day})
    aliases = {
        "sleep_deep_min": ("deep", "minutesdeep", "minutes_deep", "deep_minutes"),
        "sleep_light_min": ("light", "minuteslight", "minutes_light", "light_minutes"),
        "sleep_rem_min": ("rem", "minutesrem", "minutes_rem", "rem_minutes"),
        "sleep_wake_min": ("wake", "awake", "minutesawake", "minutes_awake", "wake_minutes"),
    }
    for output_name, candidates in aliases.items():
        mapped[output_name] = _numeric_alias(sleep, candidates)
    mapped = mapped.dropna(subset=["day_in_study"])
    mapped["day_in_study"] = mapped["day_in_study"].astype(int)
    return mapped.drop_duplicates(["participant_id", "day_in_study"], keep="first")


def _sleep_from_stage_log(
    sleep: pd.DataFrame,
    day: pd.Series,
    level_column: str,
    duration_column: str,
) -> pd.DataFrame:
    """Sum a long sleep-stage log into minutes of deep, light, REM, and wake."""
    duration = pd.to_numeric(sleep[duration_column], errors="coerce")
    if duration_column == "seconds":
        minutes = duration / 60.0
    elif duration_column == "duration":
        typical = duration.median(skipna=True)
        if typical > 100_000:
            minutes = duration / 60_000.0
        elif typical > 180:
            minutes = duration / 60.0
        else:
            minutes = duration
    else:
        minutes = duration
    stage = sleep[level_column].astype("string").str.strip().str.lower()
    stage = stage.replace({"asleep": pd.NA, "restless": "wake", "awake": "wake"})
    log = pd.DataFrame(
        {
            "participant_id": sleep["participant_id"],
            "day_in_study": day,
            "stage": stage,
            "minutes": minutes,
        }
    )
    log = log[log["stage"].isin(["deep", "light", "rem", "wake"])]
    totals = log.groupby(["participant_id", "day_in_study", "stage"], as_index=False)["minutes"].sum()
    wide = totals.pivot(index=["participant_id", "day_in_study"], columns="stage", values="minutes")
    wide = wide.rename(
        columns={
            "deep": "sleep_deep_min",
            "light": "sleep_light_min",
            "rem": "sleep_rem_min",
            "wake": "sleep_wake_min",
        }
    )
    for column in ("sleep_deep_min", "sleep_light_min", "sleep_rem_min", "sleep_wake_min"):
        if column not in wide.columns:
            wide[column] = pd.NA
    return wide.reset_index()


def _daily_first(
    participant_id: pd.Series,
    day: pd.Series,
    value: pd.Series,
    output_name: str,
) -> pd.DataFrame:
    """Keep the first wearable summary for each participant-day."""
    frame = pd.DataFrame(
        {
            "participant_id": participant_id.to_numpy(),
            "day_in_study": pd.to_numeric(day, errors="coerce"),
            output_name: value.to_numpy(),
        }
    )
    frame = frame.dropna(subset=["participant_id", "day_in_study", output_name])
    frame["day_in_study"] = frame["day_in_study"].astype(int)
    return frame.drop_duplicates(["participant_id", "day_in_study"], keep="first")


def _study_day(frame: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series:
    """Return the study-day column used to align a wearable table with hormones."""
    name = _column_name(frame, candidates)
    if name is None:
        raise ValueError(f"None of the study-day columns {candidates} are present. Columns: {list(frame.columns)}")
    if "participant_id" not in frame.columns:
        raise ValueError(f"Table is missing participant_id. Columns: {list(frame.columns)}")
    return frame[name]


def _numeric_alias(frame: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series:
    """Coerce the first matching column to a number, or return an all-missing series."""
    name = _column_name(frame, candidates)
    if name is None:
        return pd.Series(pd.NA, index=frame.index, dtype="Float64")
    return pd.to_numeric(frame[name], errors="coerce")


def _column_name(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    """Return the first candidate that is an actual column."""
    for name in candidates:
        if name in frame.columns:
            return name
    return None


def _require_columns(frame: pd.DataFrame, columns: list[str], table_name: str) -> None:
    """Raise when a source table is missing keys the join cannot recover."""
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{table_name} is missing {missing}. Columns: {list(frame.columns)}")


def _validate_schema(frame: pd.DataFrame) -> dict[str, object]:
    """Check the modeling index, phase labels, and required signal columns."""
    missing = [column for column in SIGNAL_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Aligned dataset is missing {missing}.")
    if list(frame.index.names) != INDEX_NAMES:
        raise ValueError(f"Index must be {INDEX_NAMES}, found {list(frame.index.names)}.")
    if frame.index.has_duplicates:
        raise ValueError("Index (participant_id, cycle_id, cycle_day) contains duplicates.")
    unknown = sorted(set(frame["phase"].dropna().unique()) - set(CANONICAL_PHASES))
    if unknown:
        raise ValueError(f"Phase column contains unrecognized labels: {unknown}.")
    if "ovulation_day" not in frame.columns:
        raise ValueError("ovulation_day is missing.")
    if not frame["fertile_window"].isin([0, 1]).all():
        raise ValueError("fertile_window must be 0 or 1 on every day.")
    flat = frame.reset_index()
    for (_, _), cycle in flat.groupby(["participant_id", "cycle_id"], sort=False):
        ovulation = cycle["ovulation_day"].dropna().unique()
        if len(ovulation) > 1:
            raise ValueError("A cycle has more than one ovulation day.")
        if len(ovulation) == 0:
            if int(cycle["fertile_window"].sum()) != 0:
                raise ValueError("An anovulatory cycle contains fertile days.")
            continue
        day_o = int(ovulation[0])
        expected = (cycle["cycle_day"] >= day_o - 5) & (cycle["cycle_day"] <= day_o)
        if not cycle["fertile_window"].astype(int).eq(expected.astype(int)).all():
            raise ValueError("fertile_window is not the six days from O-5 through O.")
    n_cycles = int(flat.groupby(["participant_id", "cycle_id"]).ngroups)
    n_ovulatory = int(flat.dropna(subset=["ovulation_day"]).groupby(["participant_id", "cycle_id"]).ngroups)
    return {
        "n_rows": int(len(frame)),
        "n_participants": int(frame.index.get_level_values("participant_id").nunique()),
        "n_cycles": n_cycles,
        "n_ovulatory": n_ovulatory,
        "n_anovulatory": n_cycles - n_ovulatory,
        "missing_rate": {column: float(frame[column].isna().mean()) for column in SIGNAL_COLUMNS},
    }
