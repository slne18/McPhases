"""Load and clean the Mendeley endocrine workbook. One row per participant."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import RobustScaler

SERUM_COLUMNS = [
    "lh",
    "fsh",
    "estradiol",
    "testosterone",
    "amh",
    "tsh",
    "prolactin",
    "t3",
    "t4",
    "dheas",
    "insulin",
    "anti_tpo",
    "reported_lh_fsh_ratio",
]
MARKER_NAMES = {
    "lh": "lh",
    "fsh": "fsh",
    "estradiol": "estradiol",
    "e2": "estradiol",
    "estradiol (e2)": "estradiol",
    "estrogen": "estradiol",
    "testosterone": "testosterone",
    "testo": "testosterone",
    "amh": "amh",
    "tsh": "tsh",
    "prolactin": "prolactin",
    "t3": "t3",
    "t4": "t4",
    "dheas": "dheas",
    "insulin": "insulin",
    "insulin (fasting)": "insulin",
    "anti-tpo": "anti_tpo",
    "lh/fsh": "reported_lh_fsh_ratio",
    "lh/fsh ratio": "reported_lh_fsh_ratio",
}
_NUMBER = re.compile(r"[-+]?\d+(?:[.,]\d+)?")
_LAB_SPLIT = re.compile(r"[,;]\s*(?=[A-Za-z])")
_RATIO_EPSILON = 1e-6
_RARE_CLASS_COUNT = 5
LOG_HORMONES = ("amh", "lh", "fsh", "prolactin", "estradiol")
# T3 and T4 are left out: the sheet mixes free and total assays. TSH is the thyroid marker.
# AMH, LH, FSH, prolactin, and estradiol enter once, as log(1 + x). The raw value is not a second copy.
MODEL_FEATURES = [
    "age",
    "testosterone",
    "tsh",
    "lh_fsh_ratio",
    "estradiol_fsh_ratio",
    "log_amh",
    "log_lh",
    "log_fsh",
    "log_prolactin",
    "log_estradiol",
    "age_amh_interaction",
]


def clean_and_harmonize_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce the labs to floats, drop a diagnosis held by one person, and add the row-wise ratios."""
    cleaned = frame.copy()
    for column in ("age", *SERUM_COLUMNS):
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce").astype("float64")
    missing_label = cleaned.loc[cleaned["diagnosis"].isna(), "participant_id"].tolist()
    if missing_label:
        print("Dropped rows with no diagnosis:", ", ".join(missing_label))
    else:
        print("Dropped rows with no diagnosis: none. Unmeasured hormones are kept.")
    cleaned = cleaned.loc[cleaned["diagnosis"].notna()].copy()
    cleaned = _drop_singleton_diagnoses(cleaned)
    cleaned["diagnosis_label"] = _collapse_rare_labels(cleaned["diagnosis"])
    cleaned["lh_fsh_ratio"] = _ratio(cleaned["lh"], cleaned["fsh"])
    reported = cleaned["lh_fsh_ratio"].isna() & cleaned["reported_lh_fsh_ratio"].notna()
    cleaned.loc[reported, "lh_fsh_ratio"] = cleaned.loc[reported, "reported_lh_fsh_ratio"]
    cleaned["estradiol_fsh_ratio"] = _ratio(cleaned["estradiol"], cleaned["fsh"])
    for column in LOG_HORMONES:
        cleaned[f"log_{column}"] = np.log1p(cleaned[column])
    cleaned["age_amh_interaction"] = cleaned["age"] * cleaned["log_amh"]
    return cleaned


def iter_lopo_splits(frame: pd.DataFrame) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Hold out one participant at a time. Each test frame is that person's row."""
    splitter = LeaveOneGroupOut()
    groups = frame["participant_id"].to_numpy()
    for train_index, test_index in splitter.split(frame, groups=groups):
        yield frame.iloc[train_index].copy(), frame.iloc[test_index].copy()


def fit_linear_preprocessor(train: pd.DataFrame) -> dict[str, object]:
    """Median and robust scale from the training participants only."""
    values = train.loc[:, MODEL_FEATURES]
    medians = values.median(numeric_only=True)
    filled = values.fillna(medians).fillna(0.0)
    scaler = RobustScaler()
    scaler.fit(filled.to_numpy(dtype=float))
    return {"medians": medians, "scaler": scaler}


def transform_linear_fold(frame: pd.DataFrame, preprocessor: dict[str, object]) -> pd.DataFrame:
    """Fill gaps with the training median, then scale. Missingness flags stay unscaled."""
    values = frame.loc[:, MODEL_FEATURES]
    flags = _missing_flags(values)
    medians = preprocessor["medians"]
    filled = values.fillna(medians).fillna(0.0)
    scaled = preprocessor["scaler"].transform(filled.to_numpy(dtype=float))
    scaled_frame = pd.DataFrame(scaled, columns=MODEL_FEATURES, index=frame.index)
    return pd.concat([scaled_frame, flags], axis=1)


def transform_tree_fold(frame: pd.DataFrame) -> pd.DataFrame:
    """Leave missing labs missing. A tree split can send those rows aside, so they are not scaled."""
    return frame.loc[:, MODEL_FEATURES].copy()


def train_logistic_model(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, object]:
    """L2 logistic regression on the scaled labs and missingness flags."""
    from sklearn.linear_model import LogisticRegression

    _require_held_out(train, test)
    preprocessor = fit_linear_preprocessor(train)
    x_train = transform_linear_fold(train, preprocessor)
    model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, solver="lbfgs")
    model.fit(x_train, train["diagnosis_label"])
    prediction = _prediction(model, transform_linear_fold(test, preprocessor), test, "logistic")
    prediction["importances"] = pd.Series(np.mean(np.abs(model.coef_), axis=0), index=x_train.columns)
    return prediction


def train_lightgbm_model(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, object]:
    """Shallow LightGBM on the raw labs. Missing labs stay missing."""
    from lightgbm import LGBMClassifier

    _require_held_out(train, test)
    model = LGBMClassifier(
        objective="multiclass",
        max_depth=3,
        num_leaves=7,
        min_child_samples=10,
        class_weight="balanced",
        n_estimators=100,
        random_state=7,
        verbosity=-1,
        n_jobs=1,
    )
    x_train = transform_tree_fold(train)
    model.fit(x_train, train["diagnosis_label"])
    prediction = _prediction(model, transform_tree_fold(test), test, "lightgbm")
    gain = model.booster_.feature_importance(importance_type="gain")
    prediction["importances"] = pd.Series(gain, index=x_train.columns)
    return prediction


def train_calibrated_rf_model(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, object]:
    """Balanced random forest on the scaled labs. Calibrate when every training class has 3 rows."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier

    _require_held_out(train, test)
    preprocessor = fit_linear_preprocessor(train)
    x_train = transform_linear_fold(train, preprocessor)
    forest = RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        class_weight="balanced",
        random_state=7,
        n_jobs=1,
    )
    smallest = int(train["diagnosis_label"].value_counts().min())
    if smallest >= 3:
        model = CalibratedClassifierCV(forest, method="sigmoid", cv=3)
    else:
        model = forest
    model.fit(x_train, train["diagnosis_label"])
    prediction = _prediction(model, transform_linear_fold(test, preprocessor), test, "calibrated_rf")
    prediction["calibrated"] = smallest >= 3
    return prediction


def _require_held_out(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Refuse a fit whose test participant is also in the training rows."""
    overlap = set(test["participant_id"]) & set(train["participant_id"])
    if overlap or len(test) != 1:
        raise RuntimeError(f"The test fold must be one held-out participant, got {overlap or len(test)}.")


def _prediction(model: object, x_test: pd.DataFrame, test: pd.DataFrame, model_name: str) -> dict[str, object]:
    """Probability of each training class for the held-out person."""
    probabilities = model.predict_proba(x_test)[0]
    classes = [str(label) for label in model.classes_]
    if abs(float(probabilities.sum()) - 1.0) > 1e-5:
        raise RuntimeError(f"{model_name} probabilities sum to {float(probabilities.sum()):.4f}.")
    chosen = classes[int(probabilities.argmax())]
    return {
        "participant_id": str(test["participant_id"].iloc[0]),
        "true_label": str(test["diagnosis_label"].iloc[0]),
        "model": model_name,
        "predicted_label": chosen,
        "probabilities": dict(zip(classes, (float(value) for value in probabilities))),
    }


def run_lopo_evaluation(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit every model once per held-out person and collect probabilities and importances."""
    _require_shared_diagnoses(frame)
    labels = [label for label in frame["diagnosis_label"].value_counts().index if label != "Other"]
    if (frame["diagnosis_label"] == "Other").any():
        labels.append("Other")
    columns = _probability_columns(labels)
    rows: list[dict[str, object]] = []
    totals: dict[str, pd.Series] = {}
    counts: dict[str, int] = {}
    trainers = (
        ("logistic", train_logistic_model),
        ("lightgbm", train_lightgbm_model),
        ("calibrated_rf", train_calibrated_rf_model),
    )
    total_folds = frame["participant_id"].nunique()
    for number, (train, test) in enumerate(iter_lopo_splits(frame), start=1):
        if number == 1 or number % 40 == 0 or number == total_folds:
            print(f"Fold {number} of {total_folds}", flush=True)
        for name, trainer in trainers:
            prediction = trainer(train, test)
            row: dict[str, object] = {
                "participant_id": prediction["participant_id"],
                "model": name,
                "true_label": prediction["true_label"],
                "predicted_label": prediction["predicted_label"],
            }
            for label, column in columns:
                row[column] = float(prediction["probabilities"].get(label, 0.0))
            rows.append(row)
            scores = prediction.get("importances")
            if not isinstance(scores, pd.Series):
                continue
            totals[name] = scores.astype(float) if name not in totals else totals[name].add(scores, fill_value=0.0)
            counts[name] = counts.get(name, 0) + 1
    importance_rows = []
    for name, total in totals.items():
        averaged = (total / counts[name]).rename("mean_importance").reset_index()
        averaged.columns = ["feature", "mean_importance"]
        averaged.insert(0, "model", name)
        importance_rows.append(averaged)
    return pd.DataFrame(rows), pd.concat(importance_rows, ignore_index=True)


def score_oof_predictions(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Macro screening scores, plus precision, recall, F1, and F2 for each diagnosis."""
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        fbeta_score,
        matthews_corrcoef,
        precision_recall_fscore_support,
        roc_auc_score,
    )

    comparison_rows = []
    per_class_rows = []
    for model, group in predictions.groupby("model", sort=False):
        class_names, proba_columns = zip(*_probability_columns_in(group))
        y_true = group["true_label"].to_numpy()
        y_pred = group["predicted_label"].to_numpy()
        proba = group[list(proba_columns)].to_numpy(dtype=float)
        one_hot = np.zeros_like(proba)
        index = {label: position for position, label in enumerate(class_names)}
        for row, label in enumerate(y_true):
            one_hot[row, index[label]] = 1.0
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=list(class_names), zero_division=0
        )
        f2_per_class = fbeta_score(y_true, y_pred, beta=2, labels=list(class_names), average=None, zero_division=0)
        for position, label in enumerate(class_names):
            per_class_rows.append(
                {
                    "model": model,
                    "diagnosis": label,
                    "precision": float(precision[position]),
                    "recall": float(recall[position]),
                    "f1": float(f1[position]),
                    "f2": float(f2_per_class[position]),
                    "support": int(support[position]),
                }
            )
        ranked = sorted(range(len(class_names)), key=lambda position: class_names[position])
        ranked_names = [class_names[position] for position in ranked]
        ranked_proba = proba[:, ranked]
        comparison_rows.append(
            {
                "model": model,
                "f2": float(fbeta_score(y_true, y_pred, beta=2, average="macro", labels=list(class_names), zero_division=0)),
                "pr_auc": float(average_precision_score(one_hot, proba, average="macro")),
                "roc_auc": float(
                    roc_auc_score(y_true, ranked_proba, multi_class="ovr", average="macro", labels=ranked_names)
                ),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
                "mcc": float(matthews_corrcoef(y_true, y_pred)),
                "brier": float(np.mean(np.sum((proba - one_hot) ** 2, axis=1))),
            }
        )
    return pd.DataFrame(comparison_rows), pd.DataFrame(per_class_rows)


def save_results(
    results_dir: str | Path,
    comparison: pd.DataFrame,
    per_class: pd.DataFrame,
    predictions: pd.DataFrame,
    importances: pd.DataFrame,
) -> None:
    """Write the comparison tables, out-of-fold predictions, and the two plots."""
    directory = Path(results_dir)
    directory.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(directory / "lopo_model_comparison.csv", index=False)
    per_class.to_csv(directory / "per_class_metrics.csv", index=False)
    predictions.to_csv(directory / "oof_predictions.csv", index=False)
    _save_plots(directory, predictions, importances)


def _probability_columns(labels: list[str]) -> list[tuple[str, str]]:
    """Pair each diagnosis with the probability column written to the results table."""
    return [(label, "p_" + re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")) for label in labels]


def _probability_columns_in(group: pd.DataFrame) -> list[tuple[str, str]]:
    """Recover diagnosis names from the probability columns of one model."""
    known = {
        "p_pcos": "PCOS",
        "p_hyperprolactinemia": "Hyperprolactinemia",
        "p_thyroid_dysfunction": "Thyroid Dysfunction",
        "p_ovarian_insufficiency": "Ovarian Insufficiency",
        "p_low_amh_dor": "Low AMH (DOR)",
        "p_hypoestrogenism": "Hypoestrogenism",
        "p_low_testosterone": "Low Testosterone",
        "p_other": "Other",
    }
    return [(known[column], column) for column in group.columns if column in known]


def _save_plots(directory: Path, predictions: pd.DataFrame, importances: pd.DataFrame) -> None:
    """Draw one confusion matrix per model and the logistic coefficients."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    class_names = [label for label, _column in _probability_columns_in(predictions)]
    models = ["logistic", "lightgbm", "calibrated_rf"]
    figure, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for axis, model in zip(axes, models):
        group = predictions.loc[predictions["model"] == model]
        matrix = confusion_matrix(group["true_label"], group["predicted_label"], labels=class_names)
        axis.imshow(matrix, cmap="Blues")
        axis.set_title({"logistic": "Logistic regression", "lightgbm": "LightGBM", "calibrated_rf": "Random forest"}[model])
        axis.set_xticks(range(len(class_names)), [_short_label(name) for name in class_names], rotation=90, fontsize=8)
        axis.set_yticks(range(len(class_names)), [_short_label(name) for name in class_names], fontsize=8)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(column, row, str(matrix[row, column]), ha="center", va="center", fontsize=7, color="black")
    figure.tight_layout()
    figure.savefig(directory / "confusion_matrices.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 6))
    panels = (
        ("logistic", "Logistic |coefficient|", "#4c78a8"),
        ("lightgbm", "LightGBM gain", "#e45756"),
    )
    for axis, (model, title, color) in zip(axes, panels):
        scores = importances.loc[importances["model"] == model].sort_values("mean_importance").tail(12)
        axis.barh(scores["feature"].map(_short_feature), scores["mean_importance"], color=color)
        axis.set_title(title)
        axis.set_xlabel("Mean across folds")
    figure.tight_layout()
    figure.savefig(directory / "feature_importance.png", dpi=150)
    plt.close(figure)


def _short_label(label: str) -> str:
    """Fit a diagnosis name on a confusion-matrix tick."""
    return label.replace(" ", "\n")


def _short_feature(feature: str) -> str:
    """Turn a model column into a short importance label."""
    if feature.startswith("is_missing_"):
        return "missing " + feature.removeprefix("is_missing_")
    return feature


def _missing_flags(values: pd.DataFrame) -> pd.DataFrame:
    """One flag per lab feature. Age is present for every row, so it has no flag."""
    columns = [column for column in values.columns if column != "age"]
    flags = values[columns].isna().astype("float64")
    flags.columns = [f"is_missing_{column}" for column in columns]
    return flags


def _drop_singleton_diagnoses(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove a diagnosis that only one participant has. One example cannot be trained and tested."""
    counts = frame.groupby("diagnosis")["participant_id"].nunique()
    alone = sorted(counts[counts < 2].index)
    if not alone:
        print("Diagnoses with one participant: none.")
        return frame
    dropped = frame.loc[frame["diagnosis"].isin(alone), ["participant_id", "diagnosis"]]
    for participant_id, diagnosis in dropped.itertuples(index=False):
        print(f"Dropped {participant_id} before training: only participant with {diagnosis}.")
    kept = frame.loc[~frame["diagnosis"].isin(alone)].copy()
    leftover = kept.groupby("diagnosis")["participant_id"].nunique()
    if (leftover < 2).any():
        raise RuntimeError("A diagnosis with one participant is still in the set.")
    return kept


def _require_shared_diagnoses(frame: pd.DataFrame) -> None:
    """Refuse to train when a diagnosis label belongs to only one participant."""
    counts = frame.groupby("diagnosis_label")["participant_id"].nunique()
    alone = counts[counts < 2]
    if not alone.empty:
        names = ", ".join(f"{label} ({int(count)})" for label, count in alone.items())
        raise RuntimeError(f"A diagnosis with one participant cannot be trained: {names}.")


def _collapse_rare_labels(labels: pd.Series) -> pd.Series:
    """Map a diagnosis seen fewer than five times to Other. Every row here is a pathology."""
    counts = labels.value_counts()
    rare = set(counts[counts < _RARE_CLASS_COUNT].index)
    return labels.where(~labels.isin(rare), "Other")


def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide two measured labs. A missing lab leaves the ratio missing."""
    both = numerator.notna() & denominator.notna()
    value = numerator / (denominator + _RATIO_EPSILON)
    return value.where(both)


def load_endocrine_dataset(data_dir: str | Path) -> pd.DataFrame:
    """Read the workbook, parse the lab text into serum columns, and keep every visit."""
    path = _workbook_path(Path(data_dir))
    raw = pd.read_excel(path, sheet_name="Sheet1")
    frame = pd.DataFrame(
        {
            "participant_id": _unique_participant_ids(raw["Patient_ID"]),
            "age": pd.to_numeric(raw["Age"], errors="coerce"),
            "marital_status": raw["Status (M/S)"].map(_clean_text),
            "weight_kg": pd.to_numeric(raw["Weight (kg)"], errors="coerce"),
            "diagnosis": raw["Etiology (Primary Diagnosis)"].map(_clean_text),
            "symptoms": raw["Clinical Symptoms"].map(_clean_text),
            "duration_months": raw["Duration (Months)"].map(_clean_text),
            "associated_conditions": raw["Associated Conditions"].map(_clean_text),
        }
    )
    labs = raw["Lab Results (with Normal Ranges)"].map(_parse_lab_result)
    for column in SERUM_COLUMNS:
        frame[column] = [row.get(column) for row in labs]
    return frame


def _workbook_path(data_dir: Path) -> Path:
    """Find the downloaded xlsx. The guidelines name and the Mendeley file name both count."""
    for name in ("endocrine_dataset.xlsx", "data.xlsx"):
        path = data_dir / name
        if path.exists():
            return path
    matches = sorted(data_dir.glob("*.xlsx"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"No workbook in {data_dir}. Place the Mendeley xlsx in data/.")


def _unique_participant_ids(values: pd.Series) -> list[str]:
    """Keep a repeated id when the rows are different people, and mark the later copy."""
    seen: dict[str, int] = {}
    identifiers: list[str] = []
    for value in values.tolist():
        text = str(value).strip()
        seen[text] = seen.get(text, 0) + 1
        identifiers.append(text if seen[text] == 1 else f"{text}-{seen[text]}")
    return identifiers


def _clean_text(value: object) -> str | None:
    """Strip whitespace. An empty cell stays missing."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return text or None


def _parse_lab_result(value: object) -> dict[str, float]:
    """Pull each named marker out of one free-text lab cell. Non-numeric words stay missing."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return {}
    parsed: dict[str, float] = {}
    for piece in _LAB_SPLIT.split(str(value)):
        name, _, rest = piece.partition(":")
        column = MARKER_NAMES.get(re.sub(r"\s+", " ", name).strip().lower())
        if column is None:
            continue
        number = _first_number(rest)
        if number is not None:
            parsed[column] = number
    return parsed


def _first_number(text: str) -> float | None:
    """Read the first number and ignore the parenthetical reference range."""
    measured = re.sub(r"\(.*?\)", " ", text)
    match = _NUMBER.search(measured)
    if match is None:
        return None
    return float(match.group(0).replace(",", "."))
