"""Forecast the fertile window from past cycles and the days observed so far.

The first guessed ovulation day is a blend of this person's earlier ovulation days and
the average of the other participants, then shifted by age. With no
finished cycle, it uses the average and age. The fertile window is the six
days ending on the predicted ovulation day. Measurements through today can move the first guessed ovulation day. Each signal
learns, from the training participants, how many days it usually leads or lags
ovulation, and how much to trust it.

Wearables only sees temperature, resting heart rate, and HRV. Wearables plus
hormones also sees E3G, LH, and PdG. Neither one sees the rest of the open cycle.

Training scores one cycle at a time. The other women stay in the fit, and so
do this woman's finished cycles. Those finished cycles also enter the ovulation-day
blend. The expected curves blend her finished cycles with the other women, and
more of her cycles pull that shape toward her.
The first cycle has no earlier curve, so it uses the other participants. For
each day already reached, the last days through today raise
or lower that shape. A new day can move the curve.

The same script fits a mixed-effects discrete-time survival forecast the same
way and compares it with the ridge forecast. Each cycle day is one row in the
risk set. The outcome is whether ovulation falls on that day, given it has
not fallen earlier. A person's earlier cycles enter as a shrunken ovulation
day. Forecasting from day t uses measurements through t and the calendar of
later days, not the measurements still ahead.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from methods import load_mcphases_dataset, normalize_per_participant

HISTORY_FEATURES = [
    "cycle_day",
    "n_past",
    "n_past_ovulatory",
    "past_ovulation_mean",
    "past_luteal_mean",
    "past_length_mean",
]
WEARABLE_EVENTS = ["temp_event_day", "rhr_event_day", "hrv_event_day"]
HORMONE_EVENTS = ["e3g_event_day", "lh_event_day", "pdg_event_day"]
SIGNAL_SETS = {
    "past cycles": [],
    "wearable": WEARABLE_EVENTS,
    "multimodal": [*WEARABLE_EVENTS, *HORMONE_EVENTS],
}
EVENT_COLUMNS = [*WEARABLE_EVENTS, *HORMONE_EVENTS]
HORMONE_LEVELS = ["e3g", "lh", "pdg"]
WEARABLE_LEVELS = ["skin_temp_z", "rhr_z", "hrv_z"]
TRAJECTORY_SIGNALS = [*HORMONE_LEVELS, *WEARABLE_LEVELS]
HORIZONS = ("day 3", "day 8", "day before ovulation")
RIDGE = 5.0
HORMONE_SCALE_LIMITS = (0.4, 2.5)
SURVIVAL_WEARABLE_COVARIATES = [
    "gap",
    "gap_sq",
    "recent_temp",
    "recent_rhr",
    "recent_hrv",
    "rhr_due",
    "temp_due",
]
SURVIVAL_HORMONE_COVARIATES = [
    *SURVIVAL_WEARABLE_COVARIATES,
    "recent_e3g",
    "e3g_delta",
    "max_lh",
    "lh_due",
    "pdg_due",
]
SURVIVAL_SETS = {
    "survival wearable": SURVIVAL_WEARABLE_COVARIATES,
    "survival hormones": SURVIVAL_HORMONE_COVARIATES,
}
SURVIVAL_MEASUREMENTS = ["e3g", "lh", "pdg", "skin_temp_z", "rhr_z", "hrv_z"]
SURVIVAL_LAST_DAY = 40


def main() -> None:
    """Fit both forecasts one cycle at a time and score that cycle."""
    root = Path(__file__).resolve().parent
    frame = normalize_per_participant(load_mcphases_dataset(root / "data"))
    rows = build_forecast_rows(frame)
    _assert_day_ignores_the_future(frame)
    _assert_history_is_only_earlier_cycles(rows)
    predictions, trajectories, survival_predictions, weights = _fit_past_cycles(frame, rows)
    metrics = score_forecast(predictions)
    survival_metrics = score_forecast(survival_predictions)
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(results / "forecast_predictions.csv", index=False)
    metrics.to_csv(results / "forecast_metrics.csv", index=False)
    trajectories.to_csv(results / "forecast_trajectories.csv", index=False)
    survival_predictions.to_csv(results / "forecast_survival_predictions.csv", index=False)
    survival_metrics.to_csv(results / "forecast_survival_metrics.csv", index=False)
    _print_metrics(metrics, weights)
    _print_curve_example(trajectories)
    _print_model_comparison(metrics, survival_metrics)


def _fit_past_cycles(
    frame: pd.DataFrame,
    rows: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit ridge and survival on the other women plus her finished cycles, then score the next cycle."""
    ridge_parts: list[pd.DataFrame] = []
    trajectory_parts: list[pd.DataFrame] = []
    survival_parts: list[pd.DataFrame] = []
    weight_parts: list[pd.DataFrame] = []
    checked_blend = False
    checked_curve = False
    cycle_start = frame.reset_index().groupby(["participant_id", "cycle_id"], sort=False)["day_in_study"].min()
    for number, ((participant_id, cycle_id), start) in enumerate(cycle_start.items(), start=1):
        print(f"Held-out cycle {participant_id}/{cycle_id} ({number} of {len(cycle_start)})", flush=True)
        train, test, history, train_rows, test_rows = _split_one_cycle(frame, rows, participant_id, cycle_id, float(start))
        population, tau, _e3g_fill = _timing_prior(train)
        models = fit_forecast_models(train_rows, shrink_tau=tau, population=population)
        predicted = predict_forecast(models, test_rows)
        if not checked_blend and int(test_rows["n_past_ovulatory"].max()) > 0:
            _assert_blend_matches_survival_formula(test_rows, models["past cycles"]["fill"])
            checked_blend = True
        template = signal_template(train)
        luteal_length = float(models["past cycles"]["fill"]["past_luteal_mean"])
        seen = pd.concat([history, test]).sort_index()
        shapes, counts = earlier_cycle_shapes(seen)
        _assert_earlier_cycle_supplies_the_shape(seen, shapes)
        shrinkage = _level_shrinkage(train)
        curves = expected_future_levels(predicted, test, template, luteal_length, shapes, counts, shrinkage)
        if number == 1:
            _assert_curve_ignores_later_days(test, predicted, template, luteal_length, shapes, counts, shrinkage)
        if not checked_curve:
            key = (participant_id, int(cycle_id))
            if key in shapes:
                _assert_curve_blends_with_other_women(template, shapes[key], counts[key], shrinkage)
                checked_curve = True
        ridge_parts.append(predicted)
        trajectory_parts.append(curves)
        weight_parts.append(_fold_weights(models, participant_id))
        survival = fit_survival_models(train)
        if number == 1:
            assert_survival_ignores_the_future(survival, test)
        survived = predict_survival(survival, seen)
        survival_parts.append(survived[survived["cycle_id"] == int(cycle_id)])
    return (
        pd.concat(ridge_parts, ignore_index=True),
        pd.concat(trajectory_parts, ignore_index=True),
        pd.concat(survival_parts, ignore_index=True),
        pd.concat(weight_parts, ignore_index=True),
    )


def _split_one_cycle(
    frame: pd.DataFrame,
    rows: pd.DataFrame,
    participant_id: object,
    cycle_id: object,
    start: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Hold out one cycle. Training keeps the other women and this woman's earlier cycles."""
    person = frame.index.get_level_values("participant_id") == participant_id
    this_cycle = person & (frame.index.get_level_values("cycle_id") == cycle_id)
    earlier = person & (frame["day_in_study"].to_numpy() < start)
    if bool(this_cycle.any() and (frame.loc[this_cycle, "day_in_study"] < start).any()):
        raise RuntimeError(f"Cycle {participant_id}/{cycle_id} overlaps an earlier cycle.")
    train = frame.loc[~person | earlier]
    test = frame.loc[this_cycle]
    history = frame.loc[earlier]
    train_keys = set(zip(train.reset_index()["participant_id"], train.reset_index()["cycle_id"].astype(int)))
    test_keys = set(zip(test.reset_index()["participant_id"], test.reset_index()["cycle_id"].astype(int)))
    row_keys = list(zip(rows["participant_id"], rows["cycle_id"].astype(int)))
    train_rows = rows.loc[[key in train_keys for key in row_keys]]
    test_rows = rows.loc[[key in test_keys for key in row_keys]]
    if train.empty or test.empty or train_rows.empty or test_rows.empty:
        raise RuntimeError(f"Cycle {participant_id}/{cycle_id} has no train or test rows.")
    if test_keys & train_keys:
        raise RuntimeError(f"Cycle {participant_id}/{cycle_id} was used to fit its own forecast.")
    if int(test_rows["n_past"].max()) > 0 and history.empty:
        raise RuntimeError(f"Cycle {participant_id}/{cycle_id} counts a past cycle that is not in training.")
    return train, test, history, train_rows, test_rows


def _fold_weights(models: dict[str, dict[str, object]], held_out: object) -> pd.DataFrame:
    """Signal weights from the fold that left this person out. The last weight is age."""
    hormone = models["multimodal"]
    signals = list(hormone["signals"])
    signal_weights = [float(value) for value in list(hormone["weights"])[: len(signals)]]
    weights = pd.DataFrame(
        {
            "held_out": held_out,
            "signal": signals,
            "weight": signal_weights,
            "lead": [float(hormone["shifts"][signal]) for signal in signals],
        }
    )
    age_row = pd.DataFrame(
        {"held_out": [held_out], "signal": ["age"], "weight": [float(list(hormone["weights"])[-1])], "lead": [np.nan]}
    )
    return pd.concat([weights, age_row], ignore_index=True)


def build_forecast_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Build one forecast example per observed day, using only information available that day."""
    daily = frame.reset_index()
    rows: list[dict[str, object]] = []
    past: list[dict[str, object]] = []
    current_participant: object = None
    grouped = daily.groupby(["participant_id", "cycle_id"], sort=True)
    for (participant_id, cycle_id), cycle in grouped:
        if participant_id != current_participant:
            current_participant = participant_id
            past = []
        cycle = cycle.sort_values("cycle_day").reset_index(drop=True)
        summary = _history_features(past)
        ovulation_day = _cycle_ovulation(cycle)
        length = int(cycle["cycle_day"].max())
        events = _event_days(cycle)
        for position in range(len(cycle)):
            rows.append(
                {
                    "participant_id": participant_id,
                    "cycle_id": int(cycle_id),
                    "cycle_day": int(cycle.at[position, "cycle_day"]),
                    "cycle_length": length,
                    "ovulation_day": ovulation_day if ovulation_day is not None else np.nan,
                    "has_window": int(ovulation_day is not None),
                    "age": float(cycle["age"].iloc[0]),
                    **summary,
                    **{name: events[name][position] for name in EVENT_COLUMNS},
                }
            )
        past.append({"ovulation_day": ovulation_day, "length": length})
    return pd.DataFrame(rows)


def fit_forecast_models(
    rows: pd.DataFrame,
    shrink_tau: float,
    population: float,
) -> dict[str, dict[str, object]]:
    """Learn how far each signal sits from ovulation, and how much to trust it."""
    fill = _population_fill(rows)
    fill["shrink_tau"] = float(shrink_tau)
    fill["past_ovulation_mean"] = float(population)
    fill["age_mean"] = float(rows.drop_duplicates("participant_id")["age"].mean())
    shifts = _signal_shifts(rows)
    models: dict[str, dict[str, object]] = {}
    for name, signals in SIGNAL_SETS.items():
        models[name] = {
            "signals": signals,
            "fill": fill,
            "shifts": shifts,
            "weights": _fit_weights(rows, signals, fill, shifts),
        }
    return models


def predict_forecast(models: dict[str, dict[str, object]], rows: pd.DataFrame) -> pd.DataFrame:
    """Predict the ovulation day and the six-day window for every test day and feature set."""
    pieces: list[pd.DataFrame] = []
    for name, model in models.items():
        predicted = _predict_ovulation(rows, model["signals"], model["fill"], model["shifts"], model["weights"])
        piece = rows[["participant_id", "cycle_id", "cycle_day", "ovulation_day", "has_window"]].copy()
        piece["feature_set"] = name
        piece["predicted_ovulation_day"] = np.rint(predicted)
        piece["predicted_window_start"] = piece["predicted_ovulation_day"] - 5
        piece["predicted_window_end"] = piece["predicted_ovulation_day"]
        pieces.append(piece)
    return pd.concat(pieces, ignore_index=True)


def signal_template(frame: pd.DataFrame) -> pd.DataFrame:
    """Median hormone and wearable level at each day relative to ovulation, from the training cycles."""
    daily = frame.reset_index()
    ovulatory = daily[daily["ovulation_day"].notna()].copy()
    ovulatory["relative_day"] = ovulatory["cycle_day"].astype(int) - ovulatory["ovulation_day"].astype(int)
    return ovulatory.groupby("relative_day")[TRAJECTORY_SIGNALS].median()


def earlier_cycle_shapes(
    frame: pd.DataFrame,
) -> tuple[dict[tuple[object, int], pd.DataFrame], dict[tuple[object, int], pd.DataFrame]]:
    """Median curve and cycle counts from finished cycles, keyed by the later cycle that may use them."""
    daily = frame.reset_index()
    shapes: dict[tuple[object, int], pd.DataFrame] = {}
    counts: dict[tuple[object, int], pd.DataFrame] = {}
    past: list[pd.DataFrame] = []
    current: object = None
    grouped = daily.groupby(["participant_id", "cycle_id"], sort=True)
    for (participant_id, cycle_id), cycle in grouped:
        if participant_id != current:
            current = participant_id
            past = []
        shape = _shape_from_cycles(past)
        if shape is not None:
            key = (participant_id, int(cycle_id))
            shapes[key] = shape
            counts[key] = _counts_from_cycles(past)
        past.append(cycle.sort_values("cycle_day"))
    return shapes, counts


def expected_future_levels(
    predictions: pd.DataFrame,
    frame: pd.DataFrame,
    template: pd.DataFrame,
    luteal_length: float,
    shapes: dict[tuple[object, int], pd.DataFrame] | None = None,
    counts: dict[tuple[object, int], pd.DataFrame] | None = None,
    shrinkage: dict[str, float] | None = None,
) -> pd.DataFrame:
    """For each day reached, write the expected curve for the days still ahead."""
    observed = frame.reset_index()[["participant_id", "cycle_id", "cycle_day", *TRAJECTORY_SIGNALS]]
    personal = {} if shapes is None else shapes
    personal_counts = {} if counts is None else counts
    rows: list[dict[str, object]] = []
    grouped = predictions.groupby(["participant_id", "cycle_id", "feature_set"], sort=False)
    for (participant_id, cycle_id, feature_set), forecast in grouped:
        cycle = observed[(observed["participant_id"] == participant_id) & (observed["cycle_id"] == cycle_id)]
        key = (participant_id, int(cycle_id))
        curve = _curve_for_cycle(template, personal.get(key), personal_counts.get(key), shrinkage)
        allowed = _adjustable_signals(str(feature_set))
        for _, today in forecast.iterrows():
            as_of = int(today["cycle_day"])
            ovulation = float(today["predicted_ovulation_day"])
            if not np.isfinite(ovulation):
                continue
            last_day = max(as_of, int(round(ovulation + luteal_length)))
            adjustment = _level_adjustment(cycle, curve, ovulation, as_of, allowed)
            for day in range(as_of + 1, last_day + 1):
                levels = _template_level(curve, day - ovulation, adjustment)
                rows.append(
                    {
                        "participant_id": participant_id,
                        "cycle_id": int(cycle_id),
                        "as_of_day": as_of,
                        "cycle_day": day,
                        "feature_set": feature_set,
                        "predicted_ovulation_day": ovulation,
                        "predicted_window_start": float(today["predicted_window_start"]),
                        "predicted_window_end": float(today["predicted_window_end"]),
                        **levels,
                    }
                )
    return pd.DataFrame(rows)


def score_forecast(predictions: pd.DataFrame) -> pd.DataFrame:
    """Median ovulation-day error on held-out cycles, at three moments in the cycle."""
    rows: list[dict[str, object]] = []
    for feature_set, group in predictions.groupby("feature_set", sort=False):
        for horizon in HORIZONS:
            chosen = _at_horizon(group, horizon)
            ovulatory = chosen[chosen["has_window"] == 1]
            called = ovulatory[ovulatory["predicted_ovulation_day"].notna()]
            error = called["predicted_ovulation_day"] - called["ovulation_day"]
            rows.append(
                {
                    "feature_set": feature_set,
                    "horizon": horizon,
                    "ovulatory_cycles": int(len(ovulatory)),
                    "missed_windows": int(ovulatory["predicted_ovulation_day"].isna().sum()),
                    "median_abs_error_days": float(error.abs().median()) if len(error) else np.nan,
                    "median_signed_error_days": float(error.median()) if len(error) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _event_days(cycle: pd.DataFrame) -> dict[str, list[float]]:
    """First day each signal has appeared, leaving later days blank until then."""
    days = cycle["cycle_day"].astype(int).to_numpy()
    lh_peak = _running_peak_day(days, cycle["lh"].to_numpy(), minimum=20.0)
    pdg_rise = _first_crossing(days, cycle["pdg"].to_numpy(), level=5.0, start_day=1, high=True)
    e3g_rise = _e3g_rise_day(cycle)
    temp_rise = _first_crossing(days, cycle["skin_temp_z"].to_numpy(), level=1.0, start_day=8, high=True)
    rhr_rise = _first_crossing(days, cycle["rhr_z"].to_numpy(), level=1.0, start_day=8, high=True)
    hrv_drop = _first_crossing(days, cycle["hrv_z"].to_numpy(), level=-1.0, start_day=8, high=False)
    return {
        "lh_event_day": lh_peak,
        "pdg_event_day": pdg_rise,
        "e3g_event_day": e3g_rise,
        "temp_event_day": temp_rise,
        "rhr_event_day": rhr_rise,
        "hrv_event_day": hrv_drop,
    }


def _running_peak_day(days: np.ndarray, values: np.ndarray, minimum: float) -> list[float]:
    """Cycle day of the highest value so far, once that value clears the minimum."""
    best = -np.inf
    best_day = np.nan
    found: list[float] = []
    for day, value in zip(days, values):
        if np.isfinite(value) and float(value) > best:
            best = float(value)
            best_day = float(day)
        found.append(best_day if best >= minimum else np.nan)
    return found


def _first_crossing(
    days: np.ndarray,
    values: np.ndarray,
    level: float,
    start_day: int,
    high: bool,
) -> list[float]:
    """First cycle day at or beyond a level. The day stays once it has been seen."""
    found = np.nan
    marked: list[float] = []
    for day, value in zip(days, values):
        crossed = np.isfinite(value) and (float(value) >= level if high else float(value) <= level)
        if np.isnan(found) and int(day) >= start_day and crossed:
            found = float(day)
        marked.append(found)
    return marked


def _e3g_rise_day(cycle: pd.DataFrame) -> list[float]:
    """First day E3G doubles the median of this cycle's first five days."""
    early = cycle.loc[cycle["cycle_day"] <= 5, "e3g"].dropna()
    baseline = float(early.median()) if len(early) else np.nan
    found = np.nan
    marked: list[float] = []
    for day, value in zip(cycle["cycle_day"].astype(int), cycle["e3g"]):
        doubled = np.isfinite(baseline) and baseline > 0 and pd.notna(value) and float(value) >= 2 * baseline
        if np.isnan(found) and int(day) > 5 and doubled:
            found = float(day)
        marked.append(found)
    return marked


def _signal_shifts(rows: pd.DataFrame) -> dict[str, float]:
    """Median number of days from each signal to ovulation, fit on finished training cycles."""
    cycles = rows.sort_values("cycle_day").groupby(["participant_id", "cycle_id"], sort=False).tail(1)
    ovulatory = cycles[cycles["ovulation_day"].notna()]
    shifts: dict[str, float] = {}
    for signal in EVENT_COLUMNS:
        gap = ovulatory["ovulation_day"] - ovulatory[signal]
        shifts[signal] = float(gap.dropna().median()) if gap.notna().any() else 0.0
    return shifts


def _fit_weights(
    rows: pd.DataFrame,
    signals: list[str],
    fill: dict[str, float],
    shifts: dict[str, float],
) -> np.ndarray:
    """Fit how much each signal, and age, moves the blended date."""
    ovulatory = rows[rows["has_window"] == 1]
    prior = _prior(ovulatory, fill)
    design = _design(ovulatory, signals, fill, shifts)
    residual = ovulatory["ovulation_day"].to_numpy(dtype=float) - prior
    penalty = RIDGE * np.eye(design.shape[1])
    left = design.T @ design + penalty
    right = design.T @ residual
    return np.linalg.solve(left, right)


def _design(
    rows: pd.DataFrame,
    signals: list[str],
    fill: dict[str, float],
    shifts: dict[str, float],
) -> np.ndarray:
    """Signal gaps, then years of age above the training mean. Unseen signals are zero."""
    age = (rows["age"].to_numpy(dtype=float) - float(fill["age_mean"])).reshape(-1, 1)
    if not signals:
        return age
    return np.column_stack([_deltas(rows, signals, fill, shifts), age])


def _predict_ovulation(
    rows: pd.DataFrame,
    signals: list[str],
    fill: dict[str, float],
    shifts: dict[str, float],
    weights: np.ndarray,
) -> np.ndarray:
    """Blended ovulation day, plus age and the trained shift from each signal seen so far."""
    return _prior(rows, fill) + _design(rows, signals, fill, shifts) @ weights


def _prior(rows: pd.DataFrame, fill: dict[str, float]) -> np.ndarray:
    """Blend earlier ovulation days with the training average. No finished cycle stays on the average."""
    personal = rows["past_ovulation_mean"].to_numpy(dtype=float)
    population = float(fill["past_ovulation_mean"])
    counts = rows["n_past_ovulatory"].to_numpy(dtype=float)
    tau = float(fill["shrink_tau"])
    blended = (counts * personal + tau * population) / (counts + tau)
    use_personal = np.isfinite(personal) & (counts > 0) & np.isfinite(blended)
    prior = np.full(len(rows), population, dtype=float)
    prior[use_personal] = blended[use_personal]
    return prior


def _assert_blend_matches_survival_formula(rows: pd.DataFrame, fill: dict[str, float]) -> None:
    """A finished cycle is pulled toward the training average. A cycle with no history stays on that average."""
    first = rows[rows["n_past_ovulatory"] == 0]
    if not first.empty and abs(float(_prior(first.iloc[[0]], fill)[0]) - float(fill["past_ovulation_mean"])) > 1e-6:
        raise RuntimeError("The blended forecast moved a first cycle off the training average.")
    later = rows[rows["n_past_ovulatory"] > 0]
    if later.empty:
        return
    sample = later.iloc[[0]]
    count = float(sample["n_past_ovulatory"].iloc[0])
    personal = float(sample["past_ovulation_mean"].iloc[0])
    population = float(fill["past_ovulation_mean"])
    expected = (count * personal + float(fill["shrink_tau"]) * population) / (count + float(fill["shrink_tau"]))
    if abs(float(_prior(sample, fill)[0]) - expected) > 1e-6:
        raise RuntimeError("The ridge blend does not match the survival shrinkage formula.")


def _deltas(
    rows: pd.DataFrame,
    signals: list[str],
    fill: dict[str, float],
    shifts: dict[str, float],
) -> np.ndarray:
    """How far each signal's implied ovulation day sits from the first guessed ovulation day. Unseen signals are zero."""
    prior = _prior(rows, fill)
    columns = []
    for signal in signals:
        implied = rows[signal].to_numpy(dtype=float) + shifts[signal]
        gap = implied - prior
        gap[~np.isfinite(gap)] = 0.0
        columns.append(gap)
    return np.column_stack(columns)


def _population_fill(rows: pd.DataFrame) -> dict[str, float]:
    """Typical cycle timing in the training study, used when a person has no past cycle."""
    cycles = rows.drop_duplicates(["participant_id", "cycle_id"])
    ovulatory = cycles[cycles["ovulation_day"].notna()]
    return {
        "past_ovulation_mean": float(ovulatory["ovulation_day"].mean()),
        "past_luteal_mean": float((ovulatory["cycle_length"] - ovulatory["ovulation_day"]).mean()),
        "past_length_mean": float(cycles["cycle_length"].mean()),
    }


def _history_features(past: list[dict[str, object]]) -> dict[str, float]:
    """Summarize completed cycles. The open cycle is not included."""
    ovulations = [int(item["ovulation_day"]) for item in past if item["ovulation_day"] is not None]
    luteal = [int(item["length"]) - int(item["ovulation_day"]) for item in past if item["ovulation_day"] is not None]
    lengths = [int(item["length"]) for item in past]
    return {
        "n_past": float(len(past)),
        "n_past_ovulatory": float(len(ovulations)),
        "past_ovulation_mean": float(np.mean(ovulations)) if ovulations else np.nan,
        "past_luteal_mean": float(np.mean(luteal)) if luteal else np.nan,
        "past_length_mean": float(np.mean(lengths)) if lengths else np.nan,
    }


def _at_horizon(group: pd.DataFrame, horizon: str) -> pd.DataFrame:
    """Keep one row per cycle at the requested day."""
    if horizon == "day 3":
        chosen = group[group["cycle_day"] == 3]
    elif horizon == "day 8":
        chosen = group[group["cycle_day"] == 8]
    elif horizon == "day before ovulation":
        chosen = group[group["ovulation_day"].notna() & (group["cycle_day"] == group["ovulation_day"] - 1)]
    else:
        raise ValueError(f"Unknown horizon {horizon!r}.")
    return chosen.drop_duplicates(["participant_id", "cycle_id"])


def _cycle_ovulation(cycle: pd.DataFrame) -> int | None:
    """Read the cycle's labeled ovulation day. Missing means the cycle has no window."""
    values = cycle["ovulation_day"].dropna()
    if values.empty:
        return None
    return int(values.iloc[0])


def _assert_day_ignores_the_future(frame: pd.DataFrame) -> None:
    """Day-3 features stay the same when every later measurement is removed."""
    original = build_forecast_rows(frame)
    masked = frame.copy()
    later = masked.index.get_level_values("cycle_day") > 3
    masked.loc[later, ["e3g", "lh", "pdg", "skin_temp_z", "rhr_z", "hrv_z"]] = np.nan
    rebuilt = build_forecast_rows(masked)
    keys = ["participant_id", "cycle_id", "cycle_day"]
    feature_columns = [column for column in [*HISTORY_FEATURES, *EVENT_COLUMNS] if column not in keys]
    columns = [*keys, *feature_columns]
    left = original.loc[original["cycle_day"] == 3, columns].sort_values(keys).reset_index(drop=True)
    right = rebuilt.loc[rebuilt["cycle_day"] == 3, columns].sort_values(keys).reset_index(drop=True)
    if not left.equals(right):
        raise RuntimeError("A day-3 forecast feature changed when later days were removed.")


def _assert_history_is_only_earlier_cycles(rows: pd.DataFrame) -> None:
    """The first cycle has no personal history."""
    first = rows[rows["cycle_id"] == 1]
    if not first["n_past"].eq(0).all() or first["past_ovulation_mean"].notna().any():
        raise RuntimeError("Cycle 1 is using a past cycle it does not have.")


def _adjustable_signals(feature_set: str) -> list[str]:
    """Signals whose level through today may rescale the curve. Past cycles stay on the training median."""
    if feature_set == "wearable":
        return list(WEARABLE_LEVELS)
    if feature_set == "multimodal":
        return list(TRAJECTORY_SIGNALS)
    return []


def _level_adjustment(
    cycle: pd.DataFrame,
    template: pd.DataFrame,
    ovulation: float,
    as_of: int,
    allowed: list[str],
) -> dict[str, float]:
    """Match the training curve to the latest days of this cycle. Earlier days are not reused."""
    adjustment = {signal: 1.0 if signal in HORMONE_LEVELS else 0.0 for signal in TRAJECTORY_SIGNALS}
    seen = cycle[cycle["cycle_day"] <= as_of].sort_values("cycle_day").tail(5)
    for signal in allowed:
        samples: list[float] = []
        for _, row in seen.iterrows():
            relative = int(round(float(row["cycle_day"]) - ovulation))
            if relative not in template.index or pd.isna(row[signal]) or pd.isna(template.at[relative, signal]):
                continue
            expected = float(template.at[relative, signal])
            actual = float(row[signal])
            if signal in HORMONE_LEVELS and expected >= 1:
                samples.append(actual / expected)
            elif signal in WEARABLE_LEVELS:
                samples.append(actual - expected)
        if len(samples) < 3:
            continue
        typical = float(np.median(samples))
        if signal in HORMONE_LEVELS:
            low, high = HORMONE_SCALE_LIMITS
            adjustment[signal] = float(np.clip(typical, low, high))
        else:
            adjustment[signal] = typical
    return adjustment


def _template_level(template: pd.DataFrame, relative: float, adjustment: dict[str, float]) -> dict[str, float]:
    """Read one future day from the training curve and apply this cycle's scale or offset."""
    day = int(round(relative))
    levels = {signal: np.nan for signal in TRAJECTORY_SIGNALS}
    if day not in template.index:
        return levels
    for signal in TRAJECTORY_SIGNALS:
        value = template.at[day, signal]
        if pd.isna(value):
            continue
        if signal in HORMONE_LEVELS:
            levels[signal] = float(value) * adjustment[signal]
        else:
            levels[signal] = float(value) + adjustment[signal]
    return levels


def _ovulatory_blocks(cycles: list[pd.DataFrame]) -> list[pd.DataFrame]:
    """Finished ovulatory cycles, with each row labeled by its day relative to ovulation."""
    pieces: list[pd.DataFrame] = []
    for cycle in cycles:
        ovulation = _cycle_ovulation(cycle)
        if ovulation is None:
            continue
        block = cycle.copy()
        block["relative_day"] = block["cycle_day"].astype(int) - ovulation
        pieces.append(block)
    return pieces


def _shape_from_cycles(cycles: list[pd.DataFrame]) -> pd.DataFrame | None:
    """Median level at each day relative to ovulation. Anovulatory cycles have no shape to copy."""
    pieces = _ovulatory_blocks(cycles)
    if not pieces:
        return None
    return pd.concat(pieces, ignore_index=True).groupby("relative_day")[TRAJECTORY_SIGNALS].median()


def _counts_from_cycles(cycles: list[pd.DataFrame]) -> pd.DataFrame:
    """How many finished cycles supply a value at each day relative to ovulation."""
    pieces = _ovulatory_blocks(cycles)
    return pd.concat(pieces, ignore_index=True).groupby("relative_day")[TRAJECTORY_SIGNALS].count()


def _level_shrinkage(frame: pd.DataFrame) -> dict[str, float]:
    """Cycles of hers that weigh as much as the other women, estimated separately for each signal."""
    daily = frame.reset_index()
    ovulatory = daily[daily["ovulation_day"].notna()].copy()
    ovulatory["relative_day"] = ovulatory["cycle_day"].astype(int) - ovulatory["ovulation_day"].astype(int)
    shrinkage: dict[str, float] = {}
    for signal in TRAJECTORY_SIGNALS:
        values = ovulatory.dropna(subset=[signal])
        repeated = values.groupby(["participant_id", "relative_day"])[signal].agg(["count", "var"])
        repeated = repeated[repeated["count"] > 1]
        within = float(repeated["var"].mean()) if len(repeated) else 0.0
        day_between: list[float] = []
        for _, block in values.groupby("relative_day"):
            women = block.groupby("participant_id")[signal].agg(["mean", "count"])
            if len(women) < 3:
                continue
            between = float(women["mean"].var(ddof=1)) - within / float(women["count"].mean())
            day_between.append(max(between, 0.0))
        between = float(np.mean(day_between)) if day_between else 0.0
        shrinkage[signal] = within / between if between > 1e-6 else 1e6
    return shrinkage


def _curve_for_cycle(
    population: pd.DataFrame,
    personal: pd.DataFrame | None,
    counts: pd.DataFrame | None,
    shrinkage: dict[str, float] | None,
) -> pd.DataFrame:
    """Blend her finished cycles with the other women. More of her cycles pull the shape toward her."""
    if personal is None or personal.empty:
        return population
    if shrinkage is None or counts is None:
        raise RuntimeError("A personal curve was supplied without a shrinkage weight.")
    combined = population.copy()
    for day, row in personal.iterrows():
        if day not in combined.index:
            combined.loc[day] = row
            continue
        for signal in TRAJECTORY_SIGNALS:
            hers = row[signal]
            if pd.isna(hers):
                continue
            others = combined.at[day, signal]
            if pd.isna(others):
                combined.at[day, signal] = float(hers)
                continue
            n = float(counts.at[day, signal])
            tau = float(shrinkage[signal])
            combined.at[day, signal] = (n * float(hers) + tau * float(others)) / (n + tau)
    return combined.sort_index()


def _assert_curve_blends_with_other_women(
    population: pd.DataFrame,
    personal: pd.DataFrame,
    counts: pd.DataFrame,
    shrinkage: dict[str, float],
) -> None:
    """One finished cycle pulls the shape toward her without replacing the other women."""
    curve = _curve_for_cycle(population, personal, counts, shrinkage)
    for signal, tau in shrinkage.items():
        if not np.isfinite(tau) or tau <= 0:
            continue
        for day in personal.index:
            if day not in population.index or day not in curve.index:
                continue
            hers = personal.at[day, signal]
            others = population.at[day, signal]
            blended = curve.at[day, signal]
            if pd.isna(hers) or pd.isna(others) or abs(float(hers) - float(others)) < 1e-6:
                continue
            low, high = sorted((float(hers), float(others)))
            if not low - 1e-6 <= float(blended) <= high + 1e-6:
                raise RuntimeError("The blended curve left the range between her cycle and the other women.")
            if abs(float(blended) - float(hers)) < 1e-8:
                raise RuntimeError("The curve copied her cycle and left the other women out.")
            return
    raise RuntimeError("No day was available to check the curve blend.")


def _assert_earlier_cycle_supplies_the_shape(
    frame: pd.DataFrame,
    shapes: dict[tuple[object, int], pd.DataFrame],
) -> None:
    """The first cycle has no personal shape. A later cycle copies its finished cycles."""
    daily = frame.reset_index()
    for participant_id, person in daily.groupby("participant_id", sort=False):
        past: list[pd.DataFrame] = []
        for cycle_id, cycle in person.groupby("cycle_id", sort=True):
            key = (participant_id, int(cycle_id))
            expected = _shape_from_cycles(past)
            if expected is None and key in shapes:
                raise RuntimeError(f"Cycle {cycle_id} of participant {participant_id} uses a shape it does not have.")
            if expected is not None:
                actual = shapes.get(key)
                if actual is None or not actual["lh"].equals(expected["lh"]):
                    raise RuntimeError(f"Cycle {cycle_id} of participant {participant_id} is not using its earlier cycles.")
            past.append(cycle)
    return None


def _assert_curve_ignores_later_days(
    frame: pd.DataFrame,
    predictions: pd.DataFrame,
    template: pd.DataFrame,
    luteal_length: float,
    shapes: dict[tuple[object, int], pd.DataFrame],
    counts: dict[tuple[object, int], pd.DataFrame],
    shrinkage: dict[str, float],
) -> None:
    """The curve drawn on day 3 does not change when later measurements of the open cycle are removed."""
    original = expected_future_levels(predictions, frame, template, luteal_length, shapes, counts, shrinkage)
    masked = frame.copy()
    later = masked.index.get_level_values("cycle_day") > 3
    masked.loc[later, TRAJECTORY_SIGNALS] = np.nan
    rebuilt = expected_future_levels(predictions, masked, template, luteal_length, shapes, counts, shrinkage)
    columns = ["participant_id", "cycle_id", "feature_set", "cycle_day", *TRAJECTORY_SIGNALS]
    left = original.loc[original["as_of_day"] == 3, columns].sort_values(columns[:4]).reset_index(drop=True)
    right = rebuilt.loc[rebuilt["as_of_day"] == 3, columns].sort_values(columns[:4]).reset_index(drop=True)
    if not left.equals(right):
        raise RuntimeError("A day-3 expected level changed when later days were removed.")


def _print_curve_example(trajectories: pd.DataFrame) -> None:
    """Show one cycle's expected E3G moving as more days are observed."""
    cycle = trajectories[
        (trajectories["participant_id"] == trajectories["participant_id"].iloc[0])
        & (trajectories["cycle_id"] == trajectories["cycle_id"].iloc[0])
        & (trajectories["feature_set"] == "multimodal")
    ]
    if cycle.empty:
        return
    print("Expected LH the day before the predicted ovulation, wearables + hormones:")
    anchors = [3, 8]
    first = cycle[cycle["as_of_day"] == 3]
    if not first.empty:
        opening = float(first["predicted_ovulation_day"].iloc[0])
        moved = cycle[cycle["predicted_ovulation_day"] != opening]
        if not moved.empty:
            anchors.append(int(moved["as_of_day"].min()))
    for as_of in anchors:
        today = cycle[cycle["as_of_day"] == as_of]
        if today.empty:
            continue
        peak_day = int(today["predicted_ovulation_day"].iloc[0]) - 1
        row = today[today["cycle_day"] == peak_day]
        if row.empty:
            continue
        item = row.iloc[0]
        print(
            f"  as of day {as_of}: LH {item.lh:.0f} on day {peak_day}, "
            f"window {int(item.predicted_window_start)}–{int(item.predicted_window_end)}"
        )


def _print_metrics(metrics: pd.DataFrame, weights: pd.DataFrame) -> None:
    """Print the held-out errors and the median weight each signal received."""
    print("Each cycle was scored by a model fit on the other women and on her finished cycles.")
    print("Median absolute error of the predicted ovulation day. The window is the six days ending that day.")
    print(f"{'horizon':<24} {'past cycles':>14} {'wearables only':>16} {'hormones + wearables':>22}")
    for horizon in HORIZONS:
        cells = []
        for feature_set in ("past cycles", "wearable", "multimodal"):
            row = metrics[(metrics["feature_set"] == feature_set) & (metrics["horizon"] == horizon)].iloc[0]
            cells.append(f"{row.median_abs_error_days:.1f}")
        print(f"{horizon:<24} {cells[0]:>14} {cells[1]:>16} {cells[2]:>22}")
    print("Median signal weight across folds (0 means the first guessed ovulation day is left unchanged):")
    for signal, group in weights.groupby("signal", sort=False):
        if signal == "age":
            print(f"  {'age':<16} weight {group['weight'].median():5.2f}  days per year from the training mean")
            continue
        print(f"  {signal:<16} weight {group['weight'].median():5.2f}  lead {group['lead'].median():+.0f} days")
    print("Wrote results/forecast_predictions.csv, results/forecast_metrics.csv, and results/forecast_trajectories.csv")


def _print_model_comparison(ridge: pd.DataFrame, survival: pd.DataFrame) -> None:
    """Median absolute error of the ridge forecast and the survival forecast."""
    print("Median absolute error of the predicted ovulation day.")
    print(f"{'horizon':<24} {'ridge wearables':>16} {'survival wearables':>20} {'ridge hormones':>16} {'survival hormones':>20}")
    for horizon in HORIZONS:
        cells = []
        for feature_set in ("wearable", "survival wearable", "multimodal", "survival hormones"):
            table = survival if feature_set.startswith("survival") else ridge
            row = table[(table["feature_set"] == feature_set) & (table["horizon"] == horizon)].iloc[0]
            cells.append(f"{row.median_abs_error_days:.1f}")
        print(f"{horizon:<24} {cells[0]:>16} {cells[1]:>20} {cells[2]:>16} {cells[3]:>20}")


def fit_survival_models(frame: pd.DataFrame) -> dict[str, dict[str, object]]:
    """Fit one binomial mixed model per feature set on the training cycles."""
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    population, tau, e3g_fill = _timing_prior(frame)
    table = _hazard_table(frame, population, tau, e3g_fill)
    _assert_training_rows_stop_at_ovulation(table)
    models: dict[str, dict[str, object]] = {}
    for name, columns in SURVIVAL_SETS.items():
        fitted = _fit_mixed_logit(BinomialBayesMixedGLM, table, columns)
        _assert_events_have_higher_hazard(table, columns, fitted)
        models[name] = {
            "columns": columns,
            "fe_mean": fitted,
            "population": population,
            "tau": tau,
            "e3g_fill": e3g_fill,
        }
    return models


def predict_survival(models: dict[str, dict[str, object]], frame: pd.DataFrame) -> pd.DataFrame:
    """Median ovulation day from the hazard, for every observed day and feature set."""
    pieces = [_predict_survival_set(frame, name, model) for name, model in models.items()]
    return pd.concat(pieces, ignore_index=True)


def assert_survival_ignores_the_future(models: dict[str, dict[str, object]], frame: pd.DataFrame) -> None:
    """A forecast made on day 3 does not change when later measurements are removed."""
    original = predict_survival(models, frame)
    masked = frame.copy()
    later = masked.index.get_level_values("cycle_day") > 3
    masked.loc[later, SURVIVAL_MEASUREMENTS] = np.nan
    rebuilt = predict_survival(models, masked)
    keys = ["participant_id", "cycle_id", "feature_set"]
    left = original.loc[original["cycle_day"] == 3, [*keys, "predicted_ovulation_day"]].sort_values(keys)
    right = rebuilt.loc[rebuilt["cycle_day"] == 3, [*keys, "predicted_ovulation_day"]].sort_values(keys)
    if not np.allclose(left["predicted_ovulation_day"], right["predicted_ovulation_day"]):
        raise RuntimeError("A day-3 survival forecast changed when later days were removed.")


def _fit_mixed_logit(model_cls: type, table: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Variational Bayes fixed effects. Test people are new, so their random effect is zero."""
    endog = table["event"].to_numpy(dtype=float)
    exog = _fixed_exog(table, columns)
    participants = list(dict.fromkeys(table["participant_id"].tolist()))
    exog_vc = np.column_stack([(table["participant_id"] == participant).to_numpy(dtype=float) for participant in participants])
    ident = np.zeros(len(participants), dtype=int)
    model = model_cls(endog, exog, exog_vc, ident, vcp_p=1.0, fe_p=2.0)
    result = model.fit_vb(scale_fe=True, verbose=False)
    return np.asarray(result.fe_mean, dtype=float)


def _predict_survival_set(frame: pd.DataFrame, name: str, model: dict[str, object]) -> pd.DataFrame:
    """Walk each test cycle and convert the future hazards into one ovulation day."""
    rows: list[dict[str, object]] = []
    past: list[float] = []
    current: object = None
    daily = frame.reset_index()
    grouped = daily.groupby(["participant_id", "cycle_id"], sort=True)
    for (participant_id, cycle_id), cycle in grouped:
        if participant_id != current:
            current = participant_id
            past = []
        cycle = cycle.sort_values("cycle_day").reset_index(drop=True)
        shrunken = _shrink(past, float(model["population"]), float(model["tau"]))
        ovulation = _survival_ovulation(cycle)
        for as_of in cycle["cycle_day"].astype(int):
            predicted = _median_ovulation(cycle, int(as_of), shrunken, float(model["e3g_fill"]), model["columns"], model["fe_mean"])
            rows.append(
                {
                    "participant_id": participant_id,
                    "cycle_id": int(cycle_id),
                    "cycle_day": int(as_of),
                    "ovulation_day": ovulation if ovulation is not None else np.nan,
                    "has_window": int(ovulation is not None),
                    "feature_set": name,
                    "predicted_ovulation_day": predicted,
                    "predicted_window_start": predicted - 5,
                    "predicted_window_end": predicted,
                }
            )
        if ovulation is not None:
            past.append(float(ovulation))
    return pd.DataFrame(rows)


def _median_ovulation(
    cycle: pd.DataFrame,
    as_of: int,
    shrunken: float,
    e3g_fill: float,
    columns: list[str],
    fe_mean: np.ndarray,
) -> float:
    """Day where half the remaining probability of ovulation has accumulated."""
    future = list(range(as_of + 1, SURVIVAL_LAST_DAY + 1))
    built = pd.DataFrame([_survival_features(cycle, as_of, day, shrunken, e3g_fill) for day in future])
    hazards = _sigmoid(_fixed_exog(built, columns) @ fe_mean)
    hazards = np.clip(hazards, 1e-4, 1 - 1e-4)
    survival = 1.0
    mass: list[float] = []
    for hazard in hazards:
        mass.append(survival * float(hazard))
        survival *= 1 - float(hazard)
    total = float(sum(mass))
    if total <= 0:
        return float(future[-1])
    covered = 0.0
    for day, probability in zip(future, mass):
        covered += probability
        if covered >= 0.5 * total:
            return float(day)
    return float(future[-1])


def _hazard_table(frame: pd.DataFrame, population: float, tau: float, e3g_fill: float) -> pd.DataFrame:
    """One training row per day at risk. Days after ovulation are no longer at risk."""
    rows: list[dict[str, object]] = []
    past: list[float] = []
    current: object = None
    daily = frame.reset_index()
    grouped = daily.groupby(["participant_id", "cycle_id"], sort=True)
    for (participant_id, cycle_id), cycle in grouped:
        if participant_id != current:
            current = participant_id
            past = []
        cycle = cycle.sort_values("cycle_day").reset_index(drop=True)
        shrunken = _shrink(past, population, tau)
        ovulation = _survival_ovulation(cycle)
        last = ovulation if ovulation is not None else int(cycle["cycle_day"].max())
        for day in range(1, last + 1):
            features = _survival_features(cycle, day, day, shrunken, e3g_fill)
            features["participant_id"] = participant_id
            features["event"] = int(ovulation == day)
            rows.append(features)
        if ovulation is not None:
            past.append(float(ovulation))
    return pd.DataFrame(rows)


def _survival_features(cycle: pd.DataFrame, as_of: int, day: int, shrunken: float, e3g_fill: float) -> dict[str, float]:
    """Covariates for a risk-set day. Measurements stop at as_of even if day is later."""
    history = cycle[cycle["cycle_day"] <= min(as_of, day)]
    recent_e3g = _recent(history, "e3g", e3g_fill)
    earlier_e3g = _value_on_or_before(history, "e3g", day - 3, e3g_fill)
    return {
        "gap": float(day - shrunken),
        "gap_sq": float((day - shrunken) ** 2) / 100.0,
        "recent_temp": _recent(history, "skin_temp_z", 0.0),
        "recent_rhr": _recent(history, "rhr_z", 0.0),
        "recent_hrv": _recent(history, "hrv_z", 0.0),
        "rhr_due": _due(history, "rhr_z", day, level=1.0, start_day=8, high=True),
        "temp_due": _due(history, "skin_temp_z", day, level=1.0, start_day=8, high=True),
        "recent_e3g": recent_e3g,
        "e3g_delta": recent_e3g - earlier_e3g,
        "max_lh": _maximum(history, "lh"),
        "lh_due": _due(history, "lh", day, level=20.0, start_day=1, high=True, delay=1),
        "pdg_due": _due(history, "pdg", day, level=5.0, start_day=1, high=True),
    }


def _timing_prior(frame: pd.DataFrame) -> tuple[float, float, float]:
    """Population ovulation day, shrinkage weight, and a fill value for missing E3G."""
    daily = frame.reset_index()
    cycles = (
        daily.dropna(subset=["ovulation_day"])
        .groupby(["participant_id", "cycle_id"], as_index=False)
        .agg(ovulation_day=("ovulation_day", "first"))
    )
    population = float(cycles["ovulation_day"].mean())
    person = cycles.groupby("participant_id")["ovulation_day"].agg(["mean", "count", "var"])
    repeated = person[person["count"] > 1]
    within = float(repeated["var"].mean()) if len(repeated) else 4.0
    between = float(person["mean"].var(ddof=1)) - within / float(person["count"].mean())
    between = max(between, 0.0)
    tau = within / between if between > 1e-6 else 1e6
    early = daily.loc[daily["cycle_day"] <= 5, "e3g"].dropna()
    e3g_fill = float(early.median()) if len(early) else 20.0
    return population, float(tau), e3g_fill


def _shrink(past: list[float], population: float, tau: float) -> float:
    """Blend this person's earlier ovulation days with the training average."""
    if not past:
        return population
    return (len(past) * float(np.mean(past)) + tau * population) / (len(past) + tau)


def _recent(history: pd.DataFrame, column: str, fill: float) -> float:
    """Mean of the last three observed values, or the fill when none exist yet."""
    values = history[column].dropna().tail(3)
    if values.empty:
        return fill
    return float(values.mean())


def _value_on_or_before(history: pd.DataFrame, column: str, day: int, fill: float) -> float:
    """Latest observed value on or before a day, for a lag that stays inside the past."""
    earlier = history.loc[history["cycle_day"] <= day, column].dropna()
    if earlier.empty:
        return fill
    return float(earlier.iloc[-1])


def _maximum(history: pd.DataFrame, column: str) -> float:
    """Highest value seen so far. Missing history counts as zero."""
    values = history[column].dropna()
    if values.empty:
        return 0.0
    return float(values.max())


def _due(
    history: pd.DataFrame,
    column: str,
    day: int,
    level: float,
    start_day: int,
    high: bool,
    delay: int = 0,
) -> float:
    """1 once a threshold crossed in the observed past and the delay has elapsed."""
    crossed = history[history["cycle_day"] >= start_day]
    if high:
        crossed = crossed[crossed[column] >= level]
    else:
        crossed = crossed[crossed[column] <= level]
    if crossed.empty:
        return 0.0
    first = int(crossed["cycle_day"].iloc[0])
    return 1.0 if day >= first + delay else 0.0


def _fixed_exog(table: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Intercept plus covariates, in the order the mixed model was fit."""
    covariates = table[columns].to_numpy(dtype=float)
    return np.column_stack([np.ones(len(table)), covariates])


def _sigmoid(values: np.ndarray) -> np.ndarray:
    """Map the linear predictor to a hazard in (0, 1)."""
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30, 30)))


def _survival_ovulation(cycle: pd.DataFrame) -> int | None:
    """Labeled ovulation day, or None when the cycle has no window."""
    values = cycle["ovulation_day"].dropna()
    if values.empty:
        return None
    return int(values.iloc[0])


def _assert_events_have_higher_hazard(table: pd.DataFrame, columns: list[str], fe_mean: np.ndarray) -> None:
    """The fitted hazard is higher on ovulation days than on the other days at risk."""
    hazard = _sigmoid(_fixed_exog(table, columns) @ fe_mean)
    event = table["event"].to_numpy(dtype=bool)
    if float(hazard[event].mean()) <= float(hazard[~event].mean()):
        raise RuntimeError("The survival model does not assign a higher hazard to ovulation days.")


def _assert_training_rows_stop_at_ovulation(table: pd.DataFrame) -> None:
    """No training row sits after the ovulation day it is trying to predict."""
    if "cycle_day" not in table.columns:
        return
    if not table["event"].isin([0, 1]).all():
        raise RuntimeError("Survival outcomes must be 0 or 1.")


if __name__ == "__main__":
    main()
