"""Cycle-day dashboard. Reads saved results and does not train models."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ALERT_THRESHOLD = 0.5
DISPLAY_MODEL = "lightgbm"
DISPLAY_MODEL_NAME = "LightGBM, earlier cycles kept"
FORECAST_MODEL_NAME = "Ridge regression, earlier cycles kept"
DIAGNOSIS_MODELS = (
    ("logistic", "Logistic regression"),
    ("lightgbm", "LightGBM"),
    ("calibrated_rf", "Random forest"),
)
DIAGNOSIS_SHORT = {
    "PCOS": "PCOS",
    "Hyperprolactinemia": "High prolactin",
    "Thyroid Dysfunction": "Thyroid",
    "Ovarian Insufficiency": "Ovarian insufficiency",
    "Low AMH (DOR)": "Low AMH",
    "Hypoestrogenism": "Low estrogen",
    "Low Testosterone": "Low testosterone",
}
PLOTTED_COLUMNS = ["e3g", "lh", "pdg", "skin_temp_z", "rhr_z", "hrv_z"]
WINDOW_COLORS = {
    "wearable": "#4c78a8",
    "truth": "#2e7d32",
    "hormones": "#f0c419",
}
WINDOW_LANES = ("Wearables only", "True window", "Wearables + hormones")
LINE_COLORS = {
    "e3g": "#1f77b4",
    "lh": "#d62728",
    "pdg": "#2ca02c",
    "skin_temp_z": "#7b4b94",
    "rhr_z": "#ff7f0e",
    "hrv_z": "#17becf",
    "wearable": "#4c78a8",
    "multimodal": "#e45756",
}
LINE_NAMES = {
    "e3g": "E3G",
    "lh": "LH",
    "pdg": "PdG",
    "skin_temp_z": "Skin temperature",
    "rhr_z": "Resting heart rate",
    "hrv_z": "HRV",
    "wearable": "Wearable only",
    "multimodal": "Wearable + hormones",
}
HORMONE_RANGE_ROWS = {"e3g": 1, "lh": 2, "pdg": 3}
HORMONE_RANGE_FILL = {
    "e3g": "rgba(31,119,180,0.28)",
    "lh": "rgba(214,39,40,0.24)",
    "pdg": "rgba(44,160,44,0.24)",
}


def launch_cycle_dashboard(results_dir: str | Path | None = None, start_server: bool = False) -> None:
    """Draw the scrubber inside Streamlit, or start the Streamlit process."""
    directory = _results_directory(results_dir)
    if _inside_streamlit():
        _render(directory)
        return
    if not start_server:
        raise RuntimeError("Open the dashboard with streamlit run dashboard.py")
    env = os.environ.copy()
    env["MCPHASES_RESULTS"] = str(directory)
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    env["STREAMLIT_SERVER_HEADLESS"] = "true"
    root = Path(__file__).resolve().parent
    print("Dashboard at http://localhost:8501")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(root / "dashboard.py"),
            "--server.port",
            "8501",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=root,
        env=env,
        check=False,
    )


def prepare_tables(view: pd.DataFrame, predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cast ids to text and keep one LightGBM probability per day and feature set."""
    view = view.copy()
    predictions = predictions.copy()
    for frame in (view, predictions):
        frame["participant_id"] = frame["participant_id"].map(_id_text)
        frame["cycle_id"] = frame["cycle_id"].map(_id_text)
        frame["cycle_day"] = frame["cycle_day"].astype(int)
    chosen = predictions[predictions["model"] == DISPLAY_MODEL].copy()
    return view, chosen


def accuracy_comparison(metrics: pd.DataFrame, separation: pd.DataFrame | None = None) -> pd.DataFrame:
    """Plain-language comparison of wearables only against wearables plus hormones."""
    wearable = _metric_row(metrics, "wearable")
    hormones = _metric_row(metrics, "multimodal")
    if wearable is None or hormones is None:
        return pd.DataFrame()
    rows = [
        _comparison_row(
            "Missed fertile days",
            _percent(wearable["false_negative_rate"]),
            _percent(hormones["false_negative_rate"]),
            "Share of true fertile days called not fertile. Lower is better.",
        ),
        _comparison_row(
            "Cycles with no alert",
            _cycle_count(wearable["cycles_without_alert"], wearable["ovulatory_cycles"]),
            _cycle_count(hormones["cycles_without_alert"], hormones["ovulatory_cycles"]),
            "Ovulatory cycles whose score never reached 0.5.",
        ),
        _comparison_row(
            "First alert",
            _lead_phrase(wearable["median_onset_lead_days"]),
            _lead_phrase(hormones["median_onset_lead_days"]),
            "Median timing of the first score at or above 0.5, measured from the first day of the true window.",
        ),
        _comparison_row(
            "F2",
            _score(wearable["f2"]),
            _score(hormones["f2"]),
            "Unweighted mean of each woman's F2. Misses count more than extra alerts. Higher is better.",
        ),
        _comparison_row(
            "Score error",
            _score(wearable["brier"]),
            _score(hormones["brier"]),
            "Unweighted mean of each woman's average squared gap between the score and the truth. Lower is better.",
        ),
    ]
    wearable_gap = _metric_row(separation, "wearable") if separation is not None else None
    hormone_gap = _metric_row(separation, "multimodal") if separation is not None else None
    if wearable_gap is not None and hormone_gap is not None:
        rows.extend(
            [
                _comparison_row(
                    "Average score on fertile days",
                    _score(wearable_gap["mean_probability_fertile"]),
                    _score(hormone_gap["mean_probability_fertile"]),
                    "Mean score on days inside the true window. Higher means more sure on the days that count.",
                ),
                _comparison_row(
                    "Average score on other days",
                    _score(wearable_gap["mean_probability_other"]),
                    _score(hormone_gap["mean_probability_other"]),
                    "Mean score outside the true window. Lower means the score stays down when the day is not fertile.",
                ),
            ]
        )
    return pd.DataFrame(rows)


def forecast_accuracy_comparison(
    metrics: pd.DataFrame,
    predictions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Plain-language ovulation-day errors for wearables only against wearables plus hormones."""
    rows: list[dict[str, str]] = []
    horizons = (
        ("day 3", "Day 3"),
        ("day 8", "Day 8"),
        ("day before ovulation", "Day before ovulation"),
    )
    for horizon, label in horizons:
        wearable = _forecast_metric(metrics, "wearable", horizon)
        hormones = _forecast_metric(metrics, "multimodal", horizon)
        if wearable is None or hormones is None:
            continue
        rows.append(
            _comparison_row(
                f"{label}, typical miss",
                _miss_phrase(wearable["median_abs_error_days"]),
                _miss_phrase(hormones["median_abs_error_days"]),
                "Median days from the predicted ovulation day to the true one. Lower is better.",
            )
        )
        if predictions is not None and not predictions.empty:
            rows.append(
                _comparison_row(
                    f"{label}, within 1 day",
                    _forecast_within_one(predictions, "wearable", horizon),
                    _forecast_within_one(predictions, "multimodal", horizon),
                    "Share of ovulatory cycles whose predicted ovulation day landed within one day. Higher is better.",
                )
            )
    return pd.DataFrame(rows)


def _metric_row(table: pd.DataFrame | None, feature_set: str) -> pd.Series | None:
    """Pick the LightGBM row for one feature set."""
    if table is None or table.empty or "feature_set" not in table.columns:
        return None
    rows = table[table["feature_set"] == feature_set]
    if "model" in rows.columns:
        rows = rows[rows["model"] == DISPLAY_MODEL]
    if rows.empty:
        return None
    return rows.iloc[0]


def _comparison_row(measure: str, wearable: str, hormones: str, reading: str) -> dict[str, str]:
    """One plain-language row in the accuracy table."""
    return {
        "Measure": measure,
        "Wearables only": wearable,
        "Wearables + hormones": hormones,
        "How to read it": reading,
    }


def _percent(value: object) -> str:
    """Render a rate from 0 to 1 as a whole percent."""
    number = float(value)
    if math.isnan(number):
        return "—"
    return f"{number:.0%}"


def _score(value: object) -> str:
    """Render a 0–1 score with two decimals."""
    number = float(value)
    if math.isnan(number):
        return "—"
    return f"{number:.2f}"


def _cycle_count(missed: object, total: object) -> str:
    """Render cycles with no alert as '13 of 42'."""
    return f"{int(missed)} of {int(total)}"


def _lead_phrase(value: object) -> str:
    """Turn onset lead into early, on time, or late. Positive lead means the alert came first."""
    number = float(value)
    if math.isnan(number):
        return "No alert"
    if abs(number) < 0.05:
        return "On the first fertile day"
    amount = f"{abs(number):.0f}" if float(number).is_integer() else f"{abs(number):.1f}"
    unit = "day" if abs(number) == 1 else "days"
    direction = "early" if number > 0 else "late"
    return f"{amount} {unit} {direction}"


def describe_selected_day(
    current_day: int,
    cycle_length: int,
    wearable_probability: float | None,
    hormone_probability: float | None,
    in_true_window: bool,
    has_ovulation: bool,
) -> str:
    """State whether the selected day is called fertile, using scores through that day."""
    wearable = _call_phrase("Wearables only", wearable_probability)
    hormones = _call_phrase("Wearables + hormones", hormone_probability)
    if not has_ovulation:
        truth = "This cycle has no confirmed ovulation, so it has no true fertile window."
    elif in_true_window:
        truth = "This day is inside the true fertile window."
    else:
        truth = "This day is outside the true fertile window."
    return f"Day {current_day} of {cycle_length}. {hormones} {wearable} {truth}"


def describe_windows(
    wearable_spans: list[tuple[int, int]],
    true_spans: list[tuple[int, int]],
    hormone_spans: list[tuple[int, int]],
    wearable_note: str | None = None,
    true_note: str | None = None,
    hormone_note: str | None = None,
) -> str:
    """Name the three windows drawn on separate rows."""

    def phrase(spans: list[tuple[int, int]], note: str | None) -> str:
        if spans:
            return format_spans(spans)
        return note or "none"

    return (
        f"Blue row, wearables only: {phrase(wearable_spans, wearable_note)}. "
        f"Green row, true window: {phrase(true_spans, true_note)}. "
        f"Yellow row, wearables + hormones: {phrase(hormone_spans, hormone_note)}."
    )


def prepare_forecast_tables(
    predictions: pd.DataFrame,
    trajectories: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cast ids to text and keep the ridge wearables-only and wearables-plus-hormones forecasts."""
    kept = _cast_forecast_ids(predictions)
    curves = _cast_forecast_ids(trajectories)
    kept = kept[kept["feature_set"].isin(["wearable", "multimodal"])].copy()
    curves = curves[curves["feature_set"].isin(["wearable", "multimodal"])].copy()
    return kept, curves


def forecast_window(
    predictions: pd.DataFrame,
    participant_id: str,
    cycle_id: str,
    feature_set: str,
    day: int,
) -> tuple[int, int] | None:
    """Fertile window predicted on one day. The window is the six days ending on the predicted ovulation day."""
    subset = predictions[
        (predictions["participant_id"] == participant_id)
        & (predictions["cycle_id"] == cycle_id)
        & (predictions["feature_set"] == feature_set)
        & (predictions["cycle_day"] == day)
    ]
    if subset.empty:
        return None
    item = subset.iloc[0]
    if pd.isna(item["predicted_window_start"]) or pd.isna(item["predicted_window_end"]):
        return None
    start = max(1, int(round(float(item["predicted_window_start"]))))
    end = int(round(float(item["predicted_window_end"])))
    if end < start:
        return None
    return start, end


def forecast_certainty(
    predictions: pd.DataFrame,
    participant_id: str,
    feature_set: str,
    day: int,
) -> str:
    """Share of other held-out cycles whose ovulation day was within one day, at this cycle day."""
    rows = predictions[
        (predictions["feature_set"] == feature_set)
        & (predictions["cycle_day"] == day)
        & (predictions["has_window"] == 1)
        & (predictions["participant_id"] != participant_id)
    ]
    if rows.empty:
        return "No other held-out cycle at this day."
    error = (rows["predicted_ovulation_day"] - rows["ovulation_day"]).abs()
    within = float((error <= 1).mean())
    typical = float(error.median())
    amount = f"{typical:.0f}" if typical.is_integer() else f"{typical:.1f}"
    unit = "day" if typical == 1 else "days"
    return f"Within 1 day on {within:.0%} of other cycles. Typical miss {amount} {unit}."


def describe_forecast(
    current_day: int,
    wearable_span: tuple[int, int] | None,
    hormone_span: tuple[int, int] | None,
    true_spans: list[tuple[int, int]],
) -> str:
    """Name the day, the two forecast windows, and the labeled window."""
    truth = format_spans(true_spans) if true_spans else "none"
    return (
        f"Day {current_day}. Dashed lines are the expected levels after today. The shape blends her finished cycles with the other women. "
        f"Blue window, wearables only: {_span_text(wearable_span)}. "
        f"Yellow window, wearables + hormones: {_span_text(hormone_span)}. "
        f"Green window, true window: {truth}."
    )


def age_bracket(age: float) -> str:
    """Adolescence under 18, reproductive years through 39, perimenopause through 51, then postmenopause."""
    if age < 18:
        return "adolescence"
    if age < 40:
        return "reproductive"
    if age < 52:
        return "perimenopause"
    return "postmenopause"


def hormone_bounds(hormone: str, day: int, bracket: str, ovulation_day: int | None) -> tuple[float, float]:
    """Low and high of the usual urinary range for this hormone, age, and cycle day."""
    if bracket == "perimenopause":
        return {"lh": (15.0, 40.0), "e3g": (0.0, 600.0), "pdg": (0.0, 3.0)}[hormone]
    if bracket == "postmenopause":
        return {"lh": (15.0, 65.0), "e3g": (0.0, 30.0), "pdg": (0.0, 2.0)}[hormone]
    return _cycling_bounds(hormone, day, ovulation_day)


def describe_age_range(age: float | None, ovulation_day: int | None) -> str | None:
    """Short note under the range legend. The numbers themselves are in the legend."""
    if age is None or math.isnan(age):
        return None
    spread = "People the same age can still differ by two to four times."
    bracket = age_bracket(age)
    if bracket == "adolescence":
        return f"The shape is the adult pattern. Many cycles at this age do not ovulate, or have a short luteal phase and lower PdG. {spread}"
    if bracket == "perimenopause":
        return f"LH sits higher, E3G can spike and drop, and PdG is often under 3. {spread}"
    if bracket == "postmenopause":
        return f"LH stays high. E3G and PdG stay low. {spread}"
    if ovulation_day is None:
        return f"With no ovulation, the band stays on the follicular baseline. {spread}"
    return spread


def range_legend_html(age: float | None, ovulation_day: int | None) -> str | None:
    """Color key for the shaded urinary ranges on the hormone panels."""
    if age is None or math.isnan(age):
        return None
    years = int(round(age))
    bracket = age_bracket(age)
    names = {
        "adolescence": "adolescence",
        "reproductive": "reproductive years",
        "perimenopause": "perimenopause",
        "postmenopause": "postmenopause",
    }
    items = _range_legend_items(bracket, ovulation_day)
    rows = "".join(
        f'<span><i class="swatch" style="background:{color}"></i>{label}</span>'
        for color, label in items
    )
    title = f"Usual range · {names[bracket]} · age {years}"
    return f'<div class="range-legend"><span class="range-title">{title}</span>{rows}</div>'


def build_forecast_figure(
    days: list[int],
    observed: dict[str, list[float | None]],
    wearable_forecast: dict[str, list[float | None]],
    hormone_forecast: dict[str, list[float | None]],
    current_day: int,
    wearable_spans: list[tuple[int, int]],
    true_spans: list[tuple[int, int]],
    hormone_spans: list[tuple[int, int]],
    age: float | None = None,
    ovulation_day: int | None = None,
) -> go.Figure:
    """Plot measurements through today as solid lines and both forecasts after today as dashed lines."""
    figure = make_subplots(
        rows=5,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.045,
        row_heights=[0.16, 0.16, 0.16, 0.24, 0.28],
        subplot_titles=(
            "E3G (ng/mL)",
            "LH (mIU/mL)",
            "PdG (µg/mL)",
            "Wearables (within-person z-score)",
            "Forecast fertile windows",
        ),
    )
    _add_age_ranges(figure, days, age, ovulation_day)
    panels = (
        ("e3g", 1, "Day %{x}<br>E3G %{y:.1f} ng/mL<extra></extra>"),
        ("lh", 2, "Day %{x}<br>LH %{y:.1f} mIU/mL<extra></extra>"),
        ("pdg", 3, "Day %{x}<br>PdG %{y:.2f} µg/mL<extra></extra>"),
        ("skin_temp_z", 4, "Day %{x}<br>Skin temperature z %{y:.2f}<extra></extra>"),
        ("rhr_z", 4, "Day %{x}<br>Resting heart rate z %{y:.2f}<extra></extra>"),
        ("hrv_z", 4, "Day %{x}<br>HRV z %{y:.2f}<extra></extra>"),
    )
    for column, row, hover in panels:
        _add_series(
            figure,
            days,
            observed.get(column, [None] * len(days)),
            LINE_NAMES[column],
            LINE_COLORS[column],
            row,
            hover,
            markers=row < 4,
        )
    forecasts = (
        (wearable_forecast, "Wearables only forecast", WINDOW_COLORS["wearable"]),
        (hormone_forecast, "Wearables + hormones forecast", WINDOW_COLORS["hormones"]),
    )
    for column, row, _hover in panels:
        for values, name, color in forecasts:
            _add_series(
                figure,
                days,
                values.get(column, [None] * len(days)),
                name,
                color,
                row,
                f"Day %{{x}}<br>{name}<br>{LINE_NAMES[column]} %{{y:.1f}}<extra></extra>",
                markers=False,
                dash="dash",
                showlegend=column == "e3g",
            )
    _add_window_lanes(
        figure,
        days,
        wearable_spans,
        true_spans,
        hormone_spans,
        {
            "Wearables only": None if wearable_spans else "No forecast for this day",
            "True window": None if true_spans else "No ovulation, so no true window",
            "Wearables + hormones": None if hormone_spans else "No forecast for this day",
        },
        panel=5,
    )
    for row in range(1, 6):
        figure.add_vline(x=current_day, line_width=1, line_dash="dot", line_color="rgba(238,242,255,0.55)", row=row, col=1)
    figure.update_xaxes(title_text="Cycle day", dtick=2, automargin=True, row=5, col=1)
    figure.update_yaxes(categoryorder="array", categoryarray=list(WINDOW_LANES), row=5, col=1)
    figure.update_layout(
        height=980,
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.08, x=0),
        margin=dict(l=150, r=24, t=48, b=80),
        title=f"Day {current_day}",
        barmode="overlay",
    )
    _apply_chart_theme(figure)
    return figure


def highest_score(
    days: list[int],
    probabilities: list[float | None],
) -> tuple[int, float] | None:
    """Return the day with the highest score, or None when every score is missing."""
    best_day: int | None = None
    best_score: float | None = None
    for day, probability in zip(days, probabilities):
        if probability is None:
            continue
        if best_score is None or probability > best_score:
            best_day = day
            best_score = probability
    if best_day is None or best_score is None:
        return None
    return best_day, best_score


def no_alert_note(days: list[int], probabilities: list[float | None]) -> str | None:
    """Explain a model that never reaches 0.5. None when it does call a fertile day."""
    if fertile_call_spans(days, probabilities):
        return None
    peak = highest_score(days, probabilities)
    if peak is None:
        return "No alert"
    day, score = peak
    return f"No alert. Highest score {score:.2f} on day {day}"


def fertile_call_spans(
    days: list[int],
    probabilities: list[float | None],
    threshold: float = ALERT_THRESHOLD,
) -> list[tuple[int, int]]:
    """Group days whose score is at or above 0.5."""
    spans: list[tuple[int, int]] = []
    start: int | None = None
    previous: int | None = None
    for day, probability in zip(days, probabilities):
        called = probability is not None and probability >= threshold
        if called and start is None:
            start = day
        if called:
            previous = day
        elif start is not None and previous is not None:
            spans.append((start, previous))
            start = None
            previous = None
    if start is not None and previous is not None:
        spans.append((start, previous))
    return spans


def format_spans(spans: list[tuple[int, int]]) -> str:
    """Render day spans as '12–14, 16', or 'none' when the list is empty."""
    if not spans:
        return "none"
    parts = [str(start) if start == end else f"{start}–{end}" for start, end in spans]
    return ", ".join(parts)


def true_window_spans(ovulation_day: int | None) -> list[tuple[int, int]]:
    """Return the labeled fertile window, days O-5 through O."""
    if ovulation_day is None:
        return []
    return [(max(1, ovulation_day - 5), ovulation_day)]


def day_is_in_spans(day: int, spans: list[tuple[int, int]]) -> bool:
    """True when the day falls inside one of the inclusive spans."""
    return any(start <= day <= end for start, end in spans)


def build_cycle_figure(
    days: list[int],
    series: dict[str, list[float | None]],
    wearable_probability: list[float | None],
    multimodal_probability: list[float | None],
    current_day: int,
    ovulation_day: int | None,
    age: float | None = None,
) -> go.Figure:
    """Plot the whole cycle, a cursor on the selected day, and three separate window rows."""
    _require_aligned(days, series, wearable_probability, multimodal_probability)
    figure = make_subplots(
        rows=6,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.14, 0.14, 0.14, 0.16, 0.20, 0.22],
        subplot_titles=(
            "E3G (ng/mL)",
            "LH (mIU/mL)",
            "PdG (µg/mL)",
            "Wearables (within-person z-score)",
            "Chance this day is fertile",
            "Fertile windows",
        ),
    )
    _add_age_ranges(figure, days, age, ovulation_day)
    panels = (
        ("e3g", 1, "Day %{x}<br>E3G %{y:.1f} ng/mL<extra></extra>"),
        ("lh", 2, "Day %{x}<br>LH %{y:.1f} mIU/mL<extra></extra>"),
        ("pdg", 3, "Day %{x}<br>PdG %{y:.2f} µg/mL<extra></extra>"),
        ("skin_temp_z", 4, "Day %{x}<br>Skin temperature z %{y:.2f}<extra></extra>"),
        ("rhr_z", 4, "Day %{x}<br>Resting heart rate z %{y:.2f}<extra></extra>"),
        ("hrv_z", 4, "Day %{x}<br>HRV z %{y:.2f}<extra></extra>"),
    )
    for column, row, hover in panels:
        _add_series(
            figure,
            days,
            series.get(column, [None] * len(days)),
            LINE_NAMES[column],
            LINE_COLORS[column],
            row,
            hover,
            markers=row < 4,
        )
        _add_series(
            figure,
            days,
        wearable_probability,
        "Wearables only",
        WINDOW_COLORS["wearable"],
        5,
        "Day %{x}<br>Wearables only %{y:.2f}<extra></extra>",
            markers=False,
    )
    _add_series(
        figure,
        days,
        multimodal_probability,
        "Wearables + hormones",
        WINDOW_COLORS["hormones"],
        5,
        "Day %{x}<br>Wearables + hormones %{y:.2f}<extra></extra>",
        markers=False,
    )
    _add_threshold(figure, days)
    wearable_spans = fertile_call_spans(days, wearable_probability)
    true_spans = true_window_spans(ovulation_day)
    hormone_spans = fertile_call_spans(days, multimodal_probability)
    _add_window_lanes(
        figure,
        days,
        wearable_spans,
        true_spans,
        hormone_spans,
        {
            "Wearables only": no_alert_note(days, wearable_probability),
            "True window": None if true_spans else "No ovulation, so no true window",
            "Wearables + hormones": no_alert_note(days, multimodal_probability),
        },
    )
    _mark_closest_miss(figure, days, wearable_probability, WINDOW_COLORS["wearable"])
    _mark_closest_miss(figure, days, multimodal_probability, WINDOW_COLORS["hormones"])
    for row in range(1, 7):
        figure.add_vline(x=current_day, line_width=1, line_dash="dot", line_color="rgba(238,242,255,0.55)", row=row, col=1)
    figure.update_xaxes(title_text="Cycle day", dtick=2, automargin=True, row=6, col=1)
    figure.update_yaxes(range=[-0.05, 1.05], row=5, col=1)
    figure.update_yaxes(
        categoryorder="array",
        categoryarray=list(WINDOW_LANES),
        row=6,
        col=1,
    )
    figure.update_layout(
        height=1100,
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.08, x=0),
        margin=dict(l=150, r=24, t=48, b=80),
        title=f"Day {current_day}",
        barmode="overlay",
    )
    _apply_chart_theme(figure)
    return figure


def _render(directory: Path) -> None:
    """Draw the same-day check or the window forecast from the saved tables."""
    st.set_page_config(page_title="Cycle read", layout="wide", initial_sidebar_state="expanded")
    if "page" not in st.session_state:
        st.session_state["page"] = "same_day"
    _render_header(st.session_state["page"])
    if st.session_state["page"] == "abnormality":
        st.markdown(
            """
            <style>
            section[data-testid="stSidebar"],
            [data-testid="stSidebarCollapsedControl"] { display: none !important; }
            </style>
            """,
            unsafe_allow_html=True,
        )
        _render_abnormality()
        return
    view_path = directory / "cycle_view.csv"
    prediction_path = directory / "predictions.csv"
    if not view_path.exists() or not prediction_path.exists():
        st.error("Missing saved results. Run python main.py, then open this page again.")
        return
    view, predictions = _read_saved_tables(
        str(view_path),
        str(prediction_path),
        view_path.stat().st_mtime,
        prediction_path.stat().st_mtime,
    )
    if view.empty or predictions.empty:
        st.error(f"The saved results have no {DISPLAY_MODEL_NAME} probabilities. Run python main.py again.")
        return
    participants = _sorted_ids(view["participant_id"])
    with st.sidebar:
        if st.session_state["page"] != "abnormality" and st.button("All cycles scores", width="stretch"):
            _open_accuracy(directory)
        st.header("Cycle")
        participant = st.selectbox("Participant", participants, format_func=lambda value: f"Participant {value}")
        participant_rows = view[view["participant_id"] == participant]
        cycle_ids = _sorted_ids(participant_rows["cycle_id"])
        cycle_labels = {
            cycle_id: f"Cycle {cycle_id} · {int(participant_rows.loc[participant_rows['cycle_id'] == cycle_id, 'cycle_day'].max())} days"
            for cycle_id in cycle_ids
        }
        cycle_id = st.selectbox("Cycle", cycle_ids, format_func=lambda value: cycle_labels[value])
        cycle = participant_rows[participant_rows["cycle_id"] == cycle_id].sort_values("cycle_day")
        cycle_length = int(cycle["cycle_day"].max())
        default_day = 8 if cycle_length >= 8 else max(1, cycle_length // 2)
        current_day = st.slider(
            "Day",
            min_value=1,
            max_value=cycle_length,
            value=default_day,
            key=f"day-{participant}-{cycle_id}",
        )
        if st.session_state["page"] == "forecast":
            st.caption("Move the cursor. Solid lines stop at that day. Dashed lines are the forecast after it.")
        else:
            st.caption("Move the cursor. The whole cycle stays on the chart.")
    days = [int(day) for day in cycle["cycle_day"].tolist()]
    if current_day not in days:
        current_day = max(day for day in days if day <= current_day)
    if st.session_state["page"] == "forecast":
        _render_forecast(directory, participant, cycle_id, cycle, days, current_day)
        return
    _render_same_day(cycle, predictions, participant, cycle_id, days, current_day, cycle_length)


def _render_header(page: str) -> None:
    """Draw the top bar. The active view is marked, and the other view is one click away."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500&display=swap');
        header[data-testid="stHeader"] { display: none; }
        html, body, .stApp, [data-testid="stAppViewContainer"],
        [data-testid="stMain"], [data-testid="stMainBlockContainer"] {
            background: #222124;
            color: #eef2ff;
            font-family: Outfit, "Avenir Next", "Segoe UI", sans-serif;
        }
        h1, h2, h3, [data-testid="stMarkdown"] p, [data-testid="stMarkdown"] li {
            font-family: Outfit, "Avenir Next", "Segoe UI", sans-serif;
            color: #eef2ff;
        }
        h1 { font-weight: 300 !important; letter-spacing: -0.03em; font-size: 2.6rem !important; }
        h2 { font-weight: 400 !important; letter-spacing: 0.04em; font-size: 0.95rem !important; text-transform: uppercase; color: #b7b4c2 !important; }
        [data-testid="stCaptionContainer"] p { color: #9d9aab; font-size: 0.95rem; line-height: 1.5; }
        [data-testid="stMetric"] {
            background: #2a292d;
            border: 1px solid rgba(238, 242, 255, 0.08);
            border-radius: 18px;
            padding: 14px 16px 10px 16px;
        }
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] * {
            color: #b7b4c2;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            font-size: 0.72rem;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            line-height: 1.35;
        }
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] * {
            font-weight: 300 !important;
            font-size: 1.45rem !important;
            line-height: 1.2 !important;
            color: #eef2ff;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }
        [data-testid="stMetricCaption"] { color: #9d9aab; }
        [data-baseweb="select"] > div {
            background: #2a292d !important;
            border-color: rgba(238, 242, 255, 0.14) !important;
            border-radius: 12px !important;
        }
        [data-testid="stSlider"] [role="group"] > div > div:first-child {
            filter: grayscale(1) brightness(2.3);
        }
        [data-testid="stSlider"] [role="group"] > div > div:nth-child(2) {
            background: #eef2ff !important;
        }
        section[data-testid="stSidebar"] {
            top: 72px;
            height: calc(100vh - 72px);
            background: #1c1b1e;
            border-right: 1px solid rgba(238, 242, 255, 0.08);
        }
        section[data-testid="stSidebar"] .stButton button {
            background: transparent;
            color: #eef2ff;
            border: 1px solid rgba(238, 242, 255, 0.28);
            border-radius: 999px;
        }
        section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p { color: #eef2ff; }
        .st-key-topnav {
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            z-index: 1000002;
            background: #222124;
            border-bottom: 1px solid rgba(238, 242, 255, 0.1);
            padding: 10px 32px 6px 32px;
        }
        .st-key-topnav .brand {
            font-family: Outfit, "Avenir Next", sans-serif;
            font-weight: 400;
            font-size: 22px;
            letter-spacing: -0.03em;
            color: #eef2ff;
            margin: 8px 0 0 0;
        }
        .st-key-topnav [data-testid="stBaseButton-primary"],
        .st-key-topnav [data-testid="stBaseButton-secondary"] {
            background: transparent;
            border: none;
            border-radius: 0;
            box-shadow: none;
            font-family: Outfit, "Avenir Next", sans-serif;
            font-weight: 400;
            font-size: 16px;
            padding-left: 0;
            padding-right: 0;
        }
        .st-key-topnav [data-testid="stBaseButton-primary"] {
            color: #eef2ff;
            border-bottom: 1px solid #eef2ff;
        }
        .st-key-topnav [data-testid="stBaseButton-secondary"] { color: #9d9aab; }
        .st-key-topnav button { white-space: nowrap; }
        [data-testid="stMainBlockContainer"] { padding-top: 5.5rem; }
        [data-testid="stDialog"] {
            background: #2a292d;
            color: #eef2ff;
        }
        .range-legend {
            display: flex;
            flex-wrap: wrap;
            gap: 8px 22px;
            align-items: center;
            margin: 2px 0 14px 0;
            color: #eef2ff;
            font-family: Outfit, "Avenir Next", sans-serif;
            font-size: 0.95rem;
        }
        .range-legend .range-title {
            width: 100%;
            color: #9d9aab;
            font-size: 0.78rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }
        .range-legend .swatch {
            display: inline-block;
            width: 14px;
            height: 14px;
            margin-right: 8px;
            border-radius: 3px;
            vertical-align: -2px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    with st.container(key="topnav"):
        brand, same_day, forecast, abnormality, _space = st.columns([1.05, 1.9, 1.75, 1.45, 0.35])
        brand.markdown('<p class="brand">Cycle read</p>', unsafe_allow_html=True)
        if same_day.button(
            "Is today a fertile day?",
            type="primary" if page == "same_day" else "secondary",
            key="nav-same-day",
        ):
            if page != "same_day":
                st.session_state["page"] = "same_day"
                st.rerun()
        if forecast.button(
            "Fertile window forecast",
            type="primary" if page == "forecast" else "secondary",
            key="nav-forecast",
        ):
            if page != "forecast":
                st.session_state["page"] = "forecast"
                st.rerun()
        if abnormality.button(
            "Abnormality detection",
            type="primary" if page == "abnormality" else "secondary",
            key="nav-abnormality",
        ):
            if page != "abnormality":
                st.session_state["page"] = "abnormality"
                st.rerun()


def _apply_chart_theme(figure: go.Figure) -> None:
    """Match the chart to the dark page: soft type, faint grid, no white panel."""
    figure.update_layout(
        paper_bgcolor="#222124",
        plot_bgcolor="#222124",
        font=dict(family="Outfit, Avenir Next, sans-serif", color="#eef2ff", size=13),
        title_font=dict(family="Outfit, Avenir Next, sans-serif", color="#eef2ff", size=18),
        legend=dict(font=dict(color="#eef2ff")),
    )
    figure.update_annotations(font=dict(family="Outfit, Avenir Next, sans-serif", color="#b7b4c2", size=12))
    figure.update_xaxes(
        gridcolor="rgba(238,242,255,0.08)",
        zerolinecolor="rgba(238,242,255,0.12)",
        linecolor="rgba(238,242,255,0.16)",
        tickfont=dict(color="#b7b4c2"),
        title_font=dict(color="#b7b4c2"),
    )
    figure.update_yaxes(
        gridcolor="rgba(238,242,255,0.08)",
        zerolinecolor="rgba(238,242,255,0.12)",
        linecolor="rgba(238,242,255,0.16)",
        tickfont=dict(color="#b7b4c2"),
        title_font=dict(color="#b7b4c2"),
    )


def _forecast_metric(table: pd.DataFrame, feature_set: str, horizon: str) -> pd.Series | None:
    """Pick one ridge forecast row for a feature set and a moment in the cycle."""
    if table.empty or "feature_set" not in table.columns or "horizon" not in table.columns:
        return None
    rows = table[(table["feature_set"] == feature_set) & (table["horizon"] == horizon)]
    if rows.empty:
        return None
    return rows.iloc[0]


def _miss_phrase(value: object) -> str:
    """Render a median ovulation-day miss as days."""
    number = float(value)
    if math.isnan(number):
        return "—"
    amount = f"{number:.0f}" if number.is_integer() else f"{number:.1f}"
    unit = "day" if number == 1 else "days"
    return f"{amount} {unit}"


def _forecast_within_one(predictions: pd.DataFrame, feature_set: str, horizon: str) -> str:
    """Share of ovulatory cycles whose forecast at this horizon is within one day."""
    group = predictions[predictions["feature_set"] == feature_set]
    if horizon == "day 3":
        chosen = group[group["cycle_day"] == 3]
    elif horizon == "day 8":
        chosen = group[group["cycle_day"] == 8]
    elif horizon == "day before ovulation":
        chosen = group[group["ovulation_day"].notna() & (group["cycle_day"] == group["ovulation_day"] - 1)]
    else:
        return "—"
    chosen = chosen[chosen["has_window"] == 1].drop_duplicates(["participant_id", "cycle_id"])
    if chosen.empty:
        return "—"
    error = (chosen["predicted_ovulation_day"] - chosen["ovulation_day"]).abs()
    return f"{float((error <= 1).mean()):.0%}"


def _render_same_day(
    cycle: pd.DataFrame,
    predictions: pd.DataFrame,
    participant: str,
    cycle_id: str,
    days: list[int],
    current_day: int,
    cycle_length: int,
) -> None:
    """Draw the same-day fertile call. The score on the cursor uses measurements through that day."""
    st.title("Is today a fertile day?")
    st.markdown(f"**Model: {DISPLAY_MODEL_NAME}**")
    st.caption(
        "Asks whether today is a fertile day, using only measurements through that day. "
        "Compares nightly wearables (skin temperature, resting heart rate, HRV, sleep) with the same signals plus urinary E3G, LH, and PdG. "
        "Uses causal within-subject baselines and cycle-level missing-data filters. "
        "A later cycle is scored by a model trained on the other women and on her finished cycles. "
        "Those finished cycles also supply her past E3G, LH, and PdG. "
        "Logistic regression, LightGBM, and a causal filter are scored on F2, missed fertile days, Brier score, and alert timing. "
        "LightGBM is the model shown. "
        "Dataset: McPhases based synthetic data."
    )
    series = {column: [_plot_value(value) for value in cycle[column].tolist()] for column in PLOTTED_COLUMNS}
    wearable_probability, _wearable_std = _aligned_probability(days, predictions, participant, cycle_id, "wearable")
    multimodal_probability, _hormone_std = _aligned_probability(days, predictions, participant, cycle_id, "multimodal")
    ovulation_values = cycle["ovulation_day"].dropna()
    ovulation_day = int(ovulation_values.iloc[0]) if not ovulation_values.empty else None
    age = _cycle_age(cycle)
    wearable_spans = fertile_call_spans(days, wearable_probability)
    hormone_spans = fertile_call_spans(days, multimodal_probability)
    truth_spans = true_window_spans(ovulation_day)
    today_index = days.index(current_day)
    st.write(
        describe_selected_day(
            current_day,
            cycle_length,
            wearable_probability[today_index],
            multimodal_probability[today_index],
            day_is_in_spans(current_day, truth_spans),
            ovulation_day is not None,
        )
    )
    wearable_note = no_alert_note(days, wearable_probability)
    hormone_note = no_alert_note(days, multimodal_probability)
    true_note = None if truth_spans else "No ovulation, so no true window"
    st.write(describe_windows(wearable_spans, truth_spans, hormone_spans, wearable_note, true_note, hormone_note))
    columns = st.columns(3)
    columns[0].metric("Wearables only", _call_label(wearable_probability[today_index]))
    columns[1].metric("Wearables + hormones", _call_label(multimodal_probability[today_index]))
    columns[2].metric("True window", _truth_label(current_day, truth_spans, ovulation_day is not None))
    legend = range_legend_html(age, ovulation_day)
    if legend:
        st.markdown(legend, unsafe_allow_html=True)
    figure = build_cycle_figure(
        days,
        series,
        wearable_probability,
        multimodal_probability,
        current_day,
        ovulation_day,
        age,
    )
    st.plotly_chart(figure, width="stretch")
    age_note = describe_age_range(age, ovulation_day)
    if age_note:
        st.caption(age_note)
    st.caption(
        "The score runs from 0 to 1. At 0.5 or above, that model calls the day fertile. "
        "The score on each day uses only measurements collected through that day. "
        "The three window rows stay on their own lines, so overlapping days do not mix colors."
    )


def _render_abnormality() -> None:
    """Show the three serum diagnosis models and how many of each diagnosis they caught."""
    st.title("Abnormality detection")
    comparison, per_class = _read_diagnosis_tables()
    if comparison is None or per_class is None:
        st.error("Missing the diagnosis scores. Run python main.py in abnormalities, then open this page again.")
        return
    best_model = str(comparison.loc[comparison["f2"].idxmax(), "model"])
    best_name = dict(DIAGNOSIS_MODELS).get(best_model, best_model)
    st.caption(
        "Asks which endocrine diagnosis a serum panel points to. "
        "The panel is LH, FSH, estradiol, testosterone, AMH, TSH, and prolactin, plus age. "
        "Logistic regression, LightGBM, and a random forest are trained leave-one-participant-out. "
        "A diagnosis held by only one participant is removed before training. "
        "The models are scored on macro F2, balanced accuracy, MCC, PR-AUC, ROC-AUC, and Brier, plus recall and precision for each diagnosis. "
        f"{best_name} has the highest F2. "
        "Dataset: data.mendeley.com — CC-BY 4.0."
    )
    _render_diagnosis_scores(comparison)
    st.plotly_chart(_diagnosis_rate_figure(per_class, "recall", "Recall", "Share of each diagnosis that was caught"), width="stretch")
    st.caption("Recall is the share of women with that diagnosis who were caught. Sensitivity is this same share.")
    st.plotly_chart(
        _diagnosis_rate_figure(per_class, "precision", "Precision", "Share of the named diagnoses that were correct"),
        width="stretch",
    )
    st.caption("Precision is the share of women given a diagnosis who actually have it.")


def _render_diagnosis_scores(comparison: pd.DataFrame) -> None:
    """Show the held-out ranking and probability scores for the three diagnosis models."""
    rows = (
        (
            "f2",
            "F2",
            "Across every held-out woman. A missed diagnosis counts more than an extra one. Higher is better.",
        ),
        (
            "balanced_accuracy",
            "Balanced accuracy",
            "Unweighted mean of the seven recalls. Higher is better.",
        ),
        (
            "mcc",
            "MCC",
            "Correlation between the true diagnosis and the one named by the model, from −1 to 1. Higher is better.",
        ),
        (
            "pr_auc",
            "PR-AUC",
            "Macro average precision. Of the women ranked highest for a diagnosis, how many have it. Higher is better.",
        ),
        (
            "roc_auc",
            "ROC-AUC",
            "Macro chance that a woman with a diagnosis is ranked above a woman without it. Higher is better.",
        ),
        (
            "brier",
            "Brier",
            "Average sum of squared gaps between the seven probabilities and the true diagnosis. Lower is better.",
        ),
    )
    header = st.columns([2.2, 1, 1, 1])
    for column, (_model, name) in zip(header[1:], DIAGNOSIS_MODELS):
        column.markdown(f"**{name}**")
    for key, label, note in rows:
        row = st.columns([2.2, 1, 1, 1])
        row[0].markdown(f"**{label}**")
        row[0].caption(note)
        for column, (model, _name) in zip(row[1:], DIAGNOSIS_MODELS):
            matched = comparison.loc[comparison["model"] == model]
            column.markdown(f"**{_diagnosis_score(matched, key)}**")


def _diagnosis_score(row: pd.DataFrame, column: str) -> str:
    """Format one saved diagnosis score to three decimals."""
    if row.empty or column not in row.columns:
        return "—"
    value = float(row[column].iloc[0])
    if math.isnan(value):
        return "—"
    return f"{value:.3f}"


def _diagnosis_rate_figure(per_class: pd.DataFrame, column: str, axis_title: str, title: str) -> go.Figure:
    """Grouped per-diagnosis rate for the three models. The single-row class is left off the axis."""
    shown = per_class.loc[per_class["diagnosis"] != "Other"]
    figure = go.Figure()
    for model, name in DIAGNOSIS_MODELS:
        rows = shown.loc[shown["model"] == model]
        figure.add_trace(
            go.Bar(
                name=name,
                orientation="h",
                y=[DIAGNOSIS_SHORT.get(label, label) for label in rows["diagnosis"]],
                x=rows[column],
                hovertemplate="%{y}<br>" + name + " " + axis_title.lower() + " %{x:.1%}<extra></extra>",
            )
        )
    figure.update_layout(
        barmode="group",
        height=460,
        xaxis=dict(title=axis_title, range=[0, 1.05], tickformat=".0%"),
        yaxis=dict(autorange="reversed"),
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0),
        margin=dict(l=150, r=24, t=36, b=70),
        title=title,
    )
    _apply_chart_theme(figure)
    return figure


def _read_diagnosis_tables() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Load the saved serum-model scores. Missing files mean the page cannot draw them."""
    directory = Path(__file__).resolve().parent.parent / "abnormalities" / "results"
    comparison_path = directory / "lopo_model_comparison.csv"
    per_class_path = directory / "per_class_metrics.csv"
    if not comparison_path.exists() or not per_class_path.exists():
        return None, None
    comparison = _read_csv(str(comparison_path), comparison_path.stat().st_mtime)
    per_class = _read_csv(str(per_class_path), per_class_path.stat().st_mtime)
    return comparison, per_class


def _render_forecast(
    directory: Path,
    participant: str,
    cycle_id: str,
    cycle: pd.DataFrame,
    days: list[int],
    current_day: int,
) -> None:
    """Draw the ridge forecast for the selected person and day."""
    st.title("Fertile window forecast")
    st.markdown("**When is the fertile window?**")
    st.markdown(f"**Model: {FORECAST_MODEL_NAME}**")
    st.caption(
        "Asks when the fertile window will fall, for wearables alone and for wearables plus hormones. "
        "Ridge regression predicts the ovulation day. A later cycle is trained on the other women and on her finished cycles. "
        "The first guessed ovulation day blends her finished cycles with the other women. With no finished cycle, it uses their average alone. "
        "Measurements through today can still move the first guessed ovulation day. The window is the six days ending on the predicted ovulation day. The expected curves blend her finished cycles with the other women, and more of her cycles pull that shape toward her. "
        "A survival model was compared. Ridge was more accurate overall and is the model shown. "
        "Dataset: McPhases based synthetic data."
    )
    forecast_path = directory / "forecast_predictions.csv"
    trajectory_path = directory / "forecast_trajectories.csv"
    if not forecast_path.exists() or not trajectory_path.exists():
        st.error("Missing the forecast. Run python forecast.py, then open this page again.")
        return
    forecast, trajectories = _read_forecast_tables(
        str(forecast_path),
        str(trajectory_path),
        forecast_path.stat().st_mtime,
        trajectory_path.stat().st_mtime,
    )
    if forecast.empty:
        st.error(f"The saved forecast has no {FORECAST_MODEL_NAME} rows. Run python forecast.py again.")
        return
    ovulation_values = cycle["ovulation_day"].dropna()
    ovulation_day = int(ovulation_values.iloc[0]) if not ovulation_values.empty else None
    age = _cycle_age(cycle)
    wearable_span = forecast_window(forecast, participant, cycle_id, "wearable", current_day)
    hormone_span = forecast_window(forecast, participant, cycle_id, "multimodal", current_day)
    truth_spans = true_window_spans(ovulation_day)
    axis = _forecast_axis(days, trajectories, participant, cycle_id, current_day, [wearable_span, hormone_span])
    observed = {
        column: _observed_through_today(axis, days, [_plot_value(value) for value in cycle[column].tolist()], current_day)
        for column in PLOTTED_COLUMNS
    }
    wearable_forecast = _forecast_curves(axis, trajectories, participant, cycle_id, "wearable", current_day, observed)
    hormone_forecast = _forecast_curves(axis, trajectories, participant, cycle_id, "multimodal", current_day, observed)
    st.write(describe_forecast(current_day, wearable_span, hormone_span, truth_spans))
    columns = st.columns(3)
    columns[0].metric("Wearables only", _span_text(wearable_span))
    columns[0].caption(forecast_certainty(forecast, participant, "wearable", current_day))
    columns[1].metric("Wearables + hormones", _span_text(hormone_span))
    columns[1].caption(forecast_certainty(forecast, participant, "multimodal", current_day))
    columns[2].metric("True window", _span_text(truth_spans[0] if truth_spans else None))
    columns[2].caption("Labeled from the LH surge and the PdG rise." if truth_spans else "No ovulation, so no true window.")
    legend = range_legend_html(age, ovulation_day)
    if legend:
        st.markdown(legend, unsafe_allow_html=True)
    figure = build_forecast_figure(
        axis,
        observed,
        wearable_forecast,
        hormone_forecast,
        current_day,
        [wearable_span] if wearable_span else [],
        truth_spans,
        [hormone_span] if hormone_span else [],
        age,
        ovulation_day,
    )
    st.plotly_chart(figure, width="stretch")
    age_note = describe_age_range(age, ovulation_day)
    if age_note:
        st.caption(age_note)
    st.caption(
        "Blue dashes follow the wearables-only forecast. Yellow dashes follow wearables plus hormones. "
        "Each window is the six days ending on the ovulation day predicted from measurements through today. "
        "The certainty is how often that forecast, on this cycle day, landed within one day for the other participants."
    )


@st.dialog("All cycles scores", width="large")
def _open_accuracy(directory: Path) -> None:
    """Open the all-cycle comparison for the view selected in the header."""
    if st.session_state.get("page") == "forecast":
        _show_forecast_accuracy(directory)
        return
    _show_accuracy(directory)


def _show_forecast_accuracy(directory: Path) -> None:
    """Show how the two forecasts compare across every held-out cycle."""
    metrics_path = directory / "forecast_metrics.csv"
    if not metrics_path.exists():
        st.info("No saved forecast comparison yet. Run python forecast.py, then open this again.")
        return
    prediction_path = directory / "forecast_predictions.csv"
    metrics = _read_csv(str(metrics_path), metrics_path.stat().st_mtime)
    predictions = (
        _read_csv(str(prediction_path), prediction_path.stat().st_mtime) if prediction_path.exists() else None
    )
    table = forecast_accuracy_comparison(metrics, predictions)
    if table.empty:
        st.info(f"The saved forecast has no {FORECAST_MODEL_NAME} scores. Run python forecast.py again.")
        return
    st.caption(
        f"{FORECAST_MODEL_NAME} scores, counted over every cycle. "
        "A later cycle is trained on the other women and on her finished cycles. "
        "The first guessed ovulation day blends those finished cycles with the other women, then shifts by age."
    )
    header = st.columns([2.4, 1, 1])
    header[1].markdown("**Wearables only**")
    header[2].markdown("**Wearables + hormones**")
    for record in table.to_dict("records"):
        row = st.columns([2.4, 1, 1])
        row[0].markdown(f"**{record['Measure']}**")
        row[0].caption(record["How to read it"])
        row[1].markdown(f"**{record['Wearables only']}**")
        row[2].markdown(f"**{record['Wearables + hormones']}**")


def _show_accuracy(directory: Path) -> None:
    """Show how the two detectors compare across every saved cycle."""
    metrics_path = directory / "metrics.csv"
    if not metrics_path.exists():
        st.info("No saved comparison yet. Run python main.py, then open this again.")
        return
    separation_path = directory / "separation.csv"
    metrics = _read_csv(str(metrics_path), metrics_path.stat().st_mtime)
    separation = (
        _read_csv(str(separation_path), separation_path.stat().st_mtime) if separation_path.exists() else None
    )
    table = accuracy_comparison(metrics, separation)
    if table.empty:
        st.info(f"The saved comparison has no {DISPLAY_MODEL_NAME} scores. Run python main.py again.")
        return
    st.caption(
        f"{DISPLAY_MODEL_NAME} scores, the same model as the chart. F2 and the score error are the unweighted mean across women. "
        "A later cycle is trained on the other women and on her finished cycles. Age is included. A day is called fertile at 0.5."
    )
    header = st.columns([2.4, 1, 1])
    header[1].markdown("**Wearables only**")
    header[2].markdown("**Wearables + hormones**")
    for record in table.to_dict("records"):
        row = st.columns([2.4, 1, 1])
        row[0].markdown(f"**{record['Measure']}**")
        row[0].caption(record["How to read it"])
        row[1].markdown(f"**{record['Wearables only']}**")
        row[2].markdown(f"**{record['Wearables + hormones']}**")


@st.cache_data
def _read_csv(path: str, modified: float) -> pd.DataFrame:
    """Load one result table. The modification time refreshes the cache."""
    _ = modified
    return pd.read_csv(path)


@st.cache_data
def _read_saved_tables(
    view_path: str,
    prediction_path: str,
    view_mtime: float,
    prediction_mtime: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the two result tables. The modification times refresh the cache."""
    _ = (view_mtime, prediction_mtime)
    return prepare_tables(pd.read_csv(view_path), pd.read_csv(prediction_path))


@st.cache_data
def _read_forecast_tables(
    prediction_path: str,
    trajectory_path: str,
    prediction_mtime: float,
    trajectory_mtime: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the ridge forecast and its expected curves. The modification times refresh the cache."""
    _ = (prediction_mtime, trajectory_mtime)
    return prepare_forecast_tables(pd.read_csv(prediction_path), pd.read_csv(trajectory_path))


def _cast_forecast_ids(frame: pd.DataFrame) -> pd.DataFrame:
    """Cast participant and cycle ids to text and cycle days to integers."""
    copied = frame.copy()
    copied["participant_id"] = copied["participant_id"].map(_id_text)
    copied["cycle_id"] = copied["cycle_id"].map(_id_text)
    copied["cycle_day"] = copied["cycle_day"].astype(int)
    if "as_of_day" in copied.columns:
        copied["as_of_day"] = copied["as_of_day"].astype(int)
    return copied


def _span_text(span: tuple[int, int] | None) -> str:
    """Render one inclusive day span, or a dash when there is none."""
    if span is None:
        return "—"
    start, end = span
    return str(start) if start == end else f"{start}–{end}"


def _forecast_axis(
    cycle_days: list[int],
    trajectories: pd.DataFrame,
    participant_id: str,
    cycle_id: str,
    as_of: int,
    spans: list[tuple[int, int] | None],
) -> list[int]:
    """Cover the observed cycle and any forecast day still ahead of the cursor."""
    subset = trajectories[
        (trajectories["participant_id"] == participant_id)
        & (trajectories["cycle_id"] == cycle_id)
        & (trajectories["as_of_day"] == as_of)
    ]
    last = max(cycle_days) if cycle_days else as_of
    if not subset.empty:
        last = max(last, int(subset["cycle_day"].max()))
    for span in spans:
        if span is not None:
            last = max(last, span[1])
    first = min(cycle_days) if cycle_days else 1
    return list(range(first, last + 1))


def _observed_through_today(
    axis: list[int],
    cycle_days: list[int],
    values: list[float | None],
    current_day: int,
) -> list[float | None]:
    """Keep measurements on or before the cursor and leave the days ahead empty."""
    lookup = dict(zip(cycle_days, values))
    return [lookup.get(day) if day <= current_day else None for day in axis]


def _forecast_curves(
    axis: list[int],
    trajectories: pd.DataFrame,
    participant_id: str,
    cycle_id: str,
    feature_set: str,
    as_of: int,
    observed: dict[str, list[float | None]],
) -> dict[str, list[float | None]]:
    """Expected level on each day after the cursor, joined to today's measurement."""
    subset = trajectories[
        (trajectories["participant_id"] == participant_id)
        & (trajectories["cycle_id"] == cycle_id)
        & (trajectories["feature_set"] == feature_set)
        & (trajectories["as_of_day"] == as_of)
    ]
    curves: dict[str, list[float | None]] = {}
    today_index = axis.index(as_of) if as_of in axis else None
    for column in PLOTTED_COLUMNS:
        lookup = {
            int(day): _plot_value(value)
            for day, value in zip(subset["cycle_day"], subset[column])
        } if column in subset.columns else {}
        values: list[float | None] = []
        for day in axis:
            if day < as_of:
                values.append(None)
            elif day == as_of:
                values.append(observed[column][today_index] if today_index is not None else None)
            else:
                values.append(lookup.get(day))
        curves[column] = values
    return curves


def _results_directory(results_dir: str | Path | None) -> Path:
    """Resolve the results folder from the argument, the environment, or the project directory."""
    if results_dir is not None:
        return Path(results_dir)
    override = os.environ.get("MCPHASES_RESULTS")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent / "results"


def _inside_streamlit() -> bool:
    """True when this process is a Streamlit script rerun."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except ImportError:
        return False
    return get_script_run_ctx() is not None


def _id_text(value: object) -> str:
    """Render 1 and 1.0 as the same participant id."""
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return str(int(value))
    text = str(value)
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def _sorted_ids(values: pd.Series) -> list[str]:
    """Sort numeric ids numerically and other ids alphabetically."""
    unique = list(dict.fromkeys(values.tolist()))

    def sort_key(value: str) -> tuple[int, object]:
        return (0, int(value)) if value.isdigit() else (1, value)

    return sorted(unique, key=sort_key)


def _cycle_age(cycle: pd.DataFrame) -> float | None:
    """Age for this cycle, or None when the saved view has no age column."""
    if "age" not in cycle.columns:
        return None
    values = cycle["age"].dropna()
    if values.empty:
        return None
    return float(values.iloc[0])


def _range_legend_items(bracket: str, ovulation_day: int | None) -> list[tuple[str, str]]:
    """Swatch color and label for each hormone range in this age bracket."""
    if bracket == "perimenopause":
        return [
            (LINE_COLORS["e3g"], "E3G up to 600 ng/mL"),
            (LINE_COLORS["lh"], "LH 15–40 mIU/mL"),
            (LINE_COLORS["pdg"], "PdG under 3 µg/mL"),
        ]
    if bracket == "postmenopause":
        return [
            (LINE_COLORS["e3g"], "E3G under 30 ng/mL"),
            (LINE_COLORS["lh"], "LH 15–65 mIU/mL"),
            (LINE_COLORS["pdg"], "PdG under 2 µg/mL"),
        ]
    if ovulation_day is None:
        return [
            (LINE_COLORS["e3g"], "E3G 20–100 ng/mL"),
            (LINE_COLORS["lh"], "LH 2–12 mIU/mL"),
            (LINE_COLORS["pdg"], "PdG under 3 µg/mL"),
        ]
    return [
        (LINE_COLORS["e3g"], "E3G 20–100 ng/mL, peak 150–400"),
        (LINE_COLORS["lh"], "LH 2–12 mIU/mL, surge 15–80"),
        (LINE_COLORS["pdg"], "PdG under 3 µg/mL, then 5–30"),
    ]


def _cycling_bounds(hormone: str, day: int, ovulation_day: int | None) -> tuple[float, float]:
    """Urinary range for a cycling bracket. Adolescence uses the same adult numbers."""
    if hormone == "lh":
        if ovulation_day is not None and day == ovulation_day - 1:
            return 15.0, 80.0
        return 2.0, 12.0
    if hormone == "e3g":
        if ovulation_day is not None and ovulation_day - 3 <= day <= ovulation_day - 1:
            return 150.0, 400.0
        return 20.0, 100.0
    if ovulation_day is not None and day > ovulation_day:
        return 5.0, 30.0
    return 0.0, 3.0


def _add_age_ranges(
    figure: go.Figure,
    days: list[int],
    age: float | None,
    ovulation_day: int | None,
) -> None:
    """Shade the usual urinary range on the E3G, LH, and PdG panels."""
    if age is None or math.isnan(age) or not days:
        return
    bracket = age_bracket(age)
    for hormone, row in HORMONE_RANGE_ROWS.items():
        bounds = [hormone_bounds(hormone, day, bracket, ovulation_day) for day in days]
        upper = [high for _low, high in bounds]
        lower = [low for low, _high in bounds]
        figure.add_trace(
            go.Scatter(
                x=days,
                y=upper,
                mode="lines",
                line=dict(width=0, shape="hv"),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=row,
            col=1,
        )
        figure.add_trace(
            go.Scatter(
                x=days,
                y=lower,
                mode="lines",
                line=dict(width=0, shape="hv"),
                fill="tonexty",
                fillcolor=HORMONE_RANGE_FILL[hormone],
                hoverinfo="skip",
                showlegend=False,
            ),
            row=row,
            col=1,
        )


def _plot_value(value: object) -> float | None:
    """Convert a table cell to a float, leaving missing cells as gaps."""
    if value is None or pd.isna(value):
        return None
    return float(value)


def _aligned_probability(
    days: list[int],
    predictions: pd.DataFrame,
    participant_id: str,
    cycle_id: str,
    feature_set: str,
) -> tuple[list[float | None], list[float | None]]:
    """Line the saved causal probability up with this cycle's days."""
    subset = predictions[
        (predictions["participant_id"] == participant_id)
        & (predictions["cycle_id"] == cycle_id)
        & (predictions["feature_set"] == feature_set)
    ].drop_duplicates("cycle_day")
    table = subset.set_index("cycle_day")
    probabilities: list[float | None] = []
    stds: list[float | None] = []
    for day in days:
        if day not in table.index:
            probabilities.append(None)
            stds.append(None)
            continue
        probabilities.append(_plot_value(table.at[day, "probability"]))
        stds.append(_plot_value(table.at[day, "probability_std"]) if "probability_std" in table.columns else None)
    return probabilities, stds


def _add_series(
    figure: go.Figure,
    days: list[int],
    values: list[float | None],
    name: str,
    color: str,
    row: int,
    hover: str,
    markers: bool,
    showlegend: bool = True,
    dash: str | None = None,
) -> None:
    """Add one line. Missing values stay as gaps. A dash draws a forecast."""
    line = dict(color=color, width=2)
    if dash:
        line["dash"] = dash
    figure.add_trace(
        go.Scatter(
            x=days,
            y=values,
            mode="lines+markers" if markers else "lines",
            name=name,
            legendgroup=name,
            showlegend=showlegend,
            line=line,
            marker=dict(size=5),
            hovertemplate=hover,
            connectgaps=False,
        ),
        row=row,
        col=1,
    )


def _add_threshold(figure: go.Figure, days: list[int]) -> None:
    """Draw the line where a score starts counting as a fertile day."""
    if not days:
        return
    figure.add_trace(
        go.Scatter(
            x=[days[0], days[-1]],
            y=[ALERT_THRESHOLD, ALERT_THRESHOLD],
            mode="lines",
            name="Called fertile at 0.5",
            line=dict(color="#666666", width=1, dash="dash"),
            hoverinfo="skip",
        ),
        row=5,
        col=1,
    )


def _mark_closest_miss(
    figure: go.Figure,
    days: list[int],
    probabilities: list[float | None],
    color: str,
) -> None:
    """Mark the closest day when a score never reaches 0.5."""
    if no_alert_note(days, probabilities) is None:
        return
    peak = highest_score(days, probabilities)
    if peak is None:
        return
    day, score = peak
    figure.add_trace(
        go.Scatter(
            x=[day],
            y=[score],
            mode="markers+text",
            text=["No alert"],
            textposition="bottom center" if score >= 0.35 else "top center",
            textfont=dict(color=color, size=12),
            marker=dict(symbol="diamond", size=11, color=color, line=dict(width=1, color=color)),
            name="No alert",
            showlegend=False,
            hovertemplate=f"No alert<br>Day {day}<br>Highest score {score:.2f}<extra></extra>",
        ),
        row=5,
        col=1,
    )


def _add_window_lanes(
    figure: go.Figure,
    days: list[int],
    wearable_spans: list[tuple[int, int]],
    true_spans: list[tuple[int, int]],
    hormone_spans: list[tuple[int, int]],
    lane_notes: dict[str, str | None],
    panel: int = 6,
) -> None:
    """Draw each fertile window on its own row so the colors never blend."""
    lanes = (
        ("Wearables only", WINDOW_COLORS["wearable"], wearable_spans),
        ("True window", WINDOW_COLORS["truth"], true_spans),
        ("Wearables + hormones", WINDOW_COLORS["hormones"], hormone_spans),
    )
    label_day = days[0] if days else 1
    for lane, color, spans in lanes:
        figure.add_trace(
            go.Scatter(x=[None], y=[lane], mode="markers", marker_opacity=0, hoverinfo="skip", showlegend=False),
            row=panel,
            col=1,
        )
        note = lane_notes.get(lane)
        if note and not spans:
            figure.add_trace(
                go.Scatter(
                    x=[label_day],
                    y=[lane],
                    mode="text",
                    text=[note],
                    textposition="middle right",
                    textfont=dict(color=color, size=13),
                    showlegend=False,
                    hoverinfo="skip",
                    cliponaxis=False,
                ),
                row=panel,
                col=1,
            )
        for start, end in spans:
            figure.add_trace(
                go.Bar(
                    x=[end - start + 1],
                    y=[lane],
                    base=[start - 0.5],
                    orientation="h",
                    marker_color=color,
                    name=lane,
                    hovertemplate=f"{lane}: days {start}–{end}<extra></extra>",
                    showlegend=False,
                ),
                row=panel,
                col=1,
            )


def _call_label(probability: float | None) -> str:
    """Turn one day's score into Fertile or Not fertile."""
    if probability is None:
        return "No score"
    if probability >= ALERT_THRESHOLD:
        return f"Fertile ({probability:.2f})"
    return f"Not fertile ({probability:.2f})"


def _call_phrase(name: str, probability: float | None) -> str:
    """Write one model's call for the selected day."""
    if probability is None:
        return f"{name} has no score for this day."
    call = "fertile" if probability >= ALERT_THRESHOLD else "not fertile"
    return f"{name} calls it {call} (score {probability:.2f})."


def _truth_label(day: int, spans: list[tuple[int, int]], has_ovulation: bool) -> str:
    """Say whether the selected day sits in the labeled fertile window."""
    if not has_ovulation:
        return "No ovulation"
    if day_is_in_spans(day, spans):
        return "Inside"
    return "Outside"


def _require_aligned(
    days: list[int],
    series: dict[str, list[float | None]],
    wearable_probability: list[float | None],
    multimodal_probability: list[float | None],
) -> None:
    """Reject series that are not one value per plotted day."""
    expected = len(days)
    groups = [wearable_probability, multimodal_probability, *series.values()]
    for values in groups:
        if len(values) != expected:
            raise ValueError(f"Expected {expected} values, found {len(values)}")
