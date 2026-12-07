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
    """Cast ids to text and keep one causal-filter probability per day and feature set."""
    view = view.copy()
    predictions = predictions.copy()
    for frame in (view, predictions):
        frame["participant_id"] = frame["participant_id"].map(_id_text)
        frame["cycle_id"] = frame["cycle_id"].map(_id_text)
        frame["cycle_day"] = frame["cycle_day"].astype(int)
    causal = predictions[predictions["model"] == "causal_filter"].copy()
    return view, causal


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
            "One number for catching fertile days while limiting extra alerts. Misses count more than extra alerts. Higher is better.",
        ),
        _comparison_row(
            "Score error",
            _score(wearable["brier"]),
            _score(hormones["brier"]),
            "Average squared gap between the score and the truth: 1 on a fertile day, 0 otherwise. Lower is better.",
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


def _metric_row(table: pd.DataFrame | None, feature_set: str) -> pd.Series | None:
    """Pick the smoothed causal-filter row for one feature set."""
    if table is None or table.empty or "feature_set" not in table.columns:
        return None
    rows = table[table["feature_set"] == feature_set]
    if "model" in rows.columns:
        rows = rows[rows["model"] == "causal_filter"]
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
        figure.add_vline(x=current_day, line_width=1, line_dash="dot", line_color="#222222", row=row, col=1)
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
    return figure


def _render(directory: Path) -> None:
    """Draw the participant, cycle, and cycle-day controls from the saved tables."""
    st.set_page_config(page_title="Is today a fertile day?", layout="wide")
    st.title("Is today a fertile day?")
    st.caption("The cursor marks one day. Its score uses only the measurements collected through that day.")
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
        st.error("The saved results have no causal-filter probabilities. Run python main.py again.")
        return
    participants = _sorted_ids(view["participant_id"])
    with st.sidebar:
        if st.button("All cycles scores", width="stretch"):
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
        st.caption("Move the cursor. The whole cycle stays on the chart.")
    days = [int(day) for day in cycle["cycle_day"].tolist()]
    if current_day not in days:
        current_day = max(day for day in days if day <= current_day)
    series = {column: [_plot_value(value) for value in cycle[column].tolist()] for column in PLOTTED_COLUMNS}
    wearable_probability, _wearable_std = _aligned_probability(days, predictions, participant, cycle_id, "wearable")
    multimodal_probability, _hormone_std = _aligned_probability(days, predictions, participant, cycle_id, "multimodal")
    ovulation_values = cycle["ovulation_day"].dropna()
    ovulation_day = int(ovulation_values.iloc[0]) if not ovulation_values.empty else None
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
    figure = build_cycle_figure(
        days,
        series,
        wearable_probability,
        multimodal_probability,
        current_day,
        ovulation_day,
    )
    st.plotly_chart(figure, width="stretch")
    st.caption(
        "The score runs from 0 to 1. At 0.5 or above, that model calls the day fertile. "
        "The score on each day uses only measurements collected through that day. "
        "The three window rows stay on their own lines, so overlapping days do not mix colors."
    )


@st.dialog("All cycles scores", width="large")
def _open_accuracy(directory: Path) -> None:
    """Open the all-cycle comparison in its own window."""
    _show_accuracy(directory)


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
        st.info("The saved comparison has no smoothed scores. Run python main.py again.")
        return
    st.caption(
        "Same smoothed scores as the chart, counted over every cycle. A day is called fertile at 0.5."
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
) -> None:
    """Add one solid line. Missing values stay as gaps."""
    figure.add_trace(
        go.Scatter(
            x=days,
            y=values,
            mode="lines+markers" if markers else "lines",
            name=name,
            legendgroup=name,
            showlegend=showlegend,
            line=dict(color=color, width=2),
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
            row=6,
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
                row=6,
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
                row=6,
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
