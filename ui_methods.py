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

# Same daily variance added by apply_causal_filter when a day is not observed.
PROCESS_NOISE = 0.04
ALERT_THRESHOLD = 0.5
PLOTTED_COLUMNS = ["e3g", "lh", "pdg", "skin_temp_z", "rhr_z", "hrv_z"]
GROUND_TRUTH_COLOR = "rgba(46, 160, 67, 0.28)"
HORMONE_WINDOW_COLOR = "rgba(250, 204, 21, 0.55)"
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


def expected_by_cycle_day(view: pd.DataFrame, participant_id: str, columns: list[str]) -> pd.DataFrame:
    """Median of each cycle day across other participants. This cycle is excluded."""
    others = view[view["participant_id"] != participant_id]
    usable = [column for column in columns if column in others.columns]
    if others.empty or not usable:
        return pd.DataFrame(columns=usable)
    return others.groupby("cycle_day", sort=True)[usable].median()


def describe_cycle_day(current_day: int, cycle_length: int, ovulation_day: int | None) -> str:
    """Explain the solid lines, the dashed forecast, and when the true window is shown."""
    if ovulation_day is None:
        lead = (
            f"Day {current_day} of {cycle_length}. "
            "This cycle has no confirmed ovulation, so no fertile window is shown."
        )
    elif current_day > ovulation_day:
        start = max(1, ovulation_day - 5)
        lead = (
            f"Day {current_day} of {cycle_length}, past ovulation on day {ovulation_day}. "
            f"The green band is the true fertile window, days {start}–{ovulation_day}."
        )
    else:
        lead = (
            f"Day {current_day} of {cycle_length}. "
            "The true fertile window stays hidden until the scrubber passes ovulation."
        )
    if current_day >= cycle_length:
        tail = " Solid lines use the measurements collected on each day."
    else:
        tail = (
            " Solid lines are measurements through today. "
            "Dashed lines are the usual value for that cycle day among other participants. "
            "The shaded band is one standard deviation around today's fertile probability "
            "and widens on later days."
        )
    return lead + tail


def describe_model_calls(wearable_spans: list[tuple[int, int]], hormone_spans: list[tuple[int, int]]) -> str:
    """Name the yellow hormone-model window and the wearable-only days at or above 0.5."""
    return (
        f"The yellow band is the hormone model window through today: {format_spans(hormone_spans)}. "
        f"Wearable only is at or above 0.5 on {format_spans(wearable_spans)}."
    )


def fertile_call_spans(
    days: list[int],
    probabilities: list[float | None],
    current_day: int,
    threshold: float = ALERT_THRESHOLD,
) -> list[tuple[int, int]]:
    """Group days up through today whose probability is at or above the alert threshold."""
    spans: list[tuple[int, int]] = []
    start: int | None = None
    previous: int | None = None
    for day, probability in zip(days, probabilities):
        called = day <= current_day and probability is not None and probability >= threshold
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


def build_cycle_figure(
    days: list[int],
    series: dict[str, list[float | None]],
    template: dict[str, list[float | None]],
    wearable_probability: list[float | None],
    wearable_std: list[float | None],
    multimodal_probability: list[float | None],
    multimodal_std: list[float | None],
    current_day: int,
    ovulation_day: int | None,
    process_noise: float = PROCESS_NOISE,
) -> go.Figure:
    """Plot measurements through day t and a forecast that ignores this cycle's later rows."""
    _require_aligned(days, series, template, wearable_probability, multimodal_probability)
    figure = make_subplots(
        rows=5,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.045,
        row_heights=[0.16, 0.16, 0.16, 0.22, 0.30],
        subplot_titles=(
            "E3G (ng/mL)",
            "LH (mIU/mL)",
            "PdG (µg/mL)",
            "Wearables (within-person z-score)",
            "Fertile-day probability",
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
        observed, forecast = _split_observed_and_forecast(
            days,
            series.get(column, [None] * len(days)),
            template.get(column, [None] * len(days)),
            current_day,
        )
        _add_series(
            figure,
            days,
            observed,
            LINE_NAMES[column],
            LINE_COLORS[column],
            "solid",
            row,
            hover,
            markers=row < 4,
        )
        _add_series(
            figure,
            days,
            forecast,
            f"{LINE_NAMES[column]} expected",
            LINE_COLORS[column],
            "dash",
            row,
            hover,
            markers=False,
            showlegend=False,
        )
    _add_probability(figure, days, wearable_probability, wearable_std, "wearable", current_day, process_noise)
    _add_probability(figure, days, multimodal_probability, multimodal_std, "multimodal", current_day, process_noise)
    _add_threshold(figure, days)
    past_ovulation = ovulation_day is not None and current_day > ovulation_day
    if past_ovulation and ovulation_day is not None:
        _add_ground_truth(figure, ovulation_day)
        _add_call_strips(figure, days, wearable_probability, current_day, "wearable")
    _add_hormone_window(figure, days, multimodal_probability, current_day)
    for row in range(1, 6):
        figure.add_vline(x=current_day, line_width=1, line_dash="dot", line_color="#222222", row=row, col=1)
    figure.update_xaxes(title_text="Cycle day", dtick=1, row=5, col=1)
    figure.update_yaxes(range=[-0.28, 1.22], row=5, col=1)
    figure.update_layout(
        height=980,
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.08, x=0),
        margin=dict(l=60, r=24, t=48, b=120),
        title=f"Through cycle day {current_day}",
    )
    return figure


def _render(directory: Path) -> None:
    """Draw the participant, cycle, and cycle-day controls from the saved tables."""
    st.set_page_config(page_title="mcPHASES cycle forecast", layout="wide")
    st.title("mcPHASES cycle forecast")
    st.caption("Passive wearables compared with the same signals plus urinary E3G, LH, and PdG.")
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
            "Current cycle day",
            min_value=1,
            max_value=cycle_length,
            value=default_day,
            key=f"day-{participant}-{cycle_id}",
        )
        st.caption("The forecast uses other participants' typical value for each later cycle day.")
    days = [int(day) for day in cycle["cycle_day"].tolist()]
    if current_day not in days:
        current_day = max(day for day in days if day <= current_day)
    template_frame = expected_by_cycle_day(view, participant, PLOTTED_COLUMNS).reindex(days)
    series = {column: [_plot_value(value) for value in cycle[column].tolist()] for column in PLOTTED_COLUMNS}
    template = {
        column: [_plot_value(value) for value in template_frame[column].tolist()]
        if column in template_frame.columns
        else [None] * len(days)
        for column in PLOTTED_COLUMNS
    }
    wearable_probability, wearable_std = _aligned_probability(days, predictions, participant, cycle_id, "wearable")
    multimodal_probability, multimodal_std = _aligned_probability(days, predictions, participant, cycle_id, "multimodal")
    ovulation_values = cycle["ovulation_day"].dropna()
    ovulation_day = int(ovulation_values.iloc[0]) if not ovulation_values.empty else None
    past_ovulation = ovulation_day is not None and current_day > ovulation_day
    wearable_spans = fertile_call_spans(days, wearable_probability, current_day)
    hormone_spans = fertile_call_spans(days, multimodal_probability, current_day)
    st.write(describe_cycle_day(current_day, cycle_length, ovulation_day))
    st.write(describe_model_calls(wearable_spans, hormone_spans))
    today_index = days.index(current_day)
    columns = st.columns(4 if past_ovulation else 3)
    columns[0].metric("Wearable P(fertile)", _format_probability(wearable_probability[today_index]))
    columns[1].metric("Hormones P(fertile)", _format_probability(multimodal_probability[today_index]))
    hormone_today = multimodal_probability[today_index]
    columns[2].metric(
        "Hormone model today",
        "Fertile" if hormone_today is not None and hormone_today >= ALERT_THRESHOLD else "Not fertile",
    )
    if past_ovulation and ovulation_day is not None:
        columns[3].metric("True window", f"days {max(1, ovulation_day - 5)}–{ovulation_day}")
    figure = build_cycle_figure(
        days,
        series,
        template,
        wearable_probability,
        wearable_std,
        multimodal_probability,
        multimodal_std,
        current_day,
        ovulation_day,
    )
    st.plotly_chart(figure, width="stretch")
    st.caption(
        "Labels are built from LH and PdG, so the hormone model is scored against tests it also receives. "
        "Temperature and heart rate usually rise after ovulation, so wearable alerts tend to land late."
    )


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


def _split_observed_and_forecast(
    days: list[int],
    actual: list[float | None],
    template: list[float | None],
    current_day: int,
) -> tuple[list[float | None], list[float | None]]:
    """Keep measured values through today and use the template on later days."""
    observed: list[float | None] = []
    forecast: list[float | None] = []
    for day, value, expected in zip(days, actual, template):
        observed.append(value if day <= current_day else None)
        if day < current_day:
            forecast.append(None)
        elif day == current_day:
            forecast.append(value if value is not None else expected)
        else:
            forecast.append(expected)
    return observed, forecast


def _forecast_probability(
    days: list[int],
    probabilities: list[float | None],
    stds: list[float | None],
    current_day: int,
    process_noise: float,
) -> tuple[list[float | None], list[float | None], list[float | None], list[float | None]]:
    """Hold today's probability on later days and add process noise for each unobserved day."""
    anchor_probability: float | None = None
    anchor_std = 0.0
    for day, probability, std in zip(days, probabilities, stds):
        if day <= current_day and probability is not None:
            anchor_probability = probability
            anchor_std = 0.0 if std is None else std
    observed: list[float | None] = []
    forecast: list[float | None] = []
    lower: list[float | None] = []
    upper: list[float | None] = []
    for day, probability in zip(days, probabilities):
        observed.append(probability if day <= current_day else None)
        if day < current_day or anchor_probability is None:
            forecast.append(None)
            lower.append(None)
            upper.append(None)
            continue
        steps = day - current_day
        width = anchor_std if steps == 0 else math.sqrt(anchor_std**2 + steps * process_noise)
        forecast.append(anchor_probability)
        lower.append(max(0.0, anchor_probability - width))
        upper.append(min(1.0, anchor_probability + width))
    return observed, forecast, lower, upper


def _add_probability(
    figure: go.Figure,
    days: list[int],
    probabilities: list[float | None],
    stds: list[float | None],
    feature_set: str,
    current_day: int,
    process_noise: float,
) -> None:
    """Add one model's solid history, dashed forecast, and widening band."""
    observed, forecast, lower, upper = _forecast_probability(days, probabilities, stds, current_day, process_noise)
    color = LINE_COLORS[feature_set]
    name = LINE_NAMES[feature_set]
    hover = f"Day %{{x}}<br>{name} %{{y:.2f}}<extra></extra>"
    _add_series(figure, days, observed, name, color, "solid", 5, hover, markers=False)
    _add_series(figure, days, forecast, f"{name} expected", color, "dash", 5, hover, markers=False, showlegend=False)
    band_x, band_y = _band_polygon(days, lower, upper)
    if band_x:
        figure.add_trace(
            go.Scatter(
                x=band_x,
                y=band_y,
                fill="toself",
                fillcolor=_transparent(color, 0.16),
                line=dict(width=0),
                hoverinfo="skip",
                name=f"{name} uncertainty",
                legendgroup=name,
                showlegend=True,
            ),
            row=5,
            col=1,
        )


def _add_series(
    figure: go.Figure,
    days: list[int],
    values: list[float | None],
    name: str,
    color: str,
    dash: str,
    row: int,
    hover: str,
    markers: bool,
    showlegend: bool = True,
) -> None:
    """Add one solid or dashed line. Missing values stay as gaps."""
    figure.add_trace(
        go.Scatter(
            x=days,
            y=values,
            mode="lines+markers" if markers else "lines",
            name=name,
            legendgroup=name.removesuffix(" expected"),
            showlegend=showlegend,
            line=dict(color=color, width=2, dash=dash),
            marker=dict(size=5),
            hovertemplate=hover,
            connectgaps=False,
        ),
        row=row,
        col=1,
    )


def _add_threshold(figure: go.Figure, days: list[int]) -> None:
    """Draw the 0.5 alert line on the probability panel."""
    if not days:
        return
    figure.add_trace(
        go.Scatter(
            x=[days[0], days[-1]],
            y=[ALERT_THRESHOLD, ALERT_THRESHOLD],
            mode="lines",
            name="Alert at 0.5",
            line=dict(color="#666666", width=1, dash="dash"),
            hoverinfo="skip",
        ),
        row=5,
        col=1,
    )


def _add_hormone_window(
    figure: go.Figure,
    days: list[int],
    probabilities: list[float | None],
    current_day: int,
) -> None:
    """Shade days through today that the hormone model places at or above 0.5."""
    spans = fertile_call_spans(days, probabilities, current_day)
    if not spans:
        return
    for start, end in spans:
        for row in range(1, 6):
            figure.add_vrect(
                x0=start - 0.5,
                x1=end + 0.5,
                fillcolor=HORMONE_WINDOW_COLOR,
                line_width=0,
                layer="below",
                row=row,
                col=1,
            )
    figure.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker=dict(size=12, color=HORMONE_WINDOW_COLOR, symbol="square"),
            name="Hormone model window",
        ),
        row=5,
        col=1,
    )


def _add_ground_truth(figure: go.Figure, ovulation_day: int) -> None:
    """Shade the true fertile window on every panel."""
    start = max(1, ovulation_day - 5)
    for row in range(1, 6):
        figure.add_vrect(
            x0=start - 0.5,
            x1=ovulation_day + 0.5,
            fillcolor=GROUND_TRUTH_COLOR,
            line_width=0,
            layer="below",
            row=row,
            col=1,
        )


def _add_call_strips(
    figure: go.Figure,
    days: list[int],
    probabilities: list[float | None],
    current_day: int,
    feature_set: str,
) -> None:
    """Mark days the model called fertile, using only probabilities through today."""
    y0, y1 = (1.04, 1.16) if feature_set == "wearable" else (-0.20, -0.08)
    color = LINE_COLORS[feature_set]
    for start, end in fertile_call_spans(days, probabilities, current_day):
        figure.add_shape(
            type="rect",
            x0=start - 0.5,
            x1=end + 0.5,
            y0=y0,
            y1=y1,
            yref="y5",
            xref="x",
            fillcolor=color,
            line_width=0,
            layer="above",
        )


def _band_polygon(
    days: list[int],
    lower: list[float | None],
    upper: list[float | None],
) -> tuple[list[int], list[float]]:
    """Build a closed polygon for the forecast uncertainty band."""
    xs: list[int] = []
    highs: list[float] = []
    lows: list[float] = []
    for day, low, high in zip(days, lower, upper):
        if low is None or high is None:
            continue
        xs.append(day)
        highs.append(high)
        lows.append(low)
    if not xs:
        return [], []
    return xs + xs[::-1], highs + lows[::-1]


def _transparent(hex_color: str, alpha: float) -> str:
    """Turn #rrggbb into an rgba() color."""
    red = int(hex_color[1:3], 16)
    green = int(hex_color[3:5], 16)
    blue = int(hex_color[5:7], 16)
    return f"rgba({red}, {green}, {blue}, {alpha})"


def _format_probability(probability: float | None) -> str:
    """Format a probability for the metric tiles."""
    if probability is None:
        return "—"
    return f"{probability:.2f}"


def _require_aligned(
    days: list[int],
    series: dict[str, list[float | None]],
    template: dict[str, list[float | None]],
    wearable_probability: list[float | None],
    multimodal_probability: list[float | None],
) -> None:
    """Reject series that are not one value per plotted day."""
    expected = len(days)
    groups = [wearable_probability, multimodal_probability, *series.values(), *template.values()]
    for values in groups:
        if len(values) != expected:
            raise ValueError(f"Expected {expected} values, found {len(values)}")
