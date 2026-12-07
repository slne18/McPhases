"""Write synthetic mcPHASES CSVs that follow the public starter-repo schema.

Checked against chai-toronto/mcphases `mcphases_sample_analysis.py`:

- `hormones_and_selfreport.csv` uses `estrogen` for E3G (ng/mL), plus `lh`
  (mIU/mL) and `pdg` (mcg/mL). Phase strings are Menstrual, Follicular,
  Fertility, and Luteal. `study_interval` is an integer year.
- `resting_heart_rate.csv` columns are `id`, `day_in_study`, `value`.
- `computed_temperature.csv` dates each night with `sleep_end_day_in_study`
  (the starter script renames that column to `day_in_study`) and stores
  `nightly_temperature`.

The starter repo does not open a sleep file or an HRV file. This script still
writes `sleep.csv` and `heart_rate_variability_details.csv`, because Step 0
loads them. Those column names are the ones `methods.py` already accepts.

`flow_volume` is not read by the starter script. It is included because the
hormone table carries menstrual flow and Step 0 ignores the extra column.

`demographic.csv` is one row per participant, the static pre-study table.
Gender, ethnicity, and cycle regularity use the published labels and shares.
Year of birth is drawn from the published 2022 age, 20.9 ± 2.8, and kept at
18 or older. Education, employment, and age at menarche are ordinary survey
values; the release names those fields and does not publish their categories.

Two real-world urine-test artifacts are written into the hormone file:
about 10% of mornings are skipped (lh, estrogen, and pdg are all missing),
and each ovulatory LH-peak day is repeated once as a retest. Those extra
rows are about 3% of the hormone file.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 7
N_PARTICIPANTS = 15
CYCLES_PER_PARTICIPANT = 3
# Participant id, 1-based cycle number. These cycles have no ovulation.
ANOVULATORY = {(4, 2), (12, 3)}
RHR_MISSING_RATE = 0.05
HORMONE_SKIP_RATE = 0.10
DATA_DIR = Path(__file__).resolve().parent / "data"
STUDY_YEAR = 2022
# Published Interval 1 counts. The weights are the released cohort, not a new sample.
GENDERS = (("Woman", 37), ("Gender-fluid", 1), ("Non-binary", 2), ("Questioning", 1), ("Unanswered", 1))
ETHNICITIES = (
    ("African", 1),
    ("Caucasian", 9),
    ("Indo-Carribean", 1),
    ("Latina", 1),
    ("Middle Eastern", 5),
    ("East Asian", 14),
    ("Southeast Asian", 11),
)
MENSTRUATION = (("Regular", 29), ("Irregular", 13))
EDUCATION = (("High school", 4), ("College", 8), ("Bachelor's", 22), ("Graduate", 8))
EMPLOYMENT = (("Student", 28), ("Employed", 10), ("Unemployed", 4))


def main() -> None:
    """Build the mock tables and write them under data/."""
    tables = build_tables(np.random.default_rng(SEED), demographic_seed=SEED)
    _check_tables(tables)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(DATA_DIR / f"{name}.csv", index=False)
        print(f"{name}.csv: {len(frame)} rows, columns {list(frame.columns)}")
    hormones = tables["hormones_and_selfreport"]
    unique_days = hormones.groupby(["id", "day_in_study"]).ngroups
    extra_rows = len(hormones) - unique_days
    skipped = hormones[["lh", "estrogen", "pdg"]].isna().all(axis=1).sum()
    missing = 1 - len(tables["resting_heart_rate"]) / unique_days
    print(f"Resting-heart-rate rows omitted: {missing:.1%}")
    print(f"Skipped hormone mornings: {skipped / unique_days:.1%} of days")
    print(f"Duplicate hormone rows: {extra_rows / len(hormones):.1%} of hormone rows")
    print(f"Anovulatory cycles (in the hormone file): {sorted(ANOVULATORY)}")
    print(f"Wrote mock tables to {DATA_DIR}")


def write_unseen_test_data(directory: Path | None = None) -> Path:
    """Write new participants, drawn with a different seed, for the forecast test."""
    directory = Path(__file__).resolve().parent / "test_data" if directory is None else Path(directory)
    tables = build_tables(
        np.random.default_rng(99),
        n_participants=6,
        cycles_per_participant=3,
        anovulatory={(2, 2)},
        demographic_seed=99,
    )
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(directory / f"{name}.csv", index=False)
    return directory


def build_tables(
    rng: np.random.Generator,
    n_participants: int = N_PARTICIPANTS,
    cycles_per_participant: int = CYCLES_PER_PARTICIPANT,
    anovulatory: set[tuple[int, int]] | None = None,
    demographic_seed: int = SEED,
) -> dict[str, pd.DataFrame]:
    """Simulate participants with several cycles each. Defaults match the training mock."""
    if anovulatory is None:
        anovulatory = ANOVULATORY
    hormones: list[dict[str, object]] = []
    heart_rate: list[dict[str, object]] = []
    temperature: list[dict[str, object]] = []
    hrv_rows: list[dict[str, object]] = []
    sleep_rows: list[dict[str, object]] = []

    for participant_id in range(1, n_participants + 1):
        person = _sample_person(rng)
        day_in_study = 1
        for cycle_number in range(1, cycles_per_participant + 1):
            cycle = _sample_cycle(rng, (participant_id, cycle_number) in anovulatory)
            for cycle_day in range(1, cycle["length"] + 1):
                phase = _phase(cycle_day, cycle)
                readings = {
                    "lh": round(_lh(cycle_day, cycle, person, rng), 2),
                    "estrogen": round(_e3g(cycle_day, cycle, person, rng), 2),
                    "pdg": round(_pdg(cycle_day, cycle, person, rng), 2),
                }
                stored = {name: np.nan for name in readings} if rng.random() < HORMONE_SKIP_RATE else readings
                hormones.append(
                    {
                        "id": participant_id,
                        "day_in_study": day_in_study,
                        "phase": phase,
                        "lh": stored["lh"],
                        "estrogen": stored["estrogen"],
                        "pdg": stored["pdg"],
                        "flow_volume": _flow_volume(cycle_day, phase),
                        "study_interval": 2022,
                    }
                )
                # A second strip on the LH peak day. Step 0 keeps the first row.
                if (not cycle["anovulatory"]) and cycle_day == int(cycle["ovulation"]) - 1:
                    hormones.append(
                        {
                            "id": participant_id,
                            "day_in_study": day_in_study,
                            "phase": phase,
                            "lh": _retest(float(readings["lh"]), rng, floor=20.0),
                            "estrogen": _retest(float(readings["estrogen"]), rng, floor=1.0),
                            "pdg": _retest(float(readings["pdg"]), rng, floor=0.2),
                            "flow_volume": _flow_volume(cycle_day, phase),
                            "study_interval": 2022,
                        }
                    )
                temperature.append(
                    {
                        "id": participant_id,
                        "sleep_end_day_in_study": day_in_study,
                        "nightly_temperature": round(_temperature(cycle_day, cycle, person, rng), 3),
                    }
                )
                hrv_rows.append(
                    {
                        "id": participant_id,
                        "day_in_study": day_in_study,
                        "rmssd": round(_hrv(cycle_day, cycle, person, rng), 2),
                    }
                )
                sleep_rows.append(
                    {
                        "id": participant_id,
                        "sleep_end_day_in_study": day_in_study,
                        **_sleep(cycle_day, cycle, person, rng),
                    }
                )
                # Draw the heart-rate value even on missing days so later days
                # do not depend on which rows were dropped.
                resting = round(_resting_heart_rate(cycle_day, cycle, person, rng), 1)
                if rng.random() >= RHR_MISSING_RATE:
                    heart_rate.append(
                        {
                            "id": participant_id,
                            "day_in_study": day_in_study,
                            "value": resting,
                        }
                    )
                day_in_study += 1

    demographic = _demographic_table(np.random.default_rng(demographic_seed), n_participants)
    _check_demographics(demographic, n_participants)
    return {
        "hormones_and_selfreport": pd.DataFrame(hormones),
        "resting_heart_rate": pd.DataFrame(heart_rate),
        "computed_temperature": pd.DataFrame(temperature),
        "heart_rate_variability_details": pd.DataFrame(hrv_rows),
        "sleep": pd.DataFrame(sleep_rows),
        "demographic": demographic,
    }


def _demographic_table(rng: np.random.Generator, n_participants: int) -> pd.DataFrame:
    """One static row per participant, in the shape of the mcPHASES demographic table."""
    rows = [_demographic_row(rng, participant_id) for participant_id in range(1, n_participants + 1)]
    return pd.DataFrame(rows)


def _demographic_row(rng: np.random.Generator, participant_id: int) -> dict[str, object]:
    """Draw one person's pre-study answers. Age follows the published 2022 cohort."""
    age = int(np.clip(np.rint(rng.normal(20.9, 2.8)), 18, 30))
    menarche = int(np.clip(np.rint(rng.normal(12.5, 1.2)), 9, min(16, age - 2)))
    return {
        "id": participant_id,
        "year_of_birth": STUDY_YEAR - age,
        "gender": _weighted_choice(rng, GENDERS),
        "ethnicity": _weighted_choice(rng, ETHNICITIES),
        "education": _weighted_choice(rng, EDUCATION),
        "employment": _weighted_choice(rng, EMPLOYMENT),
        "age_at_menarche": menarche,
        "menstruation_frequency": _weighted_choice(rng, MENSTRUATION),
    }


def _weighted_choice(rng: np.random.Generator, options: tuple[tuple[str, int], ...]) -> str:
    """Pick a published category with its released count as the weight."""
    labels = [label for label, _count in options]
    weights = np.array([count for _label, count in options], dtype=float)
    return str(rng.choice(labels, p=weights / weights.sum()))


def _check_demographics(frame: pd.DataFrame, n_participants: int) -> None:
    """Fail if the demographic table is not one baseline row for each participant."""
    if len(frame) != n_participants or frame["id"].nunique() != n_participants:
        raise RuntimeError("The demographic table needs one row per participant.")
    ages = STUDY_YEAR - frame["year_of_birth"]
    if (ages < 18).any() or (frame["age_at_menarche"] >= ages).any():
        raise RuntimeError("A participant is under 18, or menarche is not before the study age.")
    if not set(frame["gender"]).issubset({label for label, _count in GENDERS}):
        raise RuntimeError("A gender label is outside the published list.")


def _sample_person(rng: np.random.Generator) -> dict[str, float]:
    """Draw one person's resting levels. Cycles move around these baselines."""
    return {
        "e3g_base": float(rng.uniform(12, 35)),
        "e3g_peak": float(rng.uniform(90, 170)),
        "lh_base": float(rng.uniform(3, 8)),
        "lh_peak": float(rng.uniform(40, 85)),
        "pdg_base": float(rng.uniform(0.8, 2.2)),
        "pdg_plateau": float(rng.uniform(8, 16)),
        "temp_base": float(rng.uniform(36.15, 36.55)),
        "temp_shift": float(rng.uniform(0.25, 0.40)),
        "rhr_base": float(rng.uniform(55, 75)),
        "rhr_shift": float(rng.uniform(2.0, 4.0)),
        "hrv_base": float(rng.uniform(30, 75)),
        "hrv_drop": float(rng.uniform(5, 12)),
        "deep_base": float(rng.uniform(55, 90)),
        "light_base": float(rng.uniform(200, 260)),
        "rem_base": float(rng.uniform(70, 110)),
        "wake_base": float(rng.uniform(25, 50)),
    }


def _sample_cycle(rng: np.random.Generator, anovulatory: bool) -> dict[str, object]:
    """Pick a cycle length of 25–34 days and, when ovulatory, an ovulation day."""
    if anovulatory:
        return {
            "length": int(rng.integers(25, 35)),
            "menses": int(rng.integers(4, 7)),
            "ovulation": None,
            "peak_scale": 1.0,
            "anovulatory": True,
        }
    while True:
        length = int(rng.integers(25, 35))
        # Luteal length is about 14 days, so ovulation sits near length - 14.
        luteal_length = int(rng.integers(12, 15))
        ovulation = length - luteal_length
        menses = int(rng.integers(4, 7))
        fertile_start = ovulation - 5
        # Follicular days are those strictly between the last bleed and O-5.
        has_follicular_day = menses < fertile_start - 1
        if has_follicular_day and fertile_start >= 1 and ovulation < length:
            return {
                "length": length,
                "menses": menses,
                "ovulation": ovulation,
                "peak_scale": float(rng.uniform(0.9, 1.1)),
                "anovulatory": False,
            }


def _phase(cycle_day: int, cycle: dict[str, object]) -> str:
    """Label the day with the four Mira phase names the starter script uses."""
    menses = int(cycle["menses"])
    if cycle_day <= menses:
        return "Menstrual"
    if cycle["anovulatory"] or cycle["ovulation"] is None:
        return "Follicular"
    ovulation = int(cycle["ovulation"])
    if cycle_day < ovulation - 5:
        return "Follicular"
    if cycle_day <= ovulation:
        return "Fertility"
    return "Luteal"


def _flow_volume(cycle_day: int, phase: str) -> str:
    """Heavier flow on bleeding days, and no flow on the other days."""
    if phase != "Menstrual":
        return "Not at all"
    volumes = ("Light", "Moderate", "Heavy", "Moderate", "Light", "Spotting / Very Light")
    return volumes[(cycle_day - 1) % len(volumes)]


def _e3g(cycle_day: int, cycle: dict[str, object], person: dict[str, float], rng: np.random.Generator) -> float:
    """E3G rises from five days before ovulation and peaks the day before it."""
    if cycle["anovulatory"]:
        wobble = 8.0 * np.sin(2 * np.pi * cycle_day / 8.0)
        return _positive(person["e3g_base"] + wobble + rng.normal(0, 4), floor=1.0)
    ovulation = int(cycle["ovulation"])
    base = person["e3g_base"]
    peak = person["e3g_peak"] * float(cycle["peak_scale"])
    rise_start = ovulation - 5
    peak_day = ovulation - 1
    if cycle_day < rise_start:
        level = base
    elif cycle_day <= peak_day:
        fraction = (cycle_day - rise_start) / (peak_day - rise_start)
        level = base + (0.2 + 0.8 * fraction) * (peak - base)
    else:
        luteal_floor = base * 1.35
        decay = np.exp(-(cycle_day - peak_day) / 3.0)
        level = luteal_floor + (peak - luteal_floor) * decay
    return _positive(level + rng.normal(0, 4), floor=1.0)


def _lh(cycle_day: int, cycle: dict[str, object], person: dict[str, float], rng: np.random.Generator) -> float:
    """LH stays below 15 mIU/mL except for a one-day surge on the day before ovulation."""
    baseline = person["lh_base"] + rng.normal(0, 0.6)
    if cycle["anovulatory"]:
        return float(np.clip(baseline, 0.5, 12.0))
    ovulation = int(cycle["ovulation"])
    if cycle_day == ovulation - 1:
        peak = person["lh_peak"] * float(cycle["peak_scale"]) + rng.normal(0, 1.5)
        return float(max(22.0, peak))
    if cycle_day in (ovulation - 2, ovulation):
        return float(np.clip(baseline + rng.uniform(2.0, 5.0), 0.5, 15.0))
    return float(np.clip(baseline, 0.5, 10.0))


def _pdg(cycle_day: int, cycle: dict[str, object], person: dict[str, float], rng: np.random.Generator) -> float:
    """PdG stays under 5 through ovulation, then holds at or above 5 in the luteal phase."""
    noise = rng.normal(0, 0.25)
    if cycle["anovulatory"] or cycle_day <= int(cycle["ovulation"]):
        return float(np.clip(person["pdg_base"] + noise, 0.2, 3.5))
    days_after = cycle_day - int(cycle["ovulation"])
    if days_after == 1:
        level = 5.6
    else:
        level = person["pdg_plateau"] * float(cycle["peak_scale"])
    return float(max(5.1, level + noise))


def _temperature(cycle_day: int, cycle: dict[str, object], person: dict[str, float], rng: np.random.Generator) -> float:
    """Nightly temperature steps up by 0.25–0.40°C on the day after ovulation."""
    shift = 0.0
    if not cycle["anovulatory"] and cycle_day >= int(cycle["ovulation"]) + 1:
        shift = person["temp_shift"]
    return person["temp_base"] + shift + float(rng.normal(0, 0.06))


def _resting_heart_rate(
    cycle_day: int, cycle: dict[str, object], person: dict[str, float], rng: np.random.Generator
) -> float:
    """Resting heart rate rises 2–4 bpm from the day before ovulation through the luteal phase."""
    bump = 0.0
    if not cycle["anovulatory"] and cycle_day >= int(cycle["ovulation"]) - 1:
        bump = person["rhr_shift"]
    return person["rhr_base"] + bump + float(rng.normal(0, 1.0))


def _hrv(cycle_day: int, cycle: dict[str, object], person: dict[str, float], rng: np.random.Generator) -> float:
    """RMSSD is a noisy per-person baseline that dips after ovulation."""
    drop = 0.0
    if not cycle["anovulatory"] and cycle_day >= int(cycle["ovulation"]) + 1:
        drop = person["hrv_drop"]
    return _positive(person["hrv_base"] - drop + float(rng.normal(0, 3.5)), floor=8.0)


def _sleep(cycle_day: int, cycle: dict[str, object], person: dict[str, float], rng: np.random.Generator) -> dict[str, float]:
    """Stage minutes around a personal baseline, with a small luteal change."""
    luteal_nudge = 0.0
    if not cycle["anovulatory"] and cycle_day >= int(cycle["ovulation"]) + 1:
        luteal_nudge = 1.0
    return {
        "deep": round(_positive(person["deep_base"] - 6 * luteal_nudge + rng.normal(0, 8), floor=15), 1),
        "light": round(_positive(person["light_base"] + rng.normal(0, 15), floor=60), 1),
        "rem": round(_positive(person["rem_base"] + rng.normal(0, 10), floor=20), 1),
        "wake": round(_positive(person["wake_base"] + 5 * luteal_nudge + rng.normal(0, 6), floor=5), 1),
    }


def _positive(value: float, floor: float) -> float:
    """Keep a concentration or a duration from going negative."""
    return float(max(floor, value))


def _retest(value: float, rng: np.random.Generator, floor: float) -> float:
    """Second urine reading from the same morning, close to the first result."""
    jittered = value * float(rng.uniform(0.97, 1.03)) + float(rng.normal(0, 0.2))
    return round(_positive(jittered, floor), 2)


def _check_tables(tables: dict[str, pd.DataFrame]) -> None:
    """Fail if the mock cycles do not contain the patterns Step 0 will train on."""
    hormones = tables["hormones_and_selfreport"]
    if hormones["id"].nunique() != N_PARTICIPANTS:
        raise RuntimeError("Expected 15 participants.")
    anovulatory = 0
    for participant_id, group in hormones.groupby("id"):
        cycles = _split_cycles(group)
        if len(cycles) != CYCLES_PER_PARTICIPANT:
            raise RuntimeError(f"Participant {participant_id} does not have 3 cycles.")
        for cycle in cycles:
            fertile = cycle[cycle["phase"] == "Fertility"]
            if fertile.empty:
                anovulatory += 1
                if cycle["lh"].max() > 20 or cycle["pdg"].max() > 4:
                    raise RuntimeError(f"Anovulatory cycle for participant {participant_id} still shows an ovulatory signal.")
                continue
            phases = set(cycle["phase"].unique())
            if phases != {"Menstrual", "Follicular", "Fertility", "Luteal"}:
                raise RuntimeError(f"Ovulatory cycle for participant {participant_id} is missing a phase: {phases}.")
            fertile_days = sorted(int(day) for day in fertile["day_in_study"].unique())
            if fertile_days != list(range(fertile_days[0], fertile_days[0] + 6)):
                raise RuntimeError("Fertile window is not the six days from O-5 through O.")
            ovulation_day = fertile_days[-1]
            peak_day = ovulation_day - 1
            peak_lh = cycle.loc[cycle["day_in_study"] == peak_day, "lh"].max()
            if pd.isna(peak_lh) or float(peak_lh) < 20:
                raise RuntimeError("LH peak is missing or below 20 mIU/mL on the day before ovulation.")
            other_lh = cycle.loc[cycle["day_in_study"] != peak_day, "lh"].max()
            if pd.notna(other_lh) and float(other_lh) >= float(peak_lh):
                raise RuntimeError("LH peak is not the day before ovulation.")
            if _longest_pdg_run(cycle) < 3:
                raise RuntimeError("PdG is not at or above 5 mcg/mL for 3 consecutive luteal days.")
    if anovulatory != len(ANOVULATORY):
        raise RuntimeError(f"Expected {len(ANOVULATORY)} anovulatory cycles, found {anovulatory}.")
    unique_days = hormones.groupby(["id", "day_in_study"]).ngroups
    skipped = hormones[["lh", "estrogen", "pdg"]].isna().all(axis=1).sum() / unique_days
    if not 0.07 <= skipped <= 0.13:
        raise RuntimeError(f"Skipped hormone mornings are {skipped:.1%}, not about 10%.")
    extra_rows = (len(hormones) - unique_days) / len(hormones)
    if not 0.025 <= extra_rows <= 0.04:
        raise RuntimeError(f"Duplicate hormone rows are {extra_rows:.1%}, not about 3%.")
    observed = len(tables["resting_heart_rate"])
    missing = 1 - observed / unique_days
    if not 0.02 <= missing <= 0.09:
        raise RuntimeError(f"Resting-heart-rate missingness is {missing:.1%}, not about 5%.")


def _longest_pdg_run(cycle: pd.DataFrame) -> int:
    """Count the longest run of consecutive luteal days with PdG at or above 5."""
    luteal = (
        cycle[cycle["phase"] == "Luteal"]
        .groupby("day_in_study", as_index=False)["pdg"]
        .max()
        .sort_values("day_in_study")
    )
    best = 0
    run = 0
    previous_day: int | None = None
    for day, value in zip(luteal["day_in_study"].astype(int), luteal["pdg"]):
        continues = previous_day is not None and day == previous_day + 1
        if continues and pd.notna(value) and float(value) >= 5:
            run += 1
        elif pd.notna(value) and float(value) >= 5:
            run = 1
        else:
            run = 0
        best = max(best, run)
        previous_day = day
    return best


def _split_cycles(group: pd.DataFrame) -> list[pd.DataFrame]:
    """Split one participant on each new run of menstrual days."""
    phases = group.sort_values("day_in_study")["phase"].tolist()
    cycle_ids: list[int] = []
    current = 0
    previous: str | None = None
    for phase in phases:
        if phase == "Menstrual" and previous not in (None, "Menstrual") and cycle_ids:
            current += 1
        cycle_ids.append(current)
        previous = phase
    labeled = group.sort_values("day_in_study").copy()
    labeled["_cycle"] = cycle_ids
    return [cycle for _, cycle in labeled.groupby("_cycle", sort=True)]


if __name__ == "__main__":
    main()
