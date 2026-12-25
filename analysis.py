from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

MIN_INTERVAL_MINUTES = 5.0
MAX_INTERVAL_MINUTES = 60.0
FALLBACK_INTERVAL_MINUTES = 15.0
LARGE_GAP_MULTIPLIER = 1.5
MIN_SCREENING_READINGS = 48
LOW_IRRADIATION_W_M2 = 100.0
WEATHER_CORRELATION_MIN_IRRADIATION_W_M2 = 20.0
WEATHER_COLUMNS = [
    "Irradiation (W/m²)",
    "Ambient Temperature (°C)",
    "Module Temperature (°C)",
]


def add_energy_estimate(data: pd.DataFrame) -> pd.DataFrame:
    """Estimate interval energy as finite non-negative AC power × inferred interval.

    The nominal sampling interval is inferred independently per plant/inverter as
    the median positive timestamp gap within [5, 60] minutes, falling back to
    15 minutes when no valid gap exists. Long gaps are counted, never imputed.
    """
    if data.empty:
        result = data.copy()
        result.attrs.update(data.attrs)
        return result

    required = {"Plant", "Inverter", "Date Time", "AC Power (kW)"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(
            "Energy estimation input is missing required columns: "
            + ", ".join(sorted(missing))
        )

    result = data.copy().reset_index(drop=True)
    parsed_times = pd.to_datetime(result["Date Time"], errors="coerce", utc=True)
    if parsed_times.isna().any():
        raise ValueError("Energy estimation requires valid timestamps in every retained row.")
    result["Date Time"] = parsed_times.dt.tz_localize(None)

    if result.duplicated(["Plant", "Inverter", "Date Time"]).any():
        raise ValueError(
            "Duplicate plant/inverter/timestamp records reached energy estimation. "
            "Resolve duplicates before calculating energy."
        )

    power = pd.to_numeric(result["AC Power (kW)"], errors="coerce")
    invalid_power = power.isna() | ~np.isfinite(power) | (power < 0)
    if invalid_power.any():
        raise ValueError(
            "AC Power (kW) must contain only finite, non-negative numeric values. "
            "Clean invalid rows before running analysis."
        )
    result["AC Power (kW)"] = power.astype(float)

    result = result.sort_values(
        ["Plant", "Inverter", "Date Time"], kind="mergesort"
    ).reset_index(drop=True)

    interval_values = pd.Series(index=result.index, dtype=float)
    metadata: list[dict[str, Any]] = []

    for (plant, inverter), group in result.groupby(["Plant", "Inverter"], sort=False):
        gaps = group["Date Time"].diff().dt.total_seconds().div(60)
        valid = gaps[(gaps >= MIN_INTERVAL_MINUTES) & (gaps <= MAX_INTERVAL_MINUTES)]
        fallback = valid.empty
        nominal = float(valid.median()) if not fallback else FALLBACK_INTERVAL_MINUTES
        large_gap_count = int((gaps > nominal * LARGE_GAP_MULTIPLIER).sum())
        interval_values.loc[group.index] = nominal / 60.0
        metadata.append({
            "Plant": plant,
            "Inverter": inverter,
            "Inferred Interval (minutes)": nominal,
            "Interval Fallback Used": fallback,
            "Valid Gap Count": int(valid.notna().sum()),
            "Large Gap Count": large_gap_count,
            "Large Gap Percentage": large_gap_count / max(len(group) - 1, 1) * 100,
        })

    result["Sampling Interval (hours)"] = interval_values
    with np.errstate(over="ignore", invalid="ignore"):
        result["Estimated Energy (kWh)"] = (
            result["AC Power (kW)"] * result["Sampling Interval (hours)"]
        )
    if not np.isfinite(result["Estimated Energy (kWh)"].to_numpy(dtype=float)).all():
        raise ValueError(
            "Estimated interval energy exceeded the finite numeric range. "
            "Check for implausibly large AC-power values."
        )

    result.attrs.update(data.attrs)
    result.attrs["method_metadata"] = {
        "interval_method": "Median positive timestamp gap per plant/inverter, constrained to 5–60 minutes",
        "fallback_interval_minutes": FALLBACK_INTERVAL_MINUTES,
        "large_gap_definition": f"Gap > {LARGE_GAP_MULTIPLIER:g} × inferred nominal interval",
        "timestamp_normalization": "Timezone-aware timestamps converted to UTC; naive timestamps interpreted as UTC",
        "interval_groups": metadata,
    }
    return result


def _empty_result() -> dict[str, Any]:
    empty = pd.DataFrame()
    return {
        "records": empty,
        "plant_daily": empty,
        "plant_comparison": empty,
        "inverter_daily": empty,
        "inverter_summary": empty,
        "rpi_matrix": empty,
        "hourly_profile": empty,
        "hourly_summary": empty,
        "screening_flags": empty,
        "screening_review": empty,
        "status_counts": empty,
        "weather_correlations": empty,
        "weather_observations": empty,
        "quality_report": {},
        "file_inventory": [],
        "method_metadata": {},
        "summary": {},
    }


def _safe_numeric(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.mask(~np.isfinite(values), np.nan)


def _pearson(x: pd.Series, y: pd.Series) -> float:
    """Compute scale-normalised Pearson r to prevent overflow on extreme values."""
    x_values = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    y_values = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(x_values) & np.isfinite(y_values)
    x_values, y_values = x_values[mask], y_values[mask]
    if len(x_values) < 3 or np.unique(x_values).size < 2 or np.unique(y_values).size < 2:
        return float("nan")
    x_scale = float(np.max(np.abs(x_values)))
    y_scale = float(np.max(np.abs(y_values)))
    if x_scale == 0 or y_scale == 0:
        return float("nan")
    value = float(np.corrcoef(x_values / x_scale, y_values / y_scale)[0, 1])
    return value if np.isfinite(value) else float("nan")


def build_analysis(
    data: pd.DataFrame,
    deviation_threshold: float = 70.0,
    min_readings: int = MIN_SCREENING_READINGS,
    low_irradiation_threshold: float = LOW_IRRADIATION_W_M2,
) -> dict[str, Any]:
    """Build all dashboard tables, matrices, and metadata from cleaned records."""
    if data is None or data.empty:
        return _empty_result()

    try:
        threshold = float(deviation_threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("Threshold must be a number between 40 and 90 in increments of 5.") from exc
    if not np.isfinite(threshold) or not 40 <= threshold <= 90 or not np.isclose(threshold % 5, 0):
        raise ValueError("Threshold must be between 40 and 90 in increments of 5.")

    if isinstance(min_readings, bool) or not isinstance(min_readings, (int, np.integer)) or min_readings < 1:
        raise ValueError("Minimum screening readings must be a positive integer.")

    try:
        low_irr = float(low_irradiation_threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("Low-irradiation threshold must be a finite non-negative number.") from exc
    if not np.isfinite(low_irr) or low_irr < 0:
        raise ValueError("Low-irradiation threshold must be a finite non-negative number.")

    required = {"Plant", "Inverter", "Date Time", "AC Power (kW)"}
    missing_required = required - set(data.columns)
    if missing_required:
        raise ValueError(
            "Analysis input is missing required columns: " + ", ".join(sorted(missing_required))
        )
    for column in ("Plant", "Inverter"):
        text_values = data[column].astype("string").str.strip()
        if text_values.isna().any() or text_values.eq("").any():
            raise ValueError(f"Analysis input contains missing or blank {column} identifiers.")

    quality_report = dict(data.attrs.get("quality_report", {}))
    file_inventory = list(data.attrs.get("file_inventory", []))

    prepared = data.copy().reset_index(drop=True)
    prepared["Plant"] = prepared["Plant"].astype("string").str.strip()
    prepared["Inverter"] = prepared["Inverter"].astype("string").str.strip()
    normalized_times = pd.to_datetime(prepared["Date Time"], errors="coerce", utc=True)
    if normalized_times.isna().any():
        raise ValueError("Analysis input contains invalid timestamps. Correct or exclude them before analysis.")
    prepared["Date Time"] = normalized_times.dt.tz_localize(None)

    before_dedupe = len(prepared)
    prepared = (
        prepared.sort_values(["Plant", "Inverter", "Date Time"], kind="mergesort")
        .drop_duplicates(["Plant", "Inverter", "Date Time"], keep="last")
        .reset_index(drop=True)
    )
    quality_report["analysis_duplicate_rows_removed"] = before_dedupe - len(prepared)

    for optional_column in WEATHER_COLUMNS:
        if optional_column not in prepared.columns:
            prepared[optional_column] = np.nan
        prepared[optional_column] = _safe_numeric(prepared[optional_column])

    inventory_pairs = data.attrs.get("inverter_inventory")
    if inventory_pairs:
        inventory_frame = pd.DataFrame(inventory_pairs, columns=["Plant", "Inverter"]).drop_duplicates()
        plants_in_window = set(prepared["Plant"].dropna())
        plant_inverters = inventory_frame[inventory_frame["Plant"].isin(plants_in_window)]
        plant_inverters = pd.concat(
            [plant_inverters, prepared[["Plant", "Inverter"]]], ignore_index=True
        ).drop_duplicates()
    else:
        plant_inverters = prepared[["Plant", "Inverter"]].drop_duplicates()
    inverter_counts = plant_inverters.groupby("Plant")["Inverter"].nunique().to_dict()

    records = add_energy_estimate(prepared)
    records["Date"] = records["Date Time"].dt.date
    records["Hour"] = records["Date Time"].dt.hour

    inverter_daily = records.groupby(["Plant", "Inverter", "Date"], as_index=False).agg(
        **{
            "Estimated Energy (kWh)": ("Estimated Energy (kWh)", "sum"),
            "Average AC Power (kW)": ("AC Power (kW)", "mean"),
            "Peak AC Power (kW)": ("AC Power (kW)", "max"),
            "Reading Count": ("AC Power (kW)", "count"),
            "Average Irradiation (W/m²)": ("Irradiation (W/m²)", "mean"),
            "Weather Readings": ("Irradiation (W/m²)", "count"),
        }
    )

    plant_daily = records.groupby(["Plant", "Date"], as_index=False).agg(
        **{
            "Estimated Energy (kWh)": ("Estimated Energy (kWh)", "sum"),
            "Average AC Power (kW)": ("AC Power (kW)", "mean"),
            "Peak AC Power (kW)": ("AC Power (kW)", "max"),
            "Inverter Count": ("Inverter", "nunique"),
            "Average Irradiation (W/m²)": ("Irradiation (W/m²)", "mean"),
            "Average Ambient Temperature (°C)": ("Ambient Temperature (°C)", "mean"),
            "Average Module Temperature (°C)": ("Module Temperature (°C)", "mean"),
            "Reading Count": ("AC Power (kW)", "count"),
            "Weather Readings": ("Irradiation (W/m²)", "count"),
        }
    )

    plant_daily["Expected Inverters"] = plant_daily["Plant"].map(inverter_counts).fillna(0).astype(int)
    reading_coverage = (
        inverter_daily.assign(_meets_minimum=inverter_daily["Reading Count"] >= min_readings)
        .groupby(["Plant", "Date"], as_index=False)
        .agg(
            **{
                "Inverters Meeting Minimum Readings": ("_meets_minimum", "sum"),
                "Minimum Inverter Readings": ("Reading Count", "min"),
            }
        )
    )
    plant_daily = plant_daily.merge(
        reading_coverage, on=["Plant", "Date"], how="left", validate="one_to_one"
    )
    plant_daily["Inverter Coverage (%)"] = np.where(
        plant_daily["Expected Inverters"] > 0,
        plant_daily["Inverter Count"] / plant_daily["Expected Inverters"] * 100,
        np.nan,
    )
    plant_daily["Reading Sufficiency Coverage (%)"] = np.where(
        plant_daily["Expected Inverters"] > 0,
        plant_daily["Inverters Meeting Minimum Readings"] / plant_daily["Expected Inverters"] * 100,
        np.nan,
    )
    plant_daily["Complete Inverter Coverage"] = (
        (plant_daily["Inverter Count"] >= plant_daily["Expected Inverters"])
        & (plant_daily["Inverters Meeting Minimum Readings"] >= plant_daily["Expected Inverters"])
    )

    for label, frame in (("inverter-day", inverter_daily), ("plant-day", plant_daily)):
        if not np.isfinite(frame["Estimated Energy (kWh)"].to_numpy(dtype=float)).all():
            raise ValueError(
                f"Aggregated {label} energy exceeded the finite numeric range. "
                "Check for implausibly large AC-power values."
            )

    plant_totals = plant_daily[["Plant", "Date", "Estimated Energy (kWh)"]].rename(
        columns={"Estimated Energy (kWh)": "Plant Energy (kWh)"}
    )
    inverter_daily = inverter_daily.merge(
        plant_totals, on=["Plant", "Date"], how="left", validate="many_to_one"
    ).merge(
        plant_daily[
            [
                "Plant",
                "Date",
                "Inverter Coverage (%)",
                "Reading Sufficiency Coverage (%)",
                "Complete Inverter Coverage",
                "Expected Inverters",
                "Inverters Meeting Minimum Readings",
            ]
        ],
        on=["Plant", "Date"],
        how="left",
        validate="many_to_one",
    )
    inverter_daily["Plant Inverter Count"] = inverter_daily["Expected Inverters"]
    inverter_daily["Energy Share (%)"] = np.where(
        inverter_daily["Plant Energy (kWh)"] > 0,
        inverter_daily["Estimated Energy (kWh)"] / inverter_daily["Plant Energy (kWh)"] * 100,
        np.nan,
    )

    baseline = (
        inverter_daily.loc[inverter_daily["Complete Inverter Coverage"]]
        .groupby(["Plant", "Inverter"])["Energy Share (%)"]
        .agg(**{"Baseline Energy Share (%)": "median", "Baseline Valid Days": "count"})
        .reset_index()
    )
    inverter_daily = inverter_daily.merge(
        baseline, on=["Plant", "Inverter"], how="left", validate="many_to_one"
    )

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        raw_rpi = (
            inverter_daily["Energy Share (%)"]
            / inverter_daily["Baseline Energy Share (%)"].replace(0, np.nan)
            * 100
        )
    rpi_out_of_range = (
        ~np.isfinite(raw_rpi)
        & inverter_daily["Energy Share (%)"].notna()
        & inverter_daily["Baseline Energy Share (%)"].notna()
        & (inverter_daily["Baseline Energy Share (%)"] > 0)
    )
    inverter_daily["Relative Performance Index"] = raw_rpi.where(
        np.isfinite(raw_rpi) & inverter_daily["Complete Inverter Coverage"], np.nan
    )
    inverter_daily["RPI Deviation"] = inverter_daily["Relative Performance Index"] - 100.0
    inverter_daily["Plant Inverter Count"] = inverter_daily["Plant"].map(inverter_counts)

    enough_readings = inverter_daily["Reading Count"] >= min_readings
    has_baseline = inverter_daily["Relative Performance Index"].notna()
    low_sun = (
        inverter_daily["Average Irradiation (W/m²)"].notna()
        & (inverter_daily["Average Irradiation (W/m²)"] < low_irr)
    )
    missing_weather = inverter_daily["Average Irradiation (W/m²)"].isna()
    single_inverter = inverter_daily["Plant Inverter Count"] <= 1
    incomplete_coverage = ~inverter_daily["Complete Inverter Coverage"].fillna(False)

    conditions = [
        inverter_daily["Reading Count"].eq(0),
        ~enough_readings,
        incomplete_coverage,
        rpi_out_of_range,
        ~has_baseline,
        low_sun,
        single_inverter,
        missing_weather,
    ]
    statuses = [
        "Not evaluated: no inverter readings",
        "Not evaluated: insufficient readings",
        "Not evaluated: incomplete plant inverter coverage",
        "Not evaluated: RPI outside numeric range",
        "Not evaluated: no usable baseline",
        "Not evaluated: low irradiation",
        "Limited value: plant has one inverter",
        "Eligible: irradiation context unavailable",
    ]
    inverter_daily["Screening Status"] = np.select(
        conditions, statuses, default="Eligible for review"
    )

    flag_condition = (
        (inverter_daily["Relative Performance Index"] < threshold)
        & enough_readings
        & has_baseline
        & ~incomplete_coverage
        & ~low_sun
        & ~single_inverter
        & inverter_daily["Reading Count"].gt(0)
    )
    inverter_daily["Screening Flag"] = flag_condition
    inverter_daily.loc[
        flag_condition & missing_weather, "Screening Status"
    ] = "Flagged for review; irradiation context unavailable"
    inverter_daily.loc[
        flag_condition & ~missing_weather, "Screening Status"
    ] = "Flagged for review"

    # Surface missing inverter-days explicitly without treating them as zero output.
    plant_dates = plant_daily[["Plant", "Date"]].drop_duplicates()
    expected_days = plant_inverters.merge(plant_dates, on="Plant", how="inner")
    observed_days = inverter_daily[["Plant", "Inverter", "Date"]]
    missing_days = expected_days.merge(
        observed_days, on=["Plant", "Inverter", "Date"], how="left", indicator=True
    )
    missing_days = missing_days.loc[
        missing_days["_merge"] == "left_only", ["Plant", "Inverter", "Date"]
    ]
    if not missing_days.empty:
        missing_days = (
            missing_days.merge(
                baseline, on=["Plant", "Inverter"], how="left", validate="many_to_one"
            )
            .merge(plant_totals, on=["Plant", "Date"], how="left", validate="many_to_one")
            .merge(
                plant_daily[
                    [
                        "Plant",
                        "Date",
                        "Inverter Coverage (%)",
                        "Reading Sufficiency Coverage (%)",
                        "Complete Inverter Coverage",
                        "Expected Inverters",
                        "Inverters Meeting Minimum Readings",
                    ]
                ],
                on=["Plant", "Date"],
                how="left",
                validate="many_to_one",
            )
        )
        missing_days["Plant Inverter Count"] = missing_days["Plant"].map(inverter_counts)
        missing_days["Estimated Energy (kWh)"] = np.nan
        missing_days["Average AC Power (kW)"] = np.nan
        missing_days["Peak AC Power (kW)"] = np.nan
        missing_days["Reading Count"] = 0
        missing_days["Average Irradiation (W/m²)"] = np.nan
        missing_days["Weather Readings"] = 0
        missing_days["Energy Share (%)"] = np.nan
        missing_days["Relative Performance Index"] = np.nan
        missing_days["RPI Deviation"] = np.nan
        missing_days["Screening Status"] = "Not evaluated: no inverter readings"
        missing_days["Screening Flag"] = False
        inverter_daily = pd.concat(
            [inverter_daily, missing_days[inverter_daily.columns]], ignore_index=True
        )

    inverter_daily = inverter_daily.sort_values(
        ["Plant", "Inverter", "Date"], kind="mergesort"
    ).reset_index(drop=True)

    inverter_summary = inverter_daily.groupby(["Plant", "Inverter"], as_index=False).agg(
        **{
            "Average Daily Energy (kWh)": ("Estimated Energy (kWh)", "mean"),
            "Median Energy Share (%)": ("Energy Share (%)", "median"),
            "Average Relative Performance Index": ("Relative Performance Index", "mean"),
            "Minimum Relative Performance Index": ("Relative Performance Index", "min"),
            "Days Observed": ("Reading Count", lambda values: int((values > 0).sum())),
            "Missing Plant-Days": ("Reading Count", lambda values: int((values == 0).sum())),
            "Flagged Days": ("Screening Flag", "sum"),
            "Average Readings per Plant-Day": ("Reading Count", "mean"),
            "Average Plant Inverter Coverage (%)": ("Inverter Coverage (%)", "mean"),
            "Average Reading Sufficiency Coverage (%)": (
                "Reading Sufficiency Coverage (%)",
                "mean",
            ),
        }
    )
    total_days = inverter_summary["Days Observed"] + inverter_summary["Missing Plant-Days"]
    inverter_summary["Daily Coverage (%)"] = np.where(
        total_days > 0, inverter_summary["Days Observed"] / total_days * 100, np.nan
    )
    inverter_summary = inverter_summary.sort_values(
        ["Plant", "Average Daily Energy (kWh)"], ascending=[True, False]
    ).reset_index(drop=True)

    # Pivot matrix for the Inverter x Date RPI Heatmap.
    heatmap_source = inverter_daily.assign(
        Label=inverter_daily["Plant"].astype(str) + " · " + inverter_daily["Inverter"].astype(str)
    )
    rpi_matrix = heatmap_source.pivot_table(
        index="Label",
        columns="Date",
        values="Relative Performance Index",
        aggfunc="mean",
    )

    plant_comparison = plant_daily.groupby("Plant", as_index=False).agg(
        **{
            "Estimated Energy (kWh)": ("Estimated Energy (kWh)", "sum"),
            "Average Daily Energy (kWh)": ("Estimated Energy (kWh)", "mean"),
            "Peak AC Power (kW)": ("Peak AC Power (kW)", "max"),
            "Observed Readings": ("Reading Count", "sum"),
            "Weather Readings": ("Weather Readings", "sum"),
            "Complete Plant-Days": ("Complete Inverter Coverage", "sum"),
            "Observed Plant-Days": ("Date", "nunique"),
        }
    )
    plant_avg_power = (
        records.groupby("Plant", as_index=False)["AC Power (kW)"]
        .mean()
        .rename(columns={"AC Power (kW)": "Average AC Power (kW)"})
    )
    plant_comparison = plant_comparison.merge(
        plant_avg_power, on="Plant", how="left", validate="one_to_one"
    )
    plant_comparison["Weather Coverage (%)"] = np.where(
        plant_comparison["Observed Readings"] > 0,
        plant_comparison["Weather Readings"] / plant_comparison["Observed Readings"] * 100,
        np.nan,
    )
    plant_comparison["Complete Coverage (%)"] = np.where(
        plant_comparison["Observed Plant-Days"] > 0,
        plant_comparison["Complete Plant-Days"] / plant_comparison["Observed Plant-Days"] * 100,
        np.nan,
    )
    plant_comparison = plant_comparison.drop(columns=["Weather Readings"])

    hourly = records.groupby(["Plant", "Hour"], as_index=False).agg(
        **{
            "Average AC Power (kW)": ("AC Power (kW)", "mean"),
            "Peak AC Power (kW)": ("AC Power (kW)", "max"),
            "Reading Count": ("AC Power (kW)", "count"),
        }
    )

    hourly_summary_rows = []
    for plant, group in hourly.groupby("Plant", sort=True):
        peak_row = group.loc[group["Average AC Power (kW)"].idxmax()]
        active_hours = int((group["Average AC Power (kW)"] > 0.5).sum())
        hourly_summary_rows.append({
            "Plant": plant,
            "Peak Hour": f"{int(peak_row['Hour']):02d}:00",
            "Peak Hourly Avg (kW)": float(peak_row["Average AC Power (kW)"]),
            "Active Daylight Hours": active_hours,
        })
    hourly_summary = pd.DataFrame(hourly_summary_rows)

    weather_observations = records.groupby(["Plant", "Date Time"], as_index=False).agg(
        **{
            "Plant AC Power (kW)": ("AC Power (kW)", "sum"),
            "Irradiation (W/m²)": ("Irradiation (W/m²)", "mean"),
            "Ambient Temperature (°C)": ("Ambient Temperature (°C)", "mean"),
            "Module Temperature (°C)": ("Module Temperature (°C)", "mean"),
            "Inverters Observed": ("Inverter", "nunique"),
        }
    )
    weather_observations["Expected Inverters"] = weather_observations["Plant"].map(inverter_counts)
    weather_observations["Inverter Coverage (%)"] = np.where(
        weather_observations["Expected Inverters"] > 0,
        weather_observations["Inverters Observed"] / weather_observations["Expected Inverters"] * 100,
        np.nan,
    )
    weather_observations["Complete Timestamp Coverage"] = (
        weather_observations["Inverters Observed"] >= weather_observations["Expected Inverters"]
    )
    if not np.isfinite(weather_observations["Plant AC Power (kW)"].to_numpy(dtype=float)).all():
        raise ValueError(
            "Aggregated plant AC power exceeded the finite numeric range during weather analysis. "
            "Check for implausibly large AC-power values."
        )

    correlation_rows = []
    for plant, plant_weather in weather_observations.groupby("Plant", sort=True):
        for column in WEATHER_COLUMNS:
            paired = plant_weather.loc[
                plant_weather["Complete Timestamp Coverage"],
                ["Plant AC Power (kW)", column],
            ].dropna().copy()
            filtering_rule = (
                "Paired plant-timestamp observations with all source-listed inverters present"
            )
            if column == "Irradiation (W/m²)":
                paired = paired.loc[paired[column] >= WEATHER_CORRELATION_MIN_IRRADIATION_W_M2]
                filtering_rule += f"; irradiation ≥ {WEATHER_CORRELATION_MIN_IRRADIATION_W_M2:g} W/m²"
            correlation_rows.append({
                "Plant": plant,
                "Variable": column,
                "Pearson r": _pearson(paired["Plant AC Power (kW)"], paired[column]),
                "Paired Plant-Timestamps": int(len(paired)),
                "Filtering Rule": filtering_rule,
            })
    correlations = pd.DataFrame(correlation_rows)

    flag_columns = [
        "Plant",
        "Inverter",
        "Date",
        "Estimated Energy (kWh)",
        "Average Irradiation (W/m²)",
        "Weather Readings",
        "Energy Share (%)",
        "Baseline Energy Share (%)",
        "Baseline Valid Days",
        "Relative Performance Index",
        "RPI Deviation",
        "Reading Count",
        "Inverter Coverage (%)",
        "Screening Status",
    ]
    screening_flags = (
        inverter_daily.loc[inverter_daily["Screening Flag"], flag_columns]
        .sort_values(["Relative Performance Index", "Date"])
        .reset_index(drop=True)
    )
    screening_review = inverter_daily.loc[
        ~inverter_daily["Screening Flag"], flag_columns
    ].reset_index(drop=True)
    status_counts = (
        inverter_daily.groupby("Screening Status", as_index=False)
        .size()
        .rename(columns={"size": "Inverter-days"})
        .sort_values("Inverter-days", ascending=False)
        .reset_index(drop=True)
    )

    interval_meta = records.attrs.get("method_metadata", {})
    interval_groups = pd.DataFrame(interval_meta.get("interval_groups", []))
    with np.errstate(over="ignore", invalid="ignore"):
        total_energy = float(records["Estimated Energy (kWh)"].sum())
    if not np.isfinite(total_energy):
        raise ValueError(
            "Total estimated energy exceeded the finite numeric range. "
            "Check for implausibly large AC-power values or an unexpectedly large dataset."
        )

    observed_plant_days = int(plant_daily[["Plant", "Date"]].drop_duplicates().shape[0])
    complete_plant_days = int(plant_daily["Complete Inverter Coverage"].fillna(False).sum())

    summary = {
        "record_count": int(len(records)),
        "plant_count": int(records["Plant"].nunique()),
        "inverter_count": int(plant_inverters.drop_duplicates().shape[0]),
        "date_count": int(records["Date"].nunique()),
        "observed_plant_days": observed_plant_days,
        "complete_plant_days": complete_plant_days,
        "complete_plant_day_pct": (
            complete_plant_days / observed_plant_days * 100 if observed_plant_days else 0.0
        ),
        "total_energy_kwh": total_energy,
        "average_ac_power_kw": float(records["AC Power (kW)"].mean()),
        "peak_ac_power_kw": float(records["AC Power (kW)"].max()),
        "first_date": records["Date"].min(),
        "last_date": records["Date"].max(),
        "flagged_inverter_days": int(inverter_daily["Screening Flag"].sum()),
        "inverter_days_without_readings": int((inverter_daily["Reading Count"] == 0).sum()),
        "weather_coverage_pct": float(records["Irradiation (W/m²)"].notna().mean() * 100),
        "large_gap_count": (
            int(interval_groups["Large Gap Count"].sum()) if not interval_groups.empty else 0
        ),
        "fallback_interval_groups": (
            int(interval_groups["Interval Fallback Used"].sum()) if not interval_groups.empty else 0
        ),
    }

    method_metadata = {
        **interval_meta,
        "energy_formula": "AC power (kW) × inferred nominal interval (hours)",
        "screening_threshold": threshold,
        "minimum_readings": int(min_readings),
        "low_irradiation_exclusion_w_m2": low_irr,
        "baseline_period": f"{summary['first_date']} to {summary['last_date']}",
        "baseline_definition": (
            "Median daily inverter energy share on plant-days with complete source-inverter "
            "coverage within the selected analysis window"
        ),
        "plant_coverage_definition": (
            "Observed distinct inverters and inverters meeting the configured minimum daily "
            "reading count, each divided by the source-wide inverter inventory for that plant"
        ),
        "baseline_coverage_rule": (
            "Every source-listed inverter must have at least the configured minimum reading count on a plant-day"
        ),
        "weather_correlation_basis": (
            "Plant AC power summed at each unique plant timestamp; only timestamps containing every "
            "source-listed inverter are used; correlation computed separately per plant"
        ),
        "weather_timestamp_granularity": (
            "One observation per plant and unique timestamp with complete inverter coverage for correlation"
        ),
    }

    quality_report.setdefault("valid_generation_rows", len(records))
    quality_report.setdefault("weather_coverage_pct", summary["weather_coverage_pct"])

    return {
        "records": records,
        "plant_daily": plant_daily,
        "plant_comparison": plant_comparison,
        "inverter_daily": inverter_daily,
        "inverter_summary": inverter_summary,
        "rpi_matrix": rpi_matrix,
        "hourly_profile": hourly,
        "hourly_summary": hourly_summary,
        "screening_flags": screening_flags,
        "screening_review": screening_review,
        "status_counts": status_counts,
        "weather_correlations": correlations,
        "weather_observations": weather_observations,
        "quality_report": quality_report,
        "file_inventory": file_inventory,
        "method_metadata": method_metadata,
        "summary": summary,
    }
