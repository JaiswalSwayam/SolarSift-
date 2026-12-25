from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd


def resolve_date_range(value: Any) -> tuple[date | datetime, date | datetime] | None:
    """Normalize Streamlit's date_input scalar/range return shapes."""
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        if len(value) == 0:
            return None
        if len(value) == 1:
            selected = value[0]
            return (selected, selected) if selected is not None else None
        if len(value) == 2:
            start, end = value
            if start is None or end is None:
                return None
            return start, end
        raise ValueError("Date range must contain zero, one or two dates.")
    return value, value


def preset_date_window(
    min_date: date, max_date: date, preset: str
) -> tuple[date, date]:
    """Compute a bounded date range from a sidebar quick-select preset."""
    if preset == "Last 7 days":
        return max(min_date, max_date - timedelta(days=6)), max_date
    if preset == "Last 14 days":
        return max(min_date, max_date - timedelta(days=13)), max_date
    if preset == "First 7 days":
        return min_date, min(max_date, min_date + timedelta(days=6))
    return min_date, max_date


def format_number(value: Any, decimals: int = 1, suffix: str = "") -> str:
    """Safely format numeric values with thousands separators."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(num):
        return "—"
    return f"{num:,.{decimals}f}{suffix}"


def build_impact_snapshot(analysis: dict[str, Any]) -> dict[str, int | float | None]:
    """Return dataset/process indicators for the IDT & SDG page.

    Values describe the scope and completeness of the selected analysis and are
    never framed as energy saved, avoided emissions, or efficiency gains.
    """
    summary = analysis.get("summary") or {}
    plant_daily = analysis.get("plant_daily")

    if isinstance(plant_daily, pd.DataFrame) and not plant_daily.empty:
        if {"Plant", "Date"}.issubset(plant_daily.columns):
            observed_plant_days = int(plant_daily[["Plant", "Date"]].drop_duplicates().shape[0])
        else:
            observed_plant_days = int(len(plant_daily))
        if "Complete Inverter Coverage" in plant_daily.columns:
            complete_plant_days = int(
                plant_daily["Complete Inverter Coverage"].fillna(False).astype(bool).sum()
            )
        else:
            complete_plant_days = 0
    else:
        observed_plant_days = 0
        complete_plant_days = 0

    coverage_pct = (
        complete_plant_days / observed_plant_days * 100.0
        if observed_plant_days
        else None
    )

    energy_value = summary.get("total_energy_kwh")
    try:
        energy_value = float(energy_value) if energy_value is not None else None
    except (TypeError, ValueError):
        energy_value = None
    if energy_value is not None and not math.isfinite(energy_value):
        energy_value = None

    weather_coverage = summary.get("weather_coverage_pct")
    try:
        weather_coverage = float(weather_coverage) if weather_coverage is not None else None
    except (TypeError, ValueError):
        weather_coverage = None
    if weather_coverage is not None and not math.isfinite(weather_coverage):
        weather_coverage = None

    return {
        "records_analysed": int(summary.get("record_count", 0) or 0),
        "plants_included": int(summary.get("plant_count", 0) or 0),
        "inverters_included": int(summary.get("inverter_count", 0) or 0),
        "observed_plant_days": observed_plant_days,
        "complete_plant_days": complete_plant_days,
        "complete_plant_day_coverage_pct": coverage_pct,
        "estimated_energy_kwh_in_dataset": energy_value,
        "screening_flags_for_review": int(summary.get("flagged_inverter_days", 0) or 0),
        "weather_coverage_pct": weather_coverage,
    }
