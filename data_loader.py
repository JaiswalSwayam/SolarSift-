from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

GENERATION_REQUIRED = {"DATE_TIME", "SOURCE_KEY", "AC_POWER"}
WEATHER_REQUIRED = {"DATE_TIME", "IRRADIATION"}
WEATHER_COLUMNS = ["AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]
TIMESTAMP_NOTE = (
    "Timezone-aware timestamps converted to UTC; timezone-naive timestamps interpreted as UTC"
)


def _normalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise source headers and reject collisions introduced by normalisation."""
    result = frame.copy()
    columns = [
        re.sub(r"_+", "_", str(column).strip().lstrip("\ufeff").upper().replace(" ", "_"))
        for column in result.columns
    ]
    duplicates = sorted({name for name in columns if columns.count(name) > 1})
    if duplicates:
        raise ValueError(
            "CSV contains duplicate columns after header normalisation: "
            + ", ".join(duplicates)
            + ". Keep one column for each field."
        )
    result.columns = columns
    return result


def _parse_datetimes(values: pd.Series) -> pd.Series:
    """Parse timestamps consistently; offset-aware values are normalised to UTC."""
    try:
        parsed = pd.to_datetime(values, errors="coerce", format="mixed", dayfirst=True, utc=True)
    except (TypeError, ValueError):
        parsed = pd.to_datetime(values, errors="coerce", dayfirst=True, utc=True)
    return parsed.dt.tz_localize(None)


def _normalised_plant_ids(frame: pd.DataFrame) -> list[str]:
    """Return stable PLANT_ID strings despite pandas int/float inference."""
    if "PLANT_ID" not in frame.columns:
        return []
    values = (
        frame["PLANT_ID"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .unique()
        .tolist()
    )
    normalized: list[str] = []
    for value in values:
        text = str(value)
        integer_float = re.fullmatch(r"([+-]?\d+)\.0+", text)
        normalized.append(integer_float.group(1) if integer_float else text)
    return sorted(set(normalized))


def _plant_label(filename: str, fallback_index: int, frame: pd.DataFrame | None = None) -> str:
    """Resolve a stable plant label from the filename and source PLANT_ID."""
    filename_match = re.search(r"plant[\s_-]*([0-9]+)", filename.lower())
    filename_label = f"Plant {int(filename_match.group(1))}" if filename_match else None

    if frame is not None and "PLANT_ID" in frame.columns:
        identifiers = _normalised_plant_ids(frame)
        if len(identifiers) > 1:
            raise ValueError(
                f"{filename} contains multiple PLANT_ID values. Split the file by plant before loading it."
            )
        if identifiers:
            plant_id = str(identifiers[0])
            id_match = re.search(r"plant[\s_-]*([0-9]+)", plant_id.lower())
            id_label = f"Plant {int(id_match.group(1))}" if id_match else f"Plant {plant_id}"
            if filename_label and id_match and filename_label != id_label:
                raise ValueError(
                    f"{filename} is labelled {filename_label}, but its PLANT_ID identifies {id_label}. "
                    "Rename the file or correct the PLANT_ID values."
                )
            return filename_label or id_label

    return filename_label or f"Plant {fallback_index}"


def _read_source(source: Any) -> tuple[str, pd.DataFrame]:
    """Read a CSV path or file-like object while catching duplicate raw headers."""
    if isinstance(source, tuple) and len(source) == 2:
        name, payload = source
    else:
        name, payload = getattr(source, "name", str(source)), source

    try:
        if isinstance(payload, (str, Path)):
            with Path(payload).expanduser().open("r", encoding="utf-8-sig", newline="") as handle:
                raw_header = next(csv.reader(handle), [])
        else:
            if hasattr(payload, "seek"):
                payload.seek(0)
            first_line = payload.readline()
            if isinstance(first_line, bytes):
                first_line = first_line.decode("utf-8-sig")
            raw_header = next(csv.reader([first_line]), [])
            if hasattr(payload, "seek"):
                payload.seek(0)
        raw_names = [str(column).strip().lstrip("\ufeff") for column in raw_header]
        exact_duplicates = sorted({col for col in raw_names if raw_names.count(col) > 1})
        if exact_duplicates:
            raise ValueError(
                "CSV contains duplicate source headers: "
                + ", ".join(exact_duplicates)
                + ". Keep one column for each field."
            )
        frame = pd.read_csv(payload, encoding="utf-8-sig")
    except Exception as exc:
        if isinstance(exc, ValueError) and "duplicate source headers" in str(exc):
            raise
        raise ValueError(f"Could not read {name} as a CSV file: {exc}") from exc

    if frame.empty:
        raise ValueError(f"{name} is empty.")
    return str(name), _normalise_columns(frame)


def _coerce_numeric(frame: pd.DataFrame, columns: Iterable[str]) -> dict[str, int]:
    """Coerce numeric columns and replace +/- infinity with missing values."""
    non_finite_counts: dict[str, int] = {}
    for column in columns:
        if column in frame.columns:
            numeric = pd.to_numeric(frame[column], errors="coerce")
            non_finite = numeric.notna() & ~np.isfinite(numeric)
            non_finite_counts[column] = int(non_finite.sum())
            frame[column] = numeric.mask(non_finite, np.nan)
    return non_finite_counts


def fingerprint_uploaded_files(uploaded_files: list[Any]) -> str:
    """Return a stable SHA-256 fingerprint for uploaded file caching."""
    hasher = hashlib.sha256()
    for file in sorted(uploaded_files, key=lambda f: getattr(f, "name", "")):
        name = getattr(file, "name", "unknown")
        hasher.update(name.encode("utf-8"))
        if hasattr(file, "getvalue"):
            hasher.update(file.getvalue())
        elif hasattr(file, "seek") and hasattr(file, "read"):
            file.seek(0)
            hasher.update(file.read())
            file.seek(0)
    return hasher.hexdigest()


def prepare_dataset(
    generation_sources: list[Any],
    weather_sources: list[Any] | None = None,
) -> pd.DataFrame:
    """Load, validate, clean, and join generation and optional weather CSV sources."""
    if not generation_sources:
        raise ValueError("At least one generation CSV file is required.")

    generation_frames: list[pd.DataFrame] = []
    inventory: list[dict[str, Any]] = []
    source_inverter_inventory: set[tuple[str, str]] = set()
    plant_id_to_label: dict[str, str] = {}
    label_to_plant_ids: dict[str, set[str]] = {}
    quality: dict[str, Any] = {
        "generation_original_rows": 0,
        "invalid_timestamps": 0,
        "missing_ac_power": 0,
        "non_finite_ac_power": 0,
        "non_finite_optional_generation_values": 0,
        "negative_ac_power": 0,
        "missing_inverter_id": 0,
        "duplicate_rows_removed": 0,
        "valid_generation_rows": 0,
        "weather_original_rows": 0,
        "invalid_weather_timestamps": 0,
        "non_finite_weather_values": 0,
        "weather_duplicate_keys_aggregated": 0,
        "weather_unmatched_generation_rows": None,
        "timestamp_normalization": TIMESTAMP_NOTE,
    }

    for index, source in enumerate(generation_sources, start=1):
        filename, frame = _read_source(source)
        missing = GENERATION_REQUIRED - set(frame.columns)
        if missing:
            raise ValueError(
                f"{filename} is missing required generation columns: "
                + ", ".join(sorted(missing))
            )

        original_count = len(frame)
        quality["generation_original_rows"] += original_count
        frame["DATE_TIME"] = _parse_datetimes(frame["DATE_TIME"])
        quality["invalid_timestamps"] += int(frame["DATE_TIME"].isna().sum())

        non_finite = _coerce_numeric(
            frame, ["DC_POWER", "AC_POWER", "DAILY_YIELD", "TOTAL_YIELD"]
        )
        quality["non_finite_ac_power"] += non_finite.get("AC_POWER", 0)
        quality["non_finite_optional_generation_values"] += sum(
            count for column, count in non_finite.items() if column != "AC_POWER"
        )
        quality["missing_ac_power"] += int(frame["AC_POWER"].isna().sum())
        quality["negative_ac_power"] += int((frame["AC_POWER"] < 0).sum())

        inverter_ids = frame["SOURCE_KEY"].astype("string").str.strip()
        missing_inverter = inverter_ids.isna() | inverter_ids.eq("")
        quality["missing_inverter_id"] += int(missing_inverter.sum())

        has_filename_plant = re.search(r"plant[\s_-]*([0-9]+)", filename.lower()) is not None
        has_source_plant_id = (
            "PLANT_ID" in frame.columns
            and frame["PLANT_ID"]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
            .notna()
            .any()
        )
        if len(generation_sources) > 1 and not has_filename_plant and not has_source_plant_id:
            raise ValueError(
                f"{filename} has no unambiguous plant identity. When loading multiple generation files, "
                "include Plant_N in each filename or provide a single-value PLANT_ID column."
            )

        plant_label = _plant_label(filename, index, frame)
        for plant_id in _normalised_plant_ids(frame):
            existing_label = plant_id_to_label.get(plant_id)
            if existing_label is not None and existing_label != plant_label:
                raise ValueError(
                    f"PLANT_ID {plant_id} is assigned to both {existing_label} and {plant_label}. "
                    "Correct the filenames or source identifiers before loading."
                )
            existing_ids = label_to_plant_ids.get(plant_label, set())
            if existing_ids and plant_id not in existing_ids:
                raise ValueError(
                    f"{plant_label} is associated with multiple PLANT_ID values: "
                    f"{', '.join(sorted(existing_ids | {plant_id}))}. "
                    "Split or correct the source files before loading."
                )
            plant_id_to_label[plant_id] = plant_label
            label_to_plant_ids.setdefault(plant_label, set()).add(plant_id)

        source_inverter_inventory.update(
            (plant_label, str(value))
            for value in inverter_ids.loc[~missing_inverter].dropna().unique()
        )

        frame["Inverter"] = inverter_ids
        keep_rows = (
            frame["DATE_TIME"].notna()
            & frame["AC_POWER"].notna()
            & (frame["AC_POWER"] >= 0)
            & ~missing_inverter
        )
        frame = frame.loc[keep_rows].copy()
        frame["Plant"] = plant_label
        frame["Inverter"] = frame["Inverter"].astype(str)

        for column in ["DC_POWER", "DAILY_YIELD", "TOTAL_YIELD"]:
            if column not in frame.columns:
                frame[column] = float("nan")

        before_dedupe = len(frame)
        frame = frame.sort_values(
            ["Plant", "Inverter", "DATE_TIME"], kind="mergesort"
        ).drop_duplicates(["Plant", "Inverter", "DATE_TIME"], keep="last")
        quality["duplicate_rows_removed"] += before_dedupe - len(frame)

        inventory.append({
            "File": Path(filename).name,
            "Type": "Generation",
            "Plant": plant_label,
            "Original Rows": original_count,
            "Retained Rows": len(frame),
            "Dropped Rows": original_count - len(frame),
        })
        generation_frames.append(
            frame[
                [
                    "DATE_TIME",
                    "Plant",
                    "Inverter",
                    "DC_POWER",
                    "AC_POWER",
                    "DAILY_YIELD",
                    "TOTAL_YIELD",
                ]
            ]
        )

    generation = pd.concat(generation_frames, ignore_index=True)
    generation = generation.sort_values(["Plant", "Inverter", "DATE_TIME"], kind="mergesort")
    before_global_dedupe = len(generation)
    generation = generation.drop_duplicates(["Plant", "Inverter", "DATE_TIME"], keep="last")
    quality["duplicate_rows_removed"] += before_global_dedupe - len(generation)

    generation_plant_labels = sorted(generation["Plant"].dropna().unique().tolist())
    weather_frames: list[pd.DataFrame] = []

    for index, source in enumerate(weather_sources or [], start=1):
        filename, frame = _read_source(source)
        missing = WEATHER_REQUIRED - set(frame.columns)
        if missing:
            raise ValueError(
                f"{filename} is missing required weather columns: " + ", ".join(sorted(missing))
            )

        original_count = len(frame)
        quality["weather_original_rows"] += original_count
        frame["DATE_TIME"] = _parse_datetimes(frame["DATE_TIME"])
        quality["invalid_weather_timestamps"] += int(frame["DATE_TIME"].isna().sum())
        frame = frame.dropna(subset=["DATE_TIME"]).copy()

        filename_match = re.search(r"plant[\s_-]*([0-9]+)", filename.lower())
        filename_label = f"Plant {int(filename_match.group(1))}" if filename_match else None
        weather_ids = _normalised_plant_ids(frame)
        _plant_label(filename, index, frame)
        weather_id = str(weather_ids[0]) if weather_ids else None
        mapped_label = plant_id_to_label.get(weather_id) if weather_id else None

        if mapped_label:
            if filename_label and filename_label != mapped_label:
                raise ValueError(
                    f"{filename} is labelled {filename_label}, but its PLANT_ID maps to "
                    f"{mapped_label} in the generation files. Correct the file identity."
                )
            weather_plant_label = mapped_label
        elif filename_label:
            if filename_label not in generation_plant_labels:
                raise ValueError(
                    f"{filename} identifies {filename_label}, but no generation file for that plant was loaded."
                )
            known_ids = label_to_plant_ids.get(filename_label, set())
            if weather_id and known_ids and weather_id not in known_ids:
                raise ValueError(
                    f"{filename} has PLANT_ID {weather_id}, which does not match "
                    f"{filename_label}'s generation PLANT_ID."
                )
            weather_plant_label = filename_label
        elif len(generation_plant_labels) == 1:
            only_plant = generation_plant_labels[0]
            known_ids = label_to_plant_ids.get(only_plant, set())
            if weather_id and known_ids and weather_id not in known_ids:
                raise ValueError(
                    f"{filename} has PLANT_ID {weather_id}, which does not match the "
                    f"single generation plant {only_plant}."
                )
            weather_plant_label = only_plant
        else:
            raise ValueError(
                f"{filename} has no unambiguous plant identity. Weather files for a multi-plant "
                "dataset must include Plant_N in the filename or a matching PLANT_ID column."
            )

        frame["Plant"] = weather_plant_label
        non_finite_weather = _coerce_numeric(frame, WEATHER_COLUMNS)
        quality["non_finite_weather_values"] += sum(non_finite_weather.values())
        for column in WEATHER_COLUMNS:
            if column not in frame.columns:
                frame[column] = float("nan")

        before = len(frame)
        frame = frame.groupby(["Plant", "DATE_TIME"], as_index=False)[WEATHER_COLUMNS].mean()
        quality["weather_duplicate_keys_aggregated"] += before - len(frame)

        inventory.append({
            "File": Path(filename).name,
            "Type": "Weather",
            "Plant": weather_plant_label,
            "Original Rows": original_count,
            "Retained Rows": len(frame),
            "Dropped Rows": original_count - len(frame),
        })
        weather_frames.append(frame)

    if weather_frames:
        weather = pd.concat(weather_frames, ignore_index=True)
        before = len(weather)
        weather = weather.groupby(["Plant", "DATE_TIME"], as_index=False)[WEATHER_COLUMNS].mean()
        quality["weather_duplicate_keys_aggregated"] += before - len(weather)
        generation = generation.merge(
            weather,
            on=["Plant", "DATE_TIME"],
            how="left",
            validate="many_to_one",
            indicator="_weather_match",
        )
        quality["weather_unmatched_generation_rows"] = int(
            (generation["_weather_match"] == "left_only").sum()
        )
        generation = generation.drop(columns=["_weather_match"])
    else:
        for column in WEATHER_COLUMNS:
            generation[column] = pd.NA

    quality["valid_generation_rows"] = int(len(generation))
    quality["weather_coverage_pct"] = (
        float(generation["IRRADIATION"].notna().mean() * 100) if len(generation) else 0.0
    )

    generation = generation.rename(
        columns={
            "DATE_TIME": "Date Time",
            "DC_POWER": "DC Power (kW)",
            "AC_POWER": "AC Power (kW)",
            "DAILY_YIELD": "Daily Yield (source)",
            "TOTAL_YIELD": "Total Yield (source)",
            "AMBIENT_TEMPERATURE": "Ambient Temperature (°C)",
            "MODULE_TEMPERATURE": "Module Temperature (°C)",
            "IRRADIATION": "Irradiation (W/m²)",
        }
    )
    generation["Date"] = generation["Date Time"].dt.date
    generation["Hour"] = generation["Date Time"].dt.hour
    generation["Minute"] = generation["Date Time"].dt.minute
    generation = generation.sort_values(
        ["Plant", "Inverter", "Date Time"], kind="mergesort"
    ).reset_index(drop=True)

    if generation.empty:
        raise ValueError("No valid generation readings remain after validation and cleaning.")

    generation.attrs["quality_report"] = quality
    generation.attrs["file_inventory"] = inventory
    generation.attrs["source_type"] = "CSV files"
    generation.attrs["inverter_inventory"] = sorted(source_inverter_inventory)
    return generation


def load_from_directory(directory: str | Path) -> pd.DataFrame:
    """Recursively discover and load generation and weather CSVs from a folder."""
    path = Path(directory).expanduser()
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(f"Data directory not found: {path}")
    csv_files = sorted(path.rglob("*.csv"))
    generation_files = [p for p in csv_files if "generation" in p.name.lower()]
    weather_files = [p for p in csv_files if "weather" in p.name.lower()]
    if not generation_files:
        raise FileNotFoundError(f"No generation CSV files found in {path}")
    return prepare_dataset(generation_files, weather_files)


def split_uploaded_files(uploaded_files: list[Any]) -> tuple[list[Any], list[Any]]:
    """Split uploaded CSV file objects into generation and weather lists."""
    generation_files: list[Any] = []
    weather_files: list[Any] = []
    for file in uploaded_files:
        name = getattr(file, "name", "").lower()
        if "generation" in name:
            generation_files.append(file)
        elif "weather" in name:
            weather_files.append(file)
    return generation_files, weather_files
