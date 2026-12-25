from __future__ import annotations

import io
import json
import zipfile
from typing import Any

import pandas as pd

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _protect_cell(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    trimmed = value.lstrip(" \t\r\n")
    if trimmed.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def csv_bytes(frame: pd.DataFrame) -> bytes:
    """Return UTF-8-BOM CSV bytes with spreadsheet formula injection mitigated."""
    safe = frame.copy()
    for column in safe.columns:
        if pd.api.types.is_object_dtype(safe[column]) or pd.api.types.is_string_dtype(safe[column]):
            safe[column] = safe[column].map(_protect_cell)
    return safe.to_csv(index=False).encode("utf-8-sig")


def json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize analysis metadata or summary dictionaries safely to UTF-8 JSON."""
    return json.dumps(payload, indent=2, default=str, ensure_ascii=False).encode("utf-8")


def analysis_bundle_zip(analysis: dict[str, Any], source_label: str) -> bytes:
    """Package filtered outputs, quality report, and methodology into one ZIP archive."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        exports = {
            "solarsift_daily_plant_summary.csv": analysis.get("plant_daily"),
            "solarsift_inverter_summary.csv": analysis.get("inverter_summary"),
            "solarsift_relative_output_flags.csv": analysis.get("screening_flags"),
            "solarsift_screening_review.csv": analysis.get("screening_review"),
            "solarsift_weather_correlations.csv": analysis.get("weather_correlations"),
            "solarsift_cleaned_records.csv": analysis.get("records"),
        }
        for filename, frame in exports.items():
            if isinstance(frame, pd.DataFrame):
                archive.writestr(filename, csv_bytes(frame))

        report_payload = {
            "source": source_label,
            "summary": analysis.get("summary", {}),
            "quality_report": analysis.get("quality_report", {}),
            "method_metadata": analysis.get("method_metadata", {}),
        }
        archive.writestr("solarsift_report_metadata.json", json_bytes(report_payload))
    return buffer.getvalue()
