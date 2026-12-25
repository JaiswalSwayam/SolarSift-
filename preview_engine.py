"""Pure-Python dataset analyzer supporting both Kaggle and local solar CSVs.

Handles the mixed timestamp formats found in Ani Kannal's Kaggle dataset
(Plant 1 uses DD-MM-YYYY HH:MM, Plant 2 uses YYYY-MM-DD HH:MM:SS), computes
inferred sampling intervals, daily plant coverage, inverter shares, median RPI
baselines, screening flags, and per-plant weather correlations.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


_TIMESTAMP_FORMATS = (
    "%d-%m-%Y %H:%M",
    "%d-%m-%Y %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%d/%m/%Y %H:%M:%S",
)


def _parse_ts(raw: str) -> datetime | None:
    text = raw.strip()
    if not text:
        return None
    for fmt in _TIMESTAMP_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def _safe_float(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _plant_from_filename(name: str) -> str:
    lowered = name.lower()
    if "plant_1" in lowered or "plant 1" in lowered:
        return "Plant 1"
    if "plant_2" in lowered or "plant 2" in lowered:
        return "Plant 2"
    return "Plant 1"


def _read_csv_directory(data_dir: Path) -> tuple[list[dict], list[dict], dict[str, int]]:
    records: list[dict] = []
    weather_map: dict[tuple[str, str], dict] = {}
    inventory: list[dict] = []
    quality = {
        "generation_original_rows": 0,
        "invalid_timestamps": 0,
        "missing_ac_power": 0,
        "negative_ac_power": 0,
        "duplicate_rows_removed": 0,
        "weather_original_rows": 0,
        "invalid_weather_timestamps": 0,
    }

    csv_files = sorted(data_dir.rglob("*.csv"))
    wx_files = [p for p in csv_files if "weather" in p.name.lower()]
    gen_files = [p for p in csv_files if "generation" in p.name.lower()]

    weather_buckets: dict[tuple[str, str], list[tuple[float | None, float | None, float | None]]] = defaultdict(list)
    for wx_path in wx_files:
        plant = _plant_from_filename(wx_path.name)
        count = 0
        with wx_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                quality["weather_original_rows"] += 1
                ts = _parse_ts(row.get("DATE_TIME", ""))
                if ts is None:
                    quality["invalid_weather_timestamps"] += 1
                    continue
                irr = _safe_float(row.get("IRRADIATION"))
                amb = _safe_float(row.get("AMBIENT_TEMPERATURE"))
                mod = _safe_float(row.get("MODULE_TEMPERATURE"))
                # Kaggle irradiation is typically recorded in kW/m² (0.0 to ~1.2); normalize to W/m² if needed.
                if irr is not None and irr <= 2.5:
                    irr = irr * 1000.0
                weather_buckets[(plant, ts.isoformat())].append((irr, amb, mod))
                count += 1
        inventory.append({"file": wx_path.name, "type": "Weather", "plant": plant, "rows": count})

    for key, samples in weather_buckets.items():
        irrs = [s[0] for s in samples if s[0] is not None]
        ambs = [s[1] for s in samples if s[1] is not None]
        mods = [s[2] for s in samples if s[2] is not None]
        weather_map[key] = {
            "irr": sum(irrs) / len(irrs) if irrs else None,
            "amb": sum(ambs) / len(ambs) if ambs else None,
            "mod": sum(mods) / len(mods) if mods else None,
        }

    seen_keys: set[tuple[str, str, str]] = set()
    for gen_path in gen_files:
        plant = _plant_from_filename(gen_path.name)
        retained = 0
        with gen_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                quality["generation_original_rows"] += 1
                ts = _parse_ts(row.get("DATE_TIME", ""))
                if ts is None:
                    quality["invalid_timestamps"] += 1
                    continue
                inv = (row.get("SOURCE_KEY") or "").strip()
                if not inv:
                    continue
                ac = _safe_float(row.get("AC_POWER"))
                if ac is None:
                    quality["missing_ac_power"] += 1
                    continue
                if ac < 0:
                    quality["negative_ac_power"] += 1
                    continue
                dedupe_key = (plant, inv, ts.isoformat())
                if dedupe_key in seen_keys:
                    quality["duplicate_rows_removed"] += 1
                    continue
                seen_keys.add(dedupe_key)
                wx = weather_map.get((plant, ts.isoformat()))
                records.append(
                    {
                        "plant": plant,
                        "inverter": inv,
                        "dt": ts,
                        "date": ts.date().isoformat(),
                        "hour": ts.hour,
                        "ac": ac,
                        "irr": wx["irr"] if wx else None,
                        "amb": wx["amb"] if wx else None,
                        "mod": wx["mod"] if wx else None,
                    }
                )
                retained += 1
        inventory.append({"file": gen_path.name, "type": "Generation", "plant": plant, "rows": retained})

    return records, inventory, quality


def _infer_interval_hours(records: list[dict]) -> dict[tuple[str, str], float]:
    """Infer nominal sampling interval per plant/inverter in hours (5–60 min)."""
    timestamps: dict[tuple[str, str], list[datetime]] = defaultdict(list)
    for r in records:
        timestamps[(r["plant"], r["inverter"])].append(r["dt"])

    intervals: dict[tuple[str, str], float] = {}
    for key, ts_list in timestamps.items():
        ts_list.sort()
        gaps = []
        for prev, curr in zip(ts_list, ts_list[1:]):
            mins = (curr - prev).total_seconds() / 60.0
            if 5.0 <= mins <= 60.0:
                gaps.append(mins)
        nominal_min = statistics.median(gaps) if gaps else 15.0
        intervals[key] = nominal_min / 60.0
    return intervals


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return round(num / (dx * dy), 3)


def compute_preview(
    data_dir: Path | None = None,
    threshold: float = 70.0,
    min_readings: int = 48,
    low_irr_cutoff: float = 100.0,
) -> dict:
    base = data_dir or Path(__file__).resolve().parent / "data" / "demo"
    records, inventory, quality = _read_csv_directory(base)
    if not records:
        raise ValueError(f"No valid solar generation records found in {base}")

    intervals = _infer_interval_hours(records)
    inverters_by_plant: dict[str, set[str]] = defaultdict(set)
    for r in records:
        inverters_by_plant[r["plant"]].add(r["inverter"])

    inv_daily_agg: dict[tuple[str, str, str], dict] = defaultdict(
        lambda: {"energy": 0.0, "readings": 0, "irr_sum": 0.0, "irr_cnt": 0, "peak": 0.0}
    )
    plant_daily_agg: dict[tuple[str, str], dict] = defaultdict(
        lambda: {"energy": 0.0, "readings": 0, "peak": 0.0, "invs": set(), "irr_sum": 0.0, "irr_cnt": 0}
    )
    hourly_agg: dict[tuple[str, int], list[float]] = defaultdict(list)
    plant_ts_agg: dict[tuple[str, str], dict] = defaultdict(
        lambda: {"ac": 0.0, "invs": set(), "irr": None, "mod": None, "amb": None}
    )

    total_energy = 0.0
    for r in records:
        energy = r["ac"] * intervals[(r["plant"], r["inverter"])]
        total_energy += energy

        ik = (r["plant"], r["inverter"], r["date"])
        inv_daily_agg[ik]["energy"] += energy
        inv_daily_agg[ik]["readings"] += 1
        inv_daily_agg[ik]["peak"] = max(inv_daily_agg[ik]["peak"], r["ac"])
        if r["irr"] is not None:
            inv_daily_agg[ik]["irr_sum"] += r["irr"]
            inv_daily_agg[ik]["irr_cnt"] += 1

        pk = (r["plant"], r["date"])
        plant_daily_agg[pk]["energy"] += energy
        plant_daily_agg[pk]["readings"] += 1
        plant_daily_agg[pk]["peak"] = max(plant_daily_agg[pk]["peak"], r["ac"])
        plant_daily_agg[pk]["invs"].add(r["inverter"])
        if r["irr"] is not None:
            plant_daily_agg[pk]["irr_sum"] += r["irr"]
            plant_daily_agg[pk]["irr_cnt"] += 1

        hourly_agg[(r["plant"], r["hour"])].append(r["ac"])

        tk = (r["plant"], r["dt"].isoformat())
        plant_ts_agg[tk]["ac"] += r["ac"]
        plant_ts_agg[tk]["invs"].add(r["inverter"])
        plant_ts_agg[tk]["irr"] = r["irr"]
        plant_ts_agg[tk]["mod"] = r["mod"]
        plant_ts_agg[tk]["amb"] = r["amb"]

    complete_days: set[tuple[str, str]] = set()
    plant_daily_rows = []
    dates_sorted = sorted({d for _, d in plant_daily_agg})
    plants_sorted = sorted(inverters_by_plant)

    for (plant, d), vals in sorted(plant_daily_agg.items(), key=lambda item: (item[0][1], item[0][0])):
        expected = len(inverters_by_plant[plant])
        meeting_min = sum(
            1
            for inv in inverters_by_plant[plant]
            if inv_daily_agg.get((plant, inv, d), {"readings": 0})["readings"] >= min_readings
        )
        is_complete = len(vals["invs"]) >= expected and meeting_min >= expected
        if is_complete:
            complete_days.add((plant, d))
        plant_daily_rows.append(
            {
                "plant": plant,
                "date": d,
                "energy_kwh": round(vals["energy"], 2),
                "peak_kw": round(vals["peak"], 2),
                "avg_irr": round(vals["irr_sum"] / vals["irr_cnt"], 1) if vals["irr_cnt"] else None,
                "coverage_pct": round(meeting_min / expected * 100, 1) if expected else 0.0,
                "complete": is_complete,
            }
        )

    shares_for_baseline: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (plant, inv, d), vals in inv_daily_agg.items():
        if (plant, d) in complete_days:
            pe = plant_daily_agg[(plant, d)]["energy"]
            if pe > 0:
                shares_for_baseline[(plant, inv)].append(vals["energy"] / pe * 100)

    baseline_share = {k: statistics.median(v) for k, v in shares_for_baseline.items() if v}

    flags = []
    rpi_rows = []
    missing_inv_days = 0
    inv_summary_rows = []

    for plant in plants_sorted:
        for inv in sorted(inverters_by_plant[plant]):
            row_vals = []
            energies = []
            rpis = []
            flagged_cnt = 0
            observed_cnt = 0
            base_s = baseline_share.get((plant, inv))

            for d in dates_sorted:
                key = (plant, inv, d)
                if key not in inv_daily_agg:
                    missing_inv_days += 1
                    row_vals.append(None)
                    continue
                vals = inv_daily_agg[key]
                observed_cnt += 1
                energies.append(vals["energy"])
                pe = plant_daily_agg[(plant, d)]["energy"]
                share = (vals["energy"] / pe * 100) if pe > 0 else None
                avg_irr = (vals["irr_sum"] / vals["irr_cnt"]) if vals["irr_cnt"] else None

                if (plant, d) in complete_days and share is not None and base_s and base_s > 0:
                    rpi = round(share / base_s * 100, 1)
                    rpis.append(rpi)
                    row_vals.append(rpi)
                    if rpi < threshold and vals["readings"] >= min_readings and (avg_irr is None or avg_irr >= low_irr_cutoff):
                        flagged_cnt += 1
                        flags.append(
                            {
                                "plant": plant,
                                "inverter": inv,
                                "date": d,
                                "rpi": rpi,
                                "energy_kwh": round(vals["energy"], 1),
                                "share_pct": round(share, 2),
                                "baseline_pct": round(base_s, 2),
                                "avg_irr": round(avg_irr, 1) if avg_irr is not None else None,
                                "readings": vals["readings"],
                                "status": "Flagged for review",
                            }
                        )
                else:
                    row_vals.append(None)

            short_inv = inv if len(inv) <= 10 else inv[:8]
            rpi_rows.append({"label": f"{plant} · {short_inv}", "plant": plant, "inverter": inv, "values": row_vals})
            inv_summary_rows.append(
                {
                    "plant": plant,
                    "inverter": inv,
                    "avg_daily_kwh": round(sum(energies) / len(energies), 1) if energies else 0.0,
                    "avg_rpi": round(sum(rpis) / len(rpis), 1) if rpis else None,
                    "min_rpi": round(min(rpis), 1) if rpis else None,
                    "flagged_days": flagged_cnt,
                    "days_observed": observed_cnt,
                    "missing_days": len(dates_sorted) - observed_cnt,
                }
            )

    flags.sort(key=lambda r: (r["rpi"], r["date"]))

    hourly_rows = []
    for h in range(24):
        entry = {"hour": h}
        for plant in plants_sorted:
            vals = hourly_agg.get((plant, h), [])
            entry[plant] = round(sum(vals) / len(vals), 2) if vals else 0.0
        hourly_rows.append(entry)

    correlations = []
    for plant in plants_sorted:
        expected = len(inverters_by_plant[plant])
        irr_x, irr_y, mod_x, mod_y, amb_x, amb_y = [], [], [], [], [], []
        for (p, _), vals in plant_ts_agg.items():
            if p != plant or len(vals["invs"]) < expected:
                continue
            if vals["irr"] is not None and vals["irr"] >= 20.0:
                irr_x.append(vals["irr"])
                irr_y.append(vals["ac"])
            if vals["mod"] is not None:
                mod_x.append(vals["mod"])
                mod_y.append(vals["ac"])
            if vals["amb"] is not None:
                amb_x.append(vals["amb"])
                amb_y.append(vals["ac"])
        correlations.extend(
            [
                {"plant": plant, "variable": "Irradiation (W/m²)", "r": _pearson(irr_x, irr_y), "n": len(irr_x)},
                {"plant": plant, "variable": "Module Temp (°C)", "r": _pearson(mod_x, mod_y), "n": len(mod_x)},
                {"plant": plant, "variable": "Ambient Temp (°C)", "r": _pearson(amb_x, amb_y), "n": len(amb_x)},
            ]
        )

    avg_power = sum(r["ac"] for r in records) / len(records)
    peak_power = max(r["ac"] for r in records)
    wx_cov = sum(1 for r in records if r["irr"] is not None) / len(records) * 100

    return {
        "summary": {
            "record_count": len(records),
            "plant_count": len(plants_sorted),
            "inverter_count": sum(len(v) for v in inverters_by_plant.values()),
            "date_count": len(dates_sorted),
            "observed_plant_days": len(plant_daily_rows),
            "complete_plant_days": len(complete_days),
            "complete_plant_day_pct": round(len(complete_days) / len(plant_daily_rows) * 100, 1) if plant_daily_rows else 0.0,
            "total_energy_kwh": round(total_energy, 1),
            "average_ac_power_kw": round(avg_power, 2),
            "peak_ac_power_kw": round(peak_power, 2),
            "flagged_inverter_days": len(flags),
            "missing_inverter_days": missing_inv_days,
            "weather_coverage_pct": round(wx_cov, 1),
            "first_date": dates_sorted[0] if dates_sorted else "",
            "last_date": dates_sorted[-1] if dates_sorted else "",
        },
        "dates": dates_sorted,
        "plants": plants_sorted,
        "plant_daily": plant_daily_rows,
        "hourly_profile": hourly_rows,
        "rpi_matrix": rpi_rows,
        "inverter_summary": inv_summary_rows,
        "flags": flags,
        "correlations": correlations,
        "inventory": inventory,
        "quality": quality,
    }


if __name__ == "__main__":
    print(json.dumps(compute_preview(), indent=2))
