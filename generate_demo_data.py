"""Pure-Python standard-library generator for SolarSift demo CSV datasets.

Produces realistic, deterministic, clearly synthetic historical datasets for
two solar plants over 21 days at 15-minute intervals, including:
- Diurnal solar generation curves tied to plant irradiation & temperature
- Deliberate low relative-output screening event on Plant 1 inverter INV_1C
- Low-irradiation overcast day (day 11) excluded by the 100 W/m² rule
- One missing-inverter day on Plant 2 inverter INV_2F (day 16) to demonstrate
  partial-coverage baseline protection
"""

from __future__ import annotations

import csv
import math
import random
from datetime import datetime, timedelta
from pathlib import Path


def _solar_factor(hour_float: float) -> float:
    """Smooth sunrise-to-sunset irradiance bell curve (06:00 to 18:30)."""
    if hour_float <= 6.0 or hour_float >= 18.5:
        return 0.0
    phase = (hour_float - 6.0) / 12.5
    return math.sin(phase * math.pi) ** 1.65


def generate_demo_dataset(output_dir: str | Path | None = None, days: int = 21) -> dict[str, int]:
    """Generate four SolarSift-compatible demo CSV files using only Python stdlib."""
    target = Path(output_dir) if output_dir else Path(__file__).resolve().parent / "data" / "demo"
    target.mkdir(parents=True, exist_ok=True)

    rng = random.Random(20260401)
    start = datetime(2026, 5, 1, 0, 0, 0)
    steps_per_day = 96  # 15-minute cadence

    plants = [
        {
            "file_prefix": "Plant_1",
            "plant_id": 4135001,
            "base_irr": 960.0,
            "base_temp": 25.0,
            "inverters": [
                ("INV_1A", 1.04),
                ("INV_1B", 1.00),
                ("INV_1C", 0.98),
                ("INV_1D", 1.02),
                ("INV_1E", 0.95),
                ("INV_1F", 0.99),
            ],
        },
        {
            "file_prefix": "Plant_2",
            "plant_id": 4136001,
            "base_irr": 890.0,
            "base_temp": 27.5,
            "inverters": [
                ("INV_2A", 1.01),
                ("INV_2B", 0.97),
                ("INV_2C", 1.03),
                ("INV_2D", 0.99),
                ("INV_2E", 0.96),
                ("INV_2F", 1.00),
            ],
        },
    ]

    counts: dict[str, int] = {}

    for plant in plants:
        gen_path = target / f"{plant['file_prefix']}_Generation_Data.csv"
        wx_path = target / f"{plant['file_prefix']}_Weather_Sensor_Data.csv"
        total_yield = {inv_id: 12000.0 + idx * 950.0 for idx, (inv_id, _) in enumerate(plant["inverters"])}
        gen_rows = 0
        wx_rows = 0

        with (
            gen_path.open("w", encoding="utf-8", newline="") as gen_file,
            wx_path.open("w", encoding="utf-8", newline="") as wx_file,
        ):
            gen_writer = csv.writer(gen_file)
            wx_writer = csv.writer(wx_file)

            gen_writer.writerow(
                ["DATE_TIME", "PLANT_ID", "SOURCE_KEY", "DC_POWER", "AC_POWER", "DAILY_YIELD", "TOTAL_YIELD"]
            )
            wx_writer.writerow(
                ["DATE_TIME", "PLANT_ID", "SOURCE_KEY", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]
            )

            for day_idx in range(days):
                daily_yield = {inv_id: 0.0 for inv_id, _ in plant["inverters"]}
                # Overcast low-irradiation day (excluded from screening)
                if day_idx == 10:
                    cloud_multiplier = 0.22
                else:
                    cloud_multiplier = rng.uniform(0.84, 1.06)

                for step in range(steps_per_day):
                    ts = start + timedelta(days=day_idx, minutes=15 * step)
                    ts_text = ts.strftime("%d-%m-%Y %H:%M")
                    hour_float = ts.hour + ts.minute / 60.0
                    sun = _solar_factor(hour_float)

                    # Mild afternoon cloud pass noise
                    passing_cloud = 1.0
                    if 12.0 <= hour_float <= 14.5 and rng.random() < 0.08:
                        passing_cloud = rng.uniform(0.58, 0.85)

                    irradiation_w_m2 = round(
                        max(0.0, plant["base_irr"] * sun * cloud_multiplier * passing_cloud + rng.uniform(-6, 6) * sun),
                        3,
                    )
                    ambient_temp = round(
                        plant["base_temp"] + 7.2 * math.sin(max(0.0, hour_float - 7.5) / 14.0 * math.pi)
                        + rng.uniform(-0.4, 0.4),
                        2,
                    )
                    module_temp = round(
                        ambient_temp + 0.029 * irradiation_w_m2 + rng.uniform(-0.5, 0.5),
                        2,
                    )

                    wx_writer.writerow(
                        [
                            ts_text,
                            plant["plant_id"],
                            f"WX_{plant['file_prefix']}",
                            ambient_temp,
                            module_temp,
                            irradiation_w_m2,
                        ]
                    )
                    wx_rows += 1

                    temp_derate = max(0.82, 1.0 - max(0.0, module_temp - 25.0) * 0.0032)

                    for inv_id, inv_factor in plant["inverters"]:
                        # Demonstrate missing-inverter partial coverage day (not zero output)
                        if inv_id == "INV_2F" and day_idx == 15:
                            continue

                        # Demonstrate real screening flags on INV_1C (days 14-16) and INV_2B (day 18)
                        event_factor = 1.0
                        if inv_id == "INV_1C" and day_idx in (13, 14, 15):
                            event_factor = 0.56 if day_idx != 14 else 0.49
                        elif inv_id == "INV_2B" and day_idx == 17:
                            event_factor = 0.61

                        # Mild thermal variance across units
                        jitter = rng.uniform(0.97, 1.03)
                        ac_kw = (
                            irradiation_w_m2 * 0.0365 * inv_factor * temp_derate * event_factor * jitter
                            if irradiation_w_m2 > 0
                            else 0.0
                        )
                        ac_kw = round(max(0.0, ac_kw), 3)
                        dc_kw = round(ac_kw * 1.035 if ac_kw > 0 else 0.0, 3)

                        interval_kwh = ac_kw * 0.25
                        daily_yield[inv_id] += interval_kwh
                        total_yield[inv_id] += interval_kwh

                        gen_writer.writerow(
                            [
                                ts_text,
                                plant["plant_id"],
                                inv_id,
                                dc_kw,
                                ac_kw,
                                round(daily_yield[inv_id], 3),
                                round(total_yield[inv_id], 3),
                            ]
                        )
                        gen_rows += 1

        counts[gen_path.name] = gen_rows
        counts[wx_path.name] = wx_rows

    return counts


if __name__ == "__main__":
    summary = generate_demo_dataset()
    for name, rows in summary.items():
        print(f"{name}: {rows:,} rows")
