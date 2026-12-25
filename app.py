"""SolarSift — Solar Generation Analytics (100% pure Python / Streamlit).

Uses only Python standard library modules plus Streamlit, pandas, NumPy,
Plotly, and optional KaggleHub. Zero custom HTML, CSS, JavaScript, or TypeScript.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from analysis import MIN_SCREENING_READINGS, build_analysis
from app_helpers import (
    build_impact_snapshot,
    format_number,
    preset_date_window,
    resolve_date_range,
)
from data_loader import (
    fingerprint_uploaded_files,
    load_from_directory,
    prepare_dataset,
    split_uploaded_files,
)
from export_utils import analysis_bundle_zip, csv_bytes, json_bytes
from generate_demo_data import generate_demo_dataset
from kaggle_fetcher import (
    DATASET_URL,
    fetch_kaggle_dataset,
    find_optional_kaggle_token,
    read_sync_metadata,
)
from ui_charts import (
    coverage_timeline_chart,
    daily_energy_chart,
    flag_context_chart,
    hourly_profile_chart,
    inverter_ranking_chart,
    rpi_control_chart,
    rpi_heatmap_chart,
    weather_scatter_chart,
)
from ui_components import (
    render_footer_credits,
    render_kpi_grid,
    render_notice,
    render_page_header,
    render_panel,
    render_quality_table,
    render_reading_guide,
    render_scope_bar,
    render_section_heading,
)

ROOT = Path(__file__).resolve().parent
DEMO_DIR = ROOT / "data" / "demo"
LOCAL_DEFAULT = ROOT / "data" / "kaggle"
FETCH_DIR = ROOT / ".solarsift_cache" / "kaggle"

st.set_page_config(
    page_title="SolarSift — Solar Generation Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY_PAGES = ["Overview", "Performance", "Inverter Review", "Data & Method"]

if "solarsift_page" not in st.session_state:
    st.session_state["solarsift_page"] = "Overview"


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _load_demo_cached() -> pd.DataFrame:
    if not any(DEMO_DIR.glob("*Generation_Data.csv")):
        generate_demo_dataset(DEMO_DIR)
    frame = load_from_directory(DEMO_DIR)
    frame.attrs["source_type"] = "Sample dataset"
    return frame


@st.cache_data(show_spinner=False)
def _load_directory_cached(directory: str, _cache_token: str = "") -> pd.DataFrame:
    return load_from_directory(directory)


@st.cache_data(show_spinner=False)
def _load_uploads_cached(_files: list[Any], _fingerprint: str) -> pd.DataFrame:
    generation, weather = split_uploaded_files(_files)
    if not generation:
        raise ValueError(
            "No generation file was detected. Include filenames containing "
            "'Generation', such as Plant_1_Generation_Data.csv."
        )
    return prepare_dataset(generation, weather)


def _safe_secrets():
    try:
        return st.secrets
    except Exception:
        return None


def _ensure_inverter_inventory(frame: pd.DataFrame) -> pd.DataFrame:
    if not frame.attrs.get("inverter_inventory"):
        frame.attrs["inverter_inventory"] = [
            (str(plant), str(inverter))
            for plant, inverter in frame[["Plant", "Inverter"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        ]
    return frame


# ---------------------------------------------------------------------------
# Sidebar top: Brand & Primary Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("SolarSift")
    st.caption("Solar Generation Analytics")
    st.divider()

    for label in PRIMARY_PAGES:
        is_active = st.session_state["solarsift_page"] == label
        if st.button(
            label,
            key=f"nav_{label}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["solarsift_page"] = label
            st.rerun()

    st.divider()
    source_mode = st.selectbox(
        "Data source",
        [
            "Live Kaggle dataset",
            "Sample dataset",
            "Upload CSV files",
            "Local dataset folder",
        ],
        index=0,
    )

# ---------------------------------------------------------------------------
# Data loading & live Kaggle sync
# ---------------------------------------------------------------------------
raw: pd.DataFrame | None = None
source_label = ""
load_error: str | None = None
technical_error: str | None = None
kaggle_fetch_failed = False

if source_mode == "Sample dataset":
    try:
        raw = _load_demo_cached()
        source_label = "Sample dataset · 21-day simulated solar records"
    except Exception as exc:
        load_error, technical_error = "Could not load the sample dataset.", repr(exc)

elif source_mode == "Live Kaggle dataset":
    with st.sidebar:
        st.caption(f"[Ani Kannal Solar Power Dataset]({DATASET_URL})")
        auto_sync_label = st.selectbox(
            "Auto-refresh interval",
            ["Off", "Every 5 minutes", "Every 15 minutes", "Every 60 minutes"],
            index=2,
            help="Automatically checks Kaggle and reloads updated records while open.",
        )
        interval_map = {
            "Off": None,
            "Every 5 minutes": 300,
            "Every 15 minutes": 900,
            "Every 60 minutes": 3600,
        }
        refresh_seconds = interval_map[auto_sync_label]

        cached_path = st.session_state.get("solarsift_kaggle_path")
        cached_exists = bool(cached_path and Path(cached_path).exists())
        if FETCH_DIR.exists() and any(FETCH_DIR.rglob("*Generation_Data.csv")):
            cached_exists = True
            cached_path = str(FETCH_DIR)

        sync_meta = read_sync_metadata(FETCH_DIR)
        if sync_meta.get("last_synced_at"):
            st.caption(
                f"Last synced: {sync_meta['last_synced_at'][:19].replace('T', ' ')} UTC"
            )

        sync_clicked = st.button(
            "Sync from Kaggle", type="secondary", use_container_width=True
        )

        auto_due = False
        if refresh_seconds and sync_meta.get("last_synced_at"):
            try:
                last_dt = datetime.fromisoformat(
                    sync_meta["last_synced_at"].replace("Z", "+00:00")
                )
                auto_due = (
                    datetime.now(timezone.utc) - last_dt
                ).total_seconds() >= refresh_seconds
            except Exception:
                auto_due = False
        elif not cached_exists and not st.session_state.get(
            "solarsift_initial_kaggle_attempted"
        ):
            auto_due = True
            st.session_state["solarsift_initial_kaggle_attempted"] = True

        if sync_clicked or auto_due:
            try:
                token = find_optional_kaggle_token(_safe_secrets())
                with st.spinner("Syncing latest dataset from Kaggle..."):
                    fetched = fetch_kaggle_dataset(
                        FETCH_DIR, force_download=True, api_token=token
                    )
                st.session_state["solarsift_kaggle_path"] = str(fetched)
                sync_meta = read_sync_metadata(FETCH_DIR)
                _load_directory_cached.clear()
                if sync_clicked:
                    st.rerun()
            except Exception as exc:
                load_error, technical_error, kaggle_fetch_failed = str(exc), repr(exc), True

        active_path = (
            st.session_state.get("solarsift_kaggle_path")
            if st.session_state.get("solarsift_kaggle_path")
            and Path(st.session_state["solarsift_kaggle_path"]).exists()
            else (str(FETCH_DIR) if cached_exists and FETCH_DIR.exists() else None)
        )

    if active_path and Path(active_path).exists():
        try:
            raw = _load_directory_cached(active_path, sync_meta.get("signature", ""))
            source_label = (
                "Kaggle dataset · Cached copy (latest sync failed)"
                if kaggle_fetch_failed
                else "Kaggle Solar Power Generation Data"
            )
        except Exception as exc:
            load_error, technical_error = "Downloaded Kaggle CSVs could not be parsed.", repr(exc)
    elif not load_error:
        load_error = "No Kaggle dataset is cached yet. Click Sync from Kaggle in the sidebar."

elif source_mode == "Upload CSV files":
    with st.sidebar:
        uploads = st.file_uploader(
            "Generation (required) & weather (optional)",
            type=["csv"],
            accept_multiple_files=True,
            key="solarsift_uploads",
        )
    if uploads:
        try:
            fp = fingerprint_uploaded_files(uploads)
            raw = _load_uploads_cached(uploads, fp)
            source_label = f"Uploaded CSVs ({len(uploads)} files)"
        except Exception as exc:
            load_error, technical_error = str(exc), repr(exc)
    else:
        load_error = "Upload at least one generation CSV file to begin."

elif source_mode == "Local dataset folder":
    with st.sidebar:
        folder = st.text_input("Folder path", value=str(LOCAL_DEFAULT))
        if st.button("Load folder", use_container_width=True):
            st.session_state["solarsift_local_path"] = folder
    active_folder = st.session_state.get("solarsift_local_path", str(LOCAL_DEFAULT))
    try:
        raw = _load_directory_cached(active_folder)
        source_label = f"Local folder · {Path(active_folder).name}"
    except Exception as exc:
        load_error, technical_error = str(exc), repr(exc)

if load_error:
    st.error(load_error)
    if technical_error:
        with st.expander("Technical diagnostics"):
            st.code(technical_error)

if raw is None:
    render_page_header(
        "Solar generation, made explainable.",
        "Select a data source in the sidebar to inspect generation records, compare inverters, and audit every calculation.",
    )
    render_panel(
        "Expected CSV files",
        "Provide Plant_1_Generation_Data.csv and/or Plant_2_Generation_Data.csv. "
        "Matching weather sensor CSVs are optional and unlock irradiation and temperature context.",
    )
    render_footer_credits()
    st.stop()

raw = _ensure_inverter_inventory(raw)
plants_available = sorted(raw["Plant"].dropna().unique().tolist())
min_date, max_date = raw["Date"].min(), raw["Date"].max()

# ---------------------------------------------------------------------------
# Sidebar middle: Analysis filters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.divider()
    st.markdown("**Analysis filters**")
    selected_plants = st.multiselect("Plants", plants_available, default=plants_available)
    date_preset = st.selectbox(
        "Quick date window",
        ["Full window", "Last 14 days", "Last 7 days", "First 7 days"],
        index=0,
    )
    preset_start, preset_end = preset_date_window(min_date, max_date, date_preset)
    date_range = st.date_input(
        "Date range",
        value=(preset_start, preset_end),
        min_value=min_date,
        max_value=max_date,
    )
    with st.expander("Screening parameters"):
        threshold = st.slider(
            "RPI threshold",
            40,
            90,
            70,
            5,
            help="Relative-output threshold. Not an industry-standard fault limit.",
        )
        min_readings = st.slider(
            "Min readings / inverter-day",
            12,
            96,
            MIN_SCREENING_READINGS,
            6,
            help="Required daily sample count for an inverter-day to enter baselines and screening.",
        )
        low_irr_cutoff = st.slider(
            "Low-irradiation exclusion (W/m²)",
            0,
            250,
            100,
            25,
            help="Exclude overcast days below this average irradiation when weather data exists.",
        )

if not selected_plants:
    st.warning("Select at least one plant in the sidebar to display the analysis.")
    render_footer_credits()
    st.stop()

resolved_range = resolve_date_range(date_range)
if resolved_range is None:
    st.info("Choose a start and end date in the sidebar to run the analysis.")
    render_footer_credits()
    st.stop()

start_date, end_date = resolved_range
if start_date > end_date:
    st.error("Start date must be on or before end date.")
    render_footer_credits()
    st.stop()

filtered_source = raw[
    raw["Plant"].isin(selected_plants) & raw["Date"].between(start_date, end_date)
].copy()
filtered_source.attrs["quality_report"] = dict(raw.attrs.get("quality_report", {}))
filtered_source.attrs["file_inventory"] = list(raw.attrs.get("file_inventory", []))
filtered_source.attrs["inverter_inventory"] = list(raw.attrs.get("inverter_inventory", []))

missing_plants = [p for p in selected_plants if p not in set(filtered_source["Plant"].unique())]
if missing_plants:
    render_notice(
        f"No generation records were found for {', '.join(missing_plants)} in this window. "
        "This indicates missing dataset coverage, not a confirmed outage.",
        warn=True,
    )

if filtered_source.empty:
    st.warning("No generation readings match the selected plants and date range.")
    render_footer_credits()
    st.stop()

analysis = build_analysis(
    filtered_source,
    deviation_threshold=threshold,
    min_readings=min_readings,
    low_irradiation_threshold=low_irr_cutoff,
)

records = analysis["records"]
plant_daily = analysis["plant_daily"]
plant_comparison = analysis["plant_comparison"]
inverter_daily = analysis["inverter_daily"]
inverter_summary = analysis["inverter_summary"]
rpi_matrix = analysis["rpi_matrix"]
flags = analysis["screening_flags"]
summary = analysis["summary"]
method = analysis["method_metadata"]

# ---------------------------------------------------------------------------
# Sidebar bottom: Impact & SDG 7 directly above Export report (.zip)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.divider()
    impact_active = st.session_state["solarsift_page"] == "Impact & SDG 7"
    if st.button(
        "Impact & SDG 7",
        key="nav_impact",
        type="primary" if impact_active else "secondary",
        use_container_width=True,
    ):
        st.session_state["solarsift_page"] = "Impact & SDG 7"
        st.rerun()

    st.download_button(
        "Export report (.zip)",
        analysis_bundle_zip(analysis, source_label),
        file_name="solarsift-analysis-report.zip",
        mime="application/zip",
        use_container_width=True,
        type="primary",
    )

if source_mode == "Sample dataset":
    render_notice(
        "Showing the built-in sample solar dataset. Select Live Kaggle dataset in the sidebar to sync live records.",
        warn=True,
    )

page = st.session_state["solarsift_page"]

# ===========================================================================
# Workspace 1: Overview
# ===========================================================================
if page == "Overview":
    render_page_header(
        "Generation overview",
        "Daily energy estimates, average output profile, and inverter-days worth reviewing across the active dataset.",
        eyebrow=source_label,
    )
    render_scope_bar(source_label, summary)

    render_kpi_grid(
        [
            {
                "label": "Estimated energy",
                "value": f'{format_number(summary["total_energy_kwh"], 0)} kWh',
                "note": "Observed AC power × inferred interval",
            },
            {
                "label": "Average AC power",
                "value": f'{format_number(summary["average_ac_power_kw"], 2)} kW',
                "note": f'Peak {format_number(summary["peak_ac_power_kw"], 1)} kW',
            },
            {
                "label": "Complete plant-days",
                "value": f'{summary["complete_plant_days"]}/{summary["observed_plant_days"]}',
                "note": f'{summary["complete_plant_day_pct"]:.1f}% baseline-eligible coverage',
            },
            {
                "label": "Screening flags",
                "value": f'{summary["flagged_inverter_days"]:,}',
                "note": f"RPI < {threshold} (human review prompt)",
            },
        ]
    )

    left, right = st.columns([1.45, 1])
    with left:
        head_l, head_r = st.columns([3, 1])
        with head_l:
            render_section_heading("Daily estimated energy", "Summed interval estimate by plant (kWh)")
        with head_r:
            mode = st.radio("View", ["Line", "Grouped bars"], horizontal=True, label_visibility="collapsed")
        st.plotly_chart(daily_energy_chart(plant_daily, height=360, chart_mode=mode), use_container_width=True)
    with right:
        render_section_heading("Hourly AC-power profile", "Average output by hour of day")
        st.plotly_chart(hourly_profile_chart(analysis["hourly_profile"], height=360), use_container_width=True)

    render_section_heading(
        "Needs attention",
        f"Inverter-days below RPI {threshold} on complete-coverage days. These are prompts for human review, not confirmed hardware faults.",
    )
    if flags.empty:
        st.success("No inverter-days triggered the screening rule for the current filters.")
    else:
        st.dataframe(
            flags.head(10),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Relative Performance Index": st.column_config.NumberColumn("RPI", format="%.1f"),
                "RPI Deviation": st.column_config.NumberColumn("Delta vs 100", format="%+.1f"),
                "Energy Share (%)": st.column_config.NumberColumn("Share (%)", format="%.2f"),
                "Baseline Energy Share (%)": st.column_config.NumberColumn("Baseline (%)", format="%.2f"),
                "Estimated Energy (kWh)": st.column_config.NumberColumn("Energy (kWh)", format="%.1f"),
                "Average Irradiation (W/m²)": st.column_config.NumberColumn("Irrad. (W/m²)", format="%.1f"),
            },
        )
        if len(flags) > 10:
            st.caption(f"Showing top 10 lowest-RPI days of {len(flags)} total flags. Open Inverter Review for full details.")

    render_reading_guide(
        "Start here for a headline snapshot of how much electricity the plants produced, how steady the daily pattern looked, and whether any units stood out enough to inspect.",
        [
            (
                "kWh vs. kW",
                "kW is the rate of output at a single moment (like speed). kWh is the total energy delivered over time (like distance travelled).",
            ),
            (
                "Daily & hourly curves",
                "The daily chart shows weather and operational swings across dates. The hourly chart should rise smoothly after sunrise, peak around midday, and drop to zero at night.",
            ),
            (
                "Complete days & flags",
                "Complete plant-days are days when every inverter reported enough readings. Flags highlight unusually low relative output—they signal where to investigate, not proven equipment failure.",
            ),
        ],
    )

# ===========================================================================
# Workspace 2: Performance
# ===========================================================================
elif page == "Performance":
    render_page_header(
        "Plant performance",
        "Compare daily plant output and verify reading completeness before interpreting inverter shares.",
        eyebrow=source_label,
    )
    render_scope_bar(source_label, summary)

    tab_trends, tab_coverage, tab_table = st.tabs(["Generation trends", "Coverage audit", "Daily table"])

    with tab_trends:
        st.plotly_chart(daily_energy_chart(plant_daily, height=390, chart_mode="Grouped bars"), use_container_width=True)
        col_a, col_b = st.columns([1.25, 1])
        with col_a:
            render_section_heading("Hourly operating profile", "Mean AC output by hour of day")
            st.plotly_chart(hourly_profile_chart(analysis["hourly_profile"], height=330), use_container_width=True)
        with col_b:
            render_section_heading("Plant summary", "Descriptive totals (not capacity-normalised)")
            st.dataframe(
                plant_comparison,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Estimated Energy (kWh)": st.column_config.NumberColumn("Total kWh", format="%.1f"),
                    "Average Daily Energy (kWh)": st.column_config.NumberColumn("Avg/day kWh", format="%.1f"),
                    "Peak AC Power (kW)": st.column_config.NumberColumn("Peak kW", format="%.2f"),
                    "Average AC Power (kW)": st.column_config.NumberColumn("Avg kW", format="%.2f"),
                    "Weather Coverage (%)": st.column_config.ProgressColumn("Weather %", min_value=0, max_value=100, format="%.1f%%"),
                    "Complete Coverage (%)": st.column_config.ProgressColumn("Complete %", min_value=0, max_value=100, format="%.1f%%"),
                },
            )
            if not analysis["hourly_summary"].empty:
                render_section_heading("Peak daylight summary")
                st.dataframe(
                    analysis["hourly_summary"],
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Peak Hourly Avg (kW)": st.column_config.NumberColumn("Peak avg kW", format="%.2f"),
                    },
                )

    with tab_coverage:
        render_section_heading(
            "Reading sufficiency coverage",
            f"Percentage of source-listed inverters meeting at least {min_readings} readings each day.",
        )
        st.plotly_chart(coverage_timeline_chart(plant_daily, height=340), use_container_width=True)
        render_notice(
            "Plant-days below 100% coverage remain visible in totals and charts, but are excluded from RPI baselines and screening so partial plant output cannot skew inverter energy shares."
        )

    with tab_table:
        st.dataframe(
            plant_daily,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Estimated Energy (kWh)": st.column_config.NumberColumn(format="%.2f"),
                "Average AC Power (kW)": st.column_config.NumberColumn(format="%.2f"),
                "Peak AC Power (kW)": st.column_config.NumberColumn(format="%.2f"),
                "Inverter Coverage (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                "Reading Sufficiency Coverage (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
            },
        )
        st.download_button(
            "Download daily plant summary (CSV)",
            csv_bytes(plant_daily),
            "solarsift-daily-plant-summary.csv",
            "text/csv",
        )

    render_reading_guide(
        "Use this section to compare daily output trends across plants and check whether missing records could distort those comparisons.",
        [
            (
                "Comparing Plant 1 vs. Plant 2",
                "Total output depends on plant size, inverter count, and local sunlight. Read a gap between plants as a difference in recorded output—not proof that one plant is more efficient.",
            ),
            (
                "Reading the coverage bars",
                "Full-height bars mean every inverter reported enough samples that day. Lower bars mark incomplete days caused by missing or short data logs.",
            ),
            (
                "Why incomplete days matter",
                "Incomplete days stay visible in total energy charts for honesty, but they are excluded from inverter baseline math so missing meters do not skew peer comparisons.",
            ),
        ],
    )

# ===========================================================================
# Workspace 3: Inverter Review
# ===========================================================================
elif page == "Inverter Review":
    render_page_header(
        "Inverter review",
        "Identify relative-output deviations visually across every inverter and date, then review flagged days.",
        eyebrow=source_label,
    )
    render_scope_bar(source_label, summary)

    render_kpi_grid(
        [
            {"label": "Flagged inverter-days", "value": f'{summary["flagged_inverter_days"]:,}', "note": f"Threshold: RPI < {threshold}"},
            {"label": "No-reading inverter-days", "value": f'{summary["inverter_days_without_readings"]:,}', "note": "Not treated as zero generation"},
            {"label": "Min readings rule", "value": f"{min_readings}", "note": "Per inverter-day"},
            {"label": "Irradiation cutoff", "value": f"{low_irr_cutoff} W/m²", "note": "Overcast exclusion"},
        ]
    )

    tab_matrix, tab_inspect, tab_flags, tab_status = st.tabs(
        ["RPI heatmap & ranking", "Inverter trajectory", f"Screening flags ({len(flags)})", "Non-flagged audit"]
    )

    with tab_matrix:
        render_section_heading(
            "Relative Performance Index matrix",
            "Each cell compares an inverter's daily energy share against its own median share on complete-coverage days.",
        )
        st.plotly_chart(rpi_heatmap_chart(rpi_matrix, threshold=threshold, height=390), use_container_width=True)
        rank_col_a, rank_col_b = st.columns([3, 1])
        with rank_col_a:
            render_section_heading("Inverter ranking")
        with rank_col_b:
            rank_metric = st.selectbox(
                "Metric",
                ["Average Relative Performance Index", "Average Daily Energy (kWh)"],
                label_visibility="collapsed",
            )
        st.plotly_chart(
            inverter_ranking_chart(inverter_summary, metric=rank_metric, threshold=threshold),
            use_container_width=True,
        )

    with tab_inspect:
        options = [f'{row["Plant"]} · {row["Inverter"]}' for _, row in inverter_summary.iterrows()]
        if options:
            selected = st.selectbox("Select inverter", options)
            plant_name, inverter_name = selected.split(" · ", 1)
            selected_daily = inverter_daily[
                (inverter_daily["Plant"] == plant_name) & (inverter_daily["Inverter"] == inverter_name)
            ].sort_values("Date")
            st.plotly_chart(rpi_control_chart(selected_daily, threshold=threshold), use_container_width=True)
            st.dataframe(
                selected_daily[
                    [
                        "Date",
                        "Estimated Energy (kWh)",
                        "Energy Share (%)",
                        "Baseline Energy Share (%)",
                        "Relative Performance Index",
                        "Reading Count",
                        "Screening Status",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Relative Performance Index": st.column_config.NumberColumn("RPI", format="%.1f"),
                    "Energy Share (%)": st.column_config.NumberColumn("Share (%)", format="%.2f"),
                    "Baseline Energy Share (%)": st.column_config.NumberColumn("Baseline (%)", format="%.2f"),
                    "Estimated Energy (kWh)": st.column_config.NumberColumn("Energy (kWh)", format="%.1f"),
                },
            )

    with tab_flags:
        if flags.empty:
            st.success("No inverter-days triggered the selected screening rule.")
        else:
            query = st.text_input("Filter flags by plant, inverter, or status", placeholder="Search inverter or date...")
            shown_flags = flags.copy()
            if query.strip():
                q_low = query.strip().lower()
                mask = (
                    shown_flags["Plant"].astype(str).str.lower().str.contains(q_low)
                    | shown_flags["Inverter"].astype(str).str.lower().str.contains(q_low)
                    | shown_flags["Screening Status"].astype(str).str.lower().str.contains(q_low)
                )
                shown_flags = shown_flags[mask]

            st.dataframe(
                shown_flags,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Relative Performance Index": st.column_config.NumberColumn("RPI", format="%.1f"),
                    "RPI Deviation": st.column_config.NumberColumn("Delta", format="%+.1f"),
                    "Energy Share (%)": st.column_config.NumberColumn("Share (%)", format="%.2f"),
                    "Baseline Energy Share (%)": st.column_config.NumberColumn("Baseline (%)", format="%.2f"),
                    "Estimated Energy (kWh)": st.column_config.NumberColumn("Energy (kWh)", format="%.1f"),
                    "Average Irradiation (W/m²)": st.column_config.NumberColumn("Irrad. (W/m²)", format="%.1f"),
                },
            )
            st.download_button(
                "Download screening flags (CSV)",
                csv_bytes(shown_flags),
                "solarsift-relative-output-flags.csv",
                "text/csv",
            )

            if not shown_flags.empty:
                st.divider()
                flag_labels = [
                    f'{r["Plant"]} · {r["Inverter"]} · {r["Date"]:%d %b %Y} (RPI {r["Relative Performance Index"]:.1f})'
                    for _, r in shown_flags.iterrows()
                ]
                chosen = st.selectbox("Inspect specific flagged day", flag_labels)
                target = shown_flags.iloc[flag_labels.index(chosen)]

                c_left, c_right = st.columns([1.2, 1])
                with c_left:
                    st.plotly_chart(flag_context_chart(inverter_daily, target, threshold=threshold), use_container_width=True)
                with c_right:
                    irr = target["Average Irradiation (W/m²)"]
                    irr_note = (
                        "Irradiation unavailable; interpret without weather context."
                        if pd.isna(irr)
                        else f"Average irradiation was {irr:.1f} W/m² (above {low_irr_cutoff} W/m² cutoff)."
                    )
                    render_panel(
                        f'{target["Plant"]} · {target["Inverter"]} on {target["Date"]:%d %b %Y}',
                        f'RPI {target["Relative Performance Index"]:.1f} fell below the {threshold} threshold. '
                        f'Daily energy share was {target["Energy Share (%)"]:.2f}% against a median baseline of '
                        f'{target["Baseline Energy Share (%)"]:.2f}% ({int(target["Baseline Valid Days"])} valid days). '
                        f'{int(target["Reading Count"])} readings recorded. {irr_note}',
                    )
                    render_notice(
                        "Checklist: verify record completeness, compare peer inverters, check shading or curtailment logs, and inspect physical maintenance records before concluding a fault."
                    )

    with tab_status:
        st.dataframe(analysis["status_counts"], use_container_width=True, hide_index=True)
        with st.expander("Full non-flagged and not-evaluated rows"):
            st.dataframe(analysis["screening_review"], use_container_width=True, hide_index=True)
            st.download_button(
                "Download screening review table (CSV)",
                csv_bytes(analysis["screening_review"]),
                "solarsift-screening-review.csv",
                "text/csv",
            )

    render_reading_guide(
        "This is where you isolate which specific inverter underperformed relative to its own normal behaviour, rather than comparing raw totals across unequal units.",
        [
            (
                "What RPI means",
                "An RPI of 100 means the inverter delivered its usual share of the plant's daily output. An RPI of 70 means it delivered 30% less than its own normal share that day.",
            ),
            (
                "Spotting heatmap patterns",
                "A single red or amber streak along one row points to that specific inverter. A full blank vertical stripe across a whole column indicates an incomplete plant-day with missing data.",
            ),
            (
                "How to act on a flag",
                "Check the reading count and date first, then compare with the same inverter's neighbouring days. Persistent drops across multiple sunny days deserve maintenance-log review.",
            ),
        ],
    )

# ===========================================================================
# Workspace 4: Data & Method
# ===========================================================================
elif page == "Data & Method":
    render_page_header(
        "Data & methodology",
        "Review data validation checks, source file inventory, weather correlations, and calculation definitions.",
        eyebrow=source_label,
    )
    render_scope_bar(source_label, summary)

    t_quality, t_weather, t_method, t_explorer = st.tabs(
        ["Quality & intervals", "Weather relationships", "Methodology", "Data explorer"]
    )

    with t_quality:
        q_left, q_right = st.columns([1.05, 1])
        with q_left:
            render_section_heading("Validation summary", "Counts recorded during ingestion prior to filters")
            render_quality_table(analysis["quality_report"], summary["record_count"])
        with q_right:
            render_section_heading(
                "Sampling interval audit",
                f'Fallback groups (15 min): {summary["fallback_interval_groups"]} · Large gaps: {summary["large_gap_count"]}',
            )
            interval_rows = method.get("interval_groups", [])
            if interval_rows:
                st.dataframe(pd.DataFrame(interval_rows).round(2), use_container_width=True, hide_index=True)
            else:
                st.info("No interval metadata available.")

        if analysis["file_inventory"]:
            render_section_heading("Active dataset files")
            st.dataframe(pd.DataFrame(analysis["file_inventory"]), use_container_width=True, hide_index=True)

    with t_weather:
        render_section_heading(
            "Per-plant weather correlations",
            "Computed on complete-coverage plant timestamps. Irradiation excludes values below 20 W/m².",
        )
        st.dataframe(analysis["weather_correlations"].round(3), use_container_width=True, hide_index=True)
        show_trend = st.checkbox("Overlay linear trendlines", value=True)
        wx_obs = analysis["weather_observations"]
        irr_df = wx_obs.loc[wx_obs["Complete Timestamp Coverage"]].dropna(subset=["Irradiation (W/m²)", "Plant AC Power (kW)"])
        irr_df = irr_df[irr_df["Irradiation (W/m²)"] >= 20]
        tmp_df = wx_obs.loc[wx_obs["Complete Timestamp Coverage"]].dropna(subset=["Module Temperature (°C)", "Plant AC Power (kW)"])
        wl, wr = st.columns(2)
        with wl:
            if not irr_df.empty:
                st.plotly_chart(
                    weather_scatter_chart(irr_df, "Irradiation (W/m²)", "Plant AC Power (kW)", "Irradiation vs plant AC output", show_trendline=show_trend),
                    use_container_width=True,
                )
            else:
                st.info("No paired irradiation and plant AC-power observations available.")
        with wr:
            if not tmp_df.empty:
                st.plotly_chart(
                    weather_scatter_chart(tmp_df, "Module Temperature (°C)", "Plant AC Power (kW)", "Module temperature vs plant AC output", show_trendline=show_trend),
                    use_container_width=True,
                )
            else:
                st.info("No paired module temperature and plant AC-power observations available.")

    with t_method:
        render_section_heading("Analytical definitions")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Estimated interval energy**")
            st.latex(r"E_{\text{interval}} = P_{AC} \times \Delta t")
            st.caption("Observed AC power (kW) multiplied by median positive gap in [5, 60] minutes (15-min fallback). Missing periods are never imputed.")
            st.markdown("**Inverter energy share**")
            st.latex(r"\text{Share}_{i,d} = \frac{E_{i,d}}{E_{\text{plant},d}} \times 100")
            st.caption("Source DAILY_YIELD and TOTAL_YIELD remain reference columns and are never summed as interval energy.")
        with c2:
            st.markdown("**Relative Performance Index**")
            st.latex(r"\text{RPI}_{i,d} = \frac{\text{Share}_{i,d}}{\text{Median}(\text{Share}_i)} \times 100")
            st.caption("Baseline uses only plant-days where every source-listed inverter meets the minimum daily reading count. RPI is not capacity-normalised efficiency.")
            st.markdown("**Weather correlation**")
            st.caption("Scale-normalised Pearson r computed per plant on complete-coverage plant timestamps to prevent duplicated sensor weight.")
        st.download_button(
            "Download methodology metadata (JSON)",
            json_bytes(method),
            "solarsift-methodology.json",
            "application/json",
        )

    with t_explorer:
        cols = st.multiselect(
            "Columns to preview",
            options=list(records.columns),
            default=[
                c
                for c in ["Date Time", "Plant", "Inverter", "AC Power (kW)", "Estimated Energy (kWh)", "Irradiation (W/m²)"]
                if c in records.columns
            ],
        )
        if cols:
            st.dataframe(records[cols].head(1000), use_container_width=True, hide_index=True)
        st.caption(f"Preview shows first 1,000 of {len(records):,} retained rows.")
        st.download_button(
            "Download cleaned records (CSV)",
            csv_bytes(records),
            "solarsift-cleaned-records.csv",
            "text/csv",
            type="primary",
        )

    render_reading_guide(
        "Before citing any chart in a report or presentation, use this section to verify how clean the underlying data is and how weather relates to output.",
        [
            (
                "Reading Pearson r",
                "Pearson r ranges from -1 to +1. Values close to +1 (such as irradiation vs. power) mean both rise strongly together; values near 0 indicate little straight-line relationship.",
            ),
            (
                "Correlation vs. cause",
                "A strong correlation shows two measurements move together across timestamps. Weather sensors sit at plant level, so they explain general trends rather than shading on one inverter.",
            ),
            (
                "Why records are filtered",
                "Invalid timestamps, blank or negative power values, and duplicate entries are dropped up front so they cannot silently inflate totals or skew averages.",
            ),
        ],
    )

# ===========================================================================
# Workspace 5: Impact & SDG 7
# ===========================================================================
elif page == "Impact & SDG 7":
    render_page_header(
        "Impact & SDG 7",
        "Understand the problem SolarSift addresses, how it aligns with UN SDG 7, and the limits of its findings.",
        eyebrow=source_label,
    )
    render_scope_bar(source_label, summary)

    snapshot = build_impact_snapshot(analysis)
    render_kpi_grid(
        [
            {"label": "Records analysed", "value": f'{snapshot["records_analysed"]:,}', "note": "Historical dataset scope"},
            {"label": "Observed plant-days", "value": f'{snapshot["observed_plant_days"]:,}', "note": "Within selected filters"},
            {
                "label": "Complete coverage",
                "value": format_number(snapshot["complete_plant_day_coverage_pct"], 1, "%"),
                "note": f'{snapshot["complete_plant_days"]} complete plant-days',
            },
            {
                "label": "Flags for review",
                "value": f'{snapshot["screening_flags_for_review"]:,}',
                "note": "Prompts for human inspection",
            },
        ]
    )

    render_panel(
        "Project challenge",
        "Solar generation and weather sensor records are often split across separate CSVs with missing intervals and ambiguous totals. "
        "SolarSift brings those records into one auditable workflow so users can inspect performance and flag unusual relative output "
        "without overclaiming what the data proves.",
    )

    p_left, p_right = st.columns(2)
    with p_left:
        render_section_heading("What this tool supports")
        st.markdown(
            "- Live syncing and analysis of historical solar generation and weather CSVs.\n"
            "- Transparent interval energy estimates from inferred sampling cadence.\n"
            "- Relative inverter screening to guide human inspection on complete-coverage days.\n"
            "- Downloadable CSV summaries and audit metadata for project reporting."
        )
    with p_right:
        render_section_heading("Boundaries and limits")
        st.markdown(
            "- Screening flags highlight deviations, not confirmed inverter faults.\n"
            "- RPI measures relative daily energy share, not capacity-normalised efficiency.\n"
            "- No billing-grade metering, revenue estimates, or CO₂ avoidance claims are made.\n"
            "- Missing inverter-days remain visible and are never treated as zero generation."
        )

    render_section_heading("UN SDG alignment")
    sdg_rows = pd.DataFrame(
        [
            {
                "Goal / Target": "SDG 7.1 · Reliable energy services",
                "Relevance": "Supports clearer review of historical solar generation records.",
                "Claim boundary": "Does not measure access, affordability, or outage logs.",
            },
            {
                "Goal / Target": "SDG 7.2 · Renewable energy share",
                "Relevance": "Focuses directly on renewable solar plant data.",
                "Claim boundary": "No whole-system energy-mix denominator is available.",
            },
            {
                "Goal / Target": "SDG 7.3 · Energy efficiency",
                "Relevance": "Flags relative output shifts worth inspecting.",
                "Claim boundary": "RPI is not certified efficiency or energy intensity.",
            },
            {
                "Goal / Target": "SDG 9.5 · Research & innovation",
                "Relevance": "Applied digital prototype for clean-energy data analysis.",
                "Claim boundary": "Does not measure sector-wide R&D expenditure.",
            },
        ]
    )
    st.dataframe(sdg_rows, use_container_width=True, hide_index=True)

    render_reading_guide(
        "Use this section to frame SolarSift accurately in presentations or evaluations—focusing on what the analysis reliably shows and where its evidence stops.",
        [
            (
                "The core contribution",
                "SolarSift turns messy, split CSV logs into a repeatable review workflow, helping teams notice data gaps and unusual relative output much faster than reading raw spreadsheets.",
            ),
            (
                "How to cite SDG 7",
                "Link the project to SDG 7 as an enabling tool that improves transparency around solar generation records—not as a system that directly builds capacity or lowers grid emissions.",
            ),
            (
                "Claims to avoid",
                "Never present estimated kWh as energy saved, screening flags as confirmed hardware faults, or RPI as certified engineering efficiency without field verification.",
            ),
        ],
    )

# Minimal footer credits across all workspaces
render_footer_credits()
