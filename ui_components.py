"""Pure-Python native Streamlit UI components for SolarSift.

Built exclusively with native Streamlit widgets (`st.container`, `st.columns`,
`st.metric`, `st.dataframe`, `st.caption`)—zero raw HTML, CSS, or JavaScript.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd
import streamlit as st


def render_page_header(
    title: str,
    subtitle: str,
    eyebrow: str = "Solar Generation Analytics",
) -> None:
    """Render a consistent header using native Streamlit typography."""
    st.caption(eyebrow)
    st.title(title)
    st.write(subtitle)


def render_scope_bar(source_label: str, summary: dict) -> None:
    """Display the active dataset source and record counts in a bordered container."""
    with st.container(border=True):
        left, right = st.columns([1.2, 1.8])
        left.markdown(f"**{source_label}**")
        right.caption(
            f'{summary["record_count"]:,} readings · '
            f'{summary["plant_count"]} plants · '
            f'{summary["inverter_count"]} inverters · '
            f'{summary["date_count"]} days · '
            f'Weather {summary["weather_coverage_pct"]:.1f}%'
        )


def render_section_heading(title: str, caption: str | None = None) -> None:
    """Render a section heading with optional muted caption."""
    st.subheader(title)
    if caption:
        st.caption(caption)


def render_kpi_grid(items: Iterable[dict[str, str]]) -> None:
    """Render a responsive native Streamlit metric row."""
    item_list = list(items)
    if not item_list:
        return
    cols = st.columns(len(item_list))
    for col, item in zip(cols, item_list):
        with col:
            st.metric(
                label=item["label"],
                value=item["value"],
                help=item.get("note") or None,
            )


def render_panel(title: str, body: str) -> None:
    """Render a clean single-level bordered container."""
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.write(body)


def render_notice(text: str, warn: bool = False) -> None:
    """Render a native Streamlit info or warning callout."""
    if warn:
        st.warning(text)
    else:
        st.info(text)


def render_reading_guide(summary: str, points: Sequence[tuple[str, str]]) -> None:
    """Render a concise three-column 'How to read this section' guide."""
    st.write("")
    with st.container(border=True):
        st.markdown("**How to read this section**")
        st.caption(summary)
        st.divider()
        cols = st.columns(len(points))
        for col, (label, text) in zip(cols, points):
            with col:
                st.markdown(f"**{label}**")
                st.caption(text)


def render_footer_credits() -> None:
    """Render the subtle IDT project and team credits footer."""
    st.divider()
    st.caption("**IDT project - CSE 1st Year**")
    st.caption("Team members - Swayam · Rakshit · Ayush · Kritarth")


def render_quality_table(quality: dict, record_count: int) -> None:
    """Display ingestion cleaning checks in a native formatted dataframe."""
    rows = [
        ("Original generation rows", quality.get("generation_original_rows", "N/A")),
        ("Retained valid generation rows", quality.get("valid_generation_rows", record_count)),
        ("Invalid timestamps dropped", quality.get("invalid_timestamps", "N/A")),
        ("Missing / unparseable AC power", quality.get("missing_ac_power", "N/A")),
        ("Non-finite AC power excluded", quality.get("non_finite_ac_power", "N/A")),
        ("Negative AC power excluded", quality.get("negative_ac_power", "N/A")),
        ("Missing inverter identifiers", quality.get("missing_inverter_id", "N/A")),
        ("Duplicates removed at ingestion", quality.get("duplicate_rows_removed", "N/A")),
        ("Duplicates removed pre-analysis", quality.get("analysis_duplicate_rows_removed", 0)),
        ("Weather rows loaded", quality.get("weather_original_rows", "N/A")),
        ("Invalid weather timestamps", quality.get("invalid_weather_timestamps", "N/A")),
        ("Weather duplicate keys averaged", quality.get("weather_duplicate_keys_aggregated", "N/A")),
        (
            "Unmatched generation rows",
            quality.get("weather_unmatched_generation_rows", "Weather not supplied"),
        ),
    ]
    frame = pd.DataFrame(rows, columns=["Validation check", "Result"])
    frame["Result"] = frame["Result"].astype(str)
    st.dataframe(frame, use_container_width=True, hide_index=True)
