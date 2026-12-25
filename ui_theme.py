"""Pure-Python color constants and chart styling tokens for SolarSift.

No HTML or CSS strings are injected. Visual theming is handled natively via
`.streamlit/config.toml` and Plotly layout parameters.
"""

from __future__ import annotations

PALETTE = {
    "bg": "#F7F9F8",
    "surface": "#FFFFFF",
    "surface_muted": "#EFF3F1",
    "border": "#DCE3DF",
    "border_strong": "#C3CEC8",
    "text": "#14201B",
    "text_secondary": "#4B5B53",
    "text_muted": "#6D7C74",
    "primary": "#15614B",
    "primary_soft": "#E6F1EC",
    "secondary": "#2E6F8E",
    "warning": "#B45309",
    "warning_soft": "#FEF3C7",
    "danger": "#B91C1C",
    "danger_soft": "#FEE2E2",
    "chart_series": [
        "#15614B",
        "#2E6F8E",
        "#B45309",
        "#6B5B95",
        "#4D7C0F",
        "#0F766E",
    ],
}
