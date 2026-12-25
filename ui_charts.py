"""Reusable Plotly chart builders for SolarSift 2.0."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from ui_theme import PALETTE


def _base_layout(fig: go.Figure, height: int = 360, title: str | None = None, hovermode: str = "x unified") -> go.Figure:
    fig.update_layout(
        height=height,
        title=dict(text=title, font=dict(family="Plus Jakarta Sans", size=14, color=PALETTE["text"]), x=0) if title else None,
        margin=dict(l=12, r=12, t=42 if title else 24, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", size=12, color=PALETTE["text_secondary"]),
        colorway=PALETTE["chart_series"],
        hovermode=hovermode,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title_text="",
            font=dict(size=12, color=PALETTE["text_secondary"]),
        ),
        hoverlabel=dict(
            bgcolor="#14201B",
            font=dict(family="DM Sans", size=12, color="#FFFFFF"),
            bordercolor="#14201B",
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=PALETTE["border"],
        tickfont=dict(color=PALETTE["text_muted"], size=11),
        title_font=dict(color=PALETTE["text_secondary"], size=12),
    )
    fig.update_yaxes(
        gridcolor="rgba(20, 32, 27, 0.07)",
        zeroline=False,
        linecolor="rgba(0,0,0,0)",
        tickfont=dict(color=PALETTE["text_muted"], size=11),
        title_font=dict(color=PALETTE["text_secondary"], size=12),
    )
    return fig


def daily_energy_chart(plant_daily: pd.DataFrame, height: int = 370, chart_mode: str = "Line") -> go.Figure:
    """Plot daily estimated plant energy as a clean line or grouped bar chart."""
    if chart_mode == "Grouped bars":
        fig = px.bar(
            plant_daily,
            x="Date",
            y="Estimated Energy (kWh)",
            color="Plant",
            barmode="group",
            color_discrete_sequence=PALETTE["chart_series"],
            labels={"Estimated Energy (kWh)": "Estimated energy (kWh)", "Date": ""},
        )
    else:
        fig = px.line(
            plant_daily,
            x="Date",
            y="Estimated Energy (kWh)",
            color="Plant",
            markers=True,
            color_discrete_sequence=PALETTE["chart_series"],
            labels={"Estimated Energy (kWh)": "Estimated energy (kWh)", "Date": ""},
        )
        fig.update_traces(line=dict(width=2.3), marker=dict(size=5.5))
    return _base_layout(fig, height=height)


def hourly_profile_chart(hourly_profile: pd.DataFrame, height: int = 370) -> go.Figure:
    """Plot average diurnal AC power profile across hours 0–23."""
    fig = px.area(
        hourly_profile,
        x="Hour",
        y="Average AC Power (kW)",
        color="Plant",
        line_group="Plant",
        color_discrete_sequence=PALETTE["chart_series"],
        labels={"Hour": "Hour of day (UTC)", "Average AC Power (kW)": "Avg AC power (kW)"},
    )
    fig.update_traces(line=dict(width=2.2), opacity=0.85)
    fig.for_each_trace(lambda t: t.update(fillcolor="rgba(21,97,75,0.09)" if t.name == "Plant 1" else "rgba(46,111,142,0.09)"))
    fig.update_xaxes(dtick=2, range=[0, 23])
    return _base_layout(fig, height=height)


def coverage_timeline_chart(plant_daily: pd.DataFrame, height: int = 300) -> go.Figure:
    """Show daily reading-sufficiency coverage percentage per plant."""
    fig = px.bar(
        plant_daily,
        x="Date",
        y="Reading Sufficiency Coverage (%)",
        color="Plant",
        barmode="group",
        color_discrete_sequence=PALETTE["chart_series"],
        labels={"Reading Sufficiency Coverage (%)": "Complete coverage (%)", "Date": ""},
    )
    fig.add_hline(
        y=100,
        line_dash="dot",
        line_color=PALETTE["border_strong"],
        annotation_text="100% baseline eligibility",
        annotation_position="top left",
        annotation_font=dict(size=11, color=PALETTE["text_muted"]),
    )
    fig.update_yaxes(range=[0, 112])
    return _base_layout(fig, height=height)


def rpi_heatmap_chart(rpi_matrix: pd.DataFrame, threshold: float, height: int = 400) -> go.Figure:
    """Heatmap of Relative Performance Index (inverters × dates)."""
    if rpi_matrix.empty:
        return _base_layout(go.Figure(), height=height)

    ordered = rpi_matrix.copy().sort_index()
    date_labels = [d.strftime("%d %b") if hasattr(d, "strftime") else str(d) for d in ordered.columns]
    z_values = ordered.to_numpy(dtype=float)

    colorscale = [
        [0.0, "#B91C1C"],
        [0.35, "#D97706"],
        [0.55, "#F3F4F6"],
        [0.75, "#A7D3C2"],
        [1.0, "#15614B"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_values,
            x=date_labels,
            y=list(ordered.index),
            colorscale=colorscale,
            zmin=40,
            zmax=120,
            zmid=92,
            xgap=2,
            ygap=2,
            hoverongaps=False,
            hoverinfo="x+y+z",
            colorbar=dict(
                title=dict(text="RPI", side="right", font=dict(size=11)),
                thickness=12,
                len=0.82,
                tickvals=[40, threshold, 100, 120],
            ),
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, tickangle=-35)
    return _base_layout(fig, height=max(height, 26 * len(ordered) + 90), hovermode="closest")


def inverter_ranking_chart(
    inverter_summary: pd.DataFrame,
    metric: str = "Average Relative Performance Index",
    threshold: float = 70.0,
    height: int = 360,
) -> go.Figure:
    """Horizontal bar ranking of inverters by RPI or Average Daily Energy."""
    ranked = inverter_summary.dropna(subset=[metric]).copy()
    ranked["Label"] = ranked["Plant"].astype(str) + " · " + ranked["Inverter"].astype(str)
    ranked = ranked.sort_values(metric, ascending=True)

    fig = px.bar(
        ranked,
        x=metric,
        y="Label",
        color="Plant",
        orientation="h",
        color_discrete_sequence=PALETTE["chart_series"],
        labels={"Label": "", metric: metric},
    )
    if metric == "Average Relative Performance Index":
        fig.add_vline(x=100, line_dash="dot", line_color=PALETTE["primary"], annotation_text="100")
        fig.add_vline(x=threshold, line_dash="dash", line_color=PALETTE["warning"], annotation_text=f"{threshold:g}")
    return _base_layout(fig, height=max(height, 26 * len(ranked) + 80), hovermode="y unified")


def rpi_control_chart(selected_daily: pd.DataFrame, threshold: float, height: int = 350) -> go.Figure:
    """Single-inverter RPI trajectory with shaded screening zone."""
    fig = go.Figure()

    # Shaded threshold zone below the review parameter
    fig.add_hrect(
        y0=0,
        y1=threshold,
        fillcolor="rgba(180, 83, 9, 0.08)",
        line_width=0,
        annotation_text="Below review threshold",
        annotation_position="bottom right",
        annotation_font=dict(size=10, color=PALETTE["warning"]),
    )

    valid = selected_daily.sort_values("Date").copy()
    flagged = valid[valid["Screening Flag"]]

    def _fmt(val: float, spec: str) -> str:
        return "N/A" if pd.isna(val) else format(float(val), spec)

    hover_labels = [
        (
            f"{row['Date']:%d %b %Y} | "
            f"RPI: {_fmt(row['Relative Performance Index'], '.1f')} | "
            f"Share: {_fmt(row['Energy Share (%)'], '.2f')}% "
            f"(Baseline {_fmt(row['Baseline Energy Share (%)'], '.2f')}%) | "
            f"Readings: {int(0 if pd.isna(row['Reading Count']) else row['Reading Count'])} | "
            f"{row['Screening Status']}"
        )
        for _, row in valid.iterrows()
    ]

    fig.add_trace(
        go.Scatter(
            x=valid["Date"],
            y=valid["Relative Performance Index"],
            mode="lines+markers",
            name="RPI",
            line=dict(color=PALETTE["primary"], width=2.2),
            marker=dict(size=6, color=PALETTE["primary"]),
            text=hover_labels,
            hoverinfo="text",
        )
    )

    if not flagged.empty:
        flagged_labels = [
            f"Flagged {row['Date']:%d %b %Y} | RPI: {_fmt(row['Relative Performance Index'], '.1f')}"
            for _, row in flagged.iterrows()
        ]
        fig.add_trace(
            go.Scatter(
                x=flagged["Date"],
                y=flagged["Relative Performance Index"],
                mode="markers",
                name="Flagged for review",
                marker=dict(size=10, color=PALETTE["danger"], symbol="diamond", line=dict(width=1.5, color="#FFFFFF")),
                text=flagged_labels,
                hoverinfo="text",
            )
        )

    fig.add_hline(y=100, line_dash="dot", line_color=PALETTE["text_muted"], annotation_text="Median baseline (100)")
    fig.add_hline(y=threshold, line_dash="dash", line_color=PALETTE["warning"], annotation_text=f"Threshold ({threshold:g})")
    fig.update_yaxes(title="Relative Performance Index")
    return _base_layout(fig, height=height, hovermode="closest")


def flag_context_chart(inverter_daily: pd.DataFrame, target_row: pd.Series, threshold: float, height: int = 290) -> go.Figure:
    """Focused +/-7 day context chart centered on a selected flagged inverter-day."""
    target_date = target_row["Date"]
    subset = inverter_daily[
        (inverter_daily["Plant"] == target_row["Plant"])
        & (inverter_daily["Inverter"] == target_row["Inverter"])
        & (inverter_daily["Date"] >= target_date - timedelta(days=7))
        & (inverter_daily["Date"] <= target_date + timedelta(days=7))
    ].sort_values("Date")

    colors = [
        PALETTE["danger"] if d == target_date else PALETTE["primary"]
        for d in subset["Date"]
    ]
    fig = go.Figure(
        data=go.Bar(
            x=subset["Date"],
            y=subset["Relative Performance Index"],
            marker_color=colors,
            name="RPI",
            hoverinfo="x+y",
        )
    )
    fig.add_hline(y=100, line_dash="dot", line_color=PALETTE["text_muted"])
    fig.add_hline(y=threshold, line_dash="dash", line_color=PALETTE["warning"])
    fig.update_yaxes(title="RPI")
    return _base_layout(fig, height=height, title="15-day window around selected inverter-day", hovermode="closest")


def weather_scatter_chart(
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    show_trendline: bool = True,
    height: int = 360,
) -> go.Figure:
    """Scatter plot of plant weather vs summed plant AC power with optional numpy OLS line."""
    sampled = data.sample(min(len(data), 10000), random_state=42) if len(data) > 10000 else data
    fig = px.scatter(
        sampled,
        x=x_col,
        y=y_col,
        color="Plant",
        opacity=0.45,
        color_discrete_sequence=PALETTE["chart_series"],
    )
    fig.update_traces(marker=dict(size=5))

    if show_trendline:
        for idx, (plant, group) in enumerate(sampled.groupby("Plant", sort=True)):
            x_vals = pd.to_numeric(group[x_col], errors="coerce").to_numpy(dtype=float)
            y_vals = pd.to_numeric(group[y_col], errors="coerce").to_numpy(dtype=float)
            mask = np.isfinite(x_vals) & np.isfinite(y_vals)
            if mask.sum() >= 10 and np.unique(x_vals[mask]).size >= 2:
                slope, intercept = np.polyfit(x_vals[mask], y_vals[mask], 1)
                x_line = np.linspace(x_vals[mask].min(), x_vals[mask].max(), 40)
                y_line = slope * x_line + intercept
                fig.add_trace(
                    go.Scatter(
                        x=x_line,
                        y=y_line,
                        mode="lines",
                        name=f"{plant} trend",
                        line=dict(
                            color=PALETTE["chart_series"][idx % len(PALETTE["chart_series"])],
                            width=2,
                            dash="dash",
                        ),
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )

    return _base_layout(fig, height=height, title=title, hovermode="closest")
