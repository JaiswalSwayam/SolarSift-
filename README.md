# SolarSift — Solar Generation Analytics

A modular Streamlit application for historical solar generation analysis, live Kaggle dataset syncing, and UN SDG 7 review workflows. Built exclusively with Python libraries (`streamlit`, `pandas`, `numpy`, `plotly`, and optional `kagglehub`) with zero HTML, CSS, JavaScript, or TypeScript.

## Highlights

- **Modular Python architecture:** split into `ui_theme.py`, `ui_charts.py`, `ui_components.py`, and `app.py`.
- **Native Streamlit UI:** built solely with built-in Streamlit widgets (`st.container`, `st.columns`, `st.metric`, `st.dataframe`, `st.tabs`, `st.sidebar`) and `.streamlit/config.toml` theming—no custom HTML, CSS, or JavaScript.
- **Live Kaggle sync & auto-refresh:** connects to `anikannal/solar-power-generation-data` with configurable auto-refresh intervals (`Off`, `5`, `15`, `60` minutes) and manual sync.
- **Guided reading:** every workspace (`Overview`, `Performance`, `Inverter Review`, `Data & Method`, `Impact & SDG 7`) includes a concise **How to read this section** guide.
- **Analytical views:**
  - Inverter × Date **Relative Performance Index (RPI) heatmap**
  - Horizontal **inverter ranking bar chart** (by RPI or average daily energy)
  - Single-inverter **RPI control chart** with shaded threshold region and diamond flag markers
  - Focused **15-day flag context bar chart** around any selected flagged inverter-day
  - Daily **reading-sufficiency coverage timeline**
  - Optional NumPy OLS trendlines on weather scatter plots (no `statsmodels` needed)
- **Sidebar layout:** primary views, data source & live sync, analysis filters, **Impact & SDG 7** directly above **Export report (.zip)**.
- **Offline demo generator:** pure-Python `generate_demo_data.py` builds 21-day synthetic Plant 1 & Plant 2 datasets including realistic overcast and missing-inverter test cases.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

`run.py` verifies Python 3.10+ and required packages, generates `data/demo/` if missing, and launches `streamlit run app.py`.

## Project structure

```text
solarsift_python/
├── app.py                  # Streamlit orchestrator (5 workspaces)
├── analysis.py             # Energy estimation, coverage audit, RPI, heatmap matrix, correlations
├── data_loader.py          # Hardened CSV ingestion, header collision & PLANT_ID checks
├── app_helpers.py          # Date range normalizer, presets, formatting, impact snapshot
├── export_utils.py         # Formula-safe CSV, JSON metadata, and ZIP report bundle
├── kaggle_fetcher.py       # Live Kaggle dataset retrieval (kagglehub or urllib fallback)
├── generate_demo_data.py   # Stdlib deterministic synthetic CSV generator
├── preview_engine.py       # Stdlib analytics summary runner (no third-party deps)
├── ui_theme.py             # Python color palette constants for Plotly charts
├── ui_charts.py            # Plotly chart factory (plain-text hover tooltips)
├── ui_components.py        # Native Streamlit UI helpers, reading guides, and footer credits
├── run.py                  # Dependency-checked launcher
├── requirements.txt
├── pyproject.toml
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example
├── data/demo/              # Pre-generated offline demo CSV files
└── tests/
    └── test_solarsift.py   # Pure-Python + optional pandas/numpy unittest suite
```

## Testing & verification

```bash
python -m compileall -q .
python -m unittest discover -s tests -v
```
