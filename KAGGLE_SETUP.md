# Kaggle Setup — SolarSift 2.0

SolarSift uses `kagglehub` to retrieve the public dataset:

- **Dataset:** Solar Power Generation Data by Ani Kannal
- **Handle:** `anikannal/solar-power-generation-data`
- **URL:** https://www.kaggle.com/datasets/anikannal/solar-power-generation-data

## In-app retrieval

1. Install dependencies: `pip install -r requirements.txt`
2. Launch: `python run.py` (or `streamlit run app.py`)
3. Select **Fetch from Kaggle** in the sidebar.
4. Click **Fetch** to download locally to `.solarsift_cache/kaggle/`.
5. Use **Refresh** anytime you want to force a fresh download.

Generation CSV files are required. Weather sensor CSV files are optional.

## Optional authentication

Public retrieval works without credentials in many environments. If Kaggle requests authentication or consent:

1. Generate an API token in your Kaggle account settings.
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.
3. Add `KAGGLE_API_TOKEN = "your-token"`.

Alternatively, set the `KAGGLE_API_TOKEN` environment variable before starting Streamlit. Do not commit secrets to source control.

## Manual alternative

Download the CSV files directly from Kaggle and either upload them in **Upload CSV files** or place them inside `data/kaggle/` and select **Local dataset folder**.
