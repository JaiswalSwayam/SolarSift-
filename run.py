"""Convenience launcher for SolarSift 2.0."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

REQUIRED = ("streamlit", "pandas", "numpy", "plotly")


def main() -> int:
    if sys.version_info < (3, 10):
        print(f"Python 3.10+ is required (detected {sys.version.split()[0]}).")
        return 1

    missing = [pkg for pkg in REQUIRED if importlib.util.find_spec(pkg) is None]
    if missing:
        print("Missing required Python packages:", ", ".join(missing))
        print("Install them with: pip install -r requirements.txt")
        return 1

    app_file = Path(__file__).resolve().parent / "app.py"
    demo_dir = Path(__file__).resolve().parent / "data" / "demo"
    if not any(demo_dir.glob("*Generation_Data.csv")):
        print("Generating offline demo dataset...")
        from generate_demo_data import generate_demo_dataset

        generate_demo_dataset(demo_dir)

    return subprocess.call(
        [sys.executable, "-m", "streamlit", "run", str(app_file), *sys.argv[1:]]
    )


if __name__ == "__main__":
    raise SystemExit(main())
