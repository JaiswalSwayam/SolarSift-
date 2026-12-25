from __future__ import annotations

import hashlib
import io
import json
import os
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

DATASET_HANDLE = "anikannal/solar-power-generation-data"
DATASET_URL = f"https://www.kaggle.com/datasets/{DATASET_HANDLE}"
PUBLIC_DOWNLOAD_URL = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET_HANDLE}"
SYNC_META_FILENAME = ".sync_status.json"

REQUIRED_GENERATION = {
    "plant_1_generation_data.csv",
    "plant_2_generation_data.csv",
}

EXPECTED_FILES = {
    "plant_1_generation_data.csv",
    "plant_1_weather_sensor_data.csv",
    "plant_2_generation_data.csv",
    "plant_2_weather_sensor_data.csv",
}


def _safe_extract_zip(zip_bytes: bytes, destination: Path) -> list[str]:
    """Extract CSV entries safely without permitting path traversal."""
    extracted: list[str] = []
    dest_resolved = destination.resolve()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            target = (dest_resolved / member.filename).resolve()
            if not str(target).startswith(str(dest_resolved) + os.sep):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, target.open("wb") as dst:
                dst.write(src.read())
            extracted.append(target.name)
    return extracted


def _compute_dir_signature(directory: Path) -> str:
    """Compute a quick SHA-256 fingerprint over CSV names and sizes/mtimes."""
    hasher = hashlib.sha256()
    for csv_path in sorted(directory.rglob("*.csv")):
        stat = csv_path.stat()
        hasher.update(f"{csv_path.name}:{stat.st_size}".encode("utf-8"))
        with csv_path.open("rb") as handle:
            hasher.update(handle.read(4096))
    return hasher.hexdigest()[:16]


def read_sync_metadata(output_dir: str | Path) -> dict[str, Any]:
    """Read persisted metadata from the most recent successful Kaggle sync."""
    meta_path = Path(output_dir).expanduser().resolve() / SYNC_META_FILENAME
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_sync_metadata(output_dir: Path, method: str, file_names: list[str]) -> dict[str, Any]:
    meta = {
        "dataset": DATASET_HANDLE,
        "dataset_url": DATASET_URL,
        "last_synced_at": datetime.now(timezone.utc).isoformat(),
        "method": method,
        "files": sorted(file_names),
        "signature": _compute_dir_signature(output_dir),
    }
    (output_dir / SYNC_META_FILENAME).write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return meta


def _download_via_stdlib_api(destination: Path, api_token: Optional[str] = None) -> Path:
    """Fallback direct download from Kaggle's dataset API using Python stdlib."""
    headers = {"User-Agent": "SolarSift/2.0"}
    if api_token:
        headers["Authorization"] = f"Bearer {api_token}"

    request = urllib.request.Request(PUBLIC_DOWNLOAD_URL, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            payload = response.read()
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise RuntimeError(
                "Kaggle requested authentication or dataset terms acceptance. "
                "Add KAGGLE_API_TOKEN to your environment or secrets file, then sync again."
            ) from exc
        raise RuntimeError(
            f"Kaggle returned HTTP {exc.code} while updating the dataset. "
            "Try syncing again shortly."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            "Unable to reach Kaggle right now. Check internet access and try syncing again."
        ) from exc

    if not payload or payload[:2] != b"PK":
        raise RuntimeError(
            "Kaggle did not return a dataset archive. Verify access to the public dataset and retry."
        )

    _safe_extract_zip(payload, destination)
    return destination


def fetch_kaggle_dataset(
    output_dir: str | Path,
    force_download: bool = False,
    api_token: Optional[str] = None,
) -> Path:
    """Download or refresh the Solar Power Generation Data dataset from Kaggle.

    Prefers KaggleHub when installed and falls back to Python's standard HTTP
    client against Kaggle's dataset download endpoint.
    """
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    previous_token = os.environ.get("KAGGLE_API_TOKEN")
    supplied_token = (api_token or "").strip()
    if supplied_token:
        os.environ["KAGGLE_API_TOKEN"] = supplied_token

    resolved: Path
    method = "kagglehub"

    try:
        try:
            import kagglehub  # type: ignore[import-not-found]
        except ImportError:
            method = "kaggle-api"
            resolved = _download_via_stdlib_api(destination, api_token=supplied_token or None)
        else:
            try:
                downloaded_path = kagglehub.dataset_download(
                    DATASET_HANDLE,
                    output_dir=str(destination),
                    force_download=force_download,
                )
                resolved = Path(downloaded_path).expanduser().resolve()
            except Exception as exc:
                lowered = str(exc).lower()
                if any(
                    word in lowered
                    for word in ("unauthorized", "authentication", "token", "consent", "403")
                ):
                    raise RuntimeError(
                        "Kaggle requires authentication or dataset consent. Add "
                        "KAGGLE_API_TOKEN to `.streamlit/secrets.toml` or environment settings, "
                        "then retry."
                    ) from exc
                raise RuntimeError(
                    "Kaggle could not deliver the dataset right now. Check connectivity "
                    "and dataset access, then try again."
                ) from exc
    finally:
        if supplied_token:
            if previous_token is None:
                os.environ.pop("KAGGLE_API_TOKEN", None)
            else:
                os.environ["KAGGLE_API_TOKEN"] = previous_token

    if not resolved.exists():
        raise RuntimeError("The downloaded dataset folder could not be found.")

    csv_files = [p.name for p in resolved.rglob("*.csv")]
    csv_names_lower = {name.lower() for name in csv_files}
    missing_generation = REQUIRED_GENERATION - csv_names_lower
    if missing_generation:
        raise RuntimeError(
            "The downloaded dataset is missing expected generation files: "
            + ", ".join(sorted(missing_generation))
            + "."
        )

    _write_sync_metadata(resolved, method=method, file_names=csv_files)
    return resolved


def find_optional_kaggle_token(streamlit_secrets=None) -> Optional[str]:
    """Read an optional Kaggle API token from environment or Streamlit secrets."""
    token = (os.getenv("KAGGLE_API_TOKEN") or "").strip()
    if token:
        return token

    if streamlit_secrets is not None:
        try:
            value = streamlit_secrets["KAGGLE_API_TOKEN"]
            cleaned = str(value).strip() if value else ""
            return cleaned or None
        except Exception:
            return None
    return None
