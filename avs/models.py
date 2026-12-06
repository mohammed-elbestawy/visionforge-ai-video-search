"""Fetch the two ONNX models (YuNet detector, SFace recogniser) on demand."""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

from . import config


def missing_models(model_dir: Path | str | None = None) -> list[str]:
    model_dir = Path(model_dir or config.DEFAULT_MODEL_DIR)
    return [name for name in config.MODEL_URLS
            if not (model_dir / name).is_file() or (model_dir / name).stat().st_size == 0]


def download_models(model_dir: Path | str | None = None, quiet: bool = False) -> Path:
    """Download any model that is not there yet. Returns the model directory."""
    model_dir = Path(model_dir or config.DEFAULT_MODEL_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, url in config.MODEL_URLS.items():
        target = model_dir / name
        if target.is_file() and target.stat().st_size > 0:
            continue
        if not quiet:
            print(f"Downloading {name} ...", flush=True)
        with urllib.request.urlopen(url, timeout=180) as response, target.open("wb") as fh:
            fh.write(response.read())
        if not quiet:
            print(f"  saved {name} ({target.stat().st_size / 1e6:.1f} MB)", flush=True)
    return model_dir


if __name__ == "__main__":
    print("Fetching models into", config.DEFAULT_MODEL_DIR)
    download_models()
    print("Done.")
