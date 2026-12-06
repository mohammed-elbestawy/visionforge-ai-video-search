"""Download the two ONNX models (YuNet detector, SFace recogniser)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from avs import config           # noqa: E402
from avs.models import download_models  # noqa: E402

if __name__ == "__main__":
    print("Fetching models into", config.DEFAULT_MODEL_DIR)
    download_models()
    print("Done.")
