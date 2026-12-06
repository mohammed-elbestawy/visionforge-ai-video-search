"""Model locations and defaults."""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
DEFAULT_MODEL_DIR = Path(os.environ.get("AVS_MODEL_DIR", PROJECT_DIR / "models"))

DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_FILE = "face_recognition_sface_2021dec.onnx"

MODEL_URLS = {
    DETECTOR_FILE: "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    RECOGNIZER_FILE: "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

# Frames per second sampled from the video. 2 fps finds anything that lasts
# longer than half a second and keeps a 2 hour video to ~14k frames.
DEFAULT_SAMPLE_FPS = 2.0

# Cosine similarity above which a face counts as the same person. OpenCV
# documents 0.363 as the cosine threshold for SFace, so that is the default.
DEFAULT_THRESHOLD = 0.363

# Hits separated by less than this many seconds join into one segment.
DEFAULT_GAP = 2.5

# Segments shorter than this are dropped as noise.
DEFAULT_MIN_DURATION = 0.5

# Frames are downscaled so their longest side fits this before detection.
MAX_SIDE = 1280
