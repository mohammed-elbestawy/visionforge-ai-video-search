"""Face detection and embedding with OpenCV's YuNet + SFace models."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config


class ModelNotFound(RuntimeError):
    pass


def _load(path: Path, name: str) -> str:
    if not path.is_file():
        raise ModelNotFound(
            f"Model file missing: {path}\n"
            f"Run `python models/fetch_models.py` to fetch {name}, or check your "
            f"internet connection (the models are downloaded once, about 39 MB)."
        )
    return str(path)


def _shrink(image: np.ndarray, max_side: int = config.MAX_SIDE):
    """Downscale big frames; return (image, scale) where scale maps back."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image, 1.0
    scale = max_side / float(longest)
    resized = cv2.resize(image, (int(round(w * scale)), int(round(h * scale))),
                         interpolation=cv2.INTER_AREA)
    return resized, scale


@dataclass
class ReferenceFace:
    """The person we are looking for."""

    embedding: np.ndarray
    box: tuple            # x, y, w, h in the reference image
    source: str
    faces_found: int

    def __str__(self) -> str:  # pragma: no cover - convenience
        x, y, w, h = (int(v) for v in self.box)
        return f"reference face {w}x{h} at ({x},{y}) from {self.source}"


class FaceEngine:
    """Detect faces in a frame and turn each one into a 128-d embedding."""

    def __init__(self, model_dir: Path | str | None = None,
                 det_size: tuple[int, int] = (640, 640),
                 det_score: float = 0.6,
                 auto_download: bool = True):
        model_dir = Path(model_dir or config.DEFAULT_MODEL_DIR)
        if auto_download:
            from .models import download_models, missing_models
            if missing_models(model_dir):
                download_models(model_dir)
        det_path = _load(model_dir / config.DETECTOR_FILE, "the face detector")
        rec_path = _load(model_dir / config.RECOGNIZER_FILE, "the face recogniser")

        self.detector = cv2.FaceDetectorYN_create(
            det_path, "", det_size, det_score, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF_create(rec_path, "")

    # -- detection ---------------------------------------------------------
    def detect(self, image: np.ndarray) -> np.ndarray:
        """Return an (N, 15) array of faces: box, landmarks, score."""
        h, w = image.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(image)
        if faces is None:
            return np.empty((0, 15), dtype=np.float32)
        return faces

    # -- embeddings --------------------------------------------------------
    def embed(self, image: np.ndarray, face: np.ndarray) -> np.ndarray:
        aligned = self.recognizer.alignCrop(image, face)
        feat = self.recognizer.feature(aligned)
        vec = np.asarray(feat, dtype=np.float32).ravel()
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def detect_and_embed(self, image: np.ndarray):
        """Yield (face_row, embedding) for every face in the frame."""
        for face in self.detect(image):
            yield face, self.embed(image, face)

    # -- the reference photo ----------------------------------------------
    def reference_from_image(self, image: np.ndarray, source: str = "reference") -> ReferenceFace:
        small, scale = _shrink(image)
        faces = self.detect(small)
        if len(faces) == 0:
            raise ValueError(
                "No face found in the reference photo. Use a clear, front-facing "
                "photo where the face is large enough to see."
            )
        # The biggest face is the subject.
        areas = faces[:, 2] * faces[:, 3]
        best = faces[int(np.argmax(areas))]
        box = (best[0] / scale, best[1] / scale, best[2] / scale, best[3] / scale)
        return ReferenceFace(
            embedding=self.embed(small, best),
            box=tuple(float(v) for v in box),
            source=source,
            faces_found=len(faces),
        )

    def reference_from_file(self, path: str | Path) -> ReferenceFace:
        image = read_image(path)
        return self.reference_from_image(image, source=str(path))

    # -- comparison --------------------------------------------------------
    @staticmethod
    def similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity of two normalised embeddings, in [-1, 1]."""
        return float(np.dot(a, b))


def read_image(path: str | Path) -> np.ndarray:
    """Read an image, tolerating non-ASCII paths on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image
