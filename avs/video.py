"""Scan a video for a reference face and turn hits into timestamps.

Two passes: the first samples frames, detects faces and scores each one against
the reference; the second only re-reads the few frames it needs for snapshots.
Scores are smoothed over neighbouring samples first, because a face that turns
away for a fraction of a second should not split one appearance into two.
"""
from __future__ import annotations

import csv
import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import config
from .engine import FaceEngine, ReferenceFace, _shrink


def format_timestamp(seconds: float, millis: bool = True) -> str:
    """00:03.500 / 1:02:03.500 style timestamp."""
    seconds = max(0.0, float(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours >= 1:
        return f"{int(hours)}:{int(minutes):02d}:{secs:06.3f}" if millis else \
               f"{int(hours)}:{int(minutes):02d}:{int(secs):02d}"
    return f"{int(minutes):02d}:{secs:06.3f}" if millis else f"{int(minutes):02d}:{int(secs):02d}"


@dataclass
class Sample:
    """One sampled frame: the best score any face in it got."""

    index: int
    time: float
    score: float
    box: tuple
    faces: int


@dataclass
class Segment:
    """A continuous stretch where the person appears."""

    start: float
    end: float
    best_time: float
    best_score: float
    best_box: tuple
    frames: int
    snapshot: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(start_text=format_timestamp(self.start),
                 end_text=format_timestamp(self.end),
                 best_time_text=format_timestamp(self.best_time),
                 duration=round(self.duration, 2),
                 best_score=round(self.best_score, 4))
        return d


@dataclass
class SearchResult:
    reference: str
    video: str
    duration: float
    fps: float
    frames_scanned: int
    faces_seen: int
    threshold: float
    sample_fps: float
    elapsed: float
    segments: list = field(default_factory=list)
    samples: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def found(self) -> bool:
        return bool(self.segments)

    @property
    def matched_seconds(self) -> float:
        return round(sum(s.duration for s in self.segments), 2)

    @property
    def top_score(self) -> float:
        return round(max((s.score for s in self.samples), default=0.0), 4)

    def to_dict(self) -> dict:
        return {
            "reference": self.reference,
            "video": self.video,
            "duration": round(self.duration, 2),
            "duration_text": format_timestamp(self.duration),
            "fps": round(self.fps, 3),
            "frames_scanned": self.frames_scanned,
            "faces_seen": self.faces_seen,
            "threshold": self.threshold,
            "sample_fps": self.sample_fps,
            "elapsed": round(self.elapsed, 2),
            "found": self.found,
            "matched_seconds": self.matched_seconds,
            "segment_count": len(self.segments),
            "top_score": self.top_score,
            "segments": [s.to_dict() for s in self.segments],
            "hits": [
                {"time": round(s.time, 3), "time_text": format_timestamp(s.time),
                 "score": round(s.score, 4), "faces": s.faces}
                for s in self.samples if s.score >= self.threshold
            ],
            "meta": self.meta,
        }

    # -- output ------------------------------------------------------------
    def write_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    def write_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["start_seconds", "end_seconds", "start", "end",
                             "best_seconds", "best_timestamp", "best_score",
                             "frames", "snapshot"])
            for s in self.segments:
                writer.writerow([f"{s.start:.3f}", f"{s.end:.3f}",
                                 format_timestamp(s.start), format_timestamp(s.end),
                                 f"{s.best_time:.3f}", format_timestamp(s.best_time),
                                 f"{s.best_score:.4f}", s.frames, s.snapshot])
        return path


def smooth(scores: list[float], window: int = 3) -> list[float]:
    """Median filter over neighbouring samples (window must be odd)."""
    if window <= 1 or len(scores) < 3:
        return list(scores)
    half = window // 2
    out = []
    for i in range(len(scores)):
        lo, hi = max(0, i - half), min(len(scores), i + half + 1)
        out.append(statistics.median(scores[lo:hi]))
    return out


def build_segments(samples: list[Sample], smoothed: list[float], threshold: float,
                   step: float, duration: float, gap: float,
                   min_duration: float) -> list[Segment]:
    """Group samples above the threshold into segments."""
    groups: list[list[int]] = []
    for i, score in enumerate(smoothed):
        if score < threshold:
            continue
        if groups and samples[i].time - samples[groups[-1][-1]].time <= gap:
            groups[-1].append(i)
        else:
            groups.append([i])

    segments = []
    for group in groups:
        best = max(group, key=lambda i: samples[i].score)
        start = samples[group[0]].time
        end = min(samples[group[-1]].time + step, duration) if duration else \
            samples[group[-1]].time + step
        if end - start < min_duration:
            continue
        segments.append(Segment(start=start, end=end,
                                best_time=samples[best].time,
                                best_score=samples[best].score,
                                best_box=samples[best].box,
                                frames=len(group)))
    return segments


def _save_snapshot(frame: np.ndarray, seg: Segment, out_dir: Path, index: int) -> str:
    annotated = frame.copy()
    x, y, w, h = (int(v) for v in seg.best_box)
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (60, 220, 120), 2)
    label = f"{format_timestamp(seg.best_time)}  match {seg.best_score:.2f}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    top = max(0, y - th - 10)
    cv2.rectangle(annotated, (x, top), (x + tw + 12, top + th + 10), (60, 220, 120), -1)
    cv2.putText(annotated, label, (x + 6, top + th + 4), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (20, 20, 20), 1, cv2.LINE_AA)
    name = f"match_{index:03d}_{int(round(seg.best_time * 1000)):08d}ms.jpg"
    cv2.imwrite(str(out_dir / name), annotated, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return name


def _grab_frame(path: Path, time_s: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, time_s) * 1000)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def search_video(video_path: str | Path,
                 reference: ReferenceFace,
                 engine: FaceEngine | None = None,
                 threshold: float = config.DEFAULT_THRESHOLD,
                 sample_fps: float = config.DEFAULT_SAMPLE_FPS,
                 gap: float = config.DEFAULT_GAP,
                 min_duration: float = config.DEFAULT_MIN_DURATION,
                 out_dir: str | Path | None = None,
                 save_snapshots: bool = True,
                 smooth_window: int = 3,
                 progress: Callable[[float, str], None] | None = None) -> SearchResult:
    """Scan `video_path` and return the segments where `reference` appears."""
    video_path = Path(video_path)
    engine = engine or FaceEngine()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if total else 0.0
    step_frames = max(1, int(round(fps / max(sample_fps, 0.05))))
    step_time = step_frames / fps

    out_dir = Path(out_dir) if out_dir else None
    if out_dir and save_snapshots:
        out_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    samples: list[Sample] = []
    faces_seen = 0
    frame_idx = 0
    last_report = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step_frames:
            frame_idx += 1
            continue

        t = frame_idx / fps
        small, scale = _shrink(frame)
        faces = engine.detect(small)
        faces_seen += len(faces)

        score, box = 0.0, (0.0, 0.0, 0.0, 0.0)
        for face in faces:
            emb = engine.embed(small, face)
            s = engine.similarity(reference.embedding, emb)
            if s > score:
                score, box = s, tuple(float(v) / scale for v in face[:4])
        samples.append(Sample(index=frame_idx, time=t, score=score, box=box, faces=len(faces)))

        frame_idx += 1
        if progress and duration:
            now = time.time()
            if now - last_report > 0.25:
                last_report = now
                progress(min(0.98, 0.98 * t / duration),
                         f"{format_timestamp(t)} / {format_timestamp(duration)}")

    cap.release()

    smoothed = smooth([s.score for s in samples], smooth_window)
    segments = build_segments(samples, smoothed, threshold, step_time, duration,
                              gap, min_duration)

    if out_dir and save_snapshots:
        for i, seg in enumerate(segments, start=1):
            frame = _grab_frame(video_path, seg.best_time)
            if frame is not None:
                seg.snapshot = _save_snapshot(frame, seg, out_dir, i)

    elapsed = time.time() - started
    if progress:
        progress(1.0, "done")

    return SearchResult(
        reference=reference.source,
        video=str(video_path),
        duration=duration,
        fps=fps,
        frames_scanned=len(samples),
        faces_seen=faces_seen,
        threshold=threshold,
        sample_fps=sample_fps,
        elapsed=elapsed,
        segments=segments,
        samples=samples,
        meta={"gap": gap, "min_duration": min_duration, "step_frames": step_frames,
              "smooth_window": smooth_window},
    )
