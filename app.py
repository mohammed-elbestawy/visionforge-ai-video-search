"""VisionForge - AI Video Search web app.

Upload a reference photo and a video, get the moments the person appears.
Run:  python app.py   then open http://127.0.0.1:5000
"""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
import uuid
from pathlib import Path

from flask import (Flask, abort, jsonify, redirect, render_template, request,
                   send_from_directory, url_for)
from werkzeug.utils import secure_filename

from avs import config
from avs.engine import FaceEngine, ModelNotFound
from avs.models import download_models, missing_models
from avs.report import contact_sheet, write_html
from avs.video import format_timestamp, search_video

BASE_DIR = Path(__file__).resolve().parent
JOBS_DIR = Path(os.environ.get("AVS_JOBS_DIR", BASE_DIR / "jobs"))
JOBS_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_TYPES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".ogv", ".mpg", ".mpeg", ".wmv", ".flv"}
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MAX_UPLOAD_MB = int(os.environ.get("AVS_MAX_UPLOAD_MB", "1024"))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

_engine: FaceEngine | None = None
_engine_lock = threading.Lock()
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


def get_engine() -> FaceEngine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = FaceEngine()
        return _engine


# -- job storage -----------------------------------------------------------
def job_dir(job_id: str) -> Path:
    return JOBS_DIR / job_id


def save_job(job: dict) -> None:
    path = job_dir(job["id"]) / "job.json"
    path.write_text(json.dumps(job, indent=2), encoding="utf-8")


def load_job(job_id: str) -> dict | None:
    with _jobs_lock:
        if job_id in _jobs:
            return _jobs[job_id]
    path = job_dir(job_id) / "job.json"
    if path.is_file():
        job = json.loads(path.read_text(encoding="utf-8"))
        with _jobs_lock:
            _jobs[job_id] = job
        return job
    return None


def update_job(job_id: str, **fields) -> None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            return
        job.update(fields)
        save_job(job)


def run_job(job_id: str) -> None:
    job = load_job(job_id)
    if job is None:
        return
    folder = job_dir(job_id)
    started = time.time()

    def progress(fraction: float, message: str) -> None:
        update_job(job_id, progress=round(fraction, 4), progress_text=message,
                   elapsed=round(time.time() - started, 1))

    try:
        update_job(job_id, status="running", progress=0.0, progress_text="loading models")
        engine = get_engine()
        reference = engine.reference_from_file(folder / job["reference_file"])
        update_job(job_id, reference_faces=reference.faces_found,
                   progress_text="scanning video")

        result = search_video(
            folder / job["video_file"], reference, engine=engine,
            threshold=job["threshold"], sample_fps=job["sample_fps"],
            out_dir=folder / "snapshots", progress=progress)

        result.meta["snapshot_dir"] = str(folder / "snapshots")
        result.write_json(folder / "results.json")
        result.write_csv(folder / "results.csv")
        if result.segments:
            contact_sheet(result, folder / "contact_sheet.jpg")
        write_html(result, folder / "report.html", folder / "snapshots",
                   video_name=job["video_name"])

        update_job(job_id, status="done", progress=1.0, progress_text="done",
                   elapsed=round(time.time() - started, 1),
                   results=result.to_dict(),
                   has_sheet=bool(result.segments),
                   summary={
                       "segments": len(result.segments),
                       "matched_seconds": result.matched_seconds,
                       "matched_text": format_timestamp(result.matched_seconds),
                       "duration_text": format_timestamp(result.duration),
                       "top_score": result.top_score,
                   })
    except ModelNotFound as exc:
        update_job(job_id, status="error", error=str(exc))
    except Exception as exc:  # keep the job readable instead of dying silently
        update_job(job_id, status="error", error=f"{type(exc).__name__}: {exc}",
                   traceback=traceback.format_exc()[-2000:])


# -- routes ----------------------------------------------------------------
@app.get("/")
def index():
    return render_template("index.html", max_mb=MAX_UPLOAD_MB,
                           threshold=config.DEFAULT_THRESHOLD,
                           sample_fps=config.DEFAULT_SAMPLE_FPS)


@app.post("/search")
def search():
    reference = request.files.get("reference")
    video = request.files.get("video")
    if not reference or not video or not reference.filename or not video.filename:
        return render_template("index.html", max_mb=MAX_UPLOAD_MB,
                               threshold=config.DEFAULT_THRESHOLD,
                               sample_fps=config.DEFAULT_SAMPLE_FPS,
                               error="Choose both a reference photo and a video."), 400

    ref_ext = Path(reference.filename).suffix.lower()
    vid_ext = Path(video.filename).suffix.lower()
    if ref_ext not in IMAGE_TYPES:
        return render_template("index.html", max_mb=MAX_UPLOAD_MB,
                               threshold=config.DEFAULT_THRESHOLD,
                               sample_fps=config.DEFAULT_SAMPLE_FPS,
                               error=f"{ref_ext or 'That file'} is not a supported image "
                                     f"({', '.join(sorted(IMAGE_TYPES))})."), 400
    if vid_ext not in VIDEO_TYPES:
        return render_template("index.html", max_mb=MAX_UPLOAD_MB,
                               threshold=config.DEFAULT_THRESHOLD,
                               sample_fps=config.DEFAULT_SAMPLE_FPS,
                               error=f"{vid_ext or 'That file'} is not a supported video "
                                     f"({', '.join(sorted(VIDEO_TYPES))})."), 400

    job_id = uuid.uuid4().hex[:12]
    folder = job_dir(job_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "snapshots").mkdir(exist_ok=True)

    ref_name = "reference" + ref_ext
    vid_name = "video" + vid_ext
    reference.save(folder / ref_name)
    video.save(folder / vid_name)

    try:
        threshold = min(0.95, max(0.1, float(request.form.get("threshold", config.DEFAULT_THRESHOLD))))
    except ValueError:
        threshold = config.DEFAULT_THRESHOLD
    try:
        sample_fps = min(10.0, max(0.25, float(request.form.get("sample_fps", config.DEFAULT_SAMPLE_FPS))))
    except ValueError:
        sample_fps = config.DEFAULT_SAMPLE_FPS

    job = {
        "id": job_id,
        "created": time.time(),
        "status": "queued",
        "progress": 0.0,
        "progress_text": "queued",
        "reference_file": ref_name,
        "video_file": vid_name,
        "reference_name": secure_filename(reference.filename),
        "video_name": secure_filename(video.filename),
        "threshold": threshold,
        "sample_fps": sample_fps,
        "results": None,
    }
    with _jobs_lock:
        _jobs[job_id] = job
        save_job(job)

    threading.Thread(target=run_job, args=(job_id,), daemon=True).start()
    return redirect(url_for("job_page", job_id=job_id))


@app.get("/jobs/<job_id>")
def job_page(job_id: str):
    job = load_job(job_id)
    if job is None:
        abort(404)
    return render_template("job.html", job=job)


@app.get("/api/jobs/<job_id>")
def job_api(job_id: str):
    job = load_job(job_id)
    if job is None:
        abort(404)
    return jsonify(job)


@app.get("/jobs/<job_id>/snapshots/<path:name>")
def snapshot(job_id: str, name: str):
    folder = job_dir(job_id) / "snapshots"
    if not (folder / name).is_file():
        abort(404)
    return send_from_directory(folder, name)


@app.get("/jobs/<job_id>/download/<name>")
def job_file(job_id: str, name: str):
    allowed = {"results.json", "results.csv", "report.html", "contact_sheet.jpg"}
    if name not in allowed:
        abort(404)
    folder = job_dir(job_id)
    if not (folder / name).is_file():
        abort(404)
    return send_from_directory(folder, name)


@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", max_mb=MAX_UPLOAD_MB,
                           threshold=config.DEFAULT_THRESHOLD,
                           sample_fps=config.DEFAULT_SAMPLE_FPS,
                           error=f"That upload is over the {MAX_UPLOAD_MB} MB limit. "
                                 "Use a shorter clip or raise AVS_MAX_UPLOAD_MB."), 413


if __name__ == "__main__":
    if missing_models():
        print("First run: downloading the face models (about 39 MB, once) ...")
        download_models()
    host = os.environ.get("AVS_HOST", "127.0.0.1")
    port = int(os.environ.get("AVS_PORT", "5000"))
    print(f"VisionForge AI Video Search -> http://{host}:{port}")
    app.run(host=host, port=port, debug=False, threaded=True)
