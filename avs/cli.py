"""Command line entry point: python -m avs.cli --reference me.jpg --video clip.mp4"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import config
from .engine import FaceEngine, ModelNotFound
from .models import download_models
from .report import contact_sheet, write_html
from .video import format_timestamp, search_video


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ai-video-search",
        description="Find the moments a person appears in a video.")
    parser.add_argument("--reference", help="photo of the person to find")
    parser.add_argument("--video", help="video file to search")
    parser.add_argument("--out", default="results", help="output folder (default: results)")
    parser.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD,
                        help=f"match strictness 0-1 (default {config.DEFAULT_THRESHOLD}; "
                             "lower = more matches, more false positives)")
    parser.add_argument("--fps", type=float, default=config.DEFAULT_SAMPLE_FPS,
                        help=f"frames per second to sample (default {config.DEFAULT_SAMPLE_FPS})")
    parser.add_argument("--gap", type=float, default=config.DEFAULT_GAP,
                        help="seconds between hits before they count as separate moments")
    parser.add_argument("--min-duration", type=float, default=config.DEFAULT_MIN_DURATION,
                        help="ignore moments shorter than this many seconds")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.add_argument("--download-models", action="store_true", help="fetch the ONNX models and exit")
    args = parser.parse_args(argv)

    if args.download_models:
        download_models()
        return 0

    if not args.reference or not args.video:
        parser.error("--reference and --video are required (or use --download-models)")

    out = Path(args.out)
    try:
        engine = FaceEngine()
    except ModelNotFound as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        reference = engine.reference_from_file(args.reference)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3

    print(f"Reference: {reference}", flush=True)
    print(f"Scanning {args.video} at {args.fps} fps ...", flush=True)

    def progress(fraction: float, message: str) -> None:
        bar = "#" * int(fraction * 30)
        print(f"\r  [{bar:<30}] {fraction * 100:5.1f}%  {message}", end="", flush=True)

    try:
        result = search_video(
            args.video, reference, engine=engine,
            threshold=args.threshold, sample_fps=args.fps,
            gap=args.gap, min_duration=args.min_duration,
            out_dir=out / "snapshots", progress=progress)
    except ValueError as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 4
    print()

    result.meta["snapshot_dir"] = str((out / "snapshots").resolve())
    result.write_json(out / "results.json")
    result.write_csv(out / "results.csv")
    if result.segments:
        contact_sheet(result, out / "contact_sheet.jpg")
    write_html(result, out / "report.html", out / "snapshots")

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        if not result.found:
            print(f"No match found in {format_timestamp(result.duration)} of video "
                  f"(threshold {args.threshold}).")
        else:
            print(f"Found {len(result.segments)} moment(s), "
                  f"{format_timestamp(result.matched_seconds)} on screen:")
            for seg in result.segments:
                print(f"  {format_timestamp(seg.start)} -> {format_timestamp(seg.end)}  "
                      f"(best {format_timestamp(seg.best_time)}, score {seg.best_score:.3f})")
        print(f"\nWrote {out}/results.json, results.csv, report.html"
              + (", contact_sheet.jpg" if result.segments else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
