"""Turn a SearchResult into a contact sheet and a standalone HTML report."""
from __future__ import annotations

import base64
import html
from pathlib import Path

import cv2
import numpy as np

from .video import SearchResult, format_timestamp


def contact_sheet(result: SearchResult, out_path: str | Path,
                  columns: int = 3, tile: int = 360) -> Path:
    """Grid image of the best frame from every segment."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for seg in result.segments:
        if not seg.snapshot:
            continue
        img = cv2.imread(str(Path(result.meta.get("snapshot_dir", "")) / seg.snapshot))
        if img is None:
            continue
        frames.append(cv2.resize(img, (tile, int(tile * img.shape[0] / img.shape[1]))))
    if not frames:
        blank = np.full((tile, tile, 3), 30, np.uint8)
        cv2.putText(blank, "no matches", (40, tile // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (200, 200, 200), 2, cv2.LINE_AA)
        frames = [blank]

    columns = max(1, min(columns, len(frames)))
    rows = (len(frames) + columns - 1) // columns
    height = max(f.shape[0] for f in frames)
    sheet = np.full((rows * height, columns * tile, 3), 24, np.uint8)
    for i, frame in enumerate(frames):
        r, c = divmod(i, columns)
        sheet[r * height:r * height + frame.shape[0], c * tile:(c + 1) * tile] = frame
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out_path


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def write_html(result: SearchResult, out_path: str | Path, snapshot_dir: str | Path,
               video_name: str = "") -> Path:
    """A single self-contained HTML file with the results."""
    out_path = Path(out_path)
    snapshot_dir = Path(snapshot_dir)
    data = result.to_dict()
    video_name = video_name or Path(result.video).name

    rows = []
    for seg in result.segments:
        img = ""
        if seg.snapshot and (snapshot_dir / seg.snapshot).is_file():
            img = (f'<img src="data:image/jpeg;base64,'
                   f'{_b64(snapshot_dir / seg.snapshot)}" alt="match">')
        rows.append(f"""
        <div class="card">
          <div class="thumb">{img or '<div class="empty">no frame</div>'}</div>
          <div class="body">
            <div class="stamp">{format_timestamp(seg.start)} &rarr; {format_timestamp(seg.end)}</div>
            <div class="meta">best {format_timestamp(seg.best_time)} &middot;
              score {seg.best_score:.3f} &middot; {seg.duration:.1f}s &middot;
              {seg.frames} sampled frames</div>
          </div>
        </div>""")

    timeline = "".join(
        f'<span class="seg" style="left:{100 * s.start / max(result.duration, .001):.3f}%;'
        f'width:{max(0.4, 100 * s.duration / max(result.duration, .001)):.3f}%"'
        f' title="{format_timestamp(s.start)} - {format_timestamp(s.end)}"></span>'
        for s in result.segments)

    body = "".join(rows) if rows else '<p class="none">No match found above the threshold.</p>'
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>AI Video Search - {html.escape(video_name)}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin:0; padding:32px; background:#0d1117; color:#e6edf3;
         font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif; }}
  h1 {{ font-size:20px; margin:0 0 4px; }}
  .sub {{ color:#8b949e; margin-bottom:24px; }}
  .stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr));
            gap:14px; margin:18px 0 26px; }}
  .stat {{ background:#161b22; border:1px solid #30363d; border-radius:10px;
           padding:12px 16px; }}
  .stat b {{ display:block; font-size:20px; }}
  .stat span {{ color:#8b949e; font-size:12px; text-transform:uppercase; letter-spacing:.06em; }}
  .bar {{ position:relative; height:26px; background:#161b22; border:1px solid #30363d;
          border-radius:8px; margin:8px 0 30px; overflow:hidden; }}
  .seg {{ position:absolute; top:0; bottom:0; background:#2ea043; }}
  .card {{ display:flex; gap:16px; background:#161b22; border:1px solid #30363d;
           border-radius:12px; padding:12px; margin-bottom:14px; }}
  .thumb img {{ width:320px; border-radius:8px; display:block; }}
  .stamp {{ font-size:18px; font-weight:600; font-variant-numeric:tabular-nums; }}
  .meta {{ color:#8b949e; margin-top:6px; }}
  .none {{ color:#8b949e; }}
</style></head><body>
<h1>{'Found the person' if result.found else 'No match'}</h1>
<div class="sub">{html.escape(video_name)} &middot; reference {html.escape(Path(result.reference).name)}</div>
<div class="bar">{timeline}</div>
<div class="stats">
  <div class="stat"><b>{len(result.segments)}</b><span>moments</span></div>
  <div class="stat"><b>{format_timestamp(result.matched_seconds)}</b><span>screen time</span></div>
  <div class="stat"><b>{format_timestamp(result.duration)}</b><span>video length</span></div>
  <div class="stat"><b>{result.frames_scanned}</b><span>frames scanned</span></div>
  <div class="stat"><b>{result.faces_seen}</b><span>faces seen</span></div>
  <div class="stat"><b>{result.elapsed:.1f}s</b><span>search time</span></div>
</div>
{body}
</body></html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path
