# AI Video Search — VisionForge

Find the moments a person appears in a video, without watching it.
Give the system a reference photo and a video; it returns the timestamps where
that person shows up, with a snapshot of each moment.

> An intelligent system for finding a specific person inside a video clip: you upload a
> reference photo and a video, and the system returns the timestamps where that person
> appears, with a snapshot of each moment.

---

## What it does

1. **Reference photo** → face detector finds the face, the recogniser turns it into a 128-number fingerprint.
2. **Video** → sampled at N frames per second, every face in every sampled frame gets a fingerprint.
3. **Comparison** → cosine similarity between the reference fingerprint and each face. Frames above the threshold are hits.
4. **Moments** → hits closer than a few seconds are joined into one moment, and each moment gets a start/end timestamp and the best frame.

Output: `results.json`, `results.csv`, annotated snapshots, a contact sheet, and a standalone HTML report.

## Core technologies

| Piece | What is used |
| --- | --- |
| Language | Python 3.9+ |
| Video decoding / image work | OpenCV |
| Face detection | **YuNet** (`face_detection_yunet_2023mar.onnx`, OpenCV Zoo) |
| Face embedding | **SFace** (`face_recognition_sface_2021dec.onnx`, OpenCV Zoo) |
| Matching | cosine similarity, threshold 0.363 (OpenCV's recommended value for SFace) |
| Web interface | Flask |

No cloud service, no API key, no GPU. Everything runs on the machine.

## Install

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt
```

The first run downloads the two face models (about 39 MB) into `models/` and keeps
them there. If your machine has no internet at that moment, run
`python models/fetch_models.py` later and it will pick up where it stopped.

## Use it from the web interface

```bash
python app.py
```

Open <http://127.0.0.1:5000>, upload the photo and the video, press **Search the video**.
While it runs you get a progress bar; when it finishes you get the timeline, the
moments with their timestamps, and download links for JSON / CSV / HTML.

`app.py` listens on `127.0.0.1` only. To use it from another device on your network
(phone, another laptop) set `AVS_HOST=0.0.0.0` before starting it — and remember
there is no login, so only do that on a network you trust.

## Use it from the command line

```bash
python -m avs.cli --reference photo.jpg --video lecture.mp4 --out results
```

```
Reference: reference face 631x890 at (1002,244) from photo.jpg
Scanning lecture.mp4 at 2.0 fps ...
Found 2 moment(s), 00:36.480 on screen:
  00:01.920 -> 00:20.160  (best 00:15.360, score 0.524)
  00:39.360 -> 00:57.600  (best 00:39.360, score 0.526)

Wrote results/results.json, results.csv, report.html, contact_sheet.jpg
```

Add `--json` to print the whole result as JSON instead (handy for scripts).

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--threshold` | `0.363` | How alike two faces must be. Lower = more matches, more false positives. |
| `--fps` | `2.0` | Sampled frames per second. 2 is enough for talking-head video; raise it for fast cuts. |
| `--gap` | `2.5` | Seconds between two hits before they count as separate moments. |
| `--min-duration` | `0.5` | Ignore moments shorter than this. |
| `--out` | `results` | Where the JSON, CSV, snapshots and report go. |

In the web form the same two settings you may want to touch (strictness, frames per second) are under **Settings**.

## Output files

| File | Contents |
| --- | --- |
| `results.json` | everything: every moment, every hit, the settings used, timing |
| `results.csv` | one row per moment: start, end, best timestamp, score |
| `snapshots/match_*.jpg` | the best frame of each moment, with the face boxed |
| `contact_sheet.jpg` | all moments in one grid image |
| `report.html` | one self-contained page with the results and the images inside |

`results.json` shape:

```json
{
  "found": true,
  "duration": 59.0,
  "segment_count": 2,
  "matched_seconds": 36.48,
  "segments": [
    {"start": 1.92, "end": 20.16, "best_time": 15.36, "best_score": 0.524,
     "start_text": "00:01.920", "end_text": "00:20.160", "snapshot": "match_001_...jpg"}
  ]
}
```

## How the matching is made stable

Raw per-frame scores are noisy: a face that turns for a quarter of a second can
drop below the threshold and split one appearance into two. So the score series
is smoothed with a 3-sample median before thresholding, and neighbouring hits are
joined across gaps of up to 2.5 seconds. That is what turns a stream of frames into
a small list of moments.

## Accuracy and limits

- Works best when the face is at least ~40 px wide. Very small faces in wide shots score noisily.
- Profile views, heavy blur, and strong backlight reduce the score.
- The threshold is a single number for the whole run: if a video has both close-ups and wide shots, expect some misses on the wide shots.
- Two people who look very similar can be confused. For high-stakes use, review the snapshots.
- A match means "this frame scores above the threshold", not "identity proven". The snapshots are there so a human can confirm.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover timestamp formatting, score smoothing and segment building — they need no video and run in milliseconds.

## Project structure

```
ai-video-search/
├── app.py                  web app (Flask)
├── avs/
│   ├── config.py           defaults, model file names
│   ├── engine.py           YuNet detection + SFace embeddings
│   ├── video.py            sampling, scoring, segments, JSON/CSV output
│   ├── report.py           contact sheet + standalone HTML report
│   └── cli.py              command line entry point
├── models/                 the two ONNX models (+ fetch_models.py)
├── templates/, static/     web interface
├── tests/                  unit tests
└── scripts/                helper scripts
```

## Credits

- YuNet and SFace models come from [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (Apache 2.0).
- Built with OpenCV and Flask.

Team VisionForge.
