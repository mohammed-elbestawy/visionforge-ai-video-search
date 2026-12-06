# Demo run

`test_video.mp4` is a 59 second clip assembled from two public speeches, with a
known answer:

| Time | Who is on screen |
| --- | --- |
| 0:00 – 0:20 | Barack Obama |
| 0:20 – 0:39 | Hillary Clinton |
| 0:39 – 0:59 | Barack Obama |

Search with `reference_photo.jpg` (Obama) and the correct result is **two**
moments, one in the first 20 seconds and one in the last 20, and **nothing**
from 0:20 to 0:39.

Reproduce it:

```bash
python -m avs.cli --reference demo/reference_photo.jpg --video demo/test_video.mp4 --out demo/run
```

Result on this machine:

```
Found 2 moment(s), 00:36.480 on screen:
  00:01.920 -> 00:20.160  (best 00:15.360, score 0.524)
  00:39.360 -> 00:57.600  (best 00:39.360, score 0.526)
```

The files here are that run: `results.json`, `results.csv`, `snapshots/`,
`contact_sheet.jpg`, `report.html`.

The other half of the test: searching the same video with a photo of someone who
is **not** in it must return nothing. That run returned `No match found`.

Sources (both clips are free-licence files from Wikimedia Commons, cropped to 480x480):

- Obama: <https://commons.wikimedia.org/wiki/File:Barack_Obama_gives_statement_on_2010_Chile_earthquake_2010-02-27.ogv>
- Clinton: <https://commons.wikimedia.org/wiki/File:Hillary_Clinton_2016_DNC_Speech.webm>
- Reference portrait: <https://commons.wikimedia.org/wiki/File:President_Barack_Obama.jpg>
