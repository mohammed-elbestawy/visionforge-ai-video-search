#!/usr/bin/env bash
# Build a test video with a known answer: 20s of person A, 19s of person B,
# 20s of person A again. Requires ffmpeg and the source clips.
#   ./scripts/build_test_video.sh clipA.mp4 clipB.mp4 out.mp4
set -euo pipefail
A="$1"; B="$2"; OUT="${3:-test_video.mp4}"
TMP="$(mktemp -d)"
ffmpeg -y -v error -i "$A" -t 20 -vf scale=480:480,setsar=1 -r 25 -an "$TMP/a.mp4"
ffmpeg -y -v error -i "$B" -t 19 -vf scale=480:480,setsar=1 -r 25 -an "$TMP/b.mp4"
ffmpeg -y -v error -ss 60 -i "$A" -t 20 -vf scale=480:480,setsar=1 -r 25 -an "$TMP/c.mp4"
printf "file '%s/a.mp4'\nfile '%s/b.mp4'\nfile '%s/c.mp4'\n" "$TMP" "$TMP" "$TMP" > "$TMP/list.txt"
ffmpeg -y -v error -f concat -safe 0 -i "$TMP/list.txt" -c copy "$OUT"
rm -rf "$TMP"
echo "wrote $OUT (person A at 0-20s and 39-59s, person B at 20-39s)"
