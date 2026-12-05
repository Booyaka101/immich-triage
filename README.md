# Immich Triage

Local companion web UI and CLI for Immich that ranks burst-duplicate photos by subject sharpness and open eyes, flags blurry, underexposed, meme, screenshot, and document images on a local GPU, and lets you stage or archive losers without touching original files or Immich's database.

Built in response to [immich-app/immich Discussion #25050](https://github.com/immich-app/immich/discussions/25050).

## The problem it solves

Immich's built-in duplicate detector groups visually similar shots and defaults to picking the largest file or earliest EXIF entry. It does not check whether someone blinked, whether the subject is motion-blurred, or whether an entire burst is a set of WhatsApp forwards and phone screenshots. Cleaning those manually across thousands of timeline photos takes hours, and raw-file scripts risk desyncing Immich's database.

`immich-triage` talks strictly to Immich's REST API over `X-Api-Key`, downloads only lightweight `preview` thumbnails (`size=preview`) with bounded async concurrency, scores them locally on your GPU (or CPU), caches results in SQLite by `updatedAt`, and only ever executes safe reversible actions (`Triage: Review` album staging, `visibility="archive"`, or Trash with `force=false` behind explicit confirmation).

## Features

- **Photo-only incremental sync**: Queries `POST /api/search/metadata` with `type="IMAGE"` (supporting both v2 flat parameters and v3.2+ `filter`/`cursor` schemas) and `GET /api/duplicates`, skipping videos as well as `hidden`/`locked` assets. Unchanged assets (`updatedAt` + model key match) are cached in SQLite, while threshold or allowlist changes reclassify cached scores without re-downloading thumbnails.
- **Subject-aware sharpness**: Uses MediaPipe FaceLandmarker bounding boxes (with ONNX Runtime YuNet and OpenCV Haar fallbacks, plus an 8x8 foreground top-quartile tile fallback when no faces appear) so shallow-DOF portrait or macro bokeh is not penalized as blurry.
- **Blink detection**: Reads MediaPipe FaceLandmarker `eyeBlinkLeft` / `eyeBlinkRight` blendshapes and geometric Eye Aspect Ratio (EAR), or eye-patch gradient/cascade checks under the ONNX YuNet fallback, to push blinking frames below sharp open-eyed shots.
- **Exposure and junk triage**: Flags near-black pocket frames and blown-out shots via luminance percentiles, and combines `open-clip-torch` zero-shot classification with missing camera EXIF (`exifInfo.make == null`), screen aspect ratios, and `-WA` / `Screenshot` path heuristics to score memes, screenshots, receipts, and documents. Supports `--allow-camera` and `--ignore-album` allowlists for EXIF-stripped exports.
- **Burst Best-Shot Ranker**: Merges Immich duplicate groups with narrow-timestamp (`<= 10s`) CLIP similarity clusters, crowns `KEEP #1`, and exposes 1-click loser selection or `Keep All [X]` burst dismissal.
- **Threshold calibration**: `immich-triage calibrate` sweeps thresholds against your existing Immich favorites/keeps vs archived/trashed photos in SQLite and can persist them to `data_dir/config.json`.
- **Keyboard-driven FastAPI UI**: Review bursts and quarantined junk locally with `J`/`K` (next/prev), `1-9` (set winner), `S` (select losers), `X` (keep all in burst or toggle junk), `Q` (stage into `Triage: Review`), `A` (archive via `PUT /api/assets`), and `D` (trash via `DELETE /api/assets` with `force=false` after confirmation).

![Burst Ranker UI](https://raw.githubusercontent.com/Booyaka101/immich-triage/main/docs/burst_ranker.png)

![Junk Quarantine UI](https://raw.githubusercontent.com/Booyaka101/immich-triage/main/docs/junk_quarantine.png)

## Installation

Python 3.11 or 3.12 is required. On Windows with an NVIDIA GPU, install CUDA PyTorch first so pip does not overwrite it with a CPU wheel:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install immich-triage
```

Or install from source:

```bash
git clone https://github.com/Booyaka101/immich-triage.git
cd immich-triage
pip install -e .
```

## Quickstart

Set your Immich server URL and API key (needs `asset.read`, `asset.update`, `asset.view`, `duplicate.read`, `album.create`, `albumAsset.create`, and `asset.delete` if trashing):

```powershell
$env:IMMICH_URL = "http://localhost:2283"
$env:IMMICH_API_KEY = "your-immich-api-key"
```

Verify GPU, SQLite storage, face model, and Immich connectivity:

```bash
immich-triage doctor
```

Example output:

```text
immich-triage 1.0.0 | Python 3.11.9
GPU:        NVIDIA GeForce RTX 4090
SQLite DB:  OK (C:\Users\you\AppData\Local\ImmichTriage\triage.db)
Face Model: OK (Ready)
ONNX Fallb: OK (ort 1.28.0, CPU, model ready)
Immich API: OK | version=3.4.2 | user=owner@immich.local | duplicate_groups=1
```

Run a dry-run scan first (reads metadata and preview thumbnails, scores locally, writes zero changes to Immich):

```bash
immich-triage scan --dry-run
```

Example output on an 11-image + 1-video test library (including a 4-photo portrait burst, a 2-photo bokeh cat burst, WhatsApp memes, a mobile screenshot, a grocery receipt, a black pocket shot, and a video):

```text
Immich Triage Scan Complete [DRY RUN] | images=11 | newly_scored=11 | cached=0
Bursts: 2 group(s), 4 loser(s) | Junk flagged: 8 {'blurry': 3, 'meme': 2, 'screenshot': 1, 'receipt': 1, 'underexposed': 1}

Burst Rankings:
  Group burst:b0199ecbee75a9cc (timestamp_clip, 2 frames):
    [KEEP #1] IMG_2001_bokeh.jpg (score=71.7) - KEEP #1 best frame, Subject sharpness 444
    [#2     ] IMG_2002_blur.jpg (score=4.0) - Softer subject (-98% vs #1), Blurry frame
  Group dup:real-burst-portrait (immich_duplicate, 4 frames):
    [KEEP #1] DSC_8001_sharp.jpg (score=57.7) - KEEP #1 best frame, Eyes open (EAR 0.31), Subject sharpness 443, Immich favorite
    [#2     ] DSC_8002_blink.jpg (score=45.7) - Blink detected (EAR 0.02)
    [#3     ] DSC_8004_smear.jpg (score=-4.9) - Softer subject (-96% vs #1), Blurry frame
    [#4     ] DSC_8003_soft.jpg (score=-17.5) - Blink detected (EAR 0.11), Softer subject (-96% vs #1), Blurry frame

Flagged Junk / Low-Quality Photos:
  [MEME        ] IMG-20261201-WA0002.jpg (score=1.00) - OpenCLIP meme 0.86, WhatsApp filename/path (-WA), Missing camera EXIF
  [SCREENSHOT  ] Screenshot_20261201.png (score=1.00) - OpenCLIP screenshot 0.73, Screenshot filename/path, Screen aspect ratio, Missing camera EXIF
  [UNDEREXPOSED] IMG_9999_pocket.jpg (score=1.00) - Severely underexposed (100% near-black pixels)
  [MEME        ] IMG-20261201-WA0001.jpg (score=0.99) - OpenCLIP meme 0.69, WhatsApp filename/path (-WA), Missing camera EXIF
  [RECEIPT     ] receipt_grocery.jpg (score=0.94) - OpenCLIP receipt 0.94, Missing camera EXIF
  [BLURRY      ] IMG_2002_blur.jpg (score=0.90) - Low subject sharpness (8.0), CLIP quality 0.41
  [BLURRY      ] DSC_8003_soft.jpg (score=0.80) - Low subject sharpness (16.3), CLIP quality 0.38
  [BLURRY      ] DSC_8004_smear.jpg (score=0.78) - Low subject sharpness (19.7), CLIP quality 0.22
```

Stage losers and flagged junk into an Immich album named `Triage: Review` without hiding anything from the timeline:

```bash
immich-triage scan --stage-album
```

Or launch the keyboard-driven review UI:

```bash
immich-triage serve --open
```

Inspect cached database counts offline at any time:

```bash
immich-triage status
```

Tune thresholds from your existing Immich favorites/keeps vs archived/trashed photos (pass `--save` to persist to `data_dir/config.json`):

```bash
immich-triage calibrate --save
```

Undo the most recent live archive batch (restores those assets back to the Immich timeline):

```bash
immich-triage undo
```

## Configuration

All options work via CLI flags, environment variables, or `data_dir/config.json`:

- `IMMICH_URL` / `--url`: Base URL of your Immich server (e.g. `http://localhost:2283`).
- `IMMICH_API_KEY` / `--api-key`: Immich API key sent via `X-Api-Key`.
- `IMMICH_TRIAGE_DATA_DIR` / `--data-dir`: Local folder for `triage.db`, `config.json`, cached thumbnails, and face models (default `%LOCALAPPDATA%/ImmichTriage` on Windows, `~/.local/share/ImmichTriage` on Linux/macOS).
- `IMMICH_TRIAGE_CLIP_MODEL` / `IMMICH_TRIAGE_CLIP_PRETRAINED`: OpenCLIP model and checkpoint (default `ViT-B-32` / `laion2b_s34b_b79k`).
- `IMMICH_TRIAGE_DEVICE` / `--device`: `auto`, `cuda`, or `cpu`.
- `IMMICH_TRIAGE_OFFLINE` / `--offline`: Skip HuggingFace Hub and face-model downloads once weights are cached locally.
- `IMMICH_FACE_MODEL_PATH`: Custom path to `face_landmarker.task` (auto-downloaded on first scan if absent).
- `IMMICH_ONNX_FACE_MODEL`: Custom path to `face_detection_yunet_2026may.onnx` for the `onnxruntime` fallback.
- `IMMICH_TRIAGE_FACE_BACKEND` / `--face-backend`: `auto` (MediaPipe -> ONNX YuNet -> OpenCV Haar), `mediapipe`, `onnx`, or `haar`.
- `IMMICH_TRIAGE_ALLOW_CAMERAS` / `--allow-camera`: Comma-separated env or repeatable CLI flag for camera make/model patterns exempt from meme/screenshot/document flags.
- `IMMICH_TRIAGE_IGNORE_ALBUMS` / `--ignore-album`: Comma-separated env or repeatable CLI flag for Immich album names exempt from junk flagging.
- Threshold flags on `scan`: `--burst-window` (`10.0`), `--burst-clip-threshold` (`0.78`), `--meme-threshold` (`0.80`), `--junk-threshold` (`0.72`), `--blur-threshold` (`0.42`), `--batch-size` (`32`), `--concurrency` (`12`).

## Docker

```bash
docker build -t immich-triage .
docker run --rm -p 8765:8765 \
  -e IMMICH_URL=http://host.docker.internal:2283 \
  -e IMMICH_API_KEY=your-key \
  -v immich_triage_data:/data \
  immich-triage serve --host 0.0.0.0 --port 8765
```

## Limitations

- Scoring operates on Immich `preview` thumbnails rather than full RAW/original files, so subtle micro-focus differences at 100% sensor zoom may not appear if both frames look crisp at preview resolution.
- Zero-shot OpenCLIP thresholds are calibrated against mixed real photos and synthetic fixtures. Libraries heavy in downloaded camera photos without EXIF or text-heavy street scenes should run `immich-triage calibrate --save` or set `--allow-camera` / `--ignore-album`.
- MediaPipe `FaceLandmarker` downloads `face_landmarker.task` (~3.8 MB) on first scan if not already present. When unavailable, `immich-triage` falls back to ONNX Runtime YuNet (`face_detection_yunet_2026may.onnx`, ~230 KB, CUDA or CPU execution provider) with eye-patch openness estimation, and then to CPU OpenCV Haar face boxes if offline without cached models.
- Request and response DTOs were verified against a live Immich `v3.2.2` OpenAPI specification (`/api/spec.json`), while end-to-end execution ran against a local HTTP mock Immich server without touching a live personal Immich library.

## First distribution step

Publish `immich-triage` 1.0.0 to PyPI and share the `immich-triage scan --dry-run` workflow and screenshots in [immich-app/immich Discussion #25050](https://github.com/immich-app/immich/discussions/25050), where users are already asking for a safe blurry/dark/screenshot cleanup tool.
