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
- **Burst Best-Shot Ranker & Native Immich Stacks**: Merges Immich duplicate groups with narrow-timestamp (`<= 10s`) CLIP similarity clusters, crowns `KEEP #1`, supports 1-click loser selection or `Keep All [X]` dismissal, and non-destructively stacks bursts via `POST /api/stacks` (`--stack-bursts` or UI `Stack group (KEEP #1 on top)`) with `KEEP #1` promoted to `primaryAssetId` and rollback via `immich-triage undo --action stack`.
- **Live Photo & Existing-Stack Safety**: Parses `livePhotoVideoId` and `stack` metadata (`stack.id`, `stack.primaryAssetId`, `stackId`), preserves `type="IMAGE"` filtering, never feeds companion video IDs into `DELETE /api/assets`, surfaces companion warnings during mutations and in the Trash confirmation modal, and defaults to `--on-existing-stack skip` (or `--on-existing-stack merge` with child-orphan verification) so existing RAW+JPEG or multi-shot stacks are never split unexpectedly. Pass `--with-stacked` on `scan` when you also want Immich's hidden non-primary stack children returned by metadata search.
- **Threshold calibration**: `immich-triage calibrate` sweeps thresholds against your existing Immich favorites/keeps vs archived/trashed photos in SQLite and can persist them to `data_dir/config.json`.
- **Face-Snapping Synchronized Full-Res Loupe**: Open any burst in a full-viewport 50/50 darkroom comparison `<dialog>` with `Compare (C)`. The left pane pins `KEEP #1` while the right pane steps through candidates (`ArrowLeft`/`ArrowRight` or compact filmstrip), fetching on-demand full-resolution images (`GET /api/image/{id}?size=fullsize`) backed by a bounded 128 MB on-disk LRU cache (`data_dir/fullsize_cache`, with automatic cached preview fallback and `FULLSIZE`/`PREVIEW` badges). Auto-enabled `Face-Snap (F)` zooms each primary face to ~45% pane height using each frame's persisted `face_bbox` center while syncing relative user pan deltas across `Fit (0)`, `100%`, `200%`, `400%`, wheel zoom, and pointer drag, alongside a live sharpness/eyes/EXIF/file-size delta bar and instant `1` (promote), `A` (archive), and `D` (Trash confirm) hotkeys.
- **Keyboard-driven FastAPI UI**: Review bursts and quarantined junk locally with `J`/`K` (next/prev), `C` (Side-by-Side Compare Loupe), `1-9` (set winner), `S` (select losers), `X` (keep all in burst or toggle junk), `Q` (stage into `Triage: Review`), `A` (archive via `PATCH /api/assets` with `PUT` fallback), `D` (trash via `DELETE /api/assets` with `force=false` after confirmation), and `Stack group (KEEP #1 on top)` (`POST /api/actions` with `action="stack"`), plus one-click `Undo Stack` / `Undo Archive` (`POST /api/undo`), with `LIVE PHOTO`, `STACK PRIMARY`, and `STACKED` badges.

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

Set your Immich server URL and API key (needs `asset.read`, `asset.update`, `asset.view`, `duplicate.read`, `album.create`, `albumAsset.create`, `stack.read`, `stack.create`, `stack.delete`, and `asset.delete` if trashing):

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
immich-triage 1.2.1 | Python 3.11.9
GPU:        NVIDIA GeForce RTX 4090
SQLite DB:  OK (C:\Users\you\AppData\Local\ImmichTriage\triage.db)
Face Model: OK (Ready)
ONNX Fallb: OK (ort 1.28.0, CPU, model ready)
Immich API: OK | version=3.4.2 | user=owner@immich.local | duplicate_groups=2
```

Run a dry-run scan with burst stacking preview first (reads metadata and preview thumbnails, scores locally, writes zero changes to Immich):

```bash
immich-triage scan --stack-bursts --dry-run
```

Example output on a 14-image + 1-Live-Photo-video test library (including a 2-photo bokeh flower Live Photo burst, a 4-photo portrait burst, an existing RAW+JPEG stack overlapping a burst frame, WhatsApp memes, a mobile screenshot, a grocery receipt, and a black pocket shot):

```text
Immich Triage Scan Complete [DRY RUN] | images=14 | newly_scored=14 | cached=0
Bursts: 3 group(s), 5 loser(s) | Junk flagged: 9 {'blurry': 4, 'meme': 2, 'screenshot': 1, 'receipt': 1, 'underexposed': 1}
Stacks: 2 would be created (winner promoted), 1 skipped (existing stack (RAW+JPEG/external primary))
Note: 1 Live Photo asset(s) have companion motion videos (livePhotoVideoId); companion videos are preserved untouched and never passed to trash_assets.

Burst Rankings:
  Group burst:4ee34f4b2d3826ec (timestamp_clip, 2 frames):
    [KEEP #1] IMG_2001_bokeh.jpg [Live Photo] (score=69.7) - KEEP #1 best frame, Subject sharpness 416
    [#2     ] IMG_2002_blur.jpg (score=-0.3) - Softer subject (-100% vs #1), Blurry frame
  Group dup:raw-jpeg-overlap (immich_duplicate, 2 frames):
    [KEEP #1] DSC_9001.jpg [Stacked] (score=85.6) - KEEP #1 best frame, Eyes open (EAR 0.40), Subject sharpness 1737
    [#2     ] DSC_9002.jpg (score=15.8) - Softer subject (-100% vs #1), Blurry frame
  Group dup:real-burst-portrait (immich_duplicate, 4 frames):
    [KEEP #1] DSC_8001_sharp.jpg (score=90.6) - KEEP #1 best frame, Eyes open (EAR 0.40), Subject sharpness 1737, Immich favorite
    [#2     ] DSC_8002_blink.jpg (score=40.9) - Blink detected (EAR 0.02)
    [#3     ] DSC_8003_soft.jpg (score=15.9) - Softer subject (-100% vs #1), Blurry frame
    [#4     ] DSC_8004_smear.jpg (score=15.9) - Softer subject (-100% vs #1), Blurry frame

Flagged Junk / Low-Quality Photos:
  [MEME        ] IMG-20261201-WA0002.jpg (score=1.00) - OpenCLIP meme 0.86, WhatsApp filename/path (-WA), Missing camera EXIF
  [SCREENSHOT  ] Screenshot_20261201.png (score=1.00) - OpenCLIP screenshot 0.73, Screenshot filename/path, Screen aspect ratio, Missing camera EXIF
  [UNDEREXPOSED] IMG_9999_pocket.jpg (score=1.00) - Severely underexposed (100% near-black pixels)
  [MEME        ] IMG-20261201-WA0001.jpg (score=0.99) - OpenCLIP meme 0.69, WhatsApp filename/path (-WA), Missing camera EXIF
  [BLURRY      ] IMG_2002_blur.jpg (score=0.98) - Low subject sharpness (1.6), CLIP quality 0.26
  [RECEIPT     ] receipt_grocery.jpg (score=0.94) - OpenCLIP receipt 0.94, Missing camera EXIF
  [BLURRY      ] DSC_8004_smear.jpg (score=0.93) - Low subject sharpness (5.6), CLIP quality 0.12
  [BLURRY      ] DSC_9002.jpg (score=0.92) - Low subject sharpness (6.3), CLIP quality 0.11
  [BLURRY      ] DSC_8003_soft.jpg (score=0.92) - Low subject sharpness (6.7), CLIP quality 0.11
```

Create non-destructive Immich Stacks for clean bursts with `KEEP #1` promoted to `primaryAssetId` (pass `--on-existing-stack merge` only when you want overlapping existing stacks merged instead of skipped):

```bash
immich-triage scan --stack-bursts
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

Undo the most recent live archive or stack batch (or specify `--action stack`, `--action archive`, or `--action all`):

```bash
immich-triage undo
immich-triage undo --action stack
```

## Configuration

All options work via CLI flags, environment variables, or `data_dir/config.json`:

- `IMMICH_URL` / `--url`: Base URL of your Immich server (e.g. `http://localhost:2283`).
- `IMMICH_API_KEY` / `--api-key`: Immich API key sent via `X-Api-Key`.
- `IMMICH_TRIAGE_DATA_DIR` / `--data-dir`: Local folder for `triage.db`, `config.json`, cached thumbnails, on-demand `fullsize_cache`, and face models (default `%LOCALAPPDATA%/ImmichTriage` on Windows, `~/.local/share/ImmichTriage` on Linux/macOS).
- `IMMICH_TRIAGE_FULLSIZE_CACHE_MB`: Maximum size in MiB for the on-demand `fullsize_cache` LRU directory used by the Compare Loupe (default `128`).
- `IMMICH_TRIAGE_CLIP_MODEL` / `IMMICH_TRIAGE_CLIP_PRETRAINED`: OpenCLIP model and checkpoint (default `ViT-B-32` / `laion2b_s34b_b79k`).
- `IMMICH_TRIAGE_DEVICE` / `--device`: `auto`, `cuda`, or `cpu`.
- `IMMICH_TRIAGE_OFFLINE` / `--offline`: Skip HuggingFace Hub and face-model downloads once weights are cached locally.
- `IMMICH_FACE_MODEL_PATH`: Custom path to `face_landmarker.task` (auto-downloaded on first scan if absent).
- `IMMICH_ONNX_FACE_MODEL`: Custom path to `face_detection_yunet_2026may.onnx` for the `onnxruntime` fallback.
- `IMMICH_TRIAGE_FACE_BACKEND` / `--face-backend`: `auto` (MediaPipe -> ONNX YuNet -> OpenCV Haar), `mediapipe`, `onnx`, or `haar`.
- `IMMICH_TRIAGE_ALLOW_CAMERAS` / `--allow-camera`: Comma-separated env or repeatable CLI flag for camera make/model patterns exempt from meme/screenshot/document flags.
- `IMMICH_TRIAGE_IGNORE_ALBUMS` / `--ignore-album`: Comma-separated env or repeatable CLI flag for Immich album names exempt from junk flagging.
- Threshold and stacking flags on `scan`: `--burst-window` (`10.0`), `--burst-clip-threshold` (`0.78`), `--meme-threshold` (`0.80`), `--junk-threshold` (`0.72`), `--blur-threshold` (`0.42`), `--batch-size` (`32`), `--concurrency` (`12`), `--stack-bursts`, `--on-existing-stack` (`skip` or `merge`, mutually guarded against `--archive-losers`), `--with-stacked` (include non-primary stacked children in `POST /api/search/metadata`).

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

- Automated scoring operates on Immich `preview` thumbnails rather than full RAW/original files, so subtle micro-focus differences at 100% sensor zoom may not appear in initial ranking scores; press `C` in Burst Ranker to inspect frames side-by-side at full resolution (`size=fullsize`) with Face-Snap before deciding.
- Zero-shot OpenCLIP thresholds are calibrated against mixed real photos and synthetic fixtures. Libraries heavy in downloaded camera photos without EXIF or text-heavy street scenes should run `immich-triage calibrate --save` or set `--allow-camera` / `--ignore-album`.
- MediaPipe `FaceLandmarker` downloads `face_landmarker.task` (~3.8 MB) on first scan if not already present. When unavailable, `immich-triage` falls back to ONNX Runtime YuNet (`face_detection_yunet_2026may.onnx`, ~230 KB, CUDA or CPU execution provider) with eye-patch openness estimation, and then to CPU OpenCV Haar face boxes if offline without cached models.
- Request and response DTOs were verified against the Immich OpenAPI specification (`POST /api/stacks`, `GET /api/stacks/{id}`, `DELETE /api/stacks`, `DELETE /api/stacks/{id}`, `AssetResponseDto.livePhotoVideoId`, and `AssetStackResponseDto`), while end-to-end `1.1.0` execution ran against a local HTTP mock Immich server without modifying a live personal Immich library.
- Immich's `POST /api/stacks` requires at least 2 asset IDs, promotes `assetIds[0]` to `primaryAssetId`, automatically merges existing stacks only when their `primaryAssetId` is included, and removes non-primary child assets from prior stacks if moved individually. To prevent child orphaning, `--on-existing-stack skip` leaves overlapping stacks untouched and `--on-existing-stack merge` resolves full stack membership via `GET /api/stacks/{id}` before calling `POST /api/stacks`, skipping if members cannot be verified.
- Live Photo companion video IDs (`livePhotoVideoId`) are recorded for warnings and never passed to `DELETE /api/assets` (`trash_assets`) or stacked as standalone frames, so trashing or archiving a Live Photo still image in `immich-triage` leaves Immich's paired video component untouched unless managed inside Immich itself.

## Support

`immich-triage` is free and MIT-licensed. If it helps clean up your library, you can support maintenance on [GitHub Sponsors](https://github.com/sponsors/Booyaka101).

## First distribution step

Publish `immich-triage` 1.2.1 to PyPI and share the `immich-triage scan --stack-bursts --dry-run` and Side-by-Side Full-Res Loupe workflow in [immich-app/immich Discussion #25050](https://github.com/immich-app/immich/discussions/25050), where users are already asking for a safe blurry/dark/screenshot cleanup tool.
