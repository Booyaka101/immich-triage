<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/banner-light.svg">
  <img alt="immich-triage: Rank Immich bursts by sharpness and open eyes, and triage blurry, dark, and meme photos locally." src=".github/assets/banner-dark.svg" width="100%">
</picture>

<p align="center">
  <a href="#quick-start"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-1-dark.svg"><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-1-light.svg"><img alt="Quickstart" src=".github/assets/btn-1-dark.svg" height="34"></picture></a>
  &nbsp;&nbsp;
  <a href="https://github.com/Booyaka101/immich-triage/releases/latest"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-2-dark.svg"><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-2-light.svg"><img alt="Release v1.6.1" src=".github/assets/btn-2-dark.svg" height="34"></picture></a>
  &nbsp;&nbsp;
  <a href="https://pypi.org/project/immich-triage/"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-3-dark.svg"><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-3-light.svg"><img alt="PyPI Package" src=".github/assets/btn-3-dark.svg" height="34"></picture></a>
</p>

<p align="center">
  <a href="https://github.com/Booyaka101/immich-triage/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/Booyaka101/immich-triage/ci.yml?branch=main&label=CI&style=flat-square&labelColor=181816&color=1f6f4a"></a>
  <a href="https://pypi.org/project/immich-triage/"><img alt="PyPI" src="https://img.shields.io/pypi/v/immich-triage?label=PyPI&style=flat-square&labelColor=181816&color=c24d2c"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11_%7C_3.12-5c5a54?style=flat-square&labelColor=181816&color=5c5a54">
  <img alt="Immich API" src="https://img.shields.io/badge/Immich_API-v2_%7C_v3_%7C_v4.0%2B-5c5a54?style=flat-square&labelColor=181816&color=5c5a54">
  <a href="LICENSE"><img alt="License: AGPL-3.0" src="https://img.shields.io/badge/license-AGPL--3.0-5c5a54?style=flat-square&labelColor=181816"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a>&nbsp;&middot;&nbsp;<a href="#pipeline">Pipeline</a>&nbsp;&middot;&nbsp;<a href="#shortcuts">Shortcuts</a>&nbsp;&middot;&nbsp;<a href="#telemetry">Telemetry</a>&nbsp;&middot;&nbsp;<a href="#reference">Reference</a>
</p>

Local companion web UI and CLI for Immich that ranks burst-duplicate photos by subject sharpness and open eyes, flags blurry, underexposed, meme, screenshot, and document images on a local GPU (or CPU), and lets you stage, stack, or archive losers without touching original files or Immich's database. Built in response to [immich-app/immich Discussion #25050](https://github.com/immich-app/immich/discussions/25050).

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/burst_ranker.png" alt="Burst Ranker UI" width="100%"><br>
      <sub><b>Burst Ranker</b>: rank duplicates, inspect winners, and stack with <code>KEEP #1</code> on top</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/junk_quarantine.png" alt="Junk Quarantine UI" width="100%"><br>
      <sub><b>Junk Quarantine</b>: review blurry, underexposed, meme, screenshot, and receipt flags</sub>
    </td>
  </tr>
</table>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/demo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/demo-light.svg">
  <img alt="immich-triage terminal replay" src=".github/assets/demo-dark.svg" width="100%">
</picture>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-dark.svg" width="100%">
</picture>

## Quick Start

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

Set your Immich server URL and API key (needs `asset.read`, `asset.update`, `asset.view`, `duplicate.read`, `album.read`, `album.create`, `albumAsset.create`, `stack.read`, `stack.create`, `stack.delete`, plus optional `tag.read` / `tag.asset` for tag preservation and `asset.delete` if trashing):

```powershell
$env:IMMICH_URL = "http://localhost:2283"
$env:IMMICH_API_KEY = "your-immich-api-key"
```

Verify GPU, SQLite storage, face models, and Immich connectivity, then run a dry-run scan before writing anything to Immich:

```bash
immich-triage doctor
immich-triage scan --stack-bursts --dry-run
```

Apply safe, reversible actions or launch the keyboard-driven review UI:

```bash
# Create non-destructive Immich Stacks with KEEP #1 promoted to primaryAssetId
immich-triage scan --stack-bursts

# Stage losers and flagged junk into the "Triage: Review" album
immich-triage scan --stage-album

# Launch the FastAPI review UI and open it in your browser
immich-triage serve --open

# Check cached DB counts offline, calibrate thresholds, or undo the last live batch
immich-triage status
immich-triage calibrate --save
immich-triage undo --action stack
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-dark.svg" width="100%">
</picture>

## Pipeline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/pipeline-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/pipeline-light.svg">
  <img alt="immich-triage architecture pipeline" src=".github/assets/pipeline-dark.svg" width="100%">
</picture>

- **REST-only incremental sync (Immich v4.0+ native)**: Calls `POST /api/search/metadata` with structured v4 `filter` + keyset `cursor`/`nextCursor` first (falling back to legacy v2/v3 flat `page`/`nextPage` only on a page-1 HTTP 400), always sending explicit `trashedAt: {eq: null}` and visibility guards (`timeline` by default, `ne: locked` with `--include-archived`), plus `GET /api/duplicates`, while caching scores in SQLite by `updatedAt`. Refuses HTTP redirects (`follow_redirects=False`) so `x-api-key` is never forwarded across origins, and falls back from bulk `PATCH /assets` to legacy `PUT /assets` only on HTTP `405` or `404` `"Cannot PATCH"`.
- **Automatic winner metadata preservation & pre-cull preview**: When archiving or trashing burst/duplicate losers (`--preserve-metadata`, enabled by default in CLI, FastAPI `/api/actions`, and the Burst Ranker UI), transfers `isFavorite`, non-quarantine album memberships, tags (degrading gracefully if optional tag scopes are absent), missing description, highest positive Immich v4 star rating (`1..5`), and missing GPS coordinates (`latitude`/`longitude`) onto `KEEP #1` before culling losers. Burst Ranker surfaces live pre-cull transfer badges per loser card, and the `History` drawer lists recent `triage_actions` batches with metadata-merge audit details and selective per-batch rollback.
- **Subject-aware sharpness & blink QA**: Ranks faces using MediaPipe `FaceLandmarker` (with ONNX Runtime YuNet and OpenCV Haar fallbacks plus an 8x8 foreground top-quartile tile fallback when no faces appear), aligned on a 5-point `FaceLandmarkQA` contract with worst-person eyes-open burst ranking so one blinked subject cannot outrank an open-eyed frame.
- **Tier-2 full-res tiebreaker & exposure/junk triage**: Fetches `size=fullsize` only for the top 2 frames of close-tie bursts (`score_gap < 8.0`, configurable via `--tier2-score-gap`) for Tenengrad/PSF ROI tiebreaking, and combines `open-clip-torch` zero-shot scores with luminance percentiles, missing camera EXIF (`exifInfo.make == null`), screen aspect ratios, and `-WA` / `Screenshot` heuristics.
- **Safe bursts, Live Photos & opt-in composites**: Merges Immich duplicates with narrow-timestamp (`<= 10s`) CLIP clusters, preserves `livePhotoVideoId` companion videos untouched, defaults to `--on-existing-stack skip`, supports `immich-triage undo --action stack|archive|all`, and offers an opt-in local Poisson-blended best-eyes composite (`--best-eyes-composite`, saved to `data_dir/composites/`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-dark.svg" width="100%">
</picture>

## Shortcuts

The local FastAPI web UI (`immich-triage serve --open`) is built for rapid keyboard triage across both the queue views and the full-viewport 50/50 Side-by-Side Compare Loupe.

| Key | Context | Action |
| :--- | :--- | :--- |
| <kbd>J</kbd> / <kbd>K</kbd> | Queue / Burst Ranker | Next / previous burst or photo card |
| <kbd>C</kbd> | Burst Ranker / Loupe | Open or close the Side-by-Side Compare Loupe |
| <kbd>1</kbd>-<kbd>9</kbd> | Burst Ranker | Promote frame as `KEEP #1` winner |
| <kbd>S</kbd> | Burst Ranker | Select losers in the active burst |
| <kbd>X</kbd> | Burst Ranker / Junk | Keep all frames in burst or toggle junk disposition |
| <kbd>Q</kbd> | Queue / Burst Ranker | Stage selected items into `Triage: Review` album |
| <kbd>A</kbd> | Queue / Loupe | Archive via `PATCH /api/assets` (`PUT` fallback on `405`/`Cannot PATCH`) |
| <kbd>D</kbd> | Queue / Loupe | Trash via `DELETE /api/assets` (`force=false` after confirmation) |
| <kbd>ArrowLeft</kbd> / <kbd>ArrowRight</kbd> | Compare Loupe | Step through candidate frames against pinned `KEEP #1` |
| <kbd>F</kbd> | Compare Loupe | Toggle auto-enabled Face-Snap (~45% pane height zoom) |
| <kbd>0</kbd> | Compare Loupe | Reset zoom to Fit (also supports `100%`, `200%`, `400%`, wheel, drag) |
| <kbd>1</kbd> | Compare Loupe | Promote the right-pane candidate to `KEEP #1` |
| <kbd>Esc</kbd> | Compare Loupe | Close Loupe and preserve scroll position |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-dark.svg" width="100%">
</picture>

## Telemetry

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/metrics-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/metrics-light.svg">
  <img alt="immich-triage measured telemetry" src=".github/assets/metrics-dark.svg" width="100%">
</picture>

Measured from the 14-image + 1-Live-Photo-video test library dry run below: a 2-photo bokeh flower Live Photo burst, a 4-photo portrait burst, an existing RAW+JPEG stack overlapping a burst frame, WhatsApp memes, a mobile screenshot, a grocery receipt, and a black pocket shot.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-dark.svg" width="100%">
</picture>

## Reference

<details>
<summary><strong>Full doctor and 14-image dry-run scan outputs</strong></summary>

Example `immich-triage doctor` output (captured on 1.4.0):

```text
immich-triage 1.4.0 | Python 3.11.9
GPU:        NVIDIA GeForce RTX 4090
SQLite DB:  OK (C:\Users\you\AppData\Local\ImmichTriage\triage.db)
Face Model: OK (Ready)
ONNX Fallb: OK (ort 1.28.0, CPU, model ready)
Immich API: OK | version=4.0.1 | schema=v4_filter | user=owner@immich.local | duplicate_groups=2
Features:   duplicateDetection=on, facialRecognition=on, search=on, sidecar=on, trash=on, ocr=on
```

Example `immich-triage scan --stack-bursts --dry-run` output on the 14-image + 1-Live-Photo-video test library:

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

</details>

<details>
<summary><strong>Configuration, CLI flags, and environment variables</strong></summary>

All options work via CLI flags, environment variables, or `data_dir/config.json`:

- `IMMICH_URL` / `--url`: Base URL of your Immich server (e.g. `http://localhost:2283`).
- `IMMICH_API_KEY` / `--api-key`: Immich API key sent via `X-Api-Key`.
- `IMMICH_TRIAGE_DATA_DIR` / `--data-dir`: Local folder for `triage.db`, `config.json`, cached thumbnails, on-demand `fullsize_cache`, `composites`, and face models (default `%LOCALAPPDATA%/ImmichTriage` on Windows, `~/.local/share/ImmichTriage` on Linux/macOS).
- `IMMICH_TRIAGE_FULLSIZE_CACHE_MB`: Maximum size in MiB for the on-demand `fullsize_cache` LRU directory used by the Compare Loupe (default `128`).
- `IMMICH_TRIAGE_CLIP_MODEL` / `IMMICH_TRIAGE_CLIP_PRETRAINED`: OpenCLIP model and checkpoint (default `ViT-B-32` / `laion2b_s34b_b79k`).
- `IMMICH_TRIAGE_DEVICE` / `--device`: `auto`, `cuda`, or `cpu`.
- `IMMICH_TRIAGE_OFFLINE` / `--offline`: Skip HuggingFace Hub and face-model downloads once weights are cached locally.
- `IMMICH_FACE_MODEL_PATH`: Custom path to `face_landmarker.task` (auto-downloaded on first scan if absent).
- `IMMICH_ONNX_FACE_MODEL`: Custom path to `face_detection_yunet_2026may.onnx` for the `onnxruntime` fallback.
- `IMMICH_TRIAGE_FACE_BACKEND` / `--face-backend`: `auto` (MediaPipe -> ONNX YuNet -> OpenCV Haar), `mediapipe`, `onnx`, or `haar`.
- `IMMICH_TRIAGE_ALLOW_CAMERAS` / `--allow-camera`: Comma-separated env or repeatable CLI flag for camera make/model patterns exempt from meme/screenshot/document flags.
- `IMMICH_TRIAGE_IGNORE_ALBUMS` / `--ignore-album`: Comma-separated env or repeatable CLI flag for Immich album names exempt from junk flagging.
- `IMMICH_TRIAGE_MEME_THRESHOLD` / `--meme-threshold` (`0.80`), `IMMICH_TRIAGE_JUNK_THRESHOLD` / `--junk-threshold` (`0.72`), `IMMICH_TRIAGE_BLUR_THRESHOLD` / `--blur-threshold` (`0.42`): Classification thresholds (also tunable with `immich-triage calibrate --save`).
- `IMMICH_TRIAGE_TIER2_SCORE_GAP` / `--tier2-score-gap` (`8.0`): Invoke the Tier-2 full-res ROI focus tiebreaker only when a burst's top-2 score gap is strictly below this threshold.
- `IMMICH_TRIAGE_BEST_EYES_COMPOSITE` / `--best-eyes-composite`: Opt-in local Poisson-blended best-eyes composite when a burst winner has a blink fixable from another frame (disabled by default).
- `IMMICH_TRIAGE_PRESERVE_METADATA` / `--preserve-metadata` / `--no-preserve-metadata`: Automatically copy `isFavorite`, non-quarantine album memberships, tags, missing description, highest positive rating (`1..5`), and missing GPS coordinates from culled burst losers onto `KEEP #1` before archiving or trashing (enabled by default).
- `IMMICH_TRIAGE_RAW_JPEG_PREFERENCE` / `--prefer-raw` / `--prefer-jpeg`: In mixed RAW+JPEG bursts, promote the best RAW or JPEG/HEIC frame to `KEEP #1` (mutually exclusive; default `auto`).
- `IMMICH_TRIAGE_PAIR_RAW_JPEG` / `--pair-raw-jpeg`: Pair standalone RAW+JPEG files sharing the same filename stem (for example `DSC_0001.DNG` and `DSC_0001.jpg`) into `raw_jpeg_pair` burst groups.
- Additional `scan` flags: `--burst-window` (`10.0`), `--burst-clip-threshold` (`0.78`), `--batch-size` (`32`), `--concurrency` (`12`), `--stack-bursts`, `--on-existing-stack` (`skip` or `merge`, mutually guarded against `--archive-losers`), `--with-stacked` (include non-primary stacked children in `POST /api/search/metadata`), `--include-archived`, `--limit`, `--rescan`, `--album-name`, `--json`.

</details>

<details>
<summary><strong>Docker usage</strong></summary>

```bash
docker build -t immich-triage .
docker run --rm -p 8765:8765 \
  -e IMMICH_URL=http://host.docker.internal:2283 \
  -e IMMICH_API_KEY=your-key \
  -v immich_triage_data:/data \
  immich-triage serve --host 0.0.0.0 --port 8765
```

</details>

<details>
<summary><strong>Detailed features, Immich API safety, and limitations</strong></summary>

**The problem it solves**

Immich's built-in duplicate detector groups visually similar shots and defaults to picking the largest file or earliest EXIF entry. It does not check whether someone blinked, whether the subject is motion-blurred, or whether an entire burst is a set of WhatsApp forwards and phone screenshots. Cleaning those manually across thousands of timeline photos takes hours, and raw-file scripts risk desyncing Immich's database.

`immich-triage` talks strictly to Immich's REST API over `X-Api-Key`, downloads only lightweight `preview` thumbnails (`size=preview`) with bounded async concurrency, scores them locally on your GPU (or CPU), caches results in SQLite by `updatedAt`, and only ever executes safe reversible actions (`Triage: Review` album staging, `visibility="archive"`, or Trash with `force=false` behind explicit confirmation).

**Full feature list**

- **Photo-only incremental sync (Immich v4.0+ native)**: Queries `POST /api/search/metadata` using structured v4 `filter` + keyset `cursor`/`nextCursor` first (falling back to legacy flat `page`/`nextPage` only on a page-1 HTTP 400) with explicit `trashedAt: {eq: null}` and visibility guards (`timeline` or `ne: locked` when `--include-archived`), plus `GET /api/duplicates`. Distinguishes HTTP 401 (invalid/revoked key) from HTTP 403 (missing scopes) and surfaces server version, search schema mode, and `GET /api/server/features` flags in `immich-triage doctor`. Unchanged assets (`updatedAt` + model key match) are cached in SQLite, while threshold or allowlist changes reclassify cached scores without re-downloading thumbnails.
- **Winner metadata preservation on cull**: Before archiving or trashing burst/duplicate losers (`--preserve-metadata`, default on), inspects live metadata via `GET /api/assets/{id}` and `GET /api/albums?assetId={id}`, then non-destructively promotes `isFavorite`, adds the winner to loser albums (never copying the triage quarantine album), attaches missing loser tags via `PUT /api/tags/{id}/assets` (degrading gracefully on 403/404 when tag scopes or endpoints are absent), copies the highest-ranked loser's description only when the winner's description is empty/whitespace, promotes the highest positive Immich v4 star rating (`1..5`, never `-1` or `0`) when the winner is unrated or lower-rated, and copies GPS coordinates (`latitude`/`longitude`) when the winner lacks GPS. Runs merges strictly before archiving/trashing, is idempotent on re-runs, computes the exact `metadata_merge_plan` without writes in `--dry-run`, surfaces live pre-cull transfer previews in Burst Ranker (`GET /api/bursts/{group_id}/merge-preview`), and persists transferred fields in `triage_actions.details_json` (inspectable with selective rollback in the `History` drawer via `GET /api/history`).
- **Optional RAW+JPEG pairing and primary preference**: Pass `--pair-raw-jpeg` to pair standalone RAW+JPEG shots sharing a filename stem (`DSC_0001.DNG` + `DSC_0001.jpg`), and `--prefer-raw` or `--prefer-jpeg` to promote RAW or JPEG as `KEEP #1` in mixed groups.
- **Subject-aware sharpness**: Uses MediaPipe FaceLandmarker bounding boxes (with ONNX Runtime YuNet and OpenCV Haar fallbacks, plus an 8x8 foreground top-quartile tile fallback when no faces appear) so shallow-DOF portrait or macro bokeh is not penalized as blurry.
- **Blink detection & worst-person ranking**: Reads MediaPipe FaceLandmarker `eyeBlinkLeft` / `eyeBlinkRight` blendshapes and geometric Eye Aspect Ratio (EAR), or eye-patch gradient/cascade checks under the ONNX YuNet fallback, aligned on sorted per-person `FaceLandmarkQA` (`asset_scores.face_qa_json`). Multi-person bursts rank by worst-person eyes-open and blink status and penalize missing faces.
- **Tier-2 full-res ROI focus tiebreaker**: Strictly gated by `score_gap < 8.0` (`--tier2-score-gap`) so `size=fullsize` images are fetched only for the top 2 frames of close-tie bursts (never non-bursts, clear winners, or ranks #3+). Computes Tenengrad gradient energy and contrast-invariant Gaussian re-blur PSF sharpness on eye/face/salient ROIs and stores diagnostics in `burst_groups.tiebreaker_json`.
- **Opt-in Poisson best-eyes composite**: Disabled by default (`--best-eyes-composite`). Aligns open donor eyes onto the best base frame via a bounded 2D similarity transform and blends each eye locally with `cv2.seamlessClone` (pure-NumPy red-black SOR Poisson fallback), saving outputs under `data_dir/composites/`.
- **Exposure and junk triage**: Flags near-black pocket frames and blown-out shots via luminance percentiles, and combines `open-clip-torch` zero-shot classification with missing camera EXIF (`exifInfo.make == null`), screen aspect ratios, and `-WA` / `Screenshot` path heuristics to score memes, screenshots, receipts, and documents. Supports `--allow-camera` and `--ignore-album` allowlists for EXIF-stripped exports.
- **Burst Best-Shot Ranker & Native Immich Stacks**: Merges Immich duplicate groups with narrow-timestamp (`<= 10s`) CLIP similarity clusters, crowns `KEEP #1`, supports 1-click loser selection or `Keep All [X]` dismissal, and non-destructively stacks bursts via `POST /api/stacks` (`--stack-bursts` or UI `Stack group (KEEP #1 on top)`) with `KEEP #1` promoted to `primaryAssetId` and rollback via `immich-triage undo --action stack`.
- **Live Photo & Existing-Stack Safety**: Parses `livePhotoVideoId` and `stack` metadata (`stack.id`, `stack.primaryAssetId`, `stackId`), preserves `type="IMAGE"` filtering, never feeds companion video IDs into `DELETE /api/assets`, surfaces companion warnings during mutations and in the Trash confirmation modal, and defaults to `--on-existing-stack skip` (or `--on-existing-stack merge` with child-orphan verification). Pass `--with-stacked` on `scan` to also return hidden non-primary stack children from metadata search.
- **Threshold calibration**: `immich-triage calibrate` sweeps thresholds against your existing Immich favorites/keeps vs archived/trashed photos in SQLite and can persist them to `data_dir/config.json`.
- **Face-Snapping Synchronized Full-Res Loupe**: Open any burst in a full-viewport 50/50 darkroom comparison `<dialog>` with `Compare (C)`. The left pane pins `KEEP #1` while the right pane steps through candidates (`ArrowLeft`/`ArrowRight` or compact filmstrip), fetching on-demand full-resolution images (`GET /api/image/{id}?size=fullsize`) backed by a bounded 128 MB on-disk LRU cache (`data_dir/fullsize_cache`, with automatic cached preview fallback and `FULLSIZE`/`PREVIEW` badges). Auto-enabled `Face-Snap (F)` zooms each primary face to ~45% pane height using each frame's persisted `face_bbox` center while syncing relative user pan deltas across `Fit (0)`, `100%`, `200%`, `400%`, wheel zoom, and pointer drag, alongside a live sharpness/eyes/EXIF/file-size delta bar.
- **Keyboard-driven FastAPI UI**: Review bursts and quarantined junk locally with `LIVE PHOTO`, `STACK PRIMARY`, and `STACKED` badges, `Stack group (KEEP #1 on top)` (`POST /api/actions` with `action="stack"`), one-click `Undo Stack` / `Undo Archive` (`POST /api/undo`), and a `Scan Options` dialog next to `Scan Library` exposing RAW+JPEG preference, same-stem pairing, stacked children, cached rescans, auto-stack bursts (`skip`/`merge`), Tier-2 score gap, and opt-in best-eyes composite (pre-filled from `GET /api/stats` and reporting `stacks_created` / `composites_created` in completion toasts).

**Limitations**

- Automated scoring operates on Immich `preview` thumbnails rather than full RAW/original files, so subtle micro-focus differences at 100% sensor zoom may not appear in initial ranking scores; press `C` in Burst Ranker to inspect frames side-by-side at full resolution (`size=fullsize`) with Face-Snap before deciding (close-tie bursts with `score_gap < 8.0` also run the Tier-2 full-res ROI tiebreaker automatically).
- Zero-shot OpenCLIP thresholds are calibrated against mixed real photos and synthetic fixtures. Libraries heavy in downloaded camera photos without EXIF or text-heavy street scenes should run `immich-triage calibrate --save` or set `--allow-camera` / `--ignore-album`.
- MediaPipe `FaceLandmarker` downloads `face_landmarker.task` (~3.8 MB) on first scan if not already present. When unavailable, `immich-triage` falls back to ONNX Runtime YuNet (`face_detection_yunet_2026may.onnx`, ~230 KB, CUDA or CPU execution provider) with eye-patch openness estimation, and then to CPU OpenCV Haar face boxes if offline without cached models.
- Request and response DTOs were verified against the Immich OpenAPI specification (`POST /api/stacks`, `GET /api/stacks/{id}`, `DELETE /api/stacks`, `DELETE /api/stacks/{id}`, `AssetResponseDto.livePhotoVideoId`, and `AssetStackResponseDto`), while end-to-end `1.1.0` execution ran against a local HTTP mock Immich server without modifying a live personal Immich library.
- Immich's `POST /api/stacks` requires at least 2 asset IDs, promotes `assetIds[0]` to `primaryAssetId`, automatically merges existing stacks only when their `primaryAssetId` is included, and removes non-primary child assets from prior stacks if moved individually. To prevent child orphaning, `--on-existing-stack skip` leaves overlapping stacks untouched and `--on-existing-stack merge` resolves full stack membership via `GET /api/stacks/{id}` before calling `POST /api/stacks`, skipping if members cannot be verified.
- Live Photo companion video IDs (`livePhotoVideoId`) are recorded for warnings and never passed to `DELETE /api/assets` (`trash_assets`) or stacked as standalone frames, so trashing or archiving a Live Photo still image in `immich-triage` leaves Immich's paired video component untouched unless managed inside Immich itself.

</details>

<details>
<summary><strong>Support, community, and license</strong></summary>

Dual-licensed under GNU AGPL-3.0-or-later ([LICENSE](LICENSE)) and a Commercial License.

Copyright (c) 2026 Christo Bosch (Booyaka101).

Previously published MIT releases remain available under MIT. Changes on `main` and future releases are licensed under AGPL-3.0-or-later unless covered by a commercial license.

For commercial licensing inquiries, contact `cbosch101@gmail.com`.

Releases are published on [PyPI](https://pypi.org/project/immich-triage/) and [GitHub Releases](https://github.com/Booyaka101/immich-triage/releases).

Follow the upstream request thread in [immich-app/immich Discussion #25050](https://github.com/immich-app/immich/discussions/25050). If this tool helps clean up your library, you can support maintenance on [GitHub Sponsors](https://github.com/sponsors/Booyaka101).

</details>
