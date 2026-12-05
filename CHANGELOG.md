# Changelog

## 1.0.0 - 2026-12-05

Initial release.

- Non-invasive Immich REST API v2/v3 async client (`X-Api-Key`) pulling `IMAGE` metadata (`POST /api/search/metadata`), duplicate clusters (`GET /api/duplicates`), album memberships, and `preview` thumbnails (`GET /api/assets/{id}/thumbnail?size=preview`) without touching original files or PostgreSQL, excluding videos and `hidden`/`locked` visibility assets.
- Incremental local SQLite cache (`%LOCALAPPDATA%/ImmichTriage/triage.db` on Windows or `--data-dir`) tracking `updatedAt` timestamps, raw CLIP class probabilities, and CLIP embeddings across runs, with automatic visibility sync for assets archived or deleted upstream in Immich and fast cached threshold reclassification.
- Batched GPU/CPU scorer combining MediaPipe `FaceLandmarker` (`eyeBlinkLeft`/`eyeBlinkRight` blendshapes and Eye Aspect Ratio), an ONNX Runtime YuNet (`CUDAExecutionProvider`/`CPUExecutionProvider`) face + eye-openness fallback, and OpenCV Haar fallback, subject-aware Tenengrad + Laplacian sharpness (protecting shallow-DOF portrait and macro bokeh), luminance clipping checks, OpenCLIP zero-shot scoring, and EXIF/aspect/`-WA`/`Screenshot` path heuristics.
- Burst Best-Shot Ranker merging Immich `/api/duplicates` with narrow-timestamp (`<= 10s`) CLIP similarity clusters, crowning `KEEP #1`, preserving user winner overrides and `Keep All [X]` burst dismissals across rescans.
- Threshold calibration command (`immich-triage calibrate --save`) tuning `--meme-threshold`, `--junk-threshold`, and `--blur-threshold` from favorites/keeps vs archived/trashed history in `config.json`, plus `--allow-camera` and `--ignore-album` allowlists.
- FastAPI web UI with keyboard shortcuts (`J`/`K`, `1-9`, `S`, `X`, `Q`, `A`, `D`), live selection counters, non-blocking background server scan execution, WebP/PNG/JPEG thumbnail content-type detection, automatic filter-scoped selection pruning, and explicit modal confirmation before Trash (`DELETE /api/assets` with `force: false`).
- Typer CLI with `doctor`, `scan`, `serve`, `calibrate`, `undo` (restores the most recent live archive batch back to timeline), `status`, and `--offline` (`IMMICH_TRIAGE_OFFLINE`).
