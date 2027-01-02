"""FastAPI web backend for Immich Triage Burst Ranker and Junk Quarantine UI."""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from immich_triage import __version__
from immich_triage.client import (
    VALID_THUMBNAIL_SIZES,
    ImmichApiError,
    ImmichAuthError,
    ImmichClient,
    ImmichConfigError,
    ImmichConnectionError,
    ImmichRateLimitError,
)
from immich_triage.config import TriageSettings
from immich_triage.db import TriageDB
from immich_triage.pipeline import (
    cleanup_pipeline_resources,
    execute_triage_action,
    preview_burst_metadata_merge,
    run_scan,
    undo_last_action,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class WinnerOverrideRequest(BaseModel):
    asset_id: str = Field(..., min_length=1)


class ActionRequest(BaseModel):
    asset_ids: list[str] = Field(..., min_length=1)
    action: str = Field(..., min_length=1)
    album_name: str | None = None
    confirm_trash: bool = False
    on_existing_stack: str = "merge"
    preserve_metadata: bool | None = None


class ScanRequest(BaseModel):
    dry_run: bool | None = None
    limit: int | None = Field(default=None, ge=1)
    rescan: bool = False
    stage_album: bool = False
    stack_bursts: bool = False
    on_existing_stack: str = "skip"
    with_stacked: bool = False
    preserve_metadata: bool | None = None
    raw_jpeg_preference: str | None = None
    pair_raw_jpeg: bool | None = None
    best_eyes_composite: bool | None = None
    tier2_score_gap: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)


class UndoRequest(BaseModel):
    action: str = "auto"
    batch_timestamp: str | None = None


@asynccontextmanager
async def _translate_immich_errors():
    try:
        yield
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImmichAuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except ImmichRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except (ImmichConnectionError, ImmichApiError, ImmichConfigError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


_LAST_TOUCH_NS = 0


def _safe_thumb_file(thumbs_dir: Path, asset_id: str) -> Path:
    if (
        not asset_id
        or asset_id in (".", "..")
        or any(not (ch.isascii() and (ch.isalnum() or ch in ("-", "_"))) for ch in asset_id)
    ):
        raise HTTPException(status_code=400, detail="Invalid asset id.")
    base_dir = thumbs_dir.resolve()
    candidate = (thumbs_dir / f"{asset_id}.jpg").resolve()
    if candidate.parent != base_dir:
        raise HTTPException(status_code=400, detail="Invalid asset id.")
    return candidate


def _sniff_image_media_type(data: bytes) -> str:
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    return "image/jpeg"


def _image_response(data: bytes, *, fallback: str | None = None) -> Response:
    if fallback:
        headers = {
            "Cache-Control": "no-store",
            "X-Immich-Triage-Fallback": fallback,
        }
    else:
        headers = {"Cache-Control": "public, max-age=86400"}
    return Response(
        content=data,
        media_type=_sniff_image_media_type(data),
        headers=headers,
    )


def _touch_cache_file(path: Path) -> None:
    global _LAST_TOUCH_NS
    now_ns = max(time.time_ns(), _LAST_TOUCH_NS + 1)
    _LAST_TOUCH_NS = now_ns
    with contextlib.suppress(OSError):
        os.utime(path, ns=(now_ns, now_ns))


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.stem}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_bytes(data)
        tmp_path.replace(target_path)
    finally:
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def _evict_lru_cache(cache_dir: Path, max_bytes: int, *, preserve: Path | None = None) -> None:
    if not cache_dir.exists():
        return
    entries: list[tuple[int, int, Path]] = []
    total_bytes = 0
    for entry in cache_dir.iterdir():
        if not entry.is_file() or entry.suffix == ".tmp":
            continue
        try:
            st = entry.stat()
        except OSError:
            continue
        total_bytes += st.st_size
        entries.append((st.st_mtime_ns, st.st_size, entry))
    if max_bytes <= 0:
        for _mtime_ns, _size, path in entries:
            with contextlib.suppress(OSError):
                path.unlink()
        return
    if total_bytes <= max_bytes:
        return
    entries.sort(key=lambda item: (item[0], item[2].name))
    preserve_resolved = preserve.resolve() if preserve is not None else None
    for _mtime_ns, size, path in entries:
        if total_bytes <= max_bytes:
            break
        if preserve_resolved is not None and path.resolve() == preserve_resolved:
            continue
        with contextlib.suppress(OSError):
            path.unlink()
            total_bytes -= size


def _write_lru_cache_file(
    cache_dir: Path, target_path: Path, data: bytes, max_bytes: int
) -> None:
    if max_bytes <= 0:
        _evict_lru_cache(cache_dir, 0)
        return
    if len(data) > max_bytes:
        return
    _atomic_write_bytes(target_path, data)
    _touch_cache_file(target_path)
    _evict_lru_cache(cache_dir, max_bytes, preserve=target_path)


async def _serve_preview_image(
    asset_id: str,
    settings: TriageSettings,
    client: ImmichClient | None,
    *,
    fallback_header: str | None = None,
) -> Response:
    thumb_path = _safe_thumb_file(settings.thumbs_dir, asset_id)
    if thumb_path.exists():
        return _image_response(thumb_path.read_bytes(), fallback=fallback_header)
    if client is None:
        raise HTTPException(status_code=404, detail="Thumbnail not cached offline.")
    try:
        data = await client.fetch_thumbnail(asset_id, size="preview")
    except ImmichApiError as exc:
        status = 502 if 300 <= exc.status_code < 400 else exc.status_code
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except (ImmichConnectionError, ImmichAuthError, ImmichRateLimitError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    _atomic_write_bytes(thumb_path, data)
    return _image_response(data, fallback=fallback_header)


async def _fetch_with_preview_fallback(
    asset_id: str,
    size: str,
    settings: TriageSettings,
    client: ImmichClient | None,
    preview_path: Path,
) -> tuple[bytes | None, Response | None]:
    """Fetch requested image size from Immich, returning a preview fallback Response on offline/400/404."""
    if client is None:
        if preview_path.exists():
            return None, _image_response(preview_path.read_bytes(), fallback="preview")
        raise HTTPException(status_code=404, detail="Image not cached offline.")

    try:
        return await client.fetch_thumbnail(asset_id, size=size), None
    except ImmichApiError as exc:
        if exc.status_code in (400, 404):
            if preview_path.exists():
                return None, _image_response(preview_path.read_bytes(), fallback="preview")
            if size == "fullsize":
                return None, await _serve_preview_image(
                    asset_id, settings, client, fallback_header="preview"
                )
        status = 502 if 300 <= exc.status_code < 400 else exc.status_code
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except ImmichConnectionError as exc:
        if preview_path.exists():
            return None, _image_response(preview_path.read_bytes(), fallback="preview")
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except (ImmichAuthError, ImmichRateLimitError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


def create_app(
    settings: TriageSettings,
    *,
    dry_run: bool = False,
    client_override: ImmichClient | None = None,
) -> FastAPI:
    """Create and configure the FastAPI triage application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = TriageDB(settings.db_path)
        await db.open()
        client: ImmichClient | None = client_override
        owns_client = False
        if client is None and settings.immich_url and settings.api_key:
            client = ImmichClient(settings.immich_url, settings.api_key)
            owns_client = True
        app.state.db = db
        app.state.client = client
        app.state.settings = settings
        app.state.dry_run = dry_run
        app.state.scan_lock = asyncio.Lock()
        app.state.fullsize_cache_lock = asyncio.Lock()
        try:
            yield
        finally:
            if owns_client and client is not None:
                await client.close()
            await db.close()
            cleanup_pipeline_resources(include_mediapipe=False)

    app = FastAPI(title="Immich Triage", version=__version__, lifespan=lifespan)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "index.html",
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        client: ImmichClient | None = app.state.client
        immich_ok = False
        immich_error: str | None = None
        if client is not None:
            try:
                await client.ping()
                immich_ok = True
            except Exception as exc:  # noqa: BLE001
                immich_error = str(exc)

        import torch

        cuda_ok = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        return {
            "status": "ok",
            "version": __version__,
            "dry_run": bool(app.state.dry_run),
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "face_backend": settings.face_backend,
            "immich_configured": client is not None,
            "immich_reachable": immich_ok,
            "immich_error": immich_error,
        }

    @app.get("/api/stats")
    async def stats() -> dict[str, Any]:
        db: TriageDB = app.state.db
        data = await db.get_stats()
        data["dry_run"] = bool(app.state.dry_run)
        data["review_album_name"] = settings.review_album_name
        data["immich_configured"] = app.state.client is not None
        data["preserve_metadata"] = bool(settings.preserve_metadata)
        data["raw_jpeg_preference"] = settings.raw_jpeg_preference
        data["pair_raw_jpeg"] = bool(settings.pair_raw_jpeg)
        data["best_eyes_composite"] = bool(settings.best_eyes_composite)
        data["tier2_score_gap"] = float(settings.tier2_score_gap_threshold)
        return data

    @app.get("/api/bursts")
    async def list_bursts(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        include_archived_losers: bool = Query(default=False),
    ) -> dict[str, Any]:
        db: TriageDB = app.state.db
        return await db.list_burst_groups(
            limit=limit,
            offset=offset,
            include_archived_losers=include_archived_losers,
        )

    @app.post("/api/bursts/{group_id}/winner")
    async def override_winner(group_id: str, body: WinnerOverrideRequest) -> dict[str, Any]:
        db: TriageDB = app.state.db
        ok = await db.set_burst_winner(group_id, body.asset_id)
        if not ok:
            raise HTTPException(
                status_code=404,
                detail=f"Burst group {group_id!r} or asset {body.asset_id!r} not found.",
            )
        return {"group_id": group_id, "winner_asset_id": body.asset_id}

    @app.post("/api/bursts/{group_id}/dismiss")
    async def dismiss_burst(group_id: str) -> dict[str, Any]:
        db: TriageDB = app.state.db
        member_ids = await db.dismiss_burst_group(group_id)
        if member_ids is None:
            raise HTTPException(
                status_code=404,
                detail=f"Burst group {group_id!r} not found.",
            )
        return {"group_id": group_id, "dismissed_count": len(member_ids)}

    @app.get("/api/bursts/{group_id}/merge-preview")
    async def burst_merge_preview(
        group_id: str,
        loser_ids: Annotated[list[str] | None, Query()] = None,
    ) -> dict[str, Any]:
        db: TriageDB = app.state.db
        client: ImmichClient | None = app.state.client
        async with _translate_immich_errors():
            preview = await preview_burst_metadata_merge(
                db,
                client,
                group_id=group_id,
                loser_ids=loser_ids,
                exclude_album_names=(settings.review_album_name,),
            )
        if preview is None:
            raise HTTPException(status_code=404, detail=f"Burst group {group_id!r} not found.")
        return preview

    @app.get("/api/history")
    async def action_history(limit: int = Query(default=40, ge=1, le=200)) -> dict[str, Any]:
        db: TriageDB = app.state.db
        items = await db.list_action_batches(limit=limit)
        return {"items": items, "total": len(items)}

    @app.get("/api/junk")
    async def list_junk(
        category: str = Query(default="all"),
        min_score: float = Query(default=0.0, ge=0.0, le=1.0),
        include_acted: bool = Query(default=False),
        limit: int = Query(default=200, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        db: TriageDB = app.state.db
        return await db.list_junk_assets(
            category=category,
            min_score=min_score,
            include_acted=include_acted,
            limit=limit,
            offset=offset,
        )

    @app.post("/api/actions")
    async def apply_action(body: ActionRequest) -> dict[str, Any]:
        db: TriageDB = app.state.db
        client: ImmichClient | None = app.state.client
        effective_dry_run = bool(app.state.dry_run)
        album_name = body.album_name or settings.review_album_name
        effective_preserve = (
            settings.preserve_metadata
            if body.preserve_metadata is None
            else bool(body.preserve_metadata)
        )
        async with _translate_immich_errors():
            return await execute_triage_action(
                db,
                client,
                asset_ids=body.asset_ids,
                action=body.action,
                album_name=album_name,
                dry_run=effective_dry_run,
                confirm_trash=body.confirm_trash,
                on_existing_stack=body.on_existing_stack,
                preserve_metadata=effective_preserve,
            )

    @app.post("/api/undo")
    async def trigger_undo(body: UndoRequest) -> dict[str, Any]:
        client: ImmichClient | None = app.state.client
        effective_dry_run = bool(app.state.dry_run)
        norm_action = body.action.strip().lower()
        async with _translate_immich_errors():
            return await undo_last_action(
                settings,
                action=norm_action,
                dry_run=effective_dry_run,
                batch_timestamp=body.batch_timestamp,
                client_override=client,
            )

    @app.post("/api/scan")
    async def trigger_scan(body: ScanRequest) -> dict[str, Any]:
        client: ImmichClient | None = app.state.client
        if client is None and not (settings.immich_url and settings.api_key):
            raise HTTPException(
                status_code=400,
                detail="Immich URL and API key are not configured on this server.",
            )
        lock: asyncio.Lock = app.state.scan_lock
        if lock.locked():
            raise HTTPException(status_code=409, detail="A scan is already running.")
        async with lock:
            effective_dry = app.state.dry_run if body.dry_run is None else body.dry_run
            scan_settings = (
                replace(settings, tier2_score_gap_threshold=body.tier2_score_gap)
                if body.tier2_score_gap is not None
                else settings
            )
            async with _translate_immich_errors():
                report = await run_scan(
                    scan_settings,
                    dry_run=bool(effective_dry),
                    limit=body.limit,
                    rescan=body.rescan,
                    stage_album=body.stage_album,
                    stack_bursts=body.stack_bursts,
                    on_existing_stack=body.on_existing_stack,
                    with_stacked=body.with_stacked,
                    best_eyes_composite=body.best_eyes_composite,
                    preserve_metadata=body.preserve_metadata,
                    raw_jpeg_preference=body.raw_jpeg_preference,
                    pair_raw_jpeg=body.pair_raw_jpeg,
                    use_executor=True,
                    client_override=client,
                )

        return {
            "run_id": report.run_id,
            "total_images": report.total_images,
            "newly_scored": report.newly_scored,
            "cached_skipped": report.cached_skipped,
            "burst_groups": report.burst_groups,
            "burst_losers": report.burst_losers,
            "junk_flagged": report.junk_flagged,
            "junk_by_category": report.junk_by_category,
            "stacks_created": report.stacks_created,
            "stacks_skipped": report.stacks_skipped,
            "stack_skip_reasons": report.stack_skip_reasons,
            "tier2_tiebreakers_run": report.tier2_tiebreakers_run,
            "tier2_swaps": report.tier2_swaps,
            "tier2_unavailable": report.tier2_unavailable,
            "tier2_eval_errors": report.tier2_eval_errors,
            "composites_created": report.composites_created,
            "live_photo_assets": report.live_photo_assets,
            "live_photo_warnings": report.live_photo_warnings,
            "dry_run": report.dry_run,
        }

    @app.get("/api/thumb/{asset_id}")
    async def get_thumbnail(asset_id: str) -> Response:
        return await _serve_preview_image(asset_id, settings, app.state.client)

    @app.get("/api/image/{asset_id}")
    async def get_image(
        asset_id: str,
        size: str = Query(default="fullsize"),
    ) -> Response:
        normalized_size = size.strip().lower()
        if normalized_size not in VALID_THUMBNAIL_SIZES:
            allowed = ", ".join(sorted(VALID_THUMBNAIL_SIZES))
            raise HTTPException(
                status_code=400,
                detail=f"Invalid image size {size!r}. Must be one of: {allowed}.",
            )

        client: ImmichClient | None = app.state.client
        if normalized_size == "preview":
            return await _serve_preview_image(asset_id, settings, client)

        preview_path = _safe_thumb_file(settings.thumbs_dir, asset_id)
        if normalized_size == "thumbnail":
            data, fallback_resp = await _fetch_with_preview_fallback(
                asset_id, "thumbnail", settings, client, preview_path
            )
            return fallback_resp if fallback_resp is not None else _image_response(data or b"")

        # size == "fullsize": on-demand proxy backed by bounded on-disk LRU cache
        fullsize_path = _safe_thumb_file(settings.fullsize_cache_dir, asset_id)
        cache_lock: asyncio.Lock = app.state.fullsize_cache_lock
        async with cache_lock:
            if fullsize_path.exists():
                _touch_cache_file(fullsize_path)
                return _image_response(fullsize_path.read_bytes())

        data, fallback_resp = await _fetch_with_preview_fallback(
            asset_id, "fullsize", settings, client, preview_path
        )
        if fallback_resp is not None:
            return fallback_resp

        assert data is not None
        async with cache_lock:
            _write_lru_cache_file(
                settings.fullsize_cache_dir,
                fullsize_path,
                data,
                settings.fullsize_cache_max_bytes,
            )
        return _image_response(data)

    return app
