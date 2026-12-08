"""FastAPI web backend for Immich Triage Burst Ranker and Junk Quarantine UI."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from immich_triage import __version__
from immich_triage.client import (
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


class ScanRequest(BaseModel):
    dry_run: bool | None = None
    limit: int | None = Field(default=None, ge=1)
    rescan: bool = False
    stage_album: bool = False
    stack_bursts: bool = False
    on_existing_stack: str = "skip"
    with_stacked: bool = False


class UndoRequest(BaseModel):
    action: str = "auto"


@asynccontextmanager
async def _translate_immich_errors():
    try:
        yield
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImmichAuthError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ImmichRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except (ImmichConnectionError, ImmichApiError, ImmichConfigError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


def _safe_thumb_file(thumbs_dir: Path, asset_id: str) -> Path:
    safe_name = "".join(ch for ch in asset_id if ch.isalnum() or ch in ("-", "_"))
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid asset id.")
    return thumbs_dir / f"{safe_name}.jpg"


def _sniff_image_media_type(data: bytes) -> str:
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    return "image/jpeg"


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
            async with _translate_immich_errors():
                report = await run_scan(
                    settings,
                    dry_run=bool(effective_dry),
                    limit=body.limit,
                    rescan=body.rescan,
                    stage_album=body.stage_album,
                    stack_bursts=body.stack_bursts,
                    on_existing_stack=body.on_existing_stack,
                    with_stacked=body.with_stacked,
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
            "live_photo_assets": report.live_photo_assets,
            "live_photo_warnings": report.live_photo_warnings,
            "dry_run": report.dry_run,
        }

    @app.get("/api/thumb/{asset_id}")
    async def get_thumbnail(asset_id: str) -> Response:
        thumb_path = _safe_thumb_file(settings.thumbs_dir, asset_id)
        if thumb_path.exists():
            data = thumb_path.read_bytes()
            return Response(
                content=data,
                media_type=_sniff_image_media_type(data),
                headers={"Cache-Control": "public, max-age=86400"},
            )
        client: ImmichClient | None = app.state.client
        if client is None:
            raise HTTPException(status_code=404, detail="Thumbnail not cached offline.")
        try:
            data = await client.fetch_thumbnail(asset_id, size="preview")
        except ImmichApiError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        except (ImmichConnectionError, ImmichAuthError, ImmichRateLimitError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        settings.thumbs_dir.mkdir(parents=True, exist_ok=True)
        thumb_path.write_bytes(data)
        return Response(
            content=data,
            media_type=_sniff_image_media_type(data),
            headers={"Cache-Control": "public, max-age=86400"},
        )

    return app
