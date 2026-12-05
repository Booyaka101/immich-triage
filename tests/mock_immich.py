"""In-process ASGI mock Immich REST API v2/v3 server for testing."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from pydantic import BaseModel


class MockAlbumCreate(BaseModel):
    albumName: str
    assetIds: list[str] = []
    description: str | None = None


class MockBulkIds(BaseModel):
    ids: list[str]


class MockAssetsUpdate(BaseModel):
    ids: list[str]
    visibility: str | None = None
    isFavorite: bool | None = None


class MockAssetsDelete(BaseModel):
    ids: list[str]
    force: bool = False


@dataclass
class MockImmichState:
    api_key: str = "test-immich-api-key"
    assets: list[dict[str, Any]] = field(default_factory=list)
    thumbnails: dict[str, bytes] = field(default_factory=dict)
    duplicate_groups: list[dict[str, Any]] = field(default_factory=list)
    albums: list[dict[str, Any]] = field(default_factory=list)
    album_assets: dict[str, list[str]] = field(default_factory=dict)
    recorded_requests: list[tuple[str, str, Any]] = field(default_factory=list)
    require_v3_filter: bool = False
    fail_next_rate_limit: int = 0
    user_email: str = "owner@immich.local"


def create_mock_immich_app(state: MockImmichState) -> FastAPI:
    """Create an ASGI FastAPI app matching Immich REST v2/v3 schemas."""
    app = FastAPI(title="Mock Immich Server")

    def _auth(x_api_key: str | None) -> None:
        if x_api_key != state.api_key:
            raise HTTPException(status_code=401, detail="Invalid API key")

    @app.get("/api/server/ping")
    async def ping() -> dict[str, str]:
        return {"res": "pong"}

    @app.get("/api/server/version")
    async def version() -> dict[str, int]:
        return {"major": 3, "minor": 4, "patch": 2}

    @app.get("/api/users/me")
    async def users_me(x_api_key: str | None = Header(default=None)) -> dict[str, Any]:
        _auth(x_api_key)
        return {
            "id": "11111111-1111-4111-8111-111111111111",
            "email": state.user_email,
            "name": "Test Owner",
            "isAdmin": True,
        }

    @app.post("/api/search/metadata")
    async def search_metadata(
        request: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth(x_api_key)
        body = await request.json()
        state.recorded_requests.append(("POST", "/api/search/metadata", body))

        if state.fail_next_rate_limit > 0:
            state.fail_next_rate_limit -= 1
            return Response(
                content='{"message":"Rate limit exceeded"}',
                status_code=429,
                media_type="application/json",
                headers={"Retry-After": "0.05"},
            )

        if state.require_v3_filter and ("type" in body or "page" in body or "albumIds" in body):
            raise HTTPException(
                status_code=400,
                detail=[
                    "property type should not exist",
                    "property page should not exist",
                    "property albumIds should not exist",
                ],
            )

        filter_obj = body.get("filter") or {}
        req_type = (filter_obj.get("type") or {}).get("eq") or body.get("type")
        req_vis = (filter_obj.get("visibility") or {}).get("eq") or body.get("visibility")
        req_albums = (filter_obj.get("albumIds") or {}).get("any") or body.get("albumIds")
        allowed_by_album: set[str] | None = None
        if req_albums:
            allowed_by_album = set()
            for alb_id in req_albums:
                allowed_by_album.update(state.album_assets.get(str(alb_id), []))

        filtered = [
            a
            for a in state.assets
            if not a.get("isTrashed", False)
            and (not req_type or a.get("type") == req_type)
            and (not req_vis or a.get("visibility", "timeline") == req_vis)
            and (allowed_by_album is None or a.get("id") in allowed_by_album)
        ]

        size = int(body.get("size") or 250)
        if state.require_v3_filter:
            cursor_str = body.get("cursor")
            offset = int(cursor_str) if cursor_str is not None else 0
            page_items = filtered[offset : offset + size]
            next_offset = offset + size
            next_cursor = str(next_offset) if next_offset < len(filtered) else None
            next_page = None
        else:
            page = int(body.get("page") or 1)
            offset = (page - 1) * size
            page_items = filtered[offset : offset + size]
            next_page = page + 1 if (offset + size) < len(filtered) else None
            next_cursor = None

        return {
            "albums": {"total": 0, "count": 0, "items": [], "facets": []},
            "assets": {
                "count": len(page_items),
                "facets": [],
                "items": page_items,
                "nextPage": next_page,
                "nextCursor": next_cursor,
            },
        }

    @app.get("/api/duplicates")
    async def get_duplicates(x_api_key: str | None = Header(default=None)) -> list[dict[str, Any]]:
        _auth(x_api_key)
        state.recorded_requests.append(("GET", "/api/duplicates", None))
        by_id = {a["id"]: a for a in state.assets}
        out: list[dict[str, Any]] = []
        for grp in state.duplicate_groups:
            live_assets = [by_id[aid] for aid in grp["assetIds"] if aid in by_id and not by_id[aid].get("isTrashed")]
            if len(live_assets) >= 2:
                out.append(
                    {
                        "duplicateId": grp["duplicateId"],
                        "assets": live_assets,
                        "suggestedKeepAssetIds": grp.get("suggestedKeepAssetIds", [live_assets[0]["id"]]),
                    }
                )
        return out

    @app.get("/api/assets/{asset_id}/thumbnail")
    async def get_thumbnail(
        asset_id: str,
        size: str = Query(default="thumbnail"),
        x_api_key: str | None = Header(default=None),
    ) -> Response:
        _auth(x_api_key)
        state.recorded_requests.append(("GET", f"/api/assets/{asset_id}/thumbnail?size={size}", None))
        data = state.thumbnails.get(asset_id)
        if data is None:
            raise HTTPException(status_code=404, detail="Thumbnail not found")
        return Response(content=data, media_type="image/jpeg")

    @app.get("/api/albums")
    async def list_albums(x_api_key: str | None = Header(default=None)) -> list[dict[str, Any]]:
        _auth(x_api_key)
        return [
            {**alb, "assetCount": len(state.album_assets.get(alb["id"], []))}
            for alb in state.albums
        ]

    @app.post("/api/albums", status_code=201)
    async def create_album(
        body: MockAlbumCreate,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth(x_api_key)
        state.recorded_requests.append(("POST", "/api/albums", body.model_dump()))
        album_id = str(uuid.uuid4())
        album = {
            "id": album_id,
            "albumName": body.albumName,
            "description": body.description,
            "assetCount": len(body.assetIds),
        }
        state.albums.append(album)
        state.album_assets[album_id] = list(body.assetIds)
        return album

    @app.put("/api/albums/{album_id}/assets")
    async def add_assets_to_album(
        album_id: str,
        body: MockBulkIds,
        x_api_key: str | None = Header(default=None),
    ) -> list[dict[str, Any]]:
        _auth(x_api_key)
        state.recorded_requests.append(("PUT", f"/api/albums/{album_id}/assets", body.model_dump()))
        if album_id not in state.album_assets:
            raise HTTPException(status_code=404, detail="Album not found")
        existing = set(state.album_assets[album_id])
        results: list[dict[str, Any]] = []
        for aid in body.ids:
            if aid in existing:
                results.append({"id": aid, "success": False, "error": "duplicate"})
            else:
                state.album_assets[album_id].append(aid)
                existing.add(aid)
                results.append({"id": aid, "success": True})
        return results

    @app.put("/api/assets", status_code=204)
    async def update_assets(
        body: MockAssetsUpdate,
        x_api_key: str | None = Header(default=None),
    ) -> Response:
        _auth(x_api_key)
        state.recorded_requests.append(("PUT", "/api/assets", body.model_dump()))
        target_ids = set(body.ids)
        for asset in state.assets:
            if asset["id"] in target_ids:
                if body.visibility is not None:
                    asset["visibility"] = body.visibility
                    asset["isArchived"] = body.visibility == "archive"
                if body.isFavorite is not None:
                    asset["isFavorite"] = body.isFavorite
        return Response(status_code=204)

    @app.delete("/api/assets", status_code=204)
    async def delete_assets(
        body: MockAssetsDelete,
        x_api_key: str | None = Header(default=None),
    ) -> Response:
        _auth(x_api_key)
        state.recorded_requests.append(("DELETE", "/api/assets", body.model_dump()))
        target_ids = set(body.ids)
        for asset in state.assets:
            if asset["id"] in target_ids:
                asset["isTrashed"] = True
        return Response(status_code=204)

    return app
