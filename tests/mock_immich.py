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


class MockStackCreate(BaseModel):
    assetIds: list[str]


class MockStackUpdate(BaseModel):
    primaryAssetId: str


@dataclass
class MockImmichState:
    api_key: str = "test-immich-api-key"
    assets: list[dict[str, Any]] = field(default_factory=list)
    thumbnails: dict[str, bytes] = field(default_factory=dict)
    fullsize_thumbnails: dict[str, bytes] = field(default_factory=dict)
    fullsize_status_code: int | None = None
    duplicate_groups: list[dict[str, Any]] = field(default_factory=list)
    albums: list[dict[str, Any]] = field(default_factory=list)
    album_assets: dict[str, list[str]] = field(default_factory=dict)
    stacks: dict[str, dict[str, Any]] = field(default_factory=dict)
    recorded_requests: list[tuple[str, str, Any]] = field(default_factory=list)
    require_v3_filter: bool = False
    allow_patch_assets: bool = True
    allow_put_assets: bool = True
    hide_non_primary_stacked: bool = False
    fail_next_rate_limit: int = 0
    user_email: str = "owner@immich.local"


def create_mock_immich_app(state: MockImmichState) -> FastAPI:
    """Create an ASGI FastAPI app matching Immich REST v2/v3 schemas."""
    app = FastAPI(title="Mock Immich Server")

    def _auth(x_api_key: str | None) -> None:
        if x_api_key != state.api_key:
            raise HTTPException(status_code=401, detail="Invalid API key")

    def _sync_stacks_to_assets() -> None:
        if not state.stacks:
            return
        asset_to_stack: dict[str, dict[str, Any]] = {}
        for stk in state.stacks.values():
            info = {
                "id": stk["id"],
                "primaryAssetId": stk["primaryAssetId"],
                "assetCount": len(stk["assetIds"]),
            }
            for aid in stk["assetIds"]:
                asset_to_stack[aid] = info
        managed_ids = set(asset_to_stack.keys())
        for asset in state.assets:
            aid = asset["id"]
            if aid in managed_ids:
                asset["stack"] = asset_to_stack[aid]
            elif isinstance(asset.get("stack"), dict):
                sid = asset["stack"].get("id")
                if sid and sid not in state.stacks:
                    asset["stack"] = None

    def _stack_dto(stk: dict[str, Any]) -> dict[str, Any]:
        by_id = {a["id"]: a for a in state.assets}
        return {
            "id": stk["id"],
            "primaryAssetId": stk["primaryAssetId"],
            "assets": [by_id[aid] for aid in stk["assetIds"] if aid in by_id],
        }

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
        _sync_stacks_to_assets()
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

        with_stacked = bool(body.get("withStacked", False))
        filtered = [
            a
            for a in state.assets
            if not a.get("isTrashed", False)
            and (not req_type or a.get("type") == req_type)
            and (not req_vis or a.get("visibility", "timeline") == req_vis)
            and (allowed_by_album is None or a.get("id") in allowed_by_album)
            and (
                not state.hide_non_primary_stacked
                or with_stacked
                or not isinstance(a.get("stack"), dict)
                or a["stack"].get("primaryAssetId") == a.get("id")
            )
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
        _sync_stacks_to_assets()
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
        if size == "fullsize":
            if state.fullsize_status_code is not None:
                raise HTTPException(
                    status_code=state.fullsize_status_code,
                    detail="Fullsize thumbnail unavailable",
                )
            data = state.fullsize_thumbnails.get(asset_id, state.thumbnails.get(asset_id))
        else:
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

    def _apply_bulk_update(method: str, body: MockAssetsUpdate) -> Response:
        state.recorded_requests.append((method, "/api/assets", body.model_dump()))
        target_ids = set(body.ids)
        for asset in state.assets:
            if asset["id"] in target_ids:
                if body.visibility is not None:
                    asset["visibility"] = body.visibility
                    asset["isArchived"] = body.visibility == "archive"
                if body.isFavorite is not None:
                    asset["isFavorite"] = body.isFavorite
        return Response(status_code=204)

    @app.patch("/api/assets", status_code=204)
    async def patch_assets(
        body: MockAssetsUpdate,
        x_api_key: str | None = Header(default=None),
    ) -> Response:
        _auth(x_api_key)
        if not state.allow_patch_assets:
            raise HTTPException(status_code=405, detail="PATCH /assets disabled in legacy mode")
        return _apply_bulk_update("PATCH", body)

    @app.put("/api/assets", status_code=204)
    async def update_assets(
        body: MockAssetsUpdate,
        x_api_key: str | None = Header(default=None),
    ) -> Response:
        _auth(x_api_key)
        if not state.allow_put_assets:
            raise HTTPException(status_code=405, detail="PUT /assets removed in Immich v5 mode")
        return _apply_bulk_update("PUT", body)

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

    @app.get("/api/stacks")
    async def list_stacks(
        primaryAssetId: str | None = Query(default=None),
        x_api_key: str | None = Header(default=None),
    ) -> list[dict[str, Any]]:
        _auth(x_api_key)
        _sync_stacks_to_assets()
        return [
            _stack_dto(stk)
            for stk in state.stacks.values()
            if not primaryAssetId or stk["primaryAssetId"] == primaryAssetId
        ]

    @app.get("/api/stacks/{stack_id}")
    async def get_stack(
        stack_id: str,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth(x_api_key)
        if stack_id not in state.stacks:
            raise HTTPException(status_code=404, detail="Stack not found")
        return _stack_dto(state.stacks[stack_id])

    @app.patch("/api/stacks/{stack_id}")
    async def update_stack(
        stack_id: str,
        body: MockStackUpdate,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth(x_api_key)
        state.recorded_requests.append(("PATCH", f"/api/stacks/{stack_id}", body.model_dump()))
        if stack_id not in state.stacks:
            raise HTTPException(status_code=404, detail="Stack not found")
        stk = state.stacks[stack_id]
        if body.primaryAssetId not in stk["assetIds"]:
            raise HTTPException(status_code=400, detail="primaryAssetId not in stack")
        stk["primaryAssetId"] = body.primaryAssetId
        _sync_stacks_to_assets()
        return _stack_dto(stk)

    @app.post("/api/stacks", status_code=201)
    async def create_stack(
        body: MockStackCreate,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth(x_api_key)
        state.recorded_requests.append(("POST", "/api/stacks", body.model_dump()))
        ordered = list(dict.fromkeys(body.assetIds))
        if len(ordered) < 2:
            raise HTTPException(status_code=400, detail="assetIds must contain at least 2 assets")
        by_id = {a["id"]: a for a in state.assets}
        missing = [aid for aid in ordered if aid not in by_id]
        if missing:
            raise HTTPException(status_code=400, detail=f"Unknown assetIds: {missing}")

        merged_ids = list(ordered)
        ordered_set = set(ordered)
        for sid, existing in list(state.stacks.items()):
            if existing["primaryAssetId"] in ordered_set:
                for aid in existing["assetIds"]:
                    if aid not in merged_ids:
                        merged_ids.append(aid)
                del state.stacks[sid]
            else:
                remaining = [aid for aid in existing["assetIds"] if aid not in ordered_set]
                if len(remaining) < 2:
                    del state.stacks[sid]
                else:
                    existing["assetIds"] = remaining
                    if existing["primaryAssetId"] not in remaining:
                        existing["primaryAssetId"] = remaining[0]

        stack_id = str(uuid.uuid4())
        new_stack = {
            "id": stack_id,
            "primaryAssetId": ordered[0],
            "assetIds": merged_ids,
        }
        state.stacks[stack_id] = new_stack
        for aid in merged_ids:
            by_id[aid]["stack"] = {
                "id": stack_id,
                "primaryAssetId": ordered[0],
                "assetCount": len(merged_ids),
            }
        _sync_stacks_to_assets()
        return _stack_dto(new_stack)

    @app.delete("/api/stacks/{stack_id}", status_code=204)
    async def delete_stack(
        stack_id: str,
        x_api_key: str | None = Header(default=None),
    ) -> Response:
        _auth(x_api_key)
        state.recorded_requests.append(("DELETE", f"/api/stacks/{stack_id}", None))
        stk = state.stacks.pop(stack_id, None)
        if stk is None:
            raise HTTPException(status_code=404, detail="Stack not found")
        affected = set(stk["assetIds"])
        for asset in state.assets:
            if asset["id"] in affected:
                asset["stack"] = None
        return Response(status_code=204)

    @app.delete("/api/stacks", status_code=204)
    async def delete_stacks(
        body: MockBulkIds,
        x_api_key: str | None = Header(default=None),
    ) -> Response:
        _auth(x_api_key)
        state.recorded_requests.append(("DELETE", "/api/stacks", body.model_dump()))
        affected: set[str] = set()
        for sid in body.ids:
            stk = state.stacks.pop(sid, None)
            if stk is not None:
                affected.update(stk["assetIds"])
        for asset in state.assets:
            if asset["id"] in affected or (
                isinstance(asset.get("stack"), dict) and asset["stack"].get("id") in body.ids
            ):
                asset["stack"] = None
        return Response(status_code=204)

    return app
