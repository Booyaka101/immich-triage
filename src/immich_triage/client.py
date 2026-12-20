"""Typed async Immich REST API v2/v3 client with bounded concurrency and retry handling."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

import httpx

VALID_THUMBNAIL_SIZES = frozenset({"thumbnail", "preview", "fullsize"})


class ImmichError(Exception):
    """Base error for Immich API and transport failures."""


class ImmichConfigError(ImmichError):
    """Raised when Immich URL or API key is missing or malformed."""


class ImmichConnectionError(ImmichError):
    """Raised when the Immich server cannot be reached or times out."""


class ImmichAuthError(ImmichError):
    """Raised on 401/403 authentication or missing API key permissions."""


class ImmichRateLimitError(ImmichError):
    """Raised when rate limits (429) persist past retry attempts."""


class ImmichApiError(ImmichError):
    """Raised on unexpected 4xx/5xx responses from Immich."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        super().__init__(f"Immich API error ({status_code}): {message}")


@dataclass(slots=True)
class ExifInfo:
    """Subset of Immich ExifResponseDto fields needed for photo triage."""

    make: str | None = None
    model: str | None = None
    lens_model: str | None = None
    date_time_original: str | None = None
    f_number: float | None = None
    exposure_time: str | None = None
    iso: int | None = None
    focal_length: float | None = None
    exif_image_width: int | None = None
    exif_image_height: int | None = None
    file_size_in_bytes: int | None = None
    description: str | None = None

    @classmethod
    def from_api(cls, payload: dict[str, Any] | None) -> ExifInfo:
        if not isinstance(payload, dict):
            return cls()
        return cls(
            make=payload.get("make"),
            model=payload.get("model"),
            lens_model=payload.get("lensModel"),
            date_time_original=payload.get("dateTimeOriginal"),
            f_number=_as_float(payload.get("fNumber")),
            exposure_time=payload.get("exposureTime"),
            iso=_as_int(payload.get("iso")),
            focal_length=_as_float(payload.get("focalLength")),
            exif_image_width=_as_int(payload.get("exifImageWidth")),
            exif_image_height=_as_int(payload.get("exifImageHeight")),
            file_size_in_bytes=_as_int(payload.get("fileSizeInByte")),
            description=payload.get("description"),
        )


@dataclass(slots=True)
class ImmichAsset:
    """Subset of Immich AssetResponseDto fields used across triage."""

    id: str
    type: str
    original_file_name: str
    original_path: str
    created_at: str
    file_created_at: str
    updated_at: str
    visibility: str = "timeline"
    is_archived: bool = False
    is_favorite: bool = False
    is_trashed: bool = False
    duplicate_id: str | None = None
    checksum: str | None = None
    width: int | None = None
    height: int | None = None
    live_photo_video_id: str | None = None
    stack_id: str | None = None
    stack_primary_id: str | None = None
    stack_asset_count: int | None = None
    exif_info: ExifInfo = field(default_factory=ExifInfo)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_api(cls, payload: dict[str, Any]) -> ImmichAsset:
        exif = ExifInfo.from_api(payload.get("exifInfo"))
        width = _as_int(payload.get("width")) or exif.exif_image_width
        height = _as_int(payload.get("height")) or exif.exif_image_height
        visibility = str(payload.get("visibility") or ("archive" if payload.get("isArchived") else "timeline"))
        raw_lpv = payload.get("livePhotoVideoId")
        live_photo_video_id = str(raw_lpv).strip() or None if raw_lpv else None

        stack_obj = payload.get("stack")
        stack_id: str | None = None
        stack_primary_id: str | None = None
        stack_asset_count: int | None = None
        if isinstance(stack_obj, dict):
            raw_sid = stack_obj.get("id")
            raw_pid = stack_obj.get("primaryAssetId")
            stack_id = str(raw_sid).strip() or None if raw_sid else None
            stack_primary_id = str(raw_pid).strip() or None if raw_pid else None
            stack_asset_count = _as_int(stack_obj.get("assetCount"))
        if stack_id is None and payload.get("stackId"):
            stack_id = str(payload["stackId"]).strip() or None
        if stack_primary_id is None and payload.get("stackPrimaryAssetId"):
            stack_primary_id = str(payload["stackPrimaryAssetId"]).strip() or None
        if stack_primary_id is None and payload.get("stackParentId"):
            stack_primary_id = str(payload["stackParentId"]).strip() or None

        return cls(
            id=str(payload["id"]),
            type=str(payload.get("type") or "OTHER").upper(),
            original_file_name=str(payload.get("originalFileName") or ""),
            original_path=str(payload.get("originalPath") or ""),
            created_at=str(payload.get("createdAt") or ""),
            file_created_at=str(
                exif.date_time_original
                or payload.get("fileCreatedAt")
                or payload.get("localDateTime")
                or payload.get("createdAt")
                or ""
            ),
            updated_at=str(payload.get("updatedAt") or payload.get("fileModifiedAt") or ""),
            visibility=visibility,
            is_archived=bool(payload.get("isArchived") or visibility == "archive"),
            is_favorite=bool(payload.get("isFavorite", False)),
            is_trashed=bool(payload.get("isTrashed", False)),
            duplicate_id=payload.get("duplicateId"),
            checksum=payload.get("checksum"),
            width=width,
            height=height,
            live_photo_video_id=live_photo_video_id,
            stack_id=stack_id,
            stack_primary_id=stack_primary_id,
            stack_asset_count=stack_asset_count,
            exif_info=exif,
            raw=payload,
        )


@dataclass(slots=True)
class DuplicateGroup:
    """Cluster returned by GET /api/duplicates."""

    duplicate_id: str
    assets: list[ImmichAsset]
    suggested_keep_asset_ids: list[str]


@dataclass(slots=True)
class AlbumInfo:
    """Immich album summary."""

    id: str
    album_name: str
    asset_count: int = 0
    description: str | None = None


def normalize_api_base_url(raw_url: str) -> str:
    """Normalize a user-supplied Immich URL so all paths sit cleanly under /api."""
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        raise ImmichConfigError(
            "Immich URL is not configured. Pass --url or set IMMICH_URL."
        )
    if not cleaned.startswith(("http://", "https://")):
        raise ImmichConfigError(
            f"Immich URL must start with http:// or https:// (got {raw_url!r})."
        )
    if cleaned.endswith("/api"):
        return cleaned
    return f"{cleaned}/api"


def _as_number(value: Any, caster: type[int] | type[float]) -> Any:
    if value is None or isinstance(value, bool):
        return None
    try:
        return caster(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int | None:
    return _as_number(value, int)


def _as_float(value: Any) -> float | None:
    return _as_number(value, float)


def _extract_error_message(response: httpx.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict):
            msg = data.get("message") or data.get("error")
            if isinstance(msg, list):
                return "; ".join(str(item) for item in msg)
            if msg:
                return str(msg)
    except Exception:
        pass
    text = response.text.strip()
    return text[:240] if text else f"HTTP {response.status_code}"


def _chunked(items: list[str], size: int = 500) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


class ImmichClient:
    """Async REST client targeting Immich API v2 and v3.x."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout: float = 30.0,
        max_retries: int = 3,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_base = normalize_api_base_url(base_url)
        cleaned_key = api_key.strip()
        if not cleaned_key:
            raise ImmichConfigError(
                "Immich API key is not configured. Pass --api-key or set IMMICH_API_KEY."
            )
        self._max_retries = max(0, max_retries)
        self._known_live_photo_video_ids: set[str] = set()
        self._asset_update_method: str = "PATCH"
        self._client = httpx.AsyncClient(
            base_url=self.api_base,
            headers={
                "x-api-key": cleaned_key,
                "Accept": "application/json",
            },
            timeout=httpx.Timeout(timeout),
            follow_redirects=True,
            transport=transport,
        )

    async def __aenter__(self) -> ImmichClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def close(self) -> None:
        await self._client.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        attempt = 0
        while True:
            try:
                response = await self._client.request(
                    method, path, json=json, params=params, headers=headers
                )
            except httpx.TimeoutException as exc:
                if attempt < self._max_retries:
                    attempt += 1
                    await asyncio.sleep(0.4 * (2 ** (attempt - 1)))
                    continue
                raise ImmichConnectionError(
                    f"Timed out talking to Immich at {self.api_base}{path}."
                ) from exc
            except httpx.TransportError as exc:
                if attempt < self._max_retries:
                    attempt += 1
                    await asyncio.sleep(0.4 * (2 ** (attempt - 1)))
                    continue
                raise ImmichConnectionError(
                    f"Could not connect to Immich at {self.api_base}: {exc}"
                ) from exc

            if response.status_code in (401, 403):
                detail = _extract_error_message(response)
                raise ImmichAuthError(
                    f"Immich rejected the API key ({response.status_code}) on {method} {path}: {detail}. "
                    "Verify X-Api-Key permissions (asset.read, asset.update, asset.view, "
                    "duplicate.read, album.create, albumAsset.create, stack.read, stack.create, stack.delete)."
                )

            if response.status_code == 429:
                if attempt < self._max_retries:
                    attempt += 1
                    retry_after = _as_float(response.headers.get("Retry-After"))
                    delay = retry_after if retry_after is not None else 0.75 * (2 ** (attempt - 1))
                    await asyncio.sleep(min(delay, 10.0))
                    continue
                raise ImmichRateLimitError(
                    f"Immich rate limited {method} {path} (HTTP 429) after retries."
                )

            if response.status_code in (502, 503, 504) and attempt < self._max_retries:
                attempt += 1
                await asyncio.sleep(0.5 * (2 ** (attempt - 1)))
                continue

            if response.status_code >= 400:
                raise ImmichApiError(response.status_code, _extract_error_message(response))

            return response

    async def ping(self) -> dict[str, Any]:
        resp = await self._request("GET", "/server/ping")
        return _parse_json_dict(resp, "/server/ping")

    async def get_server_version(self) -> dict[str, Any]:
        try:
            resp = await self._request("GET", "/server/version")
            return _parse_json_dict(resp, "/server/version")
        except ImmichApiError as exc:
            if exc.status_code == 404:
                resp = await self._request("GET", "/server/about")
                return _parse_json_dict(resp, "/server/about")
            raise

    async def get_my_user(self) -> dict[str, Any]:
        resp = await self._request("GET", "/users/me")
        return _parse_json_dict(resp, "/users/me")

    async def _search_metadata_paginated(
        self,
        *,
        flat_fields: dict[str, Any],
        filter_fields: dict[str, Any],
        limit: int | None = None,
        page_size: int = 250,
        with_exif: bool = True,
        include_archived: bool = False,
        with_stacked: bool = False,
    ) -> list[ImmichAsset]:
        """Paginate POST /search/metadata across both v2 flat and v3.2+ filter schemas."""
        collected: list[ImmichAsset] = []
        use_filter_schema = False
        page = 1
        cursor: str | None = None
        seen_tokens: set[str] = set()
        effective_size = max(1, min(page_size, limit or page_size, 1000))

        while True:
            if use_filter_schema:
                filter_obj: dict[str, Any] = {"type": {"eq": "IMAGE"}, **filter_fields}
                if not include_archived:
                    filter_obj["visibility"] = {"eq": "timeline"}
                payload: dict[str, Any] = {
                    "filter": filter_obj,
                    "withExif": with_exif,
                    "size": effective_size,
                }
                if with_stacked:
                    payload["withStacked"] = True
                if cursor is not None:
                    payload["cursor"] = cursor
            else:
                payload = {
                    "type": "IMAGE",
                    "withExif": with_exif,
                    "size": effective_size,
                    "page": page,
                    **flat_fields,
                }
                if with_stacked:
                    payload["withStacked"] = True
                if not include_archived:
                    payload["visibility"] = "timeline"

            try:
                resp = await self._request("POST", "/search/metadata", json=payload)
            except ImmichApiError as exc:
                # Immich v3.2+ may reject deprecated flat fields (page/type/visibility/albumIds) with 400.
                if not use_filter_schema and exc.status_code == 400:
                    use_filter_schema = True
                    cursor = None
                    collected.clear()
                    seen_tokens.clear()
                    continue
                raise

            data = _parse_json_dict(resp, "/search/metadata")
            assets_block = data.get("assets")
            if not isinstance(assets_block, dict):
                raise ImmichApiError(
                    502, "Unexpected /search/metadata payload: missing 'assets' object."
                )

            raw_items = assets_block.get("items") or []
            if not raw_items:
                break

            for item in raw_items:
                asset = self.accept_triage_asset(item, include_archived=include_archived)
                if asset is None:
                    continue
                collected.append(asset)
                if limit is not None and len(collected) >= limit:
                    return collected[:limit]

            next_cursor = assets_block.get("nextCursor")
            next_page = assets_block.get("nextPage")
            if next_cursor:
                token = f"c:{next_cursor}"
                if token in seen_tokens:
                    break
                seen_tokens.add(token)
                cursor = str(next_cursor)
                use_filter_schema = True
            elif next_page is not None:
                token = f"p:{next_page}"
                if token in seen_tokens:
                    break
                seen_tokens.add(token)
                page = int(next_page)
            else:
                break

        return collected

    def accept_triage_asset(
        self, raw_asset: Any, *, include_archived: bool
    ) -> ImmichAsset | None:
        """Parse an API asset, track Live Photo video IDs, and keep non-trashed IMAGE assets only."""
        if not isinstance(raw_asset, dict) or not raw_asset.get("id"):
            return None
        asset = ImmichAsset.from_api(raw_asset)
        if asset.live_photo_video_id:
            self._known_live_photo_video_ids.add(asset.live_photo_video_id)
        if asset.type != "IMAGE" or asset.is_trashed:
            return None
        if not include_archived and (asset.is_archived or asset.visibility != "timeline"):
            return None
        if include_archived and asset.visibility in ("hidden", "locked"):
            return None
        return asset

    async def list_image_assets(
        self,
        *,
        limit: int | None = None,
        page_size: int = 250,
        include_archived: bool = False,
        with_stacked: bool = False,
    ) -> list[ImmichAsset]:
        """Pull photo-only metadata via POST /search/metadata, supporting v2 and v3.2+ schemas."""
        return await self._search_metadata_paginated(
            flat_fields={},
            filter_fields={},
            limit=limit,
            page_size=page_size,
            with_exif=True,
            include_archived=include_archived,
            with_stacked=with_stacked,
        )

    async def list_album_asset_ids(
        self, album_id: str, *, include_archived: bool = True
    ) -> set[str]:
        """Fetch asset IDs belonging to an album via POST /search/metadata."""
        assets = await self._search_metadata_paginated(
            flat_fields={"albumIds": [album_id]},
            filter_fields={"albumIds": {"any": [album_id]}},
            with_exif=False,
            include_archived=include_archived,
        )
        return {a.id for a in assets}

    async def get_duplicates(self, *, include_archived: bool = False) -> list[DuplicateGroup]:
        """Fetch duplicate asset clusters from GET /api/duplicates, keeping IMAGE assets only."""
        resp = await self._request("GET", "/duplicates")
        data = _parse_json_value(resp, "/duplicates")
        if not isinstance(data, list):
            raise ImmichApiError(502, "Unexpected /duplicates response: expected a JSON array.")

        groups: list[DuplicateGroup] = []
        for entry in data:
            if not isinstance(entry, dict):
                continue
            raw_assets = entry.get("assets") or []
            images: list[ImmichAsset] = []
            for raw_asset in raw_assets:
                asset = self.accept_triage_asset(raw_asset, include_archived=include_archived)
                if asset is not None:
                    images.append(asset)
            if len(images) < 2:
                continue
            suggested = [str(x) for x in (entry.get("suggestedKeepAssetIds") or [])]
            groups.append(
                DuplicateGroup(
                    duplicate_id=str(entry.get("duplicateId") or ""),
                    assets=images,
                    suggested_keep_asset_ids=suggested,
                )
            )
        return groups

    async def fetch_thumbnail(self, asset_id: str, size: str = "preview") -> bytes:
        normalized_size = size.strip().lower()
        if normalized_size not in VALID_THUMBNAIL_SIZES:
            allowed = ", ".join(sorted(VALID_THUMBNAIL_SIZES))
            raise ValueError(
                f"Unsupported thumbnail size {size!r}. Must be one of: {allowed}."
            )
        resp = await self._request(
            "GET",
            f"/assets/{asset_id}/thumbnail",
            params={"size": normalized_size},
            headers={"Accept": "image/jpeg,image/webp,image/*"},
        )
        if not resp.content:
            raise ImmichApiError(502, f"Empty thumbnail body returned for asset {asset_id}.")
        return resp.content

    async def fetch_thumbnails_many(
        self,
        asset_ids: list[str],
        *,
        concurrency: int = 12,
        size: str = "preview",
    ) -> dict[str, bytes | Exception]:
        sem = asyncio.Semaphore(max(1, concurrency))
        results: dict[str, bytes | Exception] = {}

        async def _one(asset_id: str) -> None:
            async with sem:
                try:
                    results[asset_id] = await self.fetch_thumbnail(asset_id, size=size)
                except Exception as exc:  # noqa: BLE001 - collect per-asset failures cleanly
                    results[asset_id] = exc

        await asyncio.gather(*(_one(aid) for aid in asset_ids))
        return results

    async def list_albums(self) -> list[AlbumInfo]:
        resp = await self._request("GET", "/albums")
        data = _parse_json_value(resp, "/albums")
        if not isinstance(data, list):
            raise ImmichApiError(502, "Unexpected /albums response: expected a JSON array.")
        return [
            AlbumInfo(
                id=str(a["id"]),
                album_name=str(a.get("albumName") or ""),
                asset_count=int(a.get("assetCount") or 0),
                description=a.get("description"),
            )
            for a in data
            if isinstance(a, dict) and "id" in a
        ]

    async def create_album(
        self,
        album_name: str,
        *,
        asset_ids: list[str] | None = None,
        description: str | None = None,
    ) -> AlbumInfo:
        payload: dict[str, Any] = {"albumName": album_name}
        if asset_ids:
            payload["assetIds"] = asset_ids
        if description:
            payload["description"] = description
        resp = await self._request("POST", "/albums", json=payload)
        data = _parse_json_dict(resp, "POST /albums")
        return AlbumInfo(
            id=str(data["id"]),
            album_name=str(data.get("albumName") or album_name),
            asset_count=int(data.get("assetCount") or len(asset_ids or [])),
            description=data.get("description"),
        )

    async def add_assets_to_album(
        self, album_id: str, asset_ids: list[str]
    ) -> list[dict[str, Any]]:
        if not asset_ids:
            return []
        responses: list[dict[str, Any]] = []
        for chunk in _chunked(asset_ids):
            resp = await self._request(
                "PUT", f"/albums/{album_id}/assets", json={"ids": chunk}
            )
            data = _parse_json_value(resp, f"PUT /albums/{album_id}/assets")
            if isinstance(data, list):
                responses.extend(item for item in data if isinstance(item, dict))
        return responses

    async def ensure_album_and_add(
        self,
        album_name: str,
        asset_ids: list[str],
        *,
        description: str | None = "Staged by immich-triage for review.",
    ) -> AlbumInfo:
        albums = await self.list_albums()
        existing = next((a for a in albums if a.album_name == album_name), None)
        if existing is None:
            initial = asset_ids[:500]
            created = await self.create_album(
                album_name, asset_ids=initial, description=description
            )
            if len(asset_ids) > 500:
                await self.add_assets_to_album(created.id, asset_ids[500:])
            return created
        await self.add_assets_to_album(existing.id, asset_ids)
        return existing

    async def archive_assets(self, asset_ids: list[str]) -> int:
        return await self._bulk_asset_update(asset_ids, {"visibility": "archive"})

    async def restore_assets(self, asset_ids: list[str]) -> int:
        return await self._bulk_asset_update(asset_ids, {"visibility": "timeline"})

    async def _bulk_asset_update(self, asset_ids: list[str], extra: dict[str, Any]) -> int:
        """Update assets via PATCH /assets (Immich v3/v4+), falling back to PUT on v1/v2 servers."""
        if not asset_ids:
            return 0
        for chunk in _chunked(asset_ids):
            try:
                await self._request(self._asset_update_method, "/assets", json={"ids": chunk, **extra})
            except ImmichApiError as exc:
                if self._asset_update_method == "PATCH" and exc.status_code in (404, 405):
                    self._asset_update_method = "PUT"
                    await self._request("PUT", "/assets", json={"ids": chunk, **extra})
                else:
                    raise
        return len(asset_ids)

    def register_live_photo_video_ids(self, video_ids: list[str] | set[str]) -> None:
        """Record known Live Photo companion video IDs so trash_assets refuses them offline too."""
        for vid in video_ids:
            cleaned = str(vid).strip()
            if cleaned:
                self._known_live_photo_video_ids.add(cleaned)

    async def trash_assets(self, asset_ids: list[str], *, confirm: bool = False) -> int:
        """Move assets to Immich Trash (force=False). Requires explicit confirm=True."""
        if not confirm:
            raise ValueError("Refusing to trash assets without confirm=True.")
        companion_hits = [aid for aid in asset_ids if aid in self._known_live_photo_video_ids]
        if companion_hits:
            raise ValueError(
                f"Refusing to pass Live Photo companion video ID(s) into trash_assets: {companion_hits}"
            )
        return await self._bulk_asset_request("DELETE", asset_ids, {"force": False})

    async def search_stacks(
        self, *, primary_asset_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Retrieve stacks via GET /stacks, optionally filtered by primaryAssetId."""
        params = {"primaryAssetId": primary_asset_id.strip()} if primary_asset_id else None
        resp = await self._request("GET", "/stacks", params=params)
        data = _parse_json_value(resp, "GET /stacks")
        if not isinstance(data, list):
            raise ImmichApiError(502, "Unexpected GET /stacks response: expected a JSON array.")
        return [item for item in data if isinstance(item, dict)]

    async def create_stack(self, asset_ids: list[str]) -> dict[str, Any]:
        """Create a native Immich stack via POST /stacks with assetIds[0] as primaryAssetId."""
        ordered = list(dict.fromkeys(str(aid).strip() for aid in asset_ids if str(aid).strip()))
        if len(ordered) < 2:
            raise ValueError(
                f"Creating a stack requires at least 2 distinct asset IDs (got {len(ordered)})."
            )
        resp = await self._request("POST", "/stacks", json={"assetIds": ordered})
        return _parse_json_dict(resp, "POST /stacks")

    async def get_stack(self, stack_id: str) -> dict[str, Any]:
        """Fetch stack membership and primaryAssetId via GET /stacks/{id}."""
        cleaned = stack_id.strip()
        if not cleaned:
            raise ValueError("stack_id must not be empty.")
        resp = await self._request("GET", f"/stacks/{cleaned}")
        return _parse_json_dict(resp, f"GET /stacks/{cleaned}")

    async def update_stack(self, stack_id: str, *, primary_asset_id: str) -> dict[str, Any]:
        """Update an existing stack's primaryAssetId via PATCH /stacks/{id}."""
        cleaned_sid = stack_id.strip()
        cleaned_pid = primary_asset_id.strip()
        if not cleaned_sid or not cleaned_pid:
            raise ValueError("stack_id and primary_asset_id must not be empty.")
        resp = await self._request(
            "PATCH", f"/stacks/{cleaned_sid}", json={"primaryAssetId": cleaned_pid}
        )
        return _parse_json_dict(resp, f"PATCH /stacks/{cleaned_sid}")

    async def delete_stack(self, stack_id: str) -> None:
        """Delete one Immich stack via DELETE /stacks/{id} without removing underlying assets."""
        cleaned = stack_id.strip()
        if not cleaned:
            raise ValueError("stack_id must not be empty.")
        await self._request("DELETE", f"/stacks/{cleaned}")

    async def delete_stacks(self, stack_ids: list[str]) -> int:
        """Bulk delete Immich stacks via DELETE /stacks, falling back per ID if 404/405."""
        cleaned = list(dict.fromkeys(str(sid).strip() for sid in stack_ids if str(sid).strip()))
        if not cleaned:
            return 0
        for chunk in _chunked(cleaned):
            try:
                await self._request("DELETE", "/stacks", json={"ids": chunk})
            except ImmichApiError as exc:
                if exc.status_code not in (404, 405):
                    raise
                for sid in chunk:
                    try:
                        await self.delete_stack(sid)
                    except ImmichApiError as single_exc:
                        if single_exc.status_code != 404:
                            raise
        return len(cleaned)

    async def _bulk_asset_request(
        self, method: str, asset_ids: list[str], extra: dict[str, Any]
    ) -> int:
        if not asset_ids:
            return 0
        for chunk in _chunked(asset_ids):
            await self._request(method, "/assets", json={"ids": chunk, **extra})
        return len(asset_ids)


def _parse_json_value(response: httpx.Response, label: str) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise ImmichApiError(502, f"Invalid JSON returned by {label}.") from exc


def _parse_json_dict(response: httpx.Response, label: str) -> dict[str, Any]:
    data = _parse_json_value(response, label)
    if not isinstance(data, dict):
        raise ImmichApiError(502, f"Unexpected JSON type from {label}: expected object.")
    return data
