"""Typed async Immich REST API v2/v3/v4+ client with bounded concurrency and retry handling."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from typing import Any

import httpx

VALID_THUMBNAIL_SIZES = frozenset({"thumbnail", "preview", "fullsize"})
MAX_SAME_ORIGIN_REDIRECTS = 5


class ImmichError(Exception):
    """Base error for Immich API and transport failures."""


class ImmichConfigError(ImmichError):
    """Raised when Immich URL or API key is missing or malformed."""


class ImmichConnectionError(ImmichError):
    """Raised when the Immich server cannot be reached or times out."""


class ImmichAuthError(ImmichError):
    """Raised on 401 authentication failure or 403 missing API key permissions."""

    def __init__(self, message: str, *, status_code: int = 401) -> None:
        self.status_code = status_code
        super().__init__(message)


class ImmichPermissionError(ImmichAuthError):
    """Raised on HTTP 403 when the API key is valid but lacks a required scope."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=403)


class ImmichRateLimitError(ImmichError):
    """Raised when rate limits (429) persist past retry attempts."""


class ImmichApiError(ImmichError):
    """Raised on unexpected 4xx/5xx responses from Immich."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        self.message = message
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
    latitude: float | None = None
    longitude: float | None = None
    rating: int | None = None

    @classmethod
    def from_api(cls, payload: dict[str, Any] | None) -> ExifInfo:
        if not isinstance(payload, dict):
            return cls()
        lat = _as_valid_coord(payload.get("latitude"), limit=90.0)
        lon = _as_valid_coord(payload.get("longitude"), limit=180.0)
        if lat is None or lon is None:
            lat = lon = None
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
            latitude=lat,
            longitude=lon,
            rating=_as_valid_rating(payload.get("rating")),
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
    tags: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def tag_ids(self) -> list[str]:
        return list(
            dict.fromkeys(
                str(t["id"]).strip()
                for t in self.tags
                if isinstance(t, dict) and str(t.get("id") or "").strip()
            )
        )

    @property
    def description(self) -> str | None:
        raw_desc = self.exif_info.description
        if isinstance(raw_desc, str) and raw_desc.strip():
            return raw_desc
        return None

    @property
    def rating(self) -> int | None:
        return self.exif_info.rating

    @property
    def latitude(self) -> float | None:
        return self.exif_info.latitude

    @property
    def longitude(self) -> float | None:
        return self.exif_info.longitude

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

        raw_tags = payload.get("tags")
        tags = (
            [item for item in raw_tags if isinstance(item, dict) and item.get("id")]
            if isinstance(raw_tags, list)
            else []
        )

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
            is_trashed=bool(payload.get("isTrashed", False) or payload.get("trashedAt")),
            duplicate_id=payload.get("duplicateId"),
            checksum=payload.get("checksum"),
            width=width,
            height=height,
            live_photo_video_id=live_photo_video_id,
            stack_id=stack_id,
            stack_primary_id=stack_primary_id,
            stack_asset_count=stack_asset_count,
            exif_info=exif,
            tags=tags,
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
    try:
        parsed = httpx.URL(cleaned)
    except httpx.InvalidURL as exc:
        raise ImmichConfigError(f"Immich URL is malformed (got {raw_url!r}).") from exc
    if not parsed.host:
        raise ImmichConfigError(f"Immich URL must include a host (got {raw_url!r}).")
    if cleaned.endswith("/api"):
        return cleaned
    return f"{cleaned}/api"


def _url_origin(url: httpx.URL) -> tuple[str, str, int | None]:
    scheme = url.scheme.lower()
    host = url.host.lower()
    port = url.port
    if port is None:
        if scheme == "http":
            port = 80
        elif scheme == "https":
            port = 443
    return (scheme, host, port)


def _resolve_same_origin_redirect(
    request_url: httpx.URL,
    location: str,
    expected_origin: tuple[str, str, int | None],
) -> httpx.URL | None:
    """Resolve a redirect Location against request_url, returning it only if same-origin."""
    if not location or "\\" in location or any(ord(ch) < 32 for ch in location):
        return None
    try:
        target = request_url.join(location)
    except (httpx.InvalidURL, ValueError):
        return None
    if target.userinfo or not target.host:
        return None
    if _url_origin(target) != expected_origin:
        return None
    return target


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


def _as_valid_coord(value: Any, *, limit: float) -> float | None:
    num = _as_float(value)
    if num is None or not math.isfinite(num) or abs(num) > limit:
        return None
    return num


def _as_valid_rating(value: Any) -> int | None:
    """Parse Immich v3/v4 asset rating: [1..5] (starred), -1 (rejected), or None (0 is invalid)."""
    num = _as_int(value)
    if num is None or num == 0 or num < -1 or num > 5:
        return None
    return num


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


def _should_fallback_patch_to_put(method: str, exc: ImmichApiError) -> bool:
    """Return True only when a PATCH endpoint is absent on older Immich servers."""
    return method == "PATCH" and (
        exc.status_code == 405
        or (exc.status_code == 404 and "cannot patch" in exc.message.lower())
    )


class ImmichClient:
    """Async REST client targeting Immich API v4.0+ with v2/v3 compatibility."""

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
        self._origin = _url_origin(httpx.URL(self.api_base))
        cleaned_key = api_key.strip()
        if not cleaned_key:
            raise ImmichConfigError(
                "Immich API key is not configured. Pass --api-key or set IMMICH_API_KEY."
            )
        self._max_retries = max(0, max_retries)
        self._known_live_photo_video_ids: set[str] = set()
        self._asset_update_method: str = "PATCH"
        self._single_asset_update_method: str = "PATCH"
        self._search_schema_mode: str | None = None
        self._client = httpx.AsyncClient(
            base_url=self.api_base,
            headers={
                "x-api-key": cleaned_key,
                "Accept": "application/json",
            },
            timeout=httpx.Timeout(timeout),
            # httpx forwards custom headers like x-api-key across cross-origin redirects.
            follow_redirects=False,
            transport=transport,
        )

    @property
    def search_schema_mode(self) -> str:
        """Detected /search/metadata schema mode ('v4_filter', 'legacy_flat', or 'unknown')."""
        return self._search_schema_mode or "unknown"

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
        upper_method = method.upper()
        current_url: str | httpx.URL = path
        current_params: dict[str, Any] | None = params
        current_json: Any = json
        attempt = 0
        redirects = 0
        while True:
            try:
                response = await self._client.request(
                    upper_method,
                    current_url,
                    json=current_json,
                    params=current_params,
                    headers=headers,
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

            if response.is_redirect:
                location = response.headers.get("location", "").strip()
                if upper_method == "GET" and location:
                    next_url = _resolve_same_origin_redirect(
                        response.request.url, location, self._origin
                    )
                    if next_url is not None:
                        if redirects < MAX_SAME_ORIGIN_REDIRECTS:
                            redirects += 1
                            current_url = next_url
                            current_params = None
                            current_json = None
                            continue
                        raise ImmichApiError(
                            response.status_code,
                            f"Immich exceeded {MAX_SAME_ORIGIN_REDIRECTS} same-origin redirects "
                            f"(last Location: {location}) on {upper_method} {path}.",
                        )
                target = f" to {location}" if location else ""
                if upper_method != "GET":
                    reason = (
                        "Point IMMICH_URL at the final Immich URL; "
                        "redirects are not followed on non-GET requests when sending x-api-key."
                    )
                elif not location:
                    reason = (
                        "Point IMMICH_URL at the final Immich URL; "
                        "redirect response is missing a Location header and cannot be followed when sending x-api-key."
                    )
                else:
                    reason = (
                        "Point IMMICH_URL at the final Immich URL; "
                        "cross-origin redirects are not followed when sending x-api-key."
                    )
                raise ImmichApiError(
                    response.status_code,
                    f"Immich returned a redirect (HTTP {response.status_code}){target} on {upper_method} {path}. "
                    f"{reason}",
                )

            if response.status_code == 401:
                detail = _extract_error_message(response)
                raise ImmichAuthError(
                    f"Immich authentication failed (HTTP 401) on {upper_method} {path}: {detail}. "
                    "The API key is invalid or revoked; verify IMMICH_API_KEY.",
                    status_code=401,
                )

            if response.status_code == 403:
                detail = _extract_error_message(response)
                raise ImmichPermissionError(
                    f"Immich API key lacks required permission (HTTP 403) on {upper_method} {path}: {detail}. "
                    "The key is valid, but missing required scopes (e.g. asset.read, asset.update, "
                    "album.read, albumAsset.create, tag.read, tag.asset, stack.create)."
                )

            if response.status_code == 429:
                if attempt < self._max_retries:
                    attempt += 1
                    retry_after = _as_float(response.headers.get("Retry-After"))
                    delay = retry_after if retry_after is not None else 0.75 * (2 ** (attempt - 1))
                    await asyncio.sleep(min(delay, 10.0))
                    continue
                raise ImmichRateLimitError(
                    f"Immich rate limited {upper_method} {path} (HTTP 429) after retries."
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

    async def get_server_features(self) -> dict[str, Any]:
        """Fetch server feature flags via GET /server/features, returning {} on 404/405."""
        try:
            resp = await self._request("GET", "/server/features")
            return _parse_json_dict(resp, "/server/features")
        except ImmichApiError as exc:
            if exc.status_code in (404, 405):
                return {}
            raise

    async def get_my_user(self) -> dict[str, Any]:
        resp = await self._request("GET", "/users/me")
        return _parse_json_dict(resp, "/users/me")

    async def probe_search_schema(self) -> str:
        """Issue a minimal 1-item search to detect whether the server uses v4 filter or legacy flat schema."""
        await self._search_metadata_paginated(
            flat_fields={},
            filter_fields={},
            limit=1,
            page_size=1,
            with_exif=False,
            include_archived=False,
        )
        return self.search_schema_mode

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
        """Paginate POST /search/metadata preferring v4 structured filter + cursor, falling back to legacy flat on page-1 400."""
        collected: list[ImmichAsset] = []
        use_filter_schema = True
        page = 1
        cursor: str | None = None
        seen_tokens: set[str] = set()
        effective_size = max(1, min(page_size, limit or page_size, 1000))

        while True:
            if use_filter_schema:
                # Immich v4.0.1 searchAssetBuilder omits implicit trashed/locked guards, so set them explicitly.
                filter_obj: dict[str, Any] = {
                    "type": {"eq": "IMAGE"},
                    "trashedAt": {"eq": None},
                    "visibility": {"ne": "locked"} if include_archived else {"eq": "timeline"},
                    **filter_fields,
                }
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
                # Legacy v2/early-v3 servers reject structured `filter` with 400; fall back only on page 1.
                if use_filter_schema and cursor is None and page == 1 and exc.status_code == 400:
                    use_filter_schema = False
                    page = 1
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

            next_cursor = assets_block.get("nextCursor")
            raw_next_page = assets_block.get("nextPage")
            next_page = _as_int(raw_next_page) if raw_next_page not in (None, "") else None

            # If a legacy server silently ignored unknown `filter` instead of 400ing and returned
            # legacy offset pagination (`nextPage` without `nextCursor`, even on a single page
            # where `nextPage` is null), discard the unfiltered items and re-run page 1 flat.
            is_legacy_shape = (next_page is not None and not next_cursor) or (
                "nextPage" in assets_block and "nextCursor" not in assets_block
            )
            if use_filter_schema and cursor is None and page == 1 and is_legacy_shape:
                self._search_schema_mode = "legacy_flat"
                use_filter_schema = False
                page = 1
                collected.clear()
                seen_tokens.clear()
                continue

            if use_filter_schema:
                self._search_schema_mode = "v4_filter"
            else:
                self._search_schema_mode = "legacy_flat"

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

            if next_cursor:
                token = f"c:{next_cursor}"
                if token in seen_tokens:
                    break
                seen_tokens.add(token)
                cursor = str(next_cursor)
                use_filter_schema = True
            elif next_page is not None and next_page > 0:
                token = f"p:{next_page}"
                if token in seen_tokens:
                    break
                seen_tokens.add(token)
                page = next_page
                use_filter_schema = False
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
        content_type = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type in ("text/html", "application/xhtml+xml"):
            raise ImmichApiError(
                502,
                f"Unexpected HTML response ({content_type}) when fetching {normalized_size} image for asset {asset_id}.",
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

    async def get_asset(self, asset_id: str) -> ImmichAsset:
        """Fetch full asset metadata (including tags, exifInfo.description, isFavorite) via GET /assets/{id}."""
        cleaned = asset_id.strip()
        if not cleaned:
            raise ValueError("asset_id must not be empty.")
        resp = await self._request("GET", f"/assets/{cleaned}")
        data = _parse_json_dict(resp, f"GET /assets/{cleaned}")
        asset = ImmichAsset.from_api(data)
        if asset.live_photo_video_id:
            self._known_live_photo_video_ids.add(asset.live_photo_video_id)
        return asset

    async def patch_asset(self, asset_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Update one asset via PATCH /assets/{id}, falling back to PUT only on 405 or 404 'Cannot PATCH'."""
        cleaned = asset_id.strip()
        if not cleaned:
            raise ValueError("asset_id must not be empty.")
        body = dict(payload)
        if "description" in body and isinstance(body["description"], str) and not body["description"].strip():
            # Immich v4 deprecates empty strings in favor of null for cleared descriptions.
            body["description"] = None
        if "rating" in body and body["rating"] == 0:
            # Immich v3/v4 rejects rating=0; null clears rating.
            body["rating"] = None

        path = f"/assets/{cleaned}"
        try:
            resp = await self._request(self._single_asset_update_method, path, json=body)
        except ImmichApiError as exc:
            if not _should_fallback_patch_to_put(self._single_asset_update_method, exc):
                raise
            self._single_asset_update_method = "PUT"
            resp = await self._request("PUT", path, json=body)

        if not resp.content:
            return {}
        return _parse_json_dict(resp, f"{self._single_asset_update_method} {path}")

    async def add_tags_to_asset(
        self,
        tag_ids: list[str],
        asset_id: str,
        *,
        strict: bool = False,
    ) -> dict[str, Any]:
        """Attach tag_ids to asset_id via PUT /tags/{tag_id}/assets with graceful 403/404 degradation."""
        cleaned_asset = asset_id.strip()
        if not cleaned_asset:
            raise ValueError("asset_id must not be empty.")
        cleaned_tags = list(dict.fromkeys(str(tid).strip() for tid in tag_ids if str(tid).strip()))
        if not cleaned_tags:
            return {"attached": [], "skipped": [], "warnings": []}

        attached: list[str] = []
        skipped: list[str] = []
        warnings: list[str] = []

        for idx, tag_id in enumerate(cleaned_tags):
            try:
                tag_failed_error: str | None = None
                for chunk in _chunked([cleaned_asset]):
                    resp = await self._request("PUT", f"/tags/{tag_id}/assets", json={"ids": chunk})
                    if resp.content:
                        data = _parse_json_value(resp, f"PUT /tags/{tag_id}/assets")
                        if isinstance(data, list):
                            for entry in data:
                                if (
                                    isinstance(entry, dict)
                                    and str(entry.get("id") or "") == cleaned_asset
                                    and entry.get("success") is False
                                    and str(entry.get("error") or "").lower() != "duplicate"
                                ):
                                    tag_failed_error = str(entry.get("error") or "unknown")
                                    break
                if tag_failed_error is not None:
                    if strict:
                        if tag_failed_error == "no_permission":
                            raise ImmichPermissionError(
                                f"Failed attaching tag {tag_id} to {cleaned_asset}: {tag_failed_error}"
                            )
                        raise ImmichApiError(
                            400,
                            f"Failed attaching tag {tag_id} to {cleaned_asset}: {tag_failed_error}",
                        )
                    skipped.append(tag_id)
                    warnings.append(
                        f"Skipped attaching tag {tag_id}: server reported '{tag_failed_error}'."
                    )
                else:
                    attached.append(tag_id)
            except ImmichPermissionError:
                if strict:
                    raise
                skipped.extend(cleaned_tags[idx:])
                warnings.append(
                    "Skipped attaching tag(s): API key lacks tag.asset permission (HTTP 403)."
                )
                break
            except ImmichApiError as exc:
                if exc.status_code not in (404, 405, 501) or strict:
                    raise
                if exc.status_code in (405, 501) or "cannot put" in exc.message.lower():
                    skipped.extend(cleaned_tags[idx:])
                    warnings.append(
                        f"Skipped attaching tag(s): Immich server does not expose PUT /tags/{{id}}/assets (HTTP {exc.status_code})."
                    )
                    break
                skipped.append(tag_id)
                warnings.append(f"Skipped missing tag {tag_id} (HTTP 404).")

        return {"attached": attached, "skipped": skipped, "warnings": warnings}

    async def list_albums(self, *, asset_id: str | None = None) -> list[AlbumInfo]:
        params = {"assetId": asset_id.strip()} if asset_id and asset_id.strip() else None
        resp = await self._request("GET", "/albums", params=params)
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

    async def list_asset_albums(self, asset_id: str) -> list[AlbumInfo]:
        """List albums containing asset_id via GET /albums?assetId={id}."""
        cleaned = asset_id.strip()
        if not cleaned:
            raise ValueError("asset_id must not be empty.")
        return await self.list_albums(asset_id=cleaned)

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
        """Update assets via PATCH /assets (Immich v3/v4+), falling back to PUT only on 405 or 404 'Cannot PATCH'."""
        if not asset_ids:
            return 0
        for chunk in _chunked(asset_ids):
            try:
                await self._request(self._asset_update_method, "/assets", json={"ids": chunk, **extra})
            except ImmichApiError as exc:
                if _should_fallback_patch_to_put(self._asset_update_method, exc):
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
