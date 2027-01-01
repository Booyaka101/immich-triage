"""Unit and integration tests for the Immich REST API v2/v3 async client."""

from __future__ import annotations

import httpx
import pytest

from immich_triage.client import (
    ImmichApiError,
    ImmichAuthError,
    ImmichClient,
    ImmichConfigError,
    ImmichConnectionError,
    ImmichRateLimitError,
    normalize_api_base_url,
)
from tests.fixtures import make_immich_asset_dto, make_sharp_portrait_jpeg
from tests.mock_immich import MockImmichState, create_mock_immich_app


def test_normalize_api_base_url() -> None:
    assert normalize_api_base_url("http://localhost:2283") == "http://localhost:2283/api"
    assert normalize_api_base_url("http://localhost:2283/") == "http://localhost:2283/api"
    assert normalize_api_base_url("https://photos.example.com/api/") == "https://photos.example.com/api"
    with pytest.raises(ImmichConfigError):
        normalize_api_base_url("")
    with pytest.raises(ImmichConfigError):
        normalize_api_base_url("localhost:2283")


@pytest.mark.asyncio
async def test_client_filters_videos_and_paginates_v2_and_v3() -> None:
    state = MockImmichState(
        assets=[
            make_immich_asset_dto("a1", asset_type="IMAGE", file_name="p1.jpg"),
            make_immich_asset_dto("v1", asset_type="VIDEO", file_name="clip.mp4"),
            make_immich_asset_dto("a2", asset_type="IMAGE", file_name="p2.jpg"),
            make_immich_asset_dto("a3", asset_type="IMAGE", file_name="p3.jpg"),
            make_immich_asset_dto("a4", asset_type="IMAGE", file_name="old.jpg", visibility="archive"),
            make_immich_asset_dto("a5", asset_type="IMAGE", file_name="secret.jpg", visibility="locked"),
        ]
    )
    app = create_mock_immich_app(state)

    async with ImmichClient(
        "http://mock.local",
        state.api_key,
        transport=httpx.ASGITransport(app=app),
    ) as client:
        v2_imgs = await client.list_image_assets(page_size=2)
        assert [a.id for a in v2_imgs] == ["a1", "a2", "a3"]

        # Switch mock server to strict v3.2+ SearchFilter + cursor mode
        state.require_v3_filter = True
        v3_imgs = await client.list_image_assets(page_size=2)
        assert [a.id for a in v3_imgs] == ["a1", "a2", "a3"]

        v3_all = await client.list_image_assets(page_size=2, include_archived=True)
        assert [a.id for a in v3_all] == ["a1", "a2", "a3", "a4"]


@pytest.mark.asyncio
async def test_client_auth_rate_limit_and_actions() -> None:
    jpg = make_sharp_portrait_jpeg()
    state = MockImmichState(
        assets=[
            make_immich_asset_dto("11111111-1111-4111-8111-111111111111"),
            make_immich_asset_dto("22222222-2222-4222-8222-222222222222"),
        ],
        thumbnails={"11111111-1111-4111-8111-111111111111": jpg},
        duplicate_groups=[
            {
                "duplicateId": "dup-1",
                "assetIds": [
                    "11111111-1111-4111-8111-111111111111",
                    "22222222-2222-4222-8222-222222222222",
                ],
            }
        ],
    )
    app = create_mock_immich_app(state)
    transport = httpx.ASGITransport(app=app)

    async with ImmichClient("http://mock.local", "wrong-key", transport=transport) as bad_client:
        with pytest.raises(ImmichAuthError):
            await bad_client.get_my_user()

    state.fail_next_rate_limit = 2
    async with ImmichClient(
        "http://mock.local", state.api_key, transport=transport, max_retries=3
    ) as client:
        assets = await client.list_image_assets()
        assert len(assets) == 2

        state.fail_next_rate_limit = 5
        with pytest.raises(ImmichRateLimitError):
            await client.list_image_assets()

        dups = await client.get_duplicates()
        assert len(dups) == 1 and dups[0].duplicate_id == "dup-1"

        thumbs = await client.fetch_thumbnails_many(
            ["11111111-1111-4111-8111-111111111111", "missing-id"], concurrency=2
        )
        assert thumbs["11111111-1111-4111-8111-111111111111"] == jpg
        assert isinstance(thumbs["missing-id"], ImmichApiError)

        # fetch_thumbnail validates size in {'thumbnail', 'preview', 'fullsize'}
        full_jpg = await client.fetch_thumbnail(
            "11111111-1111-4111-8111-111111111111", size="fullsize"
        )
        assert full_jpg == jpg
        assert any(
            req[1] == "/api/assets/11111111-1111-4111-8111-111111111111/thumbnail?size=fullsize"
            for req in state.recorded_requests
        )
        with pytest.raises(ValueError, match="Unsupported thumbnail size"):
            await client.fetch_thumbnail("11111111-1111-4111-8111-111111111111", size="original")

        alb = await client.ensure_album_and_add(
            "Triage: Review", ["22222222-2222-4222-8222-222222222222"]
        )
        assert alb.album_name == "Triage: Review"
        assert state.album_assets[alb.id] == ["22222222-2222-4222-8222-222222222222"]

        state.require_v3_filter = True
        alb_members = await client.list_album_asset_ids(alb.id)
        assert alb_members == {"22222222-2222-4222-8222-222222222222"}
        state.require_v3_filter = False

        await client.archive_assets(["22222222-2222-4222-8222-222222222222"])
        assert state.assets[1]["visibility"] == "archive"

        with pytest.raises(ValueError, match="confirm=True"):
            await client.trash_assets(["22222222-2222-4222-8222-222222222222"])

        await client.trash_assets(["22222222-2222-4222-8222-222222222222"], confirm=True)
        assert state.assets[1]["isTrashed"] is True
        delete_reqs = [r for r in state.recorded_requests if r[0] == "DELETE"]
        assert delete_reqs[-1][2]["force"] is False


@pytest.mark.asyncio
async def test_client_stack_crud_and_live_photo_safety() -> None:
    a1 = "11111111-1111-4111-8111-111111111101"
    a2 = "11111111-1111-4111-8111-111111111102"
    a3 = "11111111-1111-4111-8111-111111111103"
    lp_vid = "99999999-9999-4999-8999-999999999901"

    dto1 = make_immich_asset_dto(
        a1,
        file_name="IMG_01.heic",
        live_photo_video_id=lp_vid,
        stack_id="stk-existing",
        stack_primary_id=a1,
        stack_asset_count=2,
    )
    dto2 = make_immich_asset_dto(a2, file_name="IMG_02.heic")
    # Also test top-level stackId fallback format
    dto2["stackId"] = "stk-top-only"
    dto3 = make_immich_asset_dto(a3, file_name="IMG_03.heic")
    dto_vid = make_immich_asset_dto(lp_vid, asset_type="VIDEO", file_name="IMG_01.mov")

    state = MockImmichState(
        assets=[dto1, dto2, dto3, dto_vid],
        duplicate_groups=[{"duplicateId": "dup-lp", "assetIds": [a1, a2]}],
    )
    app = create_mock_immich_app(state)

    async with ImmichClient(
        "http://mock.local",
        state.api_key,
        transport=httpx.ASGITransport(app=app),
    ) as client:
        imgs = await client.list_image_assets()
        by_id = {a.id: a for a in imgs}
        assert lp_vid not in by_id
        assert by_id[a1].live_photo_video_id == lp_vid
        assert by_id[a1].stack_id == "stk-existing"
        assert by_id[a1].stack_primary_id == a1
        assert by_id[a2].stack_id == "stk-top-only"

        dups = await client.get_duplicates()
        assert len(dups) == 1
        assert dups[0].assets[0].live_photo_video_id == lp_vid

        # Known Live Photo companion video ID must never enter trash_assets
        with pytest.raises(ValueError, match="Live Photo companion video"):
            await client.trash_assets([lp_vid], confirm=True)

        # create_stack validates >= 2 distinct asset IDs and sets assetIds[0] as primary
        with pytest.raises(ValueError, match="at least 2"):
            await client.create_stack([a2])
        with pytest.raises(ValueError, match="at least 2"):
            await client.create_stack([a2, a2])

        created = await client.create_stack([a3, a2])
        assert created["primaryAssetId"] == a3
        sid = created["id"]
        assert sid in state.stacks

        # Delete single stack
        await client.delete_stack(sid)
        assert sid not in state.stacks

        # Create two stacks and bulk-delete via delete_stacks
        s1 = await client.create_stack([a3, a2])
        s2 = await client.create_stack([a1, a3])
        listed = await client.search_stacks(primary_asset_id=a1)
        assert len(listed) == 1 and listed[0]["id"] == s2["id"]
        updated = await client.update_stack(s2["id"], primary_asset_id=a3)
        assert updated["primaryAssetId"] == a3
        deleted_count = await client.delete_stacks([s1["id"], s2["id"]])
        assert deleted_count == 2
        assert state.stacks == {}
        assert await client.delete_stacks([]) == 0

        # Verify with_stacked=True exposes non-primary stacked child assets when hidden by default
        await client.create_stack([a1, a2])
        state.hide_non_primary_stacked = True
        without_children = await client.list_image_assets()
        assert a2 not in {a.id for a in without_children}
        with_children = await client.list_image_assets(with_stacked=True)
        assert {a1, a2, a3}.issubset({a.id for a in with_children})

    # Verify register_live_photo_video_ids protects fresh clients before any search call
    # and PATCH /assets -> PUT /assets fallback works on legacy Immich servers.
    state.allow_patch_assets = False
    async with ImmichClient(
        "http://mock.local",
        state.api_key,
        transport=httpx.ASGITransport(app=app),
    ) as fresh_client:
        fresh_client.register_live_photo_video_ids([lp_vid])
        with pytest.raises(ValueError, match="Live Photo companion video"):
            await fresh_client.trash_assets([lp_vid], confirm=True)
        await fresh_client.archive_assets([a3])
        assert any(r[0] == "PUT" and r[1] == "/api/assets" for r in state.recorded_requests)
        await fresh_client.restore_assets([a3])
        assert state.assets[2]["visibility"] == "timeline"

    # Bulk DELETE /stacks returning 404/405 falls back per-ID and ignores missing stacks
    calls: list[tuple[str, str]] = []

    def _delete_fallback(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, req.url.path))
        if req.method == "DELETE" and req.url.path == "/api/stacks":
            return httpx.Response(404, json={"message": "Not found"})
        if req.method == "DELETE" and req.url.path == "/api/stacks/missing-stk":
            return httpx.Response(404, json={"message": "Already removed"})
        return httpx.Response(204)

    async with ImmichClient(
        "http://mock.local",
        state.api_key,
        transport=httpx.MockTransport(_delete_fallback),
        max_retries=0,
    ) as fallback_client:
        count = await fallback_client.delete_stacks(["stk-live", "missing-stk"])
        assert count == 2
        assert calls == [
            ("DELETE", "/api/stacks"),
            ("DELETE", "/api/stacks/stk-live"),
            ("DELETE", "/api/stacks/missing-stk"),
        ]


@pytest.mark.asyncio
async def test_client_connection_error() -> None:
    def _fail(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    async with ImmichClient(
        "http://127.0.0.1:9",
        "key",
        transport=httpx.MockTransport(_fail),
        max_retries=0,
    ) as client:
        with pytest.raises(ImmichConnectionError):
            await client.ping()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "location"),
    [
        (301, "https://other.host/api/server/ping"),
        (302, "https://other.host/login"),
        (307, "https://other.host/sso"),
        (302, None),
    ],
)
async def test_client_rejects_redirects_without_forwarding_api_key(
    status_code: int, location: str | None
) -> None:
    seen_requests: list[httpx.Request] = []

    def _redirect(req: httpx.Request) -> httpx.Response:
        seen_requests.append(req)
        headers = {"Location": location} if location else {}
        return httpx.Response(status_code, headers=headers)

    async with ImmichClient(
        "http://immich.local",
        "secret-api-key",
        transport=httpx.MockTransport(_redirect),
        max_retries=2,
    ) as client:
        with pytest.raises(ImmichApiError) as exc_info:
            await client.ping()

    assert exc_info.value.status_code == status_code
    msg = exc_info.value.message
    assert "IMMICH_URL" in msg
    assert "x-api-key" in msg
    if location:
        assert location in msg
    assert len(seen_requests) == 1
    assert str(seen_requests[0].url) == "http://immich.local/api/server/ping"


@pytest.mark.asyncio
async def test_bulk_patch_assets_fallback_is_strict() -> None:
    # A 404 without "cannot patch" (e.g. missing asset ID) must propagate and keep PATCH active.
    calls: list[tuple[str, str]] = []

    def _missing_asset_404(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, req.url.path))
        return httpx.Response(404, json={"message": "Asset not found"})

    async with ImmichClient(
        "http://immich.local",
        "secret-api-key",
        transport=httpx.MockTransport(_missing_asset_404),
        max_retries=0,
    ) as client:
        with pytest.raises(ImmichApiError) as exc_info:
            await client.archive_assets(["missing-id"])
        assert exc_info.value.status_code == 404
        assert client._asset_update_method == "PATCH"
        with pytest.raises(ImmichApiError):
            await client.restore_assets(["missing-id"])
        assert client._asset_update_method == "PATCH"

    assert calls == [("PATCH", "/api/assets"), ("PATCH", "/api/assets")]

    # Both 405 and 404 "Cannot PATCH /api/assets" fall back to PUT /api/assets.
    for status_code, message in [
        (405, "Method Not Allowed"),
        (404, "Cannot PATCH /api/assets"),
    ]:
        fb_calls: list[tuple[str, str]] = []

        def _legacy_server(
            req: httpx.Request,
            _code: int = status_code,
            _msg: str = message,
            _calls: list[tuple[str, str]] = fb_calls,
        ) -> httpx.Response:
            _calls.append((req.method, req.url.path))
            if req.method == "PATCH":
                return httpx.Response(_code, json={"message": _msg})
            return httpx.Response(204)

        async with ImmichClient(
            "http://immich.local",
            "secret-api-key",
            transport=httpx.MockTransport(_legacy_server),
            max_retries=0,
        ) as fb_client:
            count = await fb_client.archive_assets(["asset-1"])
            assert count == 1
            assert fb_client._asset_update_method == "PUT"
            await fb_client.restore_assets(["asset-1"])

        assert fb_calls == [
            ("PATCH", "/api/assets"),
            ("PUT", "/api/assets"),
            ("PUT", "/api/assets"),
        ]
