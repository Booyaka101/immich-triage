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
