"""Tests for Immich v4.0+ native API compatibility and winner metadata preservation."""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from immich_triage.cli import app as cli_app
from immich_triage.client import (
    ImmichApiError,
    ImmichAuthError,
    ImmichClient,
    ImmichPermissionError,
)
from immich_triage.config import resolve_settings
from immich_triage.db import AssetScoreRecord, BurstGroupRecord, BurstMemberRecord, TriageDB
from immich_triage.pipeline import (
    AssetMetadataSnapshot,
    apply_metadata_merge,
    execute_triage_action,
    plan_metadata_merge,
    run_scan,
)
from immich_triage.server import create_app
from tests.fixtures import (
    make_immich_asset_dto,
    make_motion_blurred_jpeg,
    make_sharp_portrait_jpeg,
)
from tests.mock_immich import MockImmichState, create_mock_immich_app

CACHED_FACE_MODEL = (
    Path(__file__).resolve().parent.parent / ".triage-data" / "models" / "face_landmarker.task"
)


@pytest.mark.asyncio
async def test_v4_structured_search_first_with_trashed_and_visibility_guards() -> None:
    """v4 structured filter + cursor is sent first with explicit trashedAt/visibility guards."""
    seen_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/search/metadata"
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        # Ensure legacy flat fields are never sent first on a v4 server
        assert "filter" in body
        assert "page" not in body
        assert "type" not in body
        assert body["filter"]["type"] == {"eq": "IMAGE"}
        assert body["filter"]["trashedAt"] == {"eq": None}

        cursor = body.get("cursor")
        if cursor is None:
            return httpx.Response(
                200,
                json={
                    "assets": {
                        "count": 1,
                        "items": [make_immich_asset_dto("v4-a1", file_name="v4_1.jpg")],
                        "nextCursor": "cur-page-2",
                        "nextPage": None,
                    }
                },
            )
        assert cursor == "cur-page-2"
        items = [make_immich_asset_dto("v4-a2", file_name="v4_2.jpg")]
        if body["filter"].get("visibility") == {"ne": "locked"}:
            items.append(
                make_immich_asset_dto("v4-a3", file_name="v4_arch.jpg", visibility="archive")
            )
        return httpx.Response(
            200,
            json={
                "assets": {
                    "count": len(items),
                    "items": items,
                    "nextCursor": None,
                    "nextPage": None,
                }
            },
        )

    async with ImmichClient(
        "http://v4.local", "key-v4", transport=httpx.MockTransport(_handler), max_retries=0
    ) as client:
        timeline = await client.list_image_assets(page_size=1, include_archived=False)
        assert [a.id for a in timeline] == ["v4-a1", "v4-a2"]
        assert client.search_schema_mode == "v4_filter"
        assert seen_payloads[0]["filter"]["visibility"] == {"eq": "timeline"}
        assert seen_payloads[1]["cursor"] == "cur-page-2"

        seen_payloads.clear()
        with_arch = await client.list_image_assets(page_size=1, include_archived=True)
        assert [a.id for a in with_arch] == ["v4-a1", "v4-a2", "v4-a3"]
        assert seen_payloads[0]["filter"]["trashedAt"] == {"eq": None}
        assert seen_payloads[0]["filter"]["visibility"] == {"ne": "locked"}

        seen_payloads.clear()
        alb_ids = await client.list_album_asset_ids("alb-kyoto", include_archived=True)
        assert alb_ids == {"v4-a1", "v4-a2", "v4-a3"}
        assert seen_payloads[0]["filter"] == {
            "type": {"eq": "IMAGE"},
            "trashedAt": {"eq": None},
            "visibility": {"ne": "locked"},
            "albumIds": {"any": ["alb-kyoto"]},
        }


@pytest.mark.asyncio
async def test_page1_400_falls_back_to_legacy_flat_and_page2_400_does_not() -> None:
    """Page-1 HTTP 400 falls back to legacy v2/v3 flat pagination; page-2 HTTP 400 raises."""
    legacy_calls: list[dict[str, Any]] = []

    def _legacy_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        legacy_calls.append(body)
        if "filter" in body:
            return httpx.Response(
                400, json={"message": ["property filter should not exist"]}
            )
        page = int(body.get("page") or 1)
        if page == 1:
            return httpx.Response(
                200,
                json={
                    "assets": {
                        "count": 1,
                        "items": [make_immich_asset_dto("leg-1", file_name="l1.jpg")],
                        "nextPage": "2",
                        "nextCursor": None,
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "assets": {
                    "count": 1,
                    "items": [make_immich_asset_dto("leg-2", file_name="l2.jpg")],
                    "nextPage": None,
                    "nextCursor": None,
                }
            },
        )

    async with ImmichClient(
        "http://v2.local", "key-v2", transport=httpx.MockTransport(_legacy_handler), max_retries=0
    ) as client:
        assets = await client.list_image_assets(page_size=1)
        assert [a.id for a in assets] == ["leg-1", "leg-2"]
        assert client.search_schema_mode == "legacy_flat"
        assert "filter" in legacy_calls[0]
        assert legacy_calls[1]["page"] == 1 and "filter" not in legacy_calls[1]
        assert legacy_calls[2]["page"] == 2

    # Page-2 HTTP 400 (expired/invalid cursor) must NOT fall back to legacy flat
    page2_calls: list[dict[str, Any]] = []

    def _page2_error_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        page2_calls.append(body)
        if body.get("cursor") is None:
            return httpx.Response(
                200,
                json={
                    "assets": {
                        "count": 1,
                        "items": [make_immich_asset_dto("p1", file_name="p1.jpg")],
                        "nextCursor": "bad-cursor",
                        "nextPage": None,
                    }
                },
            )
        return httpx.Response(400, json={"message": "Invalid cursor"})

    async with ImmichClient(
        "http://v4.local", "key-v4", transport=httpx.MockTransport(_page2_error_handler), max_retries=0
    ) as client:
        with pytest.raises(ImmichApiError) as exc_info:
            await client.list_image_assets(page_size=1)
        assert exc_info.value.status_code == 400
        assert len(page2_calls) == 2
        assert all("filter" in c for c in page2_calls)


@pytest.mark.asyncio
async def test_401_vs_403_diagnostics_and_client_helpers() -> None:
    """Distinguish 401 invalid key from 403 missing scopes, plus patch/tags/features helpers."""
    seen: list[tuple[str, str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        q = str(request.url.query, "utf-8") if isinstance(request.url.query, bytes) else str(request.url.query)
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        seen.append((request.method, f"{path}?{q}" if q else path, body))

        if path == "/api/users/me" and request.headers.get("x-api-key") == "bad-key":
            return httpx.Response(401, json={"message": "Invalid API key"})
        if path == "/api/albums" and request.headers.get("x-api-key") == "scoped-key":
            return httpx.Response(403, json={"message": "Missing required permission: album.read"})
        if path == "/api/server/features":
            return httpx.Response(404, json={"message": "Cannot GET /api/server/features"})
        if path == "/api/assets/asset-missing" and request.method == "PATCH":
            return httpx.Response(404, json={"message": "Asset not found"})
        if path == "/api/assets/asset-cannot-patch" and request.method == "PATCH":
            return httpx.Response(404, json={"message": "Cannot PATCH /api/assets/asset-cannot-patch"})
        if path == "/api/assets/asset-cannot-patch" and request.method == "PUT":
            return httpx.Response(200, json={"id": "asset-cannot-patch", "isFavorite": True})
        if path == "/api/assets/asset-405" and request.method == "PATCH":
            return httpx.Response(405, json={"message": "Method Not Allowed"})
        if path == "/api/assets/asset-405" and request.method == "PUT":
            return httpx.Response(200, json={"id": "asset-405", "isFavorite": True})
        if path == "/api/assets/asset-v4" and request.method == "PATCH":
            return httpx.Response(200, json={"id": "asset-v4", **body})
        if path == "/api/tags/tag-forbidden/assets" and request.method == "PUT":
            return httpx.Response(403, json={"message": "Missing tag.asset"})
        if path == "/api/tags/tag-missing/assets" and request.method == "PUT":
            return httpx.Response(404, json={"message": "Tag not found"})
        if path == "/api/tags/tag-ok/assets" and request.method == "PUT":
            return httpx.Response(200, json=[{"id": "asset-v4", "success": True}])
        return httpx.Response(404, json={"message": "Unhandled"})

    transport = httpx.MockTransport(_handler)

    async with ImmichClient("http://mock.local", "bad-key", transport=transport, max_retries=0) as c401:
        with pytest.raises(ImmichAuthError) as e401:
            await c401.get_my_user()
        assert e401.value.status_code == 401
        assert not isinstance(e401.value, ImmichPermissionError)
        assert "invalid or revoked" in str(e401.value).lower()

    async with ImmichClient("http://mock.local", "scoped-key", transport=transport, max_retries=0) as c403:
        with pytest.raises(ImmichPermissionError) as e403:
            await c403.list_asset_albums("asset-v4")
        assert isinstance(e403.value, ImmichAuthError)
        assert e403.value.status_code == 403
        assert "missing required scopes" in str(e403.value).lower()
        assert "album.read" in str(e403.value)

    async with ImmichClient("http://mock.local", "good-key", transport=transport, max_retries=0) as c:
        # Graceful 404 fallback on GET /server/features
        assert await c.get_server_features() == {}

        # PATCH empty description is normalized to None per Immich v4 nullable contract
        patched = await c.patch_asset("asset-v4", {"isFavorite": True, "description": ""})
        assert patched["description"] is None

        # Normal 404 ("Asset not found") must NOT fall back to PUT
        seen.clear()
        with pytest.raises(ImmichApiError) as e404:
            await c.patch_asset("asset-missing", {"isFavorite": True})
        assert e404.value.status_code == 404
        assert [m for m, _p, _b in seen] == ["PATCH"]

        # 404 containing "Cannot PATCH" DOES fall back to PUT
        seen.clear()
        res_fallback = await c.patch_asset("asset-cannot-patch", {"isFavorite": True})
        assert res_fallback["isFavorite"] is True
        assert [m for m, _p, _b in seen] == ["PATCH", "PUT"]

        # Fresh client: 405 also falls back to PUT
        async with ImmichClient("http://mock.local", "good-key", transport=transport, max_retries=0) as c2:
            seen.clear()
            res_405 = await c2.patch_asset("asset-405", {"isFavorite": True})
            assert res_405["isFavorite"] is True
            assert [m for m, _p, _b in seen] == ["PATCH", "PUT"]

        # Tags: 403 degrades gracefully when strict=False, raises when strict=True
        res_403_tags = await c.add_tags_to_asset(["tag-forbidden", "tag-ok"], "asset-v4")
        assert res_403_tags["attached"] == []
        assert res_403_tags["skipped"] == ["tag-forbidden", "tag-ok"]
        assert any("403" in w for w in res_403_tags["warnings"])

        with pytest.raises(ImmichPermissionError):
            await c.add_tags_to_asset(["tag-forbidden"], "asset-v4", strict=True)

        # Single missing tag 404 skips only that tag and continues to attach valid tags
        res_partial = await c.add_tags_to_asset(["tag-missing", "tag-ok"], "asset-v4")
        assert res_partial["attached"] == ["tag-ok"]
        assert res_partial["skipped"] == ["tag-missing"]
        assert any("tag-missing" in w for w in res_partial["warnings"])


def test_plan_metadata_merge_rules_edge_cases_and_idempotency() -> None:
    """Verify all 4 merge rules, quarantine exclusion, nullable descriptions, and idempotency."""
    winner = AssetMetadataSnapshot(
        asset_id="A",
        is_favorite=False,
        album_ids=["alb-existing"],
        album_names={"alb-existing": "Existing"},
        tag_ids=["tag-existing"],
        tag_names={"tag-existing": "existing"},
        description="   ",  # whitespace-only treated as empty per Immich v4
        rank=1,
    )
    loser_rank2 = AssetMetadataSnapshot(
        asset_id="B",
        is_favorite=True,
        album_ids=["alb-existing", "alb-kyoto", "alb-review"],
        album_names={
            "alb-existing": "Existing",
            "alb-kyoto": "Kyoto 2026",
            "alb-review": "Triage: Review",
        },
        tag_ids=["tag-existing", "tag-family"],
        tag_names={"tag-existing": "existing", "tag-family": "family"},
        description="Fushimi Inari sunrise",
        rank=2,
    )
    loser_rank3 = AssetMetadataSnapshot(
        asset_id="C",
        is_favorite=False,
        album_ids=["alb-kyoto", "alb-best"],
        album_names={"alb-kyoto": "Kyoto 2026", "alb-best": "Best Shots"},
        tag_ids=["tag-travel"],
        tag_names={"tag-travel": "travel"},
        description="Lower ranked caption",
        rank=3,
    )

    # Pass losers out of rank order to confirm deterministic rank sorting
    plan = plan_metadata_merge(
        winner,
        [loser_rank3, loser_rank2],
        exclude_album_names=("Triage: Review",),
        group_id="dup:kyoto",
    )
    assert plan.has_changes is True
    assert plan.promoted_favorite is True
    assert plan.album_ids == ["alb-kyoto", "alb-best"]
    assert "alb-review" not in plan.album_ids
    assert plan.tag_ids == ["tag-family", "tag-travel"]
    assert plan.copied_description == "Fushimi Inari sunrise"
    assert plan.copied_description_from == "B"
    assert len(plan.skipped_descriptions) == 1
    assert plan.skipped_descriptions[0]["asset_id"] == "C"
    assert plan.warnings

    # Winner already has a non-empty description -> never overwrite, warn on loser descriptions
    winner_with_desc = AssetMetadataSnapshot(
        asset_id="A",
        is_favorite=True,
        album_ids=["alb-existing", "alb-kyoto", "alb-best"],
        tag_ids=["tag-existing", "tag-family", "tag-travel"],
        description="Keep my original caption",
        rank=1,
    )
    plan_no_overwrite = plan_metadata_merge(winner_with_desc, [loser_rank2])
    assert plan_no_overwrite.has_changes is False
    assert plan_no_overwrite.promoted_favorite is False
    assert plan_no_overwrite.album_ids == []
    assert plan_no_overwrite.tag_ids == []
    assert plan_no_overwrite.copied_description is None
    assert len(plan_no_overwrite.skipped_descriptions) == 1
    assert any("already has a description" in w for w in plan_no_overwrite.warnings)

    # Idempotent re-run after merge applied (same description on winner and loser -> zero changes, zero warnings)
    winner_after_merge = AssetMetadataSnapshot(
        asset_id="A",
        is_favorite=True,
        album_ids=["alb-existing", "alb-kyoto", "alb-best"],
        tag_ids=["tag-existing", "tag-family", "tag-travel"],
        description="Fushimi Inari sunrise",
        rank=1,
    )
    idempotent_plan = plan_metadata_merge(winner_after_merge, [loser_rank2])
    assert idempotent_plan.has_changes is False
    assert idempotent_plan.warnings == []


@pytest.mark.asyncio
async def test_worked_example_dry_run_live_order_idempotency_and_missing_tag_scope(
    tmp_path: Path,
) -> None:
    """End-to-end worked example: A (winner) + B (loser with fav, Kyoto 2026, family tag, description)."""
    win_id = "60000000-0000-4000-8000-000000000001"
    los_id = "60000000-0000-4000-8000-000000000002"
    lp_vid = "69999999-0000-4000-8000-000000000001"

    state = MockImmichState(
        require_v3_filter=True,
        assets=[
            make_immich_asset_dto(
                win_id,
                file_name="KYOTO_A_sharp.jpg",
                file_created_at="2026-11-20T09:00:00.000Z",
                is_favorite=False,
                description="",
                live_photo_video_id=lp_vid,
            ),
            make_immich_asset_dto(
                los_id,
                file_name="KYOTO_B_blur.jpg",
                file_created_at="2026-11-20T09:00:01.000Z",
                is_favorite=True,
                description="Golden hour at Kiyomizu-dera",
                tags=[{"id": "tag-family", "name": "family", "value": "family"}],
            ),
        ],
        thumbnails={
            win_id: make_sharp_portrait_jpeg(eyes_open=True),
            los_id: make_motion_blurred_jpeg(25),
        },
        duplicate_groups=[{"duplicateId": "dup-kyoto", "assetIds": [win_id, los_id]}],
        albums=[
            {"id": "alb-kyoto", "albumName": "Kyoto 2026", "description": None},
            {"id": "alb-triage", "albumName": "Triage: Review", "description": None},
        ],
        album_assets={
            "alb-kyoto": [los_id],
            "alb-triage": [los_id],
        },
        tags={"tag-family": {"id": "tag-family", "name": "family", "value": "family"}},
        tag_assets={"tag-family": [los_id]},
    )

    app = create_mock_immich_app(state)
    settings = resolve_settings(data_dir=tmp_path / "worked_meta")
    if CACHED_FACE_MODEL.exists():
        settings.face_model_path = CACHED_FACE_MODEL

    async with ImmichClient(
        "http://mock.local", state.api_key, transport=httpx.ASGITransport(app=app)
    ) as client:
        # 1. Dry run returns exact metadata_merge_plan with zero writes
        dry_report = await run_scan(
            settings,
            dry_run=True,
            archive_losers=True,
            preserve_metadata=True,
            client_override=client,
        )
        assert dry_report.burst_groups == 1
        assert len(dry_report.metadata_merge_plans) == 1
        plan = dry_report.metadata_merge_plans[0]
        assert plan["winner_asset_id"] == win_id
        assert plan["promoted_favorite"] is True
        assert plan["album_ids"] == ["alb-kyoto"]
        assert "alb-triage" not in plan["album_ids"]
        assert plan["tag_ids"] == ["tag-family"]
        assert plan["copied_description"] == "Golden hour at Kiyomizu-dera"
        assert dry_report.metadata_merges_applied == 0
        # Zero write requests issued in dry-run
        write_reqs = [
            r for r in state.recorded_requests if r[0] in ("PATCH", "PUT", "DELETE")
        ]
        assert write_reqs == []

        # 2. Live scan with --archive-losers executes merge BEFORE archive
        state.recorded_requests.clear()
        live_report = await run_scan(
            settings,
            dry_run=False,
            archive_losers=True,
            preserve_metadata=True,
            client_override=client,
        )
        assert live_report.archived_count == 1
        assert live_report.metadata_merges_applied == 1

        # Verify Immich state updated on winner A and loser B archived
        by_id = {a["id"]: a for a in state.assets}
        assert by_id[win_id]["isFavorite"] is True
        assert by_id[win_id]["exifInfo"]["description"] == "Golden hour at Kiyomizu-dera"
        assert win_id in state.album_assets["alb-kyoto"]
        assert win_id not in state.album_assets["alb-triage"]
        assert win_id in state.tag_assets["tag-family"]
        assert by_id[los_id]["visibility"] == "archive"

        # Verify strict request ordering: PATCH winner, PUT album, PUT tag ALL precede PATCH /api/assets archive
        mutating_paths = [
            (m, p)
            for m, p, _b in state.recorded_requests
            if m in ("PATCH", "PUT", "DELETE")
        ]
        archive_idx = mutating_paths.index(("PATCH", "/api/assets"))
        assert mutating_paths.index(("PATCH", f"/api/assets/{win_id}")) < archive_idx
        assert mutating_paths.index(("PUT", "/api/albums/alb-kyoto/assets")) < archive_idx
        assert mutating_paths.index(("PUT", "/api/tags/tag-family/assets")) < archive_idx

        # Verify action_log (triage_actions.details_json) persisted merged fields
        async with TriageDB(settings.db_path) as db:
            cur = await db.conn.execute(
                "SELECT asset_id, details_json FROM triage_actions WHERE action = 'archive' AND dry_run = 0"
            )
            rows = await cur.fetchall()
            assert len(rows) == 1
            assert rows[0]["asset_id"] == los_id
            details = json.loads(rows[0]["details_json"])
            assert details["winner_asset_id"] == win_id
            assert details["promoted_favorite"] is True
            assert details["album_ids"] == ["alb-kyoto"]
            assert details["tag_ids"] == ["tag-family"]
            assert details["copied_description"] == "Golden hour at Kiyomizu-dera"

        # 3. Idempotent re-run: restore loser and archive again -> zero merge write calls
        by_id[los_id]["visibility"] = "timeline"
        by_id[los_id]["isArchived"] = False
        async with TriageDB(settings.db_path) as db:
            await db.update_asset_visibility([los_id], "timeline")
            state.recorded_requests.clear()
            res_idempotent = await execute_triage_action(
                db,
                client,
                asset_ids=[los_id],
                action="archive",
                preserve_metadata=True,
            )
            assert res_idempotent["metadata_merge_plan"][0]["has_changes"] is False
            mutating_idemp = [
                (m, p)
                for m, p, _b in state.recorded_requests
                if m in ("PATCH", "PUT", "DELETE")
            ]
            assert mutating_idemp == [("PATCH", "/api/assets")]

        # 4. Missing optional scope (403 on tags) degrades gracefully without failing trash
        state.tag_assets["tag-family"] = [los_id]  # remove win_id so tag attach is attempted
        state.allow_tags_write = False
        by_id[los_id]["visibility"] = "timeline"
        async with TriageDB(settings.db_path) as db:
            await db.update_asset_visibility([los_id], "timeline")
            # Live Photo companion video guard still blocks direct companion trashing
            with pytest.raises(ValueError, match="Live Photo companion video"):
                await execute_triage_action(
                    db, client, asset_ids=[lp_vid], action="trash", confirm_trash=True
                )

            trash_res = await execute_triage_action(
                db,
                client,
                asset_ids=[los_id],
                action="trash",
                confirm_trash=True,
                preserve_metadata=True,
                strict_metadata=False,
            )
            assert by_id[los_id]["isTrashed"] is True
            assert any("403" in w for w in trash_res["warnings"])

            # With strict_metadata=True, 403 on tags aborts BEFORE trashing loser
            by_id[los_id]["isTrashed"] = False
            await db.update_asset_visibility([los_id], "timeline")
            with pytest.raises(ImmichPermissionError):
                await execute_triage_action(
                    db,
                    client,
                    asset_ids=[los_id],
                    action="trash",
                    confirm_trash=True,
                    preserve_metadata=True,
                    strict_metadata=True,
                )
            assert by_id[los_id]["isTrashed"] is False


def test_doctor_surfaces_version_schema_and_features_and_cli_no_preserve_metadata(
    tmp_path: Path,
) -> None:
    """Verify `doctor` prints v4 version/schema/features and `scan --no-preserve-metadata` skips merge."""
    win_id = "70000000-0000-4000-8000-000000000001"
    los_id = "70000000-0000-4000-8000-000000000002"
    state = MockImmichState(
        require_v3_filter=True,
        server_version={"major": 4, "minor": 0, "patch": 1},
        server_features={
            "duplicateDetection": True,
            "facialRecognition": True,
            "search": True,
            "sidecar": False,
        },
        assets=[
            make_immich_asset_dto(win_id, file_name="DOC_1.jpg", is_favorite=False),
            make_immich_asset_dto(los_id, file_name="DOC_2.jpg", is_favorite=True),
        ],
        thumbnails={
            win_id: make_sharp_portrait_jpeg(eyes_open=True),
            los_id: make_motion_blurred_jpeg(25),
        },
        duplicate_groups=[{"duplicateId": "dup-doc", "assetIds": [win_id, los_id]}],
    )
    mock_app = create_mock_immich_app(state)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    server = uvicorn.Server(
        uvicorn.Config(mock_app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started

    runner = CliRunner()
    cli_env = {"IMMICH_FACE_MODEL_PATH": str(CACHED_FACE_MODEL)} if CACHED_FACE_MODEL.exists() else None
    base = [
        "--url",
        f"http://127.0.0.1:{port}",
        "--api-key",
        state.api_key,
        "--data-dir",
        str(tmp_path / "doc_cli"),
    ]
    try:
        res_doc = runner.invoke(cli_app, ["doctor", *base], env=cli_env)
        assert res_doc.exit_code == 0, res_doc.stdout
        assert "version=4.0.1" in res_doc.stdout
        assert "schema=v4_filter" in res_doc.stdout
        assert "duplicateDetection=on" in res_doc.stdout
        assert "sidecar=off" in res_doc.stdout

        res_doc_json = runner.invoke(cli_app, ["doctor", *base, "--json"], env=cli_env)
        assert res_doc_json.exit_code == 0
        doc_payload = json.loads(res_doc_json.stdout)
        assert doc_payload["checks"]["immich"]["server_version"] == "4.0.1"
        assert doc_payload["checks"]["immich"]["search_schema"] == "v4_filter"
        assert doc_payload["checks"]["immich"]["features"]["duplicateDetection"] is True

        # Graceful 404 fallback on /server/features
        state.server_features = None
        res_doc_404 = runner.invoke(cli_app, ["doctor", *base], env=cli_env)
        assert res_doc_404.exit_code == 0
        assert "unavailable (GET /server/features returned 404)" in res_doc_404.stdout

        # --no-preserve-metadata skips winner metadata promotion
        res_no_meta = runner.invoke(
            cli_app,
            ["scan", *base, "--archive-losers", "--no-preserve-metadata"],
            env=cli_env,
        )
        assert res_no_meta.exit_code == 0, res_no_meta.stderr
        assert state.assets[0]["isFavorite"] is False
        assert state.assets[1]["visibility"] == "archive"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


async def _seed_kyoto_burst_db(
    settings: Any,
    win_id: str,
    los_id: str,
    *,
    group_id: str,
    description: str,
) -> MockImmichState:
    from immich_triage.client import ImmichAsset

    settings.thumbs_dir.mkdir(parents=True, exist_ok=True)
    (settings.thumbs_dir / f"{win_id}.jpg").write_bytes(make_sharp_portrait_jpeg(eyes_open=True))
    (settings.thumbs_dir / f"{los_id}.jpg").write_bytes(make_motion_blurred_jpeg(21))

    mock_state = MockImmichState(
        require_v3_filter=True,
        assets=[
            make_immich_asset_dto(win_id, file_name="KYOTO_A.jpg", is_favorite=False),
            make_immich_asset_dto(
                los_id,
                file_name="KYOTO_B.jpg",
                is_favorite=True,
                description=description,
                tags=[{"id": "tag-fam", "name": "family", "value": "family"}],
            ),
        ],
        albums=[{"id": "alb-kyoto", "albumName": "Kyoto 2026", "description": None}],
        album_assets={"alb-kyoto": [los_id]},
        tags={"tag-fam": {"id": "tag-fam", "name": "family", "value": "family"}},
        tag_assets={"tag-fam": [los_id]},
    )

    async with TriageDB(settings.db_path) as db:
        await db.upsert_assets([ImmichAsset.from_api(a) for a in mock_state.assets])
        await db.upsert_scores(
            [
                AssetScoreRecord(
                    asset_id=win_id,
                    model_key="test:v1",
                    sharpness_subject=200.0,
                    sharpness_global=180.0,
                    face_count=1,
                    eyes_open_score=0.95,
                    blink_detected=False,
                    ear_min=0.32,
                    clip_quality_score=0.9,
                    luma_mean=130.0,
                    dark_clip_ratio=0.0,
                    bright_clip_ratio=0.0,
                    exposure_flag="ok",
                    meme_score=0.01,
                    screenshot_score=0.01,
                    receipt_score=0.01,
                    document_score=0.01,
                    junk_score=0.0,
                    junk_category=None,
                    junk_reasons=[],
                    composite_score=90.0,
                ),
                AssetScoreRecord(
                    asset_id=los_id,
                    model_key="test:v1",
                    sharpness_subject=20.0,
                    sharpness_global=18.0,
                    face_count=1,
                    eyes_open_score=0.2,
                    blink_detected=True,
                    ear_min=0.1,
                    clip_quality_score=0.25,
                    luma_mean=130.0,
                    dark_clip_ratio=0.0,
                    bright_clip_ratio=0.0,
                    exposure_flag="ok",
                    meme_score=0.01,
                    screenshot_score=0.01,
                    receipt_score=0.01,
                    document_score=0.01,
                    junk_score=0.8,
                    junk_category="blurry",
                    junk_reasons=["Low sharpness"],
                    composite_score=15.0,
                ),
            ]
        )
        await db.replace_burst_groups(
            [
                BurstGroupRecord(
                    group_id=group_id,
                    source="immich_duplicate",
                    winner_asset_id=win_id,
                    members=[
                        BurstMemberRecord(win_id, 1, 90.0, True, False, ["KEEP #1"]),
                        BurstMemberRecord(los_id, 2, 15.0, False, False, ["Blurry"]),
                    ],
                )
            ]
        )
    return mock_state


@pytest.mark.asyncio
async def test_apply_metadata_merge_direct_with_mock_transport() -> None:
    """Direct apply_metadata_merge test covering dry-run, live writes, and 403 scope degradation."""
    plan = plan_metadata_merge(
        {"asset_id": "win-1", "is_favorite": False, "album_ids": [], "tag_ids": [], "description": None},
        [
            {
                "asset_id": "los-1",
                "is_favorite": True,
                "albums": [{"id": "alb-kyoto", "albumName": "Kyoto 2026"}],
                "tags": [{"id": "tag-family", "name": "family"}],
                "description": "Evening walk",
            }
        ],
    )
    calls: list[tuple[str, str]] = []

    def _forbid_albums_and_tags(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/api/assets/win-1":
            return httpx.Response(200, json={"id": "win-1", "isFavorite": True})
        if request.url.path == "/api/albums/alb-kyoto/assets":
            return httpx.Response(403, json={"message": "Missing albumAsset.create"})
        if request.url.path == "/api/tags/tag-family/assets":
            return httpx.Response(403, json={"message": "Missing tag.asset"})
        return httpx.Response(404)

    async with ImmichClient(
        "http://v4.local", "k", transport=httpx.MockTransport(_forbid_albums_and_tags), max_retries=0
    ) as client:
        dry_out = await apply_metadata_merge(client, plan, dry_run=True)
        assert dry_out["applied"] is False
        assert dry_out["dry_run"] is True
        assert dry_out["promoted_favorite"] is True
        assert dry_out["album_ids"] == ["alb-kyoto"]
        assert calls == []

        live_out = await apply_metadata_merge(client, plan, dry_run=False, strict=False)
        assert live_out["applied"] is True
        assert live_out["promoted_favorite"] is True
        assert live_out["copied_description"] == "Evening walk"
        assert live_out["album_ids"] == []
        assert live_out["tag_ids"] == []
        assert len(live_out["warnings"]) == 2
        assert any("albumAsset.create" in w for w in live_out["warnings"])
        assert any("tag.asset" in w for w in live_out["warnings"])


@pytest.mark.asyncio
async def test_fastapi_actions_preserve_metadata_default_and_opt_out(tmp_path: Path) -> None:
    """FastAPI POST /api/actions defaults preserve_metadata=True and honors preserve_metadata=False."""
    win_id = "80000000-0000-4000-8000-000000000001"
    los_id = "80000000-0000-4000-8000-000000000002"
    settings = resolve_settings(data_dir=tmp_path / "srv_meta")
    mock_state = await _seed_kyoto_burst_db(
        settings,
        win_id,
        los_id,
        group_id="dup:srv-kyoto",
        description="Sunset over Arashiyama",
    )

    mock_client = ImmichClient(
        "http://mock.local",
        mock_state.api_key,
        transport=httpx.ASGITransport(app=create_mock_immich_app(mock_state)),
    )
    app = create_app(settings, dry_run=False, client_override=mock_client)
    with TestClient(app) as client:
        # 1. Explicit preserve_metadata=False skips winner updates
        r_off = client.post(
            "/api/actions",
            json={"asset_ids": [los_id], "action": "archive", "preserve_metadata": False},
        )
        assert r_off.status_code == 200
        assert mock_state.assets[0]["isFavorite"] is False
        assert win_id not in mock_state.album_assets["alb-kyoto"]

        # Restore loser, then archive with default preserve_metadata=True
        r_rest = client.post("/api/actions", json={"asset_ids": [los_id], "action": "restore"})
        assert r_rest.status_code == 200
        r_on = client.post("/api/actions", json={"asset_ids": [los_id], "action": "archive"})
        assert r_on.status_code == 200
        body = r_on.json()
        assert body["preserve_metadata"] is True
        assert body["metadata_merges"][0]["promoted_favorite"] is True
        assert body["metadata_merges"][0]["album_ids"] == ["alb-kyoto"]
        assert body["metadata_merges"][0]["tag_ids"] == ["tag-fam"]
        assert body["metadata_merges"][0]["copied_description"] == "Sunset over Arashiyama"
        assert mock_state.assets[0]["isFavorite"] is True
        assert win_id in mock_state.album_assets["alb-kyoto"]
        assert win_id in mock_state.tag_assets["tag-fam"]
    await mock_client.close()


@pytest.mark.asyncio
async def test_ui_preserve_metadata_toggle_and_toast_with_playwright(tmp_path: Path) -> None:
    """Verify #chk-preserve-metadata defaults checked and UI archive preserves loser metadata onto winner."""
    playwright_sync = pytest.importorskip("playwright.sync_api")

    win_id = "81000000-0000-4000-8000-000000000001"
    los_id = "81000000-0000-4000-8000-000000000002"
    settings = resolve_settings(data_dir=tmp_path / "ui_meta")
    mock_state = await _seed_kyoto_burst_db(
        settings,
        win_id,
        los_id,
        group_id="dup:ui-kyoto",
        description="Kyoto bamboo grove",
    )

    mock_client = ImmichClient(
        "http://mock.local",
        mock_state.api_key,
        transport=httpx.ASGITransport(app=create_mock_immich_app(mock_state)),
    )
    app = create_app(settings, dry_run=False, client_override=mock_client)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started

    def _drive() -> None:
        errors: list[str] = []
        with playwright_sync.sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1366, "height": 900})
            page.on("pageerror", lambda err: errors.append(f"pageerror: {err}"))
            page.on(
                "console",
                lambda msg: errors.append(f"console.{msg.type}: {msg.text}")
                if msg.type == "error"
                else None,
            )
            page.goto(f"http://127.0.0.1:{port}", wait_until="networkidle")
            page.wait_for_selector("#burst-grid .card")
            assert page.locator("#chk-preserve-metadata").is_checked() is True
            page.click("#btn-burst-archive")
            page.wait_for_timeout(350)
            toast_text = page.locator("#toast-announcer").inner_text()
            assert "preserved on winner:" in toast_text
            assert "favorite" in toast_text
            assert "+1 album" in toast_text
            assert "+1 tag" in toast_text
            assert "description" in toast_text
            browser.close()
        assert not errors, f"Browser errors: {errors}"

    try:
        err_box: list[BaseException] = []

        def _runner() -> None:
            try:
                _drive()
            except BaseException as exc:  # noqa: BLE001
                err_box.append(exc)

        pw_thread = threading.Thread(target=_runner)
        pw_thread.start()
        pw_thread.join(timeout=45.0)
        assert not pw_thread.is_alive()
        if err_box:
            raise err_box[0]
        assert mock_state.assets[0]["isFavorite"] is True
        assert mock_state.assets[0]["exifInfo"]["description"] == "Kyoto bamboo grove"
        assert win_id in mock_state.album_assets["alb-kyoto"]
        assert win_id in mock_state.tag_assets["tag-fam"]
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        await mock_client.close()


def test_rating_and_gps_metadata_merge_rules_and_idempotency() -> None:
    """Verify rating (highest positive 1..5, never -1/0) and GPS (only when winner lacks coords) merge rules."""
    winner = AssetMetadataSnapshot(
        asset_id="W",
        rating=None,
        latitude=None,
        longitude=None,
        rank=1,
    )
    loser_rejected = AssetMetadataSnapshot(
        asset_id="L2",
        rating=-1,
        latitude=35.0116,
        longitude=135.7681,
        rank=2,
    )
    loser_starred = AssetMetadataSnapshot(
        asset_id="L3",
        rating=5,
        latitude=35.6762,
        longitude=139.6503,
        rank=3,
    )
    plan = plan_metadata_merge(winner, [loser_starred, loser_rejected])
    assert plan.has_changes is True
    # Highest positive star rating wins; -1 is never copied
    assert plan.copied_rating == 5
    assert plan.copied_rating_from == "L3"
    # GPS comes from highest-ranked loser (L2, rank 2)
    assert plan.copied_latitude == pytest.approx(35.0116)
    assert plan.copied_longitude == pytest.approx(135.7681)
    assert plan.copied_location_from == "L2"

    # Winner with rating=3 promotes to 5; winner with rating=5 does not downgrade
    plan_upgrade = plan_metadata_merge(
        AssetMetadataSnapshot(asset_id="W", rating=3, latitude=35.0116, longitude=135.7681),
        [loser_starred],
    )
    assert plan_upgrade.copied_rating == 5
    assert plan_upgrade.copied_latitude is None
    assert any("already has GPS" in w for w in plan_upgrade.warnings)

    # Idempotent once winner has rating=5 and matching GPS
    plan_idemp = plan_metadata_merge(
        AssetMetadataSnapshot(asset_id="W", rating=5, latitude=35.0116, longitude=135.7681),
        [loser_rejected, AssetMetadataSnapshot(asset_id="L4", rating=4, latitude=35.0116, longitude=135.7681)],
    )
    assert plan_idemp.has_changes is False
    assert plan_idemp.warnings == []


@pytest.mark.asyncio
async def test_raw_jpeg_stem_pairing_and_primary_preference(tmp_path: Path) -> None:
    """Verify filename-stem RAW+JPEG pairing and --prefer-raw / --prefer-jpeg primary rules."""
    from immich_triage.bursts import cluster_and_rank_bursts

    raw_id = "91000000-0000-4000-8000-000000000001"
    jpg_id = "91000000-0000-4000-8000-000000000002"
    rows = [
        {
            "id": raw_id,
            "original_file_name": "DSC_0042.DNG",
            "original_path": "/DCIM/100SONY/DSC_0042.DNG",
            "file_created_at": "2026-12-01T08:00:00Z",
            "visibility": "timeline",
            "exif_make": "Sony",
            "exif_model": "A7IV",
            "sharpness_subject": 120.0,
            "clip_quality_score": 0.78,
            "width": 4000,
            "height": 3000,
            "file_size_bytes": 32_000_000,
            "face_count": 0,
            "eyes_open_score": 0.5,
            "blink_detected": False,
            "exposure_flag": "ok",
            "junk_category": None,
            "is_favorite": False,
        },
        {
            "id": jpg_id,
            "original_file_name": "DSC_0042.JPG",
            "original_path": "/DCIM/100SONY/DSC_0042.JPG",
            "file_created_at": "2026-12-01T08:00:15Z",  # >10s burst window, paired via stem + <=60s
            "visibility": "timeline",
            "exif_make": "Sony",
            "exif_model": "A7IV",
            "sharpness_subject": 190.0,  # JPEG sharper on preview than RAW
            "clip_quality_score": 0.88,
            "width": 4000,
            "height": 3000,
            "file_size_bytes": 5_000_000,
            "face_count": 0,
            "eyes_open_score": 0.5,
            "blink_detected": False,
            "exposure_flag": "ok",
            "junk_category": None,
            "is_favorite": False,
        },
    ]

    # Without pair_raw_jpeg, 15s apart with no duplicate group -> not paired
    assert cluster_and_rank_bursts(rows, [], window_seconds=10.0, pair_raw_jpeg=False) == []

    # With pair_raw_jpeg=True and raw_jpeg_preference='raw' -> paired, RAW promoted to KEEP #1
    raw_groups = cluster_and_rank_bursts(
        rows, [], window_seconds=10.0, pair_raw_jpeg=True, raw_jpeg_preference="raw"
    )
    assert len(raw_groups) == 1
    assert raw_groups[0].source == "raw_jpeg_pair"
    assert raw_groups[0].winner_asset_id == raw_id
    assert any("Preferred RAW primary" in r for r in raw_groups[0].members[0].reasons)

    # With raw_jpeg_preference='jpeg' -> JPEG promoted to KEEP #1
    jpg_groups = cluster_and_rank_bursts(
        rows, [], window_seconds=10.0, pair_raw_jpeg=True, raw_jpeg_preference="jpeg"
    )
    assert len(jpg_groups) == 1
    assert jpg_groups[0].winner_asset_id == jpg_id
    assert any("Preferred JPEG primary" in r for r in jpg_groups[0].members[0].reasons)

    # CLI rejects combining --prefer-raw and --prefer-jpeg
    runner = CliRunner()
    res_conflict = runner.invoke(
        cli_app,
        [
            "scan",
            "--url",
            "http://mock.local",
            "--api-key",
            "k",
            "--data-dir",
            str(tmp_path / "raw_conflict"),
            "--prefer-raw",
            "--prefer-jpeg",
        ],
    )
    assert res_conflict.exit_code == 1
    assert "Cannot combine --prefer-raw and --prefer-jpeg" in res_conflict.stderr


@pytest.mark.asyncio
async def test_ui_merge_preview_badges_and_undo_history_drawer_selective_rollback(
    tmp_path: Path,
) -> None:
    """Verify pre-cull merge preview badges, rating/GPS transfer, and History drawer selective rollback."""
    playwright_sync = pytest.importorskip("playwright.sync_api")

    win_id = "82000000-0000-4000-8000-000000000001"
    los_id = "82000000-0000-4000-8000-000000000002"
    extra_id = "82000000-0000-4000-8000-000000000003"
    settings = resolve_settings(data_dir=tmp_path / "ui_hist_preview")
    mock_state = await _seed_kyoto_burst_db(
        settings,
        win_id,
        los_id,
        group_id="dup:ui-preview-hist",
        description="Arashiyama bridge",
    )
    # Enrich loser with rating=5 and GPS coordinates, and add a third standalone asset for selective undo
    mock_state.assets[1]["exifInfo"]["rating"] = 5
    mock_state.assets[1]["exifInfo"]["latitude"] = 35.0116
    mock_state.assets[1]["exifInfo"]["longitude"] = 135.7681
    extra_dto = make_immich_asset_dto(extra_id, file_name="STANDALONE_3.jpg")
    mock_state.assets.append(extra_dto)
    (settings.thumbs_dir / f"{extra_id}.jpg").write_bytes(make_motion_blurred_jpeg(19))

    from immich_triage.client import ImmichAsset

    async with TriageDB(settings.db_path) as db:
        await db.upsert_assets([ImmichAsset.from_api(extra_dto)])

    mock_client = ImmichClient(
        "http://mock.local",
        mock_state.api_key,
        transport=httpx.ASGITransport(app=create_mock_immich_app(mock_state)),
    )
    app = create_app(settings, dry_run=False, client_override=mock_client)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started

    def _drive() -> None:
        errors: list[str] = []
        with playwright_sync.sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1400, "height": 900})
            page.on("pageerror", lambda err: errors.append(f"pageerror: {err}"))
            page.on(
                "console",
                lambda msg: errors.append(f"console.{msg.type}: {msg.text}")
                if msg.type == "error"
                else None,
            )
            page.goto(f"http://127.0.0.1:{port}", wait_until="networkidle")
            page.wait_for_selector("#burst-merge-preview:not([hidden])")

            preview_text = page.locator("#burst-merge-preview").inner_text()
            assert "PRE-CULL MERGE" in preview_text
            assert "Favorite" in preview_text
            assert "Kyoto 2026" in preview_text
            assert "#family" in preview_text
            assert "5\u2605" in preview_text
            assert "GPS" in preview_text

            pill_text = page.locator("#burst-grid .merge-transfer-pill").first.inner_text()
            assert "KEEP #1" in pill_text
            assert "Kyoto 2026" in pill_text

            # Toggling Preserve metadata off updates banner to MERGE OFF
            page.click("#chk-preserve-metadata")
            assert "MERGE OFF" in page.locator("#burst-merge-preview").inner_text()
            page.click("#chk-preserve-metadata")
            assert "PRE-CULL MERGE" in page.locator("#burst-merge-preview").inner_text()

            # Archive loser -> transfers favorite, album, tag, caption, rating, GPS onto winner
            page.click("#btn-burst-archive")
            page.wait_for_timeout(400)
            toast_text = page.locator("#toast-announcer").inner_text()
            assert "rating" in toast_text and "GPS" in toast_text

            # Also archive standalone asset as a second newer batch via fetch so we can test selective undo of batch 1
            page.evaluate(
                """async (aid) => {
                    await fetch('/api/actions', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({asset_ids: [aid], action: 'archive'})
                    });
                }""",
                extra_id,
            )

            # Open Undo History drawer -> verify metadata merge audit box and selectively undo the OLDER burst batch
            page.click("#btn-history")
            page.wait_for_selector("#history-dialog[open]")
            page.wait_for_selector("#history-list .history-merge-box")
            merge_audit_text = page.locator("#history-list .history-merge-box").first.inner_text()
            assert "Metadata merged to KEEP #1" in merge_audit_text
            assert "Favorite" in merge_audit_text
            assert "5\u2605" in merge_audit_text
            assert "GPS" in merge_audit_text

            # Click "Undo archive" on the item containing the metadata merge box (the older burst batch)
            older_item = page.locator("#history-list .history-item", has=page.locator(".history-merge-box"))
            older_item.get_by_role("button", name="Undo archive").click()
            page.wait_for_selector("#history-toast:not([hidden])")
            assert "rolled back archive batch" in page.locator("#history-toast").inner_text()
            page.click("#btn-history-close")
            page.wait_for_timeout(150)
            assert not page.locator("#history-dialog").is_visible()

            browser.close()
        assert not errors, f"Browser errors: {errors}"

    try:
        err_box: list[BaseException] = []

        def _runner() -> None:
            try:
                _drive()
            except BaseException as exc:  # noqa: BLE001
                err_box.append(exc)

        pw_thread = threading.Thread(target=_runner)
        pw_thread.start()
        pw_thread.join(timeout=45.0)
        assert not pw_thread.is_alive()
        if err_box:
            raise err_box[0]

        by_id = {a["id"]: a for a in mock_state.assets}
        # Winner received rating + GPS + favorite + description
        assert by_id[win_id]["isFavorite"] is True
        assert by_id[win_id]["exifInfo"]["rating"] == 5
        assert by_id[win_id]["exifInfo"]["latitude"] == pytest.approx(35.0116)
        assert by_id[win_id]["exifInfo"]["longitude"] == pytest.approx(135.7681)
        # Selective undo restored older burst loser back to timeline while keeping newer standalone asset archived
        assert by_id[los_id]["visibility"] == "timeline"
        assert by_id[extra_id]["visibility"] == "archive"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        await mock_client.close()


@pytest.mark.asyncio
async def test_bulk_id_response_soft_failures_for_albums_and_tags() -> None:
    """HTTP 200 BulkIdResponseDto with success:false is surfaced as warning or error, while duplicate is ok."""
    plan = plan_metadata_merge(
        {"asset_id": "win-soft", "is_favorite": False, "album_ids": [], "tag_ids": []},
        [
            {
                "asset_id": "los-soft",
                "albums": [
                    {"id": "alb-dup", "albumName": "Already There"},
                    {"id": "alb-denied", "albumName": "Shared ReadOnly"},
                ],
                "tags": [
                    {"id": "tag-dup", "name": "already"},
                    {"id": "tag-denied", "name": "locked"},
                ],
            }
        ],
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/albums/alb-dup/assets":
            return httpx.Response(
                200, json=[{"id": "win-soft", "success": False, "error": "duplicate"}]
            )
        if request.url.path == "/api/albums/alb-denied/assets":
            return httpx.Response(
                200, json=[{"id": "win-soft", "success": False, "error": "no_permission"}]
            )
        if request.url.path == "/api/tags/tag-dup/assets":
            return httpx.Response(
                200, json=[{"id": "win-soft", "success": False, "error": "duplicate"}]
            )
        if request.url.path == "/api/tags/tag-denied/assets":
            return httpx.Response(
                200, json=[{"id": "win-soft", "success": False, "error": "no_permission"}]
            )
        return httpx.Response(404)

    async with ImmichClient(
        "http://v4.local", "k", transport=httpx.MockTransport(_handler), max_retries=0
    ) as client:
        out = await apply_metadata_merge(client, plan, dry_run=False, strict=False)
        assert out["album_ids"] == ["alb-dup"]
        assert out["album_names"] == ["Already There"]
        assert out["tag_ids"] == ["tag-dup"]
        assert out["tag_names"] == ["already"]
        assert any("alb-denied" in w and "no_permission" in w for w in out["warnings"])
        assert any("tag-denied" in w and "no_permission" in w for w in out["warnings"])

        with pytest.raises(ImmichPermissionError):
            await apply_metadata_merge(client, plan, dry_run=False, strict=True)
        with pytest.raises(ImmichPermissionError):
            await client.add_tags_to_asset(["tag-denied"], "win-soft", strict=True)


@pytest.mark.asyncio
async def test_legacy_server_stripping_filter_reissues_flat_page1_and_handles_empty_next_page() -> None:
    """Legacy server returning 200+nextPage on stripped filter discards page 1 and retries flat page 1."""
    calls: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if "filter" in body:
            # Simulates NestJS ValidationPipe whitelist stripping `filter` and returning unfiltered page 1
            return httpx.Response(
                200,
                json={
                    "assets": {
                        "count": 1,
                        "items": [make_immich_asset_dto("unfiltered-leak", file_name="leak.jpg")],
                        "nextPage": "2",
                    }
                },
            )
        page = int(body.get("page") or 1)
        if page == 1:
            assert body.get("albumIds") == ["alb-target"]
            return httpx.Response(
                200,
                json={
                    "assets": {
                        "count": 1,
                        "items": [make_immich_asset_dto("alb-only-1", file_name="a1.jpg")],
                        "nextPage": "2",
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "assets": {
                    "count": 1,
                    "items": [make_immich_asset_dto("alb-only-2", file_name="a2.jpg")],
                    "nextPage": "",  # empty string must terminate cleanly without ValueError
                }
            },
        )

    async with ImmichClient(
        "http://v2-whitelist.local", "k", transport=httpx.MockTransport(_handler), max_retries=0
    ) as client:
        ids = await client.list_album_asset_ids("alb-target")
        assert ids == {"alb-only-1", "alb-only-2"}
        assert "unfiltered-leak" not in ids
        assert client.search_schema_mode == "legacy_flat"
        assert calls[0].get("filter") is not None
        assert calls[1].get("page") == 1 and "filter" not in calls[1]
        assert calls[2].get("page") == 2

    # Single-page legacy server (nextPage: None, NO nextCursor key) must ALSO discard stripped filter page 1
    single_calls: list[dict[str, Any]] = []

    def _single_page_legacy(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        single_calls.append(body)
        if "filter" in body:
            return httpx.Response(
                200,
                json={
                    "assets": {
                        "count": 2,
                        "items": [
                            make_immich_asset_dto("leak-1", file_name="l1.jpg"),
                            make_immich_asset_dto("leak-2", file_name="l2.jpg"),
                        ],
                        "nextPage": None,
                    }
                },
            )
        assert body.get("albumIds") == ["alb-only"]
        return httpx.Response(
            200,
            json={
                "assets": {
                    "count": 1,
                    "items": [make_immich_asset_dto("alb-single-1", file_name="ok.jpg")],
                    "nextPage": None,
                }
            },
        )

    async with ImmichClient(
        "http://v2-single.local", "k", transport=httpx.MockTransport(_single_page_legacy), max_retries=0
    ) as client:
        single_ids = await client.list_album_asset_ids("alb-only")
        assert single_ids == {"alb-single-1"}
        assert client.search_schema_mode == "legacy_flat"
        assert len(single_calls) == 2
        assert "filter" in single_calls[0]
        assert single_calls[1].get("page") == 1 and "filter" not in single_calls[1]


@pytest.mark.asyncio
async def test_history_large_batch_no_truncation_rearchive_guard_and_stack_selective_undo(
    tmp_path: Path,
) -> None:
    """Verify CTE batch grouping avoids truncation, undone archive never resurrects, and stack selective undo works."""
    from immich_triage.client import ImmichAsset

    settings = resolve_settings(data_dir=tmp_path / "hist_edge")
    # Seed 65 assets for a large batch plus 4 assets for two stack batches
    all_dtos = [
        make_immich_asset_dto(f"93000000-0000-4000-8000-{i:012d}", file_name=f"IMG_{i:04d}.jpg")
        for i in range(69)
    ]
    mock_state = MockImmichState(require_v3_filter=True, assets=all_dtos)

    async with TriageDB(settings.db_path) as db:
        await db.upsert_assets([ImmichAsset.from_api(a) for a in all_dtos])

        # 1. Log a 65-asset archive batch (older) and a 1-asset re-archive batch (newer)
        batch1_ids = [d["id"] for d in all_dtos[:65]]
        t1 = "2026-12-27T10:00:00+00:00"
        t2 = "2026-12-27T10:01:00+00:00"
        t3 = "2026-12-27T10:02:00+00:00"
        await db.record_actions(batch1_ids, "archive", executed_at=t1)

        # Undo batch1, then re-archive batch1[0] in a newer batch t3
        await db.record_actions(batch1_ids, "restore", details={"undo_of": t1}, executed_at=t2)
        await db.record_actions([batch1_ids[0]], "archive", executed_at=t3)

        batches = await db.list_action_batches(limit=3)
        assert len(batches) == 3
        by_ts = {b["executed_at"]: b for b in batches}
        # Large 65-asset batch is NOT truncated and its older undone archive is NOT undoable
        assert by_ts[t1]["asset_count"] == 65
        assert by_ts[t1]["can_undo"] is False
        assert await db.get_latest_undoable_batch(executed_at=t1) is None
        # Latest re-archive batch IS undoable
        assert by_ts[t3]["asset_count"] == 1
        assert by_ts[t3]["can_undo"] is True

    # 2. Selective undo of an older stack batch via FastAPI POST /api/undo
    mock_client = ImmichClient(
        "http://mock.local",
        mock_state.api_key,
        transport=httpx.ASGITransport(app=create_mock_immich_app(mock_state)),
    )
    app = create_app(settings, dry_run=False, client_override=mock_client)
    s1_ids = [all_dtos[65]["id"], all_dtos[66]["id"]]
    s2_ids = [all_dtos[67]["id"], all_dtos[68]["id"]]

    async with TriageDB(settings.db_path) as db:
        await db.replace_burst_groups(
            [
                BurstGroupRecord(
                    group_id="burst:stk1",
                    source="timestamp_clip",
                    winner_asset_id=s1_ids[0],
                    members=[
                        BurstMemberRecord(s1_ids[0], 1, 90.0, True, False, ["KEEP #1"]),
                        BurstMemberRecord(s1_ids[1], 2, 70.0, False, False, ["Softer"]),
                    ],
                ),
                BurstGroupRecord(
                    group_id="burst:stk2",
                    source="timestamp_clip",
                    winner_asset_id=s2_ids[0],
                    members=[
                        BurstMemberRecord(s2_ids[0], 1, 91.0, True, False, ["KEEP #1"]),
                        BurstMemberRecord(s2_ids[1], 2, 71.0, False, False, ["Softer"]),
                    ],
                ),
            ]
        )

    with TestClient(app) as client:
        r_s1 = client.post("/api/actions", json={"asset_ids": s1_ids, "action": "stack"})
        assert r_s1.status_code == 200
        time.sleep(0.02)
        r_s2 = client.post("/api/actions", json={"asset_ids": s2_ids, "action": "stack"})
        assert r_s2.status_code == 200

        hist_batches = client.get("/api/history?limit=10").json()["items"]
        stack_batches = [b for b in hist_batches if b["action"] == "stack"]
        assert len(stack_batches) == 2
        # Oldest stack batch is index 1 (newest first)
        ts_s1 = stack_batches[1]["executed_at"]
        assert stack_batches[1]["can_undo"] is True

        assert len(mock_state.stacks) == 2
        # Selectively undo the OLDER stack batch (s1) while leaving s2 stacked
        r_undo = client.post("/api/undo", json={"action": "stack", "batch_timestamp": ts_s1})
        assert r_undo.status_code == 200
        assert r_undo.json()["undone"] is True
        assert len(mock_state.stacks) == 1
        remaining_stack = next(iter(mock_state.stacks.values()))
        assert set(remaining_stack["assetIds"]) == set(s2_ids)
    await mock_client.close()


def test_raw_jpeg_missing_timestamp_no_false_pair_and_tier2_preference_guard() -> None:
    """Missing timestamps with empty original_path must not pair; positive CLIP/dir pairs safely."""
    import numpy as np

    from immich_triage.bursts import cluster_and_rank_bursts, is_raw_filename

    base = {
        "visibility": "timeline",
        "exif_make": "Sony",
        "exif_model": "A7IV",
        "sharpness_subject": 120.0,
        "clip_quality_score": 0.8,
        "width": 4000,
        "height": 3000,
        "file_size_bytes": 10_000_000,
        "face_count": 0,
        "eyes_open_score": 0.5,
        "blink_detected": False,
        "exposure_flag": "ok",
        "junk_category": None,
        "is_favorite": False,
    }
    # Same stem, same camera, missing timestamps, empty original_path, no CLIP -> MUST NOT pair
    no_ts_empty = [
        {**base, "id": "raw-1", "original_file_name": "IMG_0001.DNG", "original_path": ""},
        {**base, "id": "jpg-1", "original_file_name": "IMG_0001.JPG", "original_path": ""},
    ]
    assert cluster_and_rank_bursts(no_ts_empty, [], pair_raw_jpeg=True) == []

    # Same stem, missing timestamps, matching non-empty directory (including Windows vs POSIX separators) -> pairs
    same_dir = [
        {**base, "id": "raw-2", "original_file_name": "IMG_0002.DNG", "original_path": r"C:\DCIM\101\IMG_0002.DNG"},
        {**base, "id": "jpg-2", "original_file_name": "IMG_0002.JPG", "original_path": "C:/DCIM/101/IMG_0002.JPG"},
    ]
    assert len(cluster_and_rank_bursts(same_dir, [], pair_raw_jpeg=True)) == 1

    # Same stem, missing timestamps, empty paths, matching CLIP embedding -> pairs
    emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    same_clip = [
        {**base, "id": "raw-3", "original_file_name": "IMG_0003.DNG", "original_path": "", "clip_embedding": emb},
        {**base, "id": "jpg-3", "original_file_name": "IMG_0003.JPG", "original_path": "", "clip_embedding": emb},
    ]
    assert len(cluster_and_rank_bursts(same_clip, [], pair_raw_jpeg=True)) == 1

    # RAW + PNG + JPEG with --prefer-raw puts RAW at #1 ahead of PNG (#2) and JPEG (#3)
    mixed = [
        {**base, "id": "a-raw", "original_file_name": "DSC_9.ARW", "file_created_at": "2026-12-01T08:00:00Z", "sharpness_subject": 100.0, "clip_embedding": emb},
        {**base, "id": "b-png", "original_file_name": "DSC_9.PNG", "file_created_at": "2026-12-01T08:00:01Z", "sharpness_subject": 150.0, "clip_embedding": emb},
        {**base, "id": "c-jpg", "original_file_name": "DSC_9.JPG", "file_created_at": "2026-12-01T08:00:02Z", "sharpness_subject": 140.0, "clip_embedding": emb},
    ]
    groups = cluster_and_rank_bursts(mixed, [], raw_jpeg_preference="raw")
    assert len(groups) == 1
    assert groups[0].members[0].asset_id == "a-raw"
    assert is_raw_filename(next(r["original_file_name"] for r in mixed if r["id"] == groups[0].members[0].asset_id))
    assert not is_raw_filename(next(r["original_file_name"] for r in mixed if r["id"] == groups[0].members[1].asset_id))


@pytest.mark.asyncio
async def test_winner_live_read_failure_blocks_non_additive_overwrite_and_preview_and_config_default(
    tmp_path: Path,
) -> None:
    """Failed live GET /assets/{winner_id} skips overwriting description/rating/GPS; merge-preview & settings default honored."""
    win_id = "83000000-0000-4000-8000-000000000001"
    los_id = "83000000-0000-4000-8000-000000000002"
    settings = resolve_settings(
        data_dir=tmp_path / "winner_read_fail",
        preserve_metadata=False,
    )
    mock_state = await _seed_kyoto_burst_db(
        settings,
        win_id,
        los_id,
        group_id="dup:live-fail",
        description="Loser caption should not overwrite unverified winner",
    )
    mock_state.assets[1]["exifInfo"]["rating"] = 5
    mock_state.assets[1]["exifInfo"]["latitude"] = 35.0116
    mock_state.assets[1]["exifInfo"]["longitude"] = 135.7681

    inner_app = create_mock_immich_app(mock_state)
    inner_transport = httpx.ASGITransport(app=inner_app)
    fail_winner_get = [True]

    async def _intercept(request: httpx.Request) -> httpx.Response:
        if fail_winner_get[0] and request.method == "GET" and request.url.path == f"/api/assets/{win_id}":
            return httpx.Response(403, json={"message": "Missing asset.read"})
        return await inner_transport.handle_async_request(request)

    mock_client = ImmichClient(
        "http://mock.local",
        mock_state.api_key,
        transport=httpx.MockTransport(_intercept),
        max_retries=0,
    )
    app = create_app(settings, dry_run=False, client_override=mock_client)

    with TestClient(app) as client:
        # 1. Server exposes settings.preserve_metadata=False in /api/stats and respects it as default
        stats = client.get("/api/stats").json()
        assert stats["preserve_metadata"] is False

        # 2. merge-preview returns 404 for unknown group, and skips non-additive fields when winner GET fails
        assert client.get("/api/bursts/dup:does-not-exist/merge-preview").status_code == 404
        prev = client.get("/api/bursts/dup:live-fail/merge-preview").json()
        assert prev["plan"]["promoted_favorite"] is True
        assert prev["plan"]["copied_description"] is None
        assert prev["plan"]["copied_rating"] is None
        assert prev["plan"]["copied_latitude"] is None
        assert any("could not be verified" in w for w in prev["warnings"])

        # 3. Executing archive with preserve_metadata=True while winner GET fails does NOT overwrite description/rating/GPS
        res = client.post(
            "/api/actions",
            json={"asset_ids": [los_id], "action": "archive", "preserve_metadata": True},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["metadata_merges"][0]["promoted_favorite"] is True
        assert body["metadata_merges"][0]["copied_description"] is None
        assert body["metadata_merges"][0]["copied_rating"] is None
        assert body["metadata_merges"][0]["copied_latitude"] is None
        assert mock_state.assets[0]["isFavorite"] is True
        assert mock_state.assets[0]["exifInfo"]["description"] is None
        assert mock_state.assets[0]["exifInfo"].get("rating") is None

        # 4. Restore and archive omitting preserve_metadata -> inherits settings.preserve_metadata=False
        fail_winner_get[0] = False
        mock_state.assets[0]["isFavorite"] = False
        client.post("/api/actions", json={"asset_ids": [los_id], "action": "restore"})
        res_default = client.post("/api/actions", json={"asset_ids": [los_id], "action": "archive"})
        assert res_default.status_code == 200
        assert res_default.json()["preserve_metadata"] is False
        assert mock_state.assets[0]["isFavorite"] is False

        # 5. Merge preview returns empty plan when winner is not on timeline OR when burst is dismissed
        client.post("/api/actions", json={"asset_ids": [los_id], "action": "restore"})
        prev_active = client.get("/api/bursts/dup:live-fail/merge-preview").json()
        assert prev_active["plan"]["has_changes"] is True

        # Archive winner (group NOT dismissed yet) -> winner_visibility != 'timeline' branch returns empty plan
        client.post("/api/actions", json={"asset_ids": [win_id], "action": "archive"})
        prev_archived_winner = client.get("/api/bursts/dup:live-fail/merge-preview").json()
        assert prev_archived_winner["plan"]["has_changes"] is False
        assert prev_archived_winner["per_loser"] == {}

        # Restore winner -> preview active again, then dismiss group -> dismissed branch returns empty plan
        client.post("/api/actions", json={"asset_ids": [win_id], "action": "restore"})
        assert client.get("/api/bursts/dup:live-fail/merge-preview").json()["plan"]["has_changes"] is True
        client.post("/api/bursts/dup:live-fail/dismiss")
        prev_dismissed = client.get("/api/bursts/dup:live-fail/merge-preview").json()
        assert prev_dismissed["plan"]["has_changes"] is False
        assert prev_dismissed["per_loser"] == {}
    await mock_client.close()

