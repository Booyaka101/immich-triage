"""Integration tests for FastAPI server endpoints and Playwright keyboard-driven UI."""

from __future__ import annotations

import os
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi import HTTPException
from fastapi.testclient import TestClient

from immich_triage.client import ImmichAsset, ImmichClient
from immich_triage.config import resolve_settings
from immich_triage.db import AssetScoreRecord, BurstGroupRecord, BurstMemberRecord, TriageDB
from immich_triage.server import _safe_thumb_file, create_app
from tests.fixtures import (
    make_immich_asset_dto,
    make_meme_jpeg,
    make_motion_blurred_jpeg,
    make_screenshot_jpeg,
    make_sharp_portrait_jpeg,
)
from tests.mock_immich import MockImmichState, create_mock_immich_app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _seed_sample_db(db_path: Path, thumbs_dir: Path) -> None:
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    sharp_jpg = make_sharp_portrait_jpeg(eyes_open=True)
    blur_jpg = make_motion_blurred_jpeg()
    meme_jpg = make_meme_jpeg()
    scr_jpg = make_screenshot_jpeg()

    (thumbs_dir / "11111111-1111-4111-8111-111111111101.jpg").write_bytes(sharp_jpg)
    (thumbs_dir / "11111111-1111-4111-8111-111111111102.jpg").write_bytes(blur_jpg)
    (thumbs_dir / "11111111-1111-4111-8111-111111111103.jpg").write_bytes(meme_jpg)
    (thumbs_dir / "11111111-1111-4111-8111-111111111104.jpg").write_bytes(scr_jpg)

    assets = [
        ImmichAsset.from_api(
            make_immich_asset_dto(
                "11111111-1111-4111-8111-111111111101",
                file_name="burst_1.jpg",
                live_photo_video_id="99999999-9999-4999-8999-999999999101",
            )
        ),
        ImmichAsset.from_api(
            make_immich_asset_dto("11111111-1111-4111-8111-111111111102", file_name="burst_2.jpg")
        ),
        ImmichAsset.from_api(
            make_immich_asset_dto(
                "11111111-1111-4111-8111-111111111103",
                file_name="IMG-20261015-WA0001.jpg",
                make=None,
                model=None,
            )
        ),
        ImmichAsset.from_api(
            make_immich_asset_dto(
                "11111111-1111-4111-8111-111111111104",
                file_name="Screenshot_20261015.png",
                make=None,
                model=None,
                width=1080,
                height=2340,
            )
        ),
    ]
    scores = [
        AssetScoreRecord(
            asset_id="11111111-1111-4111-8111-111111111101",
            model_key="ViT-B-32:test",
            sharpness_subject=180.0,
            sharpness_global=175.0,
            face_count=1,
            eyes_open_score=0.92,
            blink_detected=False,
            ear_min=0.29,
            clip_quality_score=0.88,
            luma_mean=132.0,
            dark_clip_ratio=0.01,
            bright_clip_ratio=0.01,
            exposure_flag="ok",
            meme_score=0.05,
            screenshot_score=0.04,
            receipt_score=0.01,
            document_score=0.01,
            junk_score=0.0,
            junk_category=None,
            junk_reasons=[],
            composite_score=86.5,
            face_x=0.31,
            face_y=0.22,
            face_w=0.36,
            face_h=0.46,
        ),
        AssetScoreRecord(
            asset_id="11111111-1111-4111-8111-111111111102",
            model_key="ViT-B-32:test",
            sharpness_subject=22.0,
            sharpness_global=18.0,
            face_count=1,
            eyes_open_score=0.25,
            blink_detected=True,
            ear_min=0.12,
            clip_quality_score=0.28,
            luma_mean=130.0,
            dark_clip_ratio=0.01,
            bright_clip_ratio=0.01,
            exposure_flag="ok",
            meme_score=0.04,
            screenshot_score=0.03,
            receipt_score=0.01,
            document_score=0.01,
            junk_score=0.72,
            junk_category="blurry",
            junk_reasons=["Low subject sharpness (22.0)"],
            composite_score=14.2,
            face_x=0.34,
            face_y=0.24,
            face_w=0.35,
            face_h=0.45,
        ),
        AssetScoreRecord(
            asset_id="11111111-1111-4111-8111-111111111103",
            model_key="ViT-B-32:test",
            sharpness_subject=120.0,
            sharpness_global=120.0,
            face_count=0,
            eyes_open_score=0.5,
            blink_detected=False,
            ear_min=None,
            clip_quality_score=0.75,
            luma_mean=145.0,
            dark_clip_ratio=0.02,
            bright_clip_ratio=0.05,
            exposure_flag="ok",
            meme_score=0.94,
            screenshot_score=0.05,
            receipt_score=0.01,
            document_score=0.01,
            junk_score=0.94,
            junk_category="meme",
            junk_reasons=["OpenCLIP meme 0.86", "WhatsApp filename/path (-WA)"],
            composite_score=40.0,
        ),
        AssetScoreRecord(
            asset_id="11111111-1111-4111-8111-111111111104",
            model_key="ViT-B-32:test",
            sharpness_subject=130.0,
            sharpness_global=130.0,
            face_count=0,
            eyes_open_score=0.5,
            blink_detected=False,
            ear_min=None,
            clip_quality_score=0.72,
            luma_mean=210.0,
            dark_clip_ratio=0.01,
            bright_clip_ratio=0.10,
            exposure_flag="ok",
            meme_score=0.05,
            screenshot_score=0.91,
            receipt_score=0.02,
            document_score=0.02,
            junk_score=0.91,
            junk_category="screenshot",
            junk_reasons=["OpenCLIP screenshot 0.78", "Screenshot filename/path"],
            composite_score=42.0,
        ),
    ]
    bursts = [
        BurstGroupRecord(
            group_id="dup:group-alpha",
            source="immich_duplicate",
            winner_asset_id="11111111-1111-4111-8111-111111111101",
            members=[
                BurstMemberRecord(
                    asset_id="11111111-1111-4111-8111-111111111101",
                    rank=1,
                    composite_score=86.5,
                    is_winner=True,
                    is_user_override=False,
                    reasons=["KEEP #1 best frame", "Eyes open (EAR 0.29)"],
                ),
                BurstMemberRecord(
                    asset_id="11111111-1111-4111-8111-111111111102",
                    rank=2,
                    composite_score=14.2,
                    is_winner=False,
                    is_user_override=False,
                    reasons=["Blink detected (EAR 0.12)", "Softer subject (-88% vs #1)"],
                ),
            ],
        )
    ]

    async with TriageDB(db_path) as db:
        await db.upsert_assets(assets)
        await db.upsert_scores(scores)
        await db.replace_burst_groups(bursts)


@pytest.mark.asyncio
async def test_server_endpoints_and_safety_guards(tmp_path: Path) -> None:
    settings = resolve_settings(data_dir=tmp_path / "data")
    await _seed_sample_db(settings.db_path, settings.thumbs_dir)

    mock_state = MockImmichState(
        assets=[
            make_immich_asset_dto("11111111-1111-4111-8111-111111111101"),
            make_immich_asset_dto("11111111-1111-4111-8111-111111111102"),
            make_immich_asset_dto("11111111-1111-4111-8111-111111111103"),
            make_immich_asset_dto("11111111-1111-4111-8111-111111111104"),
        ]
    )
    mock_client = ImmichClient(
        "http://mock.local",
        mock_state.api_key,
        transport=httpx.ASGITransport(app=create_mock_immich_app(mock_state)),
    )
    app = create_app(settings, dry_run=False, client_override=mock_client)

    with TestClient(app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "Immich Triage" in r_html.text

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["immich_reachable"] is True

        r_stats = client.get("/api/stats")
        assert r_stats.status_code == 200
        assert r_stats.json()["burst_groups"] == 1
        assert r_stats.json()["junk_total"] == 3

        r_thumb = client.get("/api/thumb/11111111-1111-4111-8111-111111111101")
        assert r_thumb.status_code == 200
        assert r_thumb.headers["content-type"].startswith("image/jpeg")

        # Override winner to frame #2
        r_win = client.post(
            "/api/bursts/dup:group-alpha/winner",
            json={"asset_id": "11111111-1111-4111-8111-111111111102"},
        )
        assert r_win.status_code == 200
        bursts_after = client.get("/api/bursts").json()
        assert bursts_after["items"][0]["winner_asset_id"] == "11111111-1111-4111-8111-111111111102"
        members_by_id = {m["asset_id"]: m for m in bursts_after["items"][0]["members"]}
        assert members_by_id["11111111-1111-4111-8111-111111111101"]["face_bbox"] == {
            "x": 0.31,
            "y": 0.22,
            "w": 0.36,
            "h": 0.46,
        }
        assert members_by_id["11111111-1111-4111-8111-111111111102"]["face_bbox"] == {
            "x": 0.34,
            "y": 0.24,
            "w": 0.35,
            "h": 0.45,
        }

        # Trash must refuse without confirm_trash=True
        r_refused = client.post(
            "/api/actions",
            json={
                "asset_ids": ["11111111-1111-4111-8111-111111111103"],
                "action": "trash",
                "confirm_trash": False,
            },
        )
        assert r_refused.status_code == 400

        # Quarantine meme -> creates 'Triage: Review' album
        r_q = client.post(
            "/api/actions",
            json={
                "asset_ids": ["11111111-1111-4111-8111-111111111103"],
                "action": "quarantine",
            },
        )
        assert r_q.status_code == 200
        assert len(mock_state.albums) == 1
        assert mock_state.albums[0]["albumName"] == "Triage: Review"

        # Archive screenshot -> PUT /api/assets visibility='archive'
        r_a = client.post(
            "/api/actions",
            json={
                "asset_ids": ["11111111-1111-4111-8111-111111111104"],
                "action": "archive",
            },
        )
        assert r_a.status_code == 200
        assert mock_state.assets[3]["visibility"] == "archive"

        # Stack burst via POST /api/actions with winner first
        r_stk = client.post(
            "/api/actions",
            json={
                "asset_ids": [
                    "11111111-1111-4111-8111-111111111102",
                    "11111111-1111-4111-8111-111111111101",
                ],
                "action": "stack",
            },
        )
        assert r_stk.status_code == 200
        stk_data = r_stk.json()
        assert stk_data["primary_asset_id"] == "11111111-1111-4111-8111-111111111102"
        assert stk_data["live_photo_companion_count"] == 1
        assert stk_data["stack_id"] in mock_state.stacks
        assert client.get("/api/stats").json()["can_undo_stack"] is True

        # Roll back stack via POST /api/undo
        r_undo_stk = client.post("/api/undo", json={"action": "stack"})
        assert r_undo_stk.status_code == 200
        undo_stk_data = r_undo_stk.json()
        assert undo_stk_data["undone"] is True
        assert undo_stk_data["stacks_deleted"] == 1
        assert mock_state.stacks == {}
        assert client.get("/api/stats").json()["can_undo_stack"] is False

        # Attempting to target the Live Photo companion video ID directly must 400
        r_lp_block = client.post(
            "/api/actions",
            json={
                "asset_ids": ["99999999-9999-4999-8999-999999999101"],
                "action": "trash",
                "confirm_trash": True,
            },
        )
        assert r_lp_block.status_code == 400

        # Dismiss burst -> Keep All clears active burst count cleanly
        r_dim = client.post("/api/bursts/dup:group-alpha/dismiss")
        assert r_dim.status_code == 200
        assert r_dim.json()["dismissed_count"] == 2
        bursts_dismissed = client.get("/api/bursts").json()
        assert bursts_dismissed["total"] == 0 and bursts_dismissed["items"] == []

        # Sniff WebP thumbnail media type
        webp_path = settings.thumbs_dir / "11111111-1111-4111-8111-111111111199.jpg"
        webp_path.write_bytes(b"RIFF\x24\x00\x00\x00WEBPVP8 \x18\x00\x00\x00")
        r_webp = client.get("/api/thumb/11111111-1111-4111-8111-111111111199")
        assert r_webp.status_code == 200
        assert r_webp.headers["content-type"] == "image/webp"

    await mock_client.close()


@pytest.mark.asyncio
async def test_ui_keyboard_workflows_with_playwright(tmp_path: Path) -> None:
    playwright_sync = pytest.importorskip("playwright.sync_api")

    settings = resolve_settings(data_dir=tmp_path / "ui_data")
    await _seed_sample_db(settings.db_path, settings.thumbs_dir)

    mock_state = MockImmichState(
        assets=[
            make_immich_asset_dto("11111111-1111-4111-8111-111111111101"),
            make_immich_asset_dto("11111111-1111-4111-8111-111111111102"),
            make_immich_asset_dto("11111111-1111-4111-8111-111111111103"),
            make_immich_asset_dto("11111111-1111-4111-8111-111111111104"),
        ]
    )
    mock_client = ImmichClient(
        "http://mock.local",
        mock_state.api_key,
        transport=httpx.ASGITransport(app=create_mock_immich_app(mock_state)),
    )
    app = create_app(settings, dry_run=False, client_override=mock_client)

    port = _find_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started

    def _drive_browser() -> None:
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

            assert page.locator("#burst-grid .card").count() == 2
            assert page.locator("#burst-grid .card.is-winner").count() == 1
            assert "LIVE PHOTO" in page.locator("#burst-grid .card").nth(0).inner_text()

            # Press '2' to override winner to second card; verify PICKED/RANK badges
            page.keyboard.press("2")
            page.locator("#burst-grid .card").nth(1).get_by_text("KEEP (PICKED)").wait_for(timeout=5000)
            card0_text = page.locator("#burst-grid .card").nth(0).inner_text()
            card1_text = page.locator("#burst-grid .card").nth(1).inner_text()
            assert "RANK #1" in card0_text and "LOSER #1" not in card0_text
            assert "KEEP (PICKED)" in card1_text and "Winner [2]" in card1_text

            # Click "Stack group (KEEP #1 on top)" -> posts winner-first stack action and updates badges
            stack_btn = page.get_by_role("button", name="Stack group (KEEP #1 on top)")
            assert stack_btn.is_visible()
            stack_btn.click()
            page.locator("#burst-grid .card").nth(1).get_by_text("STACK PRIMARY").wait_for(timeout=5000)
            assert "STACKED" in page.locator("#toast-announcer").inner_text()
            assert len(mock_state.stacks) == 1
            only_stack = next(iter(mock_state.stacks.values()))
            assert only_stack["primaryAssetId"] == "11111111-1111-4111-8111-111111111102"
            assert "STACKED" in page.locator("#burst-grid .card").nth(0).inner_text()
            assert "STACK PRIMARY" in page.locator("#burst-grid .card").nth(1).inner_text()
            assert page.locator("#stat-stacked").inner_text() == "2"
            assert "Undo Stack" in page.locator("#btn-undo").inner_text()
            assert page.locator("#btn-burst-stack").inner_text() == "Stacked (KEEP #1 on top)"
            assert page.locator("#btn-burst-stack").is_disabled() is True

            # Click "Undo Stack" in UI -> deletes stack on Immich and clears stack badges
            page.click("#btn-undo")
            page.wait_for_function(
                "() => document.querySelector('#stat-stacked')?.textContent === '0'",
                timeout=5000,
            )
            assert "UNDO" in page.locator("#toast-announcer").inner_text()
            assert len(mock_state.stacks) == 0
            assert page.locator("#stat-stacked").inner_text() == "0"
            assert "STACK PRIMARY" not in page.locator("#burst-grid .card").nth(1).inner_text()
            assert page.locator("#btn-burst-stack").is_disabled() is False

            # Re-stack so Live Photo + Stack warning in trash dialog can be verified, then override winner -> Re-stack state
            stack_btn.click()
            page.wait_for_function(
                "() => document.querySelector('#btn-burst-stack')?.textContent === 'Stacked (KEEP #1 on top)'",
                timeout=5000,
            )
            assert len(mock_state.stacks) == 1
            page.keyboard.press("1")
            page.wait_for_function(
                "() => document.querySelector('#btn-burst-stack')?.textContent === 'Re-stack group (KEEP #1 on top)'",
                timeout=5000,
            )
            assert page.locator("#btn-burst-stack").inner_text() == "Re-stack group (KEEP #1 on top)"
            assert page.locator("#btn-burst-stack").is_disabled() is False
            page.keyboard.press("2")
            page.wait_for_function(
                "() => document.querySelector('#btn-burst-stack')?.textContent === 'Stacked (KEEP #1 on top)'",
                timeout=5000,
            )
            assert page.locator("#btn-burst-stack").inner_text() == "Stacked (KEEP #1 on top)"

            # Opening trash dialog with the Live Photo selected must surface Live Photo & stack warnings
            page.keyboard.press("d")
            page.wait_for_selector("#trash-dialog[open]")
            dialog_text = page.locator("#trash-dialog-body").inner_text()
            assert "livePhotoVideoId" in dialog_text
            assert "existing stack" in dialog_text
            page.click('#trash-dialog button[value="cancel"]')
            page.wait_for_timeout(150)

            # Press 'Q' to stage selected loser into Triage: Review album
            page.keyboard.press("q")
            page.wait_for_function(
                "() => (document.querySelector('#toast-announcer')?.textContent || '').includes('QUARANTINE')",
                timeout=5000,
            )
            assert "QUARANTINE" in page.locator("#toast-announcer").inner_text()

            # Switch to Junk Quarantine tab, select all (3 junk items), then switch filter -> hidden selections clear
            page.click("#tab-junk")
            page.wait_for_selector("#junk-grid .card")
            page.click("#btn-junk-select-all")
            assert page.evaluate("state.junkSelected.size") == 3
            assert "(3)" in page.locator("#btn-junk-archive").inner_text()
            page.click('button[data-cat="meme"]')
            page.wait_for_timeout(200)
            assert page.locator("#junk-grid .card").count() == 1
            assert page.evaluate("state.junkSelected.size") == 1
            page.click('button[data-cat="docs"]')
            page.wait_for_timeout(200)
            assert page.evaluate("state.junkSelected.size") == 0
            page.click('button[data-cat="meme"]')
            page.wait_for_timeout(200)
            assert page.locator("#junk-grid .card").count() == 1

            # Press 'D' -> opens modal dialog; cancel first
            page.keyboard.press("d")
            page.wait_for_selector("#trash-dialog[open]")
            page.click('#trash-dialog button[value="cancel"]')
            page.wait_for_timeout(150)
            assert mock_state.assets[2]["isTrashed"] is False

            # Press 'D' -> confirm move to Trash
            page.keyboard.press("d")
            page.wait_for_selector("#trash-dialog[open]")
            page.click('#trash-dialog button[value="confirm"]')
            page.wait_for_timeout(300)
            assert mock_state.assets[2]["isTrashed"] is True

            # Switch back to Burst Ranker and press 'X' to Keep All / Dismiss burst
            page.click("#tab-bursts")
            page.wait_for_selector("#burst-grid .card")
            page.keyboard.press("x")
            page.wait_for_timeout(300)
            assert page.locator("#burst-grid .card").count() == 0
            assert page.locator("#burst-empty").is_visible()

            browser.close()
        assert not errors, f"Browser errors occurred: {errors}"

    try:
        # Run sync_playwright on a worker thread so it doesn't clash with pytest's asyncio loop
        err_box: list[BaseException] = []

        def _runner() -> None:
            try:
                _drive_browser()
            except BaseException as exc:  # noqa: BLE001
                err_box.append(exc)

        pw_thread = threading.Thread(target=_runner)
        pw_thread.start()
        pw_thread.join(timeout=45.0)
        assert not pw_thread.is_alive(), "Playwright browser test timed out"
        if err_box:
            raise err_box[0]
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        await mock_client.close()


@pytest.mark.asyncio
async def test_fullsize_image_proxy_cache_lru_traversal_and_fallback(tmp_path: Path) -> None:
    preview_bytes = make_sharp_portrait_jpeg(eyes_open=True)
    full_a = b"\xff\xd8\xff\xe0" + (b"A" * 600)
    full_b = b"\xff\xd8\xff\xe0" + (b"B" * 600)
    full_c = b"\xff\xd8\xff\xe0" + (b"C" * 600)

    # Cap allows two ~604-byte files (~1208 bytes), forcing LRU eviction on the third
    settings = resolve_settings(
        data_dir=tmp_path / "cache_data",
        fullsize_cache_max_bytes=1300,
    )
    settings.thumbs_dir.mkdir(parents=True, exist_ok=True)
    (settings.thumbs_dir / "asset-a.jpg").write_bytes(preview_bytes)
    (settings.thumbs_dir / "asset-missing-full.jpg").write_bytes(preview_bytes)

    mock_state = MockImmichState(
        assets=[
            make_immich_asset_dto("asset-a"),
            make_immich_asset_dto("asset-b"),
            make_immich_asset_dto("asset-c"),
            make_immich_asset_dto("asset-missing-full"),
        ],
        thumbnails={
            "asset-a": preview_bytes,
            "asset-b": preview_bytes,
            "asset-c": preview_bytes,
        },
        fullsize_thumbnails={
            "asset-a": full_a,
            "asset-b": full_b,
            "asset-c": full_c,
        },
    )
    mock_client = ImmichClient(
        "http://mock.local",
        mock_state.api_key,
        transport=httpx.ASGITransport(app=create_mock_immich_app(mock_state)),
    )
    app = create_app(settings, dry_run=False, client_override=mock_client)

    with TestClient(app) as client:
        # 1. Path-traversal and invalid size rejection
        for raw_bad in ("../secret", "..\\secret", "..", ".", "a/b", "foo.jpg"):
            with pytest.raises(HTTPException) as exc_info:
                _safe_thumb_file(settings.fullsize_cache_dir, raw_bad)
            assert exc_info.value.status_code == 400
        for bad_id in ("..%5Csecret", "..secret", "foo.bar", "a%20b"):
            r_bad = client.get(f"/api/image/{bad_id}?size=fullsize")
            assert r_bad.status_code == 400
        r_slash = client.get("/api/image/..%2Fsecret?size=fullsize")
        assert r_slash.status_code in (400, 404)
        r_bad_size = client.get("/api/image/asset-a?size=original")
        assert r_bad_size.status_code == 400

        # 2. First fullsize fetch caches on disk under fullsize_cache; second request serves from disk
        r1 = client.get("/api/image/asset-a?size=fullsize")
        assert r1.status_code == 200
        assert r1.content == full_a
        assert "X-Immich-Triage-Fallback" not in r1.headers
        assert (settings.fullsize_cache_dir / "asset-a.jpg").exists()

        req_count_before = len(mock_state.recorded_requests)
        r1_cached = client.get("/api/image/asset-a?size=fullsize")
        assert r1_cached.status_code == 200
        assert r1_cached.content == full_a
        assert len(mock_state.recorded_requests) == req_count_before

        # 3. LRU eviction: make asset-a older, add asset-b, touch asset-a via hit, then add asset-c -> asset-b evicted
        cache_a = settings.fullsize_cache_dir / "asset-a.jpg"
        os.utime(cache_a, (1_700_000_000, 1_700_000_000))
        r_b = client.get("/api/image/asset-b?size=fullsize")
        assert r_b.status_code == 200
        cache_b = settings.fullsize_cache_dir / "asset-b.jpg"
        os.utime(cache_b, (1_700_000_010, 1_700_000_010))

        # Access asset-a again so its mtime refreshes to newest (making asset-b the LRU victim)
        r_a_hit = client.get("/api/image/asset-a?size=fullsize")
        assert r_a_hit.status_code == 200

        r_c = client.get("/api/image/asset-c?size=fullsize")
        assert r_c.status_code == 200
        assert r_c.content == full_c
        assert cache_a.exists()
        assert (settings.fullsize_cache_dir / "asset-c.jpg").exists()
        assert not cache_b.exists()
        cached_total = sum(p.stat().st_size for p in settings.fullsize_cache_dir.iterdir() if p.is_file())
        assert cached_total <= 1300

        # 4. Immich 404 on fullsize falls back to cached preview with X-Immich-Triage-Fallback: preview and no-store
        r_404_fb = client.get("/api/image/asset-missing-full?size=fullsize")
        assert r_404_fb.status_code == 200
        assert r_404_fb.content == preview_bytes
        assert r_404_fb.headers.get("X-Immich-Triage-Fallback") == "preview"
        assert r_404_fb.headers.get("Cache-Control") == "no-store"

        # 4b. Immich 404 on fullsize when preview is NOT cached locally still falls back to remote preview
        mock_state.fullsize_status_code = 404
        (settings.fullsize_cache_dir / "asset-b.jpg").unlink(missing_ok=True)
        (settings.thumbs_dir / "asset-b.jpg").unlink(missing_ok=True)
        r_404_remote_fb = client.get("/api/image/asset-b?size=fullsize")
        assert r_404_remote_fb.status_code == 200
        assert r_404_remote_fb.content == preview_bytes
        assert r_404_remote_fb.headers.get("X-Immich-Triage-Fallback") == "preview"
        assert r_404_remote_fb.headers.get("Cache-Control") == "no-store"
        mock_state.fullsize_status_code = None

        # 4c. Single file larger than fullsize_cache_max_bytes is served cleanly without breaking cap
        oversized = b"\xff\xd8\xff\xe0" + (b"Z" * 2000)
        mock_state.fullsize_thumbnails["asset-big"] = oversized
        r_big = client.get("/api/image/asset-big?size=fullsize")
        assert r_big.status_code == 200
        assert r_big.content == oversized
        assert not (settings.fullsize_cache_dir / "asset-big.jpg").exists()

        # 5. Immich 400 on fullsize also falls back to cached preview with no-store
        mock_state.fullsize_status_code = 400
        (settings.fullsize_cache_dir / "asset-a.jpg").unlink(missing_ok=True)
        r_400_fb = client.get("/api/image/asset-a?size=fullsize")
        assert r_400_fb.status_code == 200
        assert r_400_fb.content == preview_bytes
        assert r_400_fb.headers.get("X-Immich-Triage-Fallback") == "preview"
        assert r_400_fb.headers.get("Cache-Control") == "no-store"
        mock_state.fullsize_status_code = None

        # 5b. HEIC asset without fullsize follows Immich's same-origin 302 -> /api/assets/{id}/thumbnail?size=preview
        heic_preview = b"\xff\xd8\xff\xe0" + (b"H" * 200)
        mock_state.assets.append(make_immich_asset_dto("asset-heic", file_name="IMG_99.HEIC"))
        mock_state.thumbnails["asset-heic"] = heic_preview
        r_heic = client.get("/api/image/asset-heic?size=fullsize")
        assert r_heic.status_code == 200
        assert r_heic.content == heic_preview
        assert ("GET", "/api/assets/asset-heic/thumbnail?size=fullsize", None) in mock_state.recorded_requests
        assert ("GET", "/api/assets/asset-heic/thumbnail?size=preview", None) in mock_state.recorded_requests

    await mock_client.close()

    # 6. Offline mode (client is None) falls back to cached preview with header, 404 when absent
    offline_settings = resolve_settings(data_dir=tmp_path / "offline_data")
    offline_settings.thumbs_dir.mkdir(parents=True, exist_ok=True)
    (offline_settings.thumbs_dir / "asset-offline.jpg").write_bytes(preview_bytes)
    offline_app = create_app(offline_settings, dry_run=False, client_override=None)
    with TestClient(offline_app) as offline_client:
        r_off = offline_client.get("/api/image/asset-offline?size=fullsize")
        assert r_off.status_code == 200
        assert r_off.content == preview_bytes
        assert r_off.headers.get("X-Immich-Triage-Fallback") == "preview"

        r_off_missing = offline_client.get("/api/image/asset-none?size=fullsize")
        assert r_off_missing.status_code == 404


@pytest.mark.asyncio
async def test_ui_loupe_worked_example_with_playwright(tmp_path: Path) -> None:
    playwright_sync = pytest.importorskip("playwright.sync_api")

    settings = resolve_settings(data_dir=tmp_path / "loupe_data")
    settings.thumbs_dir.mkdir(parents=True, exist_ok=True)

    shot_ids = [f"22222222-2222-4222-8222-22222222220{i}" for i in range(1, 6)]
    full_img_open = make_sharp_portrait_jpeg(eyes_open=True)
    full_img_blink = make_sharp_portrait_jpeg(eyes_open=False)
    full_img_blur = make_motion_blurred_jpeg(19)

    shot_bytes = [full_img_open, full_img_blink, full_img_open, full_img_blur, full_img_blur]
    for sid, raw in zip(shot_ids, shot_bytes, strict=True):
        (settings.thumbs_dir / f"{sid}.jpg").write_bytes(raw)

    dtos = []
    for idx, sid in enumerate(shot_ids, start=1):
        dto = make_immich_asset_dto(
            sid,
            file_name=f"PORTRAIT_0{idx}.jpg",
            file_created_at=f"2026-11-10T14:00:0{idx}.000Z",
            width=720,
            height=720,
            file_size=4_200_000 - idx * 150_000,
        )
        dto["exifInfo"]["exposureTime"] = f"1/{500 - idx * 50}"
        dto["exifInfo"]["iso"] = 100 * idx
        dto["exifInfo"]["fNumber"] = 1.8
        dtos.append(dto)

    face_boxes = [
        (0.30, 0.20, 0.36, 0.46),
        (0.35, 0.22, 0.36, 0.46),
        (0.26, 0.19, 0.36, 0.46),
        (0.33, 0.25, 0.34, 0.44),
        (0.31, 0.21, 0.35, 0.45),
    ]
    scores = [
        AssetScoreRecord(
            asset_id=sid,
            model_key="ViT-B-32:test",
            sharpness_subject=220.0 - idx * 25.0,
            sharpness_global=180.0 - idx * 20.0,
            face_count=1,
            eyes_open_score=0.2 if idx == 2 else 0.92,
            blink_detected=(idx == 2),
            ear_min=0.11 if idx == 2 else 0.33,
            clip_quality_score=0.90 - idx * 0.05,
            luma_mean=135.0,
            dark_clip_ratio=0.01,
            bright_clip_ratio=0.01,
            exposure_flag="ok",
            meme_score=0.02,
            screenshot_score=0.01,
            receipt_score=0.01,
            document_score=0.01,
            junk_score=0.0,
            junk_category=None,
            junk_reasons=[],
            composite_score=92.0 - idx * 8.0,
            face_x=fb[0],
            face_y=fb[1],
            face_w=fb[2],
            face_h=fb[3],
        )
        for idx, (sid, fb) in enumerate(zip(shot_ids, face_boxes, strict=True), start=1)
    ]
    burst = BurstGroupRecord(
        group_id="dup:five-shot-portrait",
        source="immich_duplicate",
        winner_asset_id=shot_ids[0],
        members=[
            BurstMemberRecord(
                asset_id=sid,
                rank=idx,
                composite_score=92.0 - idx * 8.0,
                is_winner=(idx == 1),
                is_user_override=False,
                reasons=["KEEP #1 best frame"] if idx == 1 else [f"Candidate #{idx}"],
            )
            for idx, sid in enumerate(shot_ids, start=1)
        ],
    )
    async with TriageDB(settings.db_path) as db:
        await db.upsert_assets([ImmichAsset.from_api(d) for d in dtos])
        await db.upsert_scores(scores)
        await db.replace_burst_groups([burst])

    mock_state = MockImmichState(
        assets=dtos,
        thumbnails=dict(zip(shot_ids, shot_bytes, strict=True)),
        fullsize_thumbnails=dict(zip(shot_ids, shot_bytes, strict=True)),
    )
    mock_client = ImmichClient(
        "http://mock.local",
        mock_state.api_key,
        transport=httpx.ASGITransport(app=create_mock_immich_app(mock_state)),
    )
    app = create_app(settings, dry_run=False, client_override=mock_client)

    port = _find_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started

    def _drive_loupe() -> None:
        errors: list[str] = []
        with playwright_sync.sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("pageerror", lambda err: errors.append(f"pageerror: {err}"))
            page.on(
                "console",
                lambda msg: errors.append(f"console.{msg.type}: {msg.text}")
                if msg.type == "error"
                else None,
            )
            page.goto(f"http://127.0.0.1:{port}", wait_until="networkidle")
            page.wait_for_selector("#burst-grid .card")
            assert page.locator("#burst-grid .card").count() == 5

            # Worked example: press C -> opens darkroom loupe with fullsize + Face-Snap auto-enabled
            page.keyboard.press("c")
            page.wait_for_selector("#loupe-dialog[open]")
            page.wait_for_function(
                "document.getElementById('loupe-left-source').textContent === 'FULLSIZE' && "
                "document.getElementById('loupe-right-source').textContent === 'FULLSIZE'"
            )
            assert page.locator("#loupe-face-snap").get_attribute("aria-pressed") == "true"
            assert "PORTRAIT_01.jpg" in page.locator("#loupe-left-name").inner_text()
            assert "PORTRAIT_02.jpg" in page.locator("#loupe-right-name").inner_text()
            assert "1/450s" in page.locator("#loupe-delta-bar").inner_text()
            assert "ISO 100" in page.locator("#loupe-delta-bar").inner_text()
            assert page.locator("#loupe-filmstrip .filmstrip-item").count() == 5

            # Verify synchronized pointer drag shifts both panes together by the same delta
            left_tx_before = float(page.locator("#loupe-img-left").get_attribute("data-tx"))
            right_tx_before = float(page.locator("#loupe-img-right").get_attribute("data-tx"))
            vp_box = page.locator("#loupe-viewport-left").bounding_box()
            assert vp_box is not None
            cx = vp_box["x"] + vp_box["width"] / 2
            cy = vp_box["y"] + vp_box["height"] / 2
            page.mouse.move(cx, cy)
            page.mouse.down()
            page.mouse.move(cx + 60, cy + 25)
            page.mouse.up()
            page.wait_for_timeout(120)
            left_tx_after = float(page.locator("#loupe-img-left").get_attribute("data-tx"))
            right_tx_after = float(page.locator("#loupe-img-right").get_attribute("data-tx"))
            assert abs((left_tx_after - left_tx_before) - 60.0) < 3.0
            assert abs((right_tx_after - right_tx_before) - 60.0) < 3.0

            # Toggle Face-Snap off and back on with F
            page.keyboard.press("f")
            page.wait_for_timeout(100)
            assert page.locator("#loupe-face-snap").get_attribute("aria-pressed") == "false"
            page.keyboard.press("f")
            page.wait_for_timeout(100)
            assert page.locator("#loupe-face-snap").get_attribute("aria-pressed") == "true"

            # Step right with ArrowRight to #3
            page.keyboard.press("ArrowRight")
            page.wait_for_function(
                "document.getElementById('loupe-right-name').textContent.includes('PORTRAIT_03.jpg') && "
                "document.getElementById('loupe-right-source').textContent === 'FULLSIZE'"
            )

            # Press 1 to promote #3 to KEEP #1
            page.keyboard.press("1")
            page.wait_for_function(
                "document.getElementById('loupe-left-name').textContent.includes('PORTRAIT_03.jpg')"
            )

            # Press D to verify Trash confirm modal opens on top, then cancel
            page.keyboard.press("d")
            page.wait_for_selector("#trash-dialog[open]")
            page.click('#trash-dialog button[value="cancel"]')
            page.wait_for_timeout(120)
            assert page.locator("#loupe-dialog").is_visible()

            # Press Esc to close loupe
            page.keyboard.press("Escape")
            page.wait_for_timeout(150)
            assert not page.locator("#loupe-dialog").is_visible()
            # Main Burst Ranker reflects promoted winner #3
            assert "PORTRAIT_03.jpg" in page.locator("#burst-grid .card.is-winner").inner_text()

            browser.close()
        assert not errors, f"Browser errors occurred: {errors}"

    try:
        err_box: list[BaseException] = []

        def _runner() -> None:
            try:
                _drive_loupe()
            except BaseException as exc:  # noqa: BLE001
                err_box.append(exc)

        pw_thread = threading.Thread(target=_runner)
        pw_thread.start()
        pw_thread.join(timeout=45.0)
        assert not pw_thread.is_alive(), "Playwright loupe test timed out"
        if err_box:
            raise err_box[0]
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        await mock_client.close()


@pytest.mark.asyncio
async def test_ui_loupe_edge_cases_mixed_zero_face_resize_and_archive(tmp_path: Path) -> None:
    playwright_sync = pytest.importorskip("playwright.sync_api")

    settings = resolve_settings(data_dir=tmp_path / "loupe_edge_data")
    settings.thumbs_dir.mkdir(parents=True, exist_ok=True)

    # Group 1: mixed face/no-face burst (winner has face, #2 has NO face, #3 has face)
    # Group 2: 0-face landscape burst (2 shots, no faces)
    g1_ids = [f"33333333-3333-4333-8333-33333333330{i}" for i in range(1, 4)]
    g2_ids = [f"44444444-4444-4444-8444-44444444440{i}" for i in range(1, 3)]
    img_face = make_sharp_portrait_jpeg(eyes_open=True)
    img_blur = make_motion_blurred_jpeg(21)
    img_screen = make_screenshot_jpeg()  # tall portrait aspect ratio (1080x2340 scaled)

    all_bytes = {
        g1_ids[0]: img_face,
        g1_ids[1]: img_blur,
        g1_ids[2]: img_screen,
        g2_ids[0]: img_blur,
        g2_ids[1]: img_blur,
    }
    for sid, raw in all_bytes.items():
        (settings.thumbs_dir / f"{sid}.jpg").write_bytes(raw)

    dtos = [
        make_immich_asset_dto(g1_ids[0], file_name="MIX_01_face.jpg", width=720, height=720),
        make_immich_asset_dto(g1_ids[1], file_name="MIX_02_noface.jpg", width=720, height=720),
        make_immich_asset_dto(g1_ids[2], file_name="MIX_03_portrait_face.jpg", width=540, height=1170),
        make_immich_asset_dto(g2_ids[0], file_name="ZERO_01.jpg", width=800, height=600),
        make_immich_asset_dto(g2_ids[1], file_name="ZERO_02.jpg", width=800, height=600),
    ]

    def _rec(sid: str, score: float, bbox: tuple[float, float, float, float] | None) -> AssetScoreRecord:
        return AssetScoreRecord(
            asset_id=sid,
            model_key="ViT-B-32:test",
            sharpness_subject=score * 2.0,
            sharpness_global=score * 1.5,
            face_count=1 if bbox else 0,
            eyes_open_score=0.9 if bbox else 0.5,
            blink_detected=False,
            ear_min=0.32 if bbox else None,
            clip_quality_score=0.85,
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
            composite_score=score,
            face_x=bbox[0] if bbox else None,
            face_y=bbox[1] if bbox else None,
            face_w=bbox[2] if bbox else None,
            face_h=bbox[3] if bbox else None,
        )

    scores = [
        _rec(g1_ids[0], 90.0, (0.30, 0.20, 0.36, 0.46)),
        _rec(g1_ids[1], 70.0, None),
        _rec(g1_ids[2], 65.0, (0.25, 0.15, 0.40, 0.25)),
        _rec(g2_ids[0], 80.0, None),
        _rec(g2_ids[1], 60.0, None),
    ]
    bursts = [
        BurstGroupRecord(
            group_id="dup:mixed-face",
            source="immich_duplicate",
            winner_asset_id=g1_ids[0],
            members=[
                BurstMemberRecord(g1_ids[0], 1, 90.0, True, False, ["KEEP #1"]),
                BurstMemberRecord(g1_ids[1], 2, 70.0, False, False, ["No face"]),
                BurstMemberRecord(g1_ids[2], 3, 65.0, False, False, ["Portrait"]),
            ],
        ),
        BurstGroupRecord(
            group_id="dup:zero-face",
            source="immich_duplicate",
            winner_asset_id=g2_ids[0],
            members=[
                BurstMemberRecord(g2_ids[0], 1, 80.0, True, False, ["KEEP #1"]),
                BurstMemberRecord(g2_ids[1], 2, 60.0, False, False, ["Softer"]),
            ],
        ),
    ]
    async with TriageDB(settings.db_path) as db:
        await db.upsert_assets([ImmichAsset.from_api(d) for d in dtos])
        await db.upsert_scores(scores)
        await db.replace_burst_groups(bursts)

    mock_state = MockImmichState(
        assets=dtos,
        thumbnails=all_bytes,
        fullsize_thumbnails=all_bytes,
    )
    mock_client = ImmichClient(
        "http://mock.local",
        mock_state.api_key,
        transport=httpx.ASGITransport(app=create_mock_immich_app(mock_state)),
    )
    app = create_app(settings, dry_run=False, client_override=mock_client)

    port = _find_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started

    def _drive_edges() -> None:
        errors: list[str] = []
        with playwright_sync.sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1366, "height": 860})
            page.on("pageerror", lambda err: errors.append(f"pageerror: {err}"))
            page.on(
                "console",
                lambda msg: errors.append(f"console.{msg.type}: {msg.text}")
                if msg.type == "error"
                else None,
            )
            page.goto(f"http://127.0.0.1:{port}", wait_until="networkidle")
            page.wait_for_selector("#burst-grid .card")

            # Group 1 (dup:mixed-face): default candidate #2 has no face -> opens in FIT with Face-Snap OFF
            page.keyboard.press("c")
            page.wait_for_selector("#loupe-dialog[open]")
            page.wait_for_function(
                "document.getElementById('loupe-left-source').textContent === 'FULLSIZE' && "
                "document.getElementById('loupe-right-source').textContent === 'FULLSIZE'"
            )
            assert page.locator("#loupe-face-snap").get_attribute("aria-pressed") == "false"
            assert page.locator("#loupe-zoom-readout").inner_text() == "FIT"
            assert "NO FACE RIGHT" in page.locator("#loupe-delta-bar").inner_text().upper()

            # Step right to #3 (portrait WITH face) -> auto-enables Face-Snap & FACE readout
            page.keyboard.press("ArrowRight")
            page.wait_for_function(
                "document.getElementById('loupe-right-name').textContent.includes('MIX_03_portrait_face.jpg') && "
                "document.getElementById('loupe-right-source').textContent === 'FULLSIZE'"
            )
            assert page.locator("#loupe-face-snap").get_attribute("aria-pressed") == "true"
            assert page.locator("#loupe-zoom-readout").inner_text().startswith("FACE ")

            # Resize viewport -> scale recalculates cleanly without errors
            scale_before_resize = float(page.locator("#loupe-img-right").get_attribute("data-scale"))
            page.set_viewport_size({"width": 960, "height": 640})
            page.wait_for_timeout(150)
            scale_after_resize = float(page.locator("#loupe-img-right").get_attribute("data-scale"))
            assert scale_after_resize != scale_before_resize

            # Step back to #2 (no face) -> cleanly drops back to FIT (not stuck on FACE readout!)
            page.keyboard.press("ArrowLeft")
            page.wait_for_function(
                "document.getElementById('loupe-right-name').textContent.includes('MIX_02_noface.jpg')"
            )
            assert page.locator("#loupe-face-snap").get_attribute("aria-pressed") == "false"
            assert page.locator("#loupe-zoom-readout").inner_text() == "FIT"
            assert "NO FACE RIGHT" in page.locator("#loupe-delta-bar").inner_text().upper()

            # Archive #2 inside Loupe -> candidate list shrinks cleanly to #3 without stale index
            page.keyboard.press("a")
            page.wait_for_function(
                "document.getElementById('loupe-right-name').textContent.includes('MIX_03_portrait_face.jpg')"
            )
            assert page.locator("#loupe-filmstrip .filmstrip-item").count() == 2

            # Archive #3 (last candidate) -> group drops < 2 frames, Loupe auto-closes cleanly
            page.keyboard.press("a")
            page.wait_for_function("!document.getElementById('loupe-dialog').open")

            # Remaining group is Group 2 (0-face burst): opens in FIT, pressing F shows toast and stays FIT
            page.wait_for_selector("#burst-grid .card")
            assert "ZERO_01.jpg" in page.locator("#burst-grid").inner_text()
            page.keyboard.press("c")
            page.wait_for_selector("#loupe-dialog[open]")
            page.wait_for_function(
                "document.getElementById('loupe-left-source').textContent === 'FULLSIZE' && "
                "document.getElementById('loupe-right-source').textContent === 'FULLSIZE'"
            )
            assert page.locator("#loupe-face-snap").get_attribute("aria-pressed") == "false"
            assert page.locator("#loupe-zoom-readout").inner_text() == "FIT"
            assert "NO FACES" in page.locator("#loupe-delta-bar").inner_text().upper()
            page.keyboard.press("f")
            page.wait_for_timeout(120)
            assert page.locator("#loupe-face-snap").get_attribute("aria-pressed") == "false"
            assert "No face bounding boxes" in page.locator("#loupe-toast").inner_text()
            page.keyboard.press("Escape")
            page.wait_for_timeout(120)
            assert not page.locator("#loupe-dialog").is_visible()

            browser.close()
        assert not errors, f"Browser errors occurred: {errors}"

    try:
        err_box: list[BaseException] = []

        def _runner() -> None:
            try:
                _drive_edges()
            except BaseException as exc:  # noqa: BLE001
                err_box.append(exc)

        pw_thread = threading.Thread(target=_runner)
        pw_thread.start()
        pw_thread.join(timeout=45.0)
        assert not pw_thread.is_alive(), "Playwright loupe edge test timed out"
        if err_box:
            raise err_box[0]
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        await mock_client.close()


@pytest.mark.asyncio
async def test_scan_options_api_forwarding_stats_defaults_and_redirect_502(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from immich_triage import server as server_mod
    from immich_triage.pipeline import ScanReport

    settings = resolve_settings(
        data_dir=tmp_path / "scan_opts",
        raw_jpeg_preference="raw",
        pair_raw_jpeg=True,
        best_eyes_composite=True,
        tier2_score_gap_threshold=12.5,
    )
    captured: list[tuple[object, dict[str, object]]] = []

    async def _fake_run_scan(scan_settings, **kwargs):
        captured.append((scan_settings, kwargs))
        return ScanReport(
            run_id="scan-test-1",
            started_at="2027-01-01T00:00:00Z",
            finished_at="2027-01-01T00:00:01Z",
            total_images=5,
            newly_scored=3,
            cached_skipped=2,
            fetch_errors=0,
            decode_errors=0,
            burst_groups=1,
            burst_losers=2,
            junk_flagged=1,
            junk_by_category={"blurry": 1},
            dry_run=bool(kwargs.get("dry_run", False)),
            stacks_created=2,
            composites_created=3,
        )

    monkeypatch.setattr(server_mod, "run_scan", _fake_run_scan)

    def _redirect(_: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "https://other.host/login"})

    redirect_client = ImmichClient(
        "http://mock.local",
        "secret-key",
        transport=httpx.MockTransport(_redirect),
        max_retries=0,
    )
    app = create_app(settings, dry_run=False, client_override=redirect_client)

    with TestClient(app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        for control_id in (
            "btn-scan-options",
            "scan-options-dialog",
            "scan-opt-raw-jpeg",
            "scan-opt-pair-raw-jpeg",
            "scan-opt-with-stacked",
            "scan-opt-rescan",
            "scan-opt-stack-bursts",
            "scan-opt-on-existing-stack",
            "scan-opt-tier2-gap",
            "scan-opt-best-eyes",
        ):
            assert f'id="{control_id}"' in r_html.text

        r_stats = client.get("/api/stats")
        assert r_stats.status_code == 200
        stats_json = r_stats.json()
        assert stats_json["raw_jpeg_preference"] == "raw"
        assert stats_json["pair_raw_jpeg"] is True
        assert stats_json["best_eyes_composite"] is True
        assert stats_json["tier2_score_gap"] == 12.5

        r_bad_gap = client.post("/api/scan", json={"tier2_score_gap": -1.0})
        assert r_bad_gap.status_code == 422

        r_scan = client.post(
            "/api/scan",
            json={
                "raw_jpeg_preference": "jpeg",
                "pair_raw_jpeg": False,
                "best_eyes_composite": True,
                "tier2_score_gap": 4.5,
                "stack_bursts": True,
                "on_existing_stack": "merge",
                "with_stacked": True,
                "rescan": True,
            },
        )
        assert r_scan.status_code == 200
        body = r_scan.json()
        assert body["stacks_created"] == 2
        assert body["composites_created"] == 3
        assert len(captured) == 1
        scan_settings, scan_kwargs = captured[0]
        assert scan_settings.tier2_score_gap_threshold == 4.5
        assert settings.tier2_score_gap_threshold == 12.5
        assert scan_kwargs["raw_jpeg_preference"] == "jpeg"
        assert scan_kwargs["pair_raw_jpeg"] is False
        assert scan_kwargs["best_eyes_composite"] is True
        assert scan_kwargs["stack_bursts"] is True
        assert scan_kwargs["on_existing_stack"] == "merge"
        assert scan_kwargs["with_stacked"] is True
        assert scan_kwargs["rescan"] is True

        # Redirect from upstream Immich on image proxy becomes 502 instead of bare 302
        r_img = client.get("/api/image/asset-redir?size=fullsize")
        assert r_img.status_code == 502
        assert "IMMICH_URL" in r_img.json()["detail"]

    await redirect_client.close()


@pytest.mark.asyncio
async def test_ui_scan_options_dialog_posts_options_with_playwright(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    playwright_sync = pytest.importorskip("playwright.sync_api")
    from immich_triage import server as server_mod
    from immich_triage.pipeline import ScanReport

    settings = resolve_settings(
        data_dir=tmp_path / "scan_ui_data",
        raw_jpeg_preference="raw",
        pair_raw_jpeg=True,
        best_eyes_composite=False,
        tier2_score_gap_threshold=12.5,
    )
    await _seed_sample_db(settings.db_path, settings.thumbs_dir)

    captured: list[tuple[object, dict[str, object]]] = []

    async def _fake_run_scan(scan_settings, **kwargs):
        captured.append((scan_settings, kwargs))
        return ScanReport(
            run_id="scan-ui-1",
            started_at="2027-01-01T00:00:00Z",
            finished_at="2027-01-01T00:00:01Z",
            total_images=4,
            newly_scored=2,
            cached_skipped=2,
            fetch_errors=0,
            decode_errors=0,
            burst_groups=1,
            burst_losers=1,
            junk_flagged=1,
            junk_by_category={"meme": 1},
            dry_run=bool(kwargs.get("dry_run", False)),
            stacks_created=2,
            composites_created=1,
        )

    monkeypatch.setattr(server_mod, "run_scan", _fake_run_scan)

    mock_state = MockImmichState(assets=[])
    mock_client = ImmichClient(
        "http://mock.local",
        mock_state.api_key,
        transport=httpx.ASGITransport(app=create_mock_immich_app(mock_state)),
    )
    app = create_app(settings, dry_run=False, client_override=mock_client)

    port = _find_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started

    def _drive_scan_options() -> None:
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
            page.wait_for_selector("#btn-scan-options")

            # Open Scan Options and verify /api/stats defaults are pre-filled
            page.click("#btn-scan-options")
            page.wait_for_selector("#scan-options-dialog[open]")
            assert page.locator("#scan-opt-raw-jpeg").input_value() == "raw"
            assert page.locator("#scan-opt-pair-raw-jpeg").is_checked() is True
            assert page.locator("#scan-opt-tier2-gap").input_value() == "12.5"
            assert page.locator("#scan-opt-best-eyes").is_checked() is False
            assert page.locator("#scan-opt-on-existing-stack").is_disabled() is True

            # Customize options, test negative gap validation, then Save & verify persistence
            page.select_option("#scan-opt-raw-jpeg", "jpeg")
            page.uncheck("#scan-opt-pair-raw-jpeg")
            page.check("#scan-opt-with-stacked")
            page.check("#scan-opt-rescan")
            page.check("#scan-opt-stack-bursts")
            assert page.locator("#scan-opt-on-existing-stack").is_disabled() is False
            page.select_option("#scan-opt-on-existing-stack", "merge")
            page.check("#scan-opt-best-eyes")
            page.fill("#scan-opt-tier2-gap", "-1")
            page.click("#btn-scan-options-save")
            assert page.locator("#scan-options-dialog").is_visible()

            page.fill("#scan-opt-tier2-gap", "5.5")
            page.click("#btn-scan-options-save")
            page.wait_for_function("!document.getElementById('scan-options-dialog').open")
            assert "tier2 gap: 5.5" in (page.locator("#btn-scan").get_attribute("title") or "")

            # Reopen and click Run Scan -> toast reports stacks_created and composites_created
            page.click("#btn-scan-options")
            page.wait_for_selector("#scan-options-dialog[open]")
            assert page.locator("#scan-opt-raw-jpeg").input_value() == "jpeg"
            assert page.locator("#scan-opt-tier2-gap").input_value() == "5.5"
            assert page.locator("#scan-opt-best-eyes").is_checked() is True
            page.click("#btn-scan-run")
            page.wait_for_function(
                "() => (document.querySelector('#toast-announcer')?.textContent || '').includes('composite(s) created')",
                timeout=5000,
            )
            toast = page.locator("#toast-announcer").inner_text()
            assert "2 stack(s) created" in toast
            assert "1 composite(s) created" in toast

            browser.close()
        assert not errors, f"Browser errors occurred: {errors}"

    try:
        err_box: list[BaseException] = []

        def _runner() -> None:
            try:
                _drive_scan_options()
            except BaseException as exc:  # noqa: BLE001
                err_box.append(exc)

        pw_thread = threading.Thread(target=_runner)
        pw_thread.start()
        pw_thread.join(timeout=45.0)
        assert not pw_thread.is_alive(), "Playwright scan options test timed out"
        if err_box:
            raise err_box[0]
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        await mock_client.close()

    assert len(captured) == 1
    scan_settings, scan_kwargs = captured[0]
    assert scan_settings.tier2_score_gap_threshold == 5.5
    assert scan_kwargs["raw_jpeg_preference"] == "jpeg"
    assert scan_kwargs["pair_raw_jpeg"] is False
    assert scan_kwargs["with_stacked"] is True
    assert scan_kwargs["rescan"] is True
    assert scan_kwargs["stack_bursts"] is True
    assert scan_kwargs["on_existing_stack"] == "merge"
    assert scan_kwargs["best_eyes_composite"] is True
