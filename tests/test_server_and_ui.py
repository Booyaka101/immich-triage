"""Integration tests for FastAPI server endpoints and Playwright keyboard-driven UI."""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from immich_triage.client import ImmichAsset, ImmichClient
from immich_triage.config import resolve_settings
from immich_triage.db import AssetScoreRecord, BurstGroupRecord, BurstMemberRecord, TriageDB
from immich_triage.server import create_app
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
            page.wait_for_timeout(300)
            card0_text = page.locator("#burst-grid .card").nth(0).inner_text()
            card1_text = page.locator("#burst-grid .card").nth(1).inner_text()
            assert "RANK #1" in card0_text and "LOSER #1" not in card0_text
            assert "KEEP (PICKED)" in card1_text and "Winner [2]" in card1_text

            # Click "Stack group (KEEP #1 on top)" -> posts winner-first stack action and updates badges
            stack_btn = page.get_by_role("button", name="Stack group (KEEP #1 on top)")
            assert stack_btn.is_visible()
            stack_btn.click()
            page.wait_for_timeout(350)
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
            page.wait_for_timeout(350)
            assert "UNDO" in page.locator("#toast-announcer").inner_text()
            assert len(mock_state.stacks) == 0
            assert page.locator("#stat-stacked").inner_text() == "0"
            assert "STACK PRIMARY" not in page.locator("#burst-grid .card").nth(1).inner_text()
            assert page.locator("#btn-burst-stack").is_disabled() is False

            # Re-stack so Live Photo + Stack warning in trash dialog can be verified, then override winner -> Re-stack state
            stack_btn.click()
            page.wait_for_timeout(350)
            assert len(mock_state.stacks) == 1
            page.keyboard.press("1")
            page.wait_for_timeout(250)
            assert page.locator("#btn-burst-stack").inner_text() == "Re-stack group (KEEP #1 on top)"
            assert page.locator("#btn-burst-stack").is_disabled() is False
            page.keyboard.press("2")
            page.wait_for_timeout(250)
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
            page.wait_for_timeout(300)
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
