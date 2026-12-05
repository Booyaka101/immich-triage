"""End-to-end worked-example pipeline and CLI tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from immich_triage.cli import app as cli_app
from immich_triage.client import ImmichClient
from immich_triage.config import resolve_settings
from immich_triage.pipeline import run_scan, undo_last_archive
from tests.fixtures import (
    make_immich_asset_dto,
    make_meme_jpeg,
    make_motion_blurred_jpeg,
    make_sharp_portrait_jpeg,
)
from tests.mock_immich import MockImmichState, create_mock_immich_app

CACHED_FACE_MODEL = Path(__file__).resolve().parent.parent / ".triage-data" / "models" / "face_landmarker.task"


def _build_worked_example_state() -> MockImmichState:
    sharp_id = "00000000-0000-4000-8000-000000000001"
    blink_id = "00000000-0000-4000-8000-000000000002"
    blur1_id = "00000000-0000-4000-8000-000000000003"
    blur2_id = "00000000-0000-4000-8000-000000000004"
    meme1_id = "00000000-0000-4000-8000-000000000005"
    meme2_id = "00000000-0000-4000-8000-000000000006"
    video_id = "00000000-0000-4000-8000-000000000007"

    return MockImmichState(
        assets=[
            make_immich_asset_dto(sharp_id, file_name="DSC_1001.jpg", file_created_at="2026-10-15T10:00:00.000Z"),
            make_immich_asset_dto(blink_id, file_name="DSC_1002.jpg", file_created_at="2026-10-15T10:00:01.000Z"),
            make_immich_asset_dto(blur1_id, file_name="DSC_1003.jpg", file_created_at="2026-10-15T10:00:02.000Z"),
            make_immich_asset_dto(blur2_id, file_name="DSC_1004.jpg", file_created_at="2026-10-15T10:00:03.000Z"),
            make_immich_asset_dto(
                meme1_id,
                file_name="IMG-20261015-WA0001.jpg",
                original_path="/WhatsApp Images/IMG-20261015-WA0001.jpg",
                make=None,
                model=None,
                file_created_at="2026-10-15T11:00:00.000Z",
            ),
            make_immich_asset_dto(
                meme2_id,
                file_name="IMG-20261015-WA0002.jpg",
                original_path="/WhatsApp Images/IMG-20261015-WA0002.jpg",
                make=None,
                model=None,
                file_created_at="2026-10-15T11:00:02.000Z",
            ),
            make_immich_asset_dto(
                video_id,
                asset_type="VIDEO",
                file_name="VID_9001.mp4",
                file_created_at="2026-10-15T12:00:00.000Z",
            ),
        ],
        thumbnails={
            sharp_id: make_sharp_portrait_jpeg(eyes_open=True),
            blink_id: make_sharp_portrait_jpeg(eyes_open=False),
            blur1_id: make_motion_blurred_jpeg(21),
            blur2_id: make_motion_blurred_jpeg(29),
            meme1_id: make_meme_jpeg("WHEN THE BUILD", "PASSES ALL TESTS"),
            meme2_id: make_meme_jpeg("NOBODY: ABSOLUTELY NOBODY:", "ME CLEANING PHOTOS AT 2AM"),
        },
        duplicate_groups=[
            {
                "duplicateId": "worked-dup-1",
                "assetIds": [sharp_id, blink_id, blur1_id, blur2_id],
            }
        ],
    )


@pytest.mark.asyncio
async def test_worked_example_scan_dry_run_incremental_and_mutations(tmp_path: Path) -> None:
    state = _build_worked_example_state()
    app = create_mock_immich_app(state)
    settings = resolve_settings(data_dir=tmp_path / "data")
    if CACHED_FACE_MODEL.exists():
        settings.face_model_path = CACHED_FACE_MODEL

    async with ImmichClient(
        "http://mock.local",
        state.api_key,
        transport=httpx.ASGITransport(app=app),
    ) as client:
        # 1. Dry run scan must not mutate Immich even with stage_album=True & archive_losers=True
        dry_report = await run_scan(
            settings,
            dry_run=True,
            stage_album=True,
            archive_losers=True,
            client_override=client,
        )
        assert dry_report.total_images == 6
        assert dry_report.newly_scored == 6
        assert dry_report.cached_skipped == 0
        assert dry_report.burst_groups == 1
        assert dry_report.burst_losers == 3
        assert dry_report.burst_summaries[0]["winner_asset_id"] == "00000000-0000-4000-8000-000000000001"
        assert len(dry_report.junk_summaries) >= 2
        meme_scores = {
            j["asset_id"]: j["meme_score"]
            for j in dry_report.junk_summaries
            if j["asset_id"].endswith(("005", "006"))
        }
        assert len(meme_scores) == 2
        assert all(score >= 0.80 for score in meme_scores.values())
        assert not state.albums
        assert all(a["visibility"] == "timeline" for a in state.assets)

        # 2. Second scan must hit SQLite updatedAt cache and skip re-scoring all 6 images
        inc_report = await run_scan(settings, dry_run=True, client_override=client)
        assert inc_report.newly_scored == 0
        assert inc_report.cached_skipped == 6

        # 3. Live stage into "Triage: Review" + archive burst losers
        live_report = await run_scan(
            settings,
            dry_run=False,
            stage_album=True,
            archive_losers=True,
            client_override=client,
        )
        assert live_report.staged_album_id is not None
        assert len(state.albums) == 1
        assert state.albums[0]["albumName"] == "Triage: Review"
        by_id = {a["id"]: a for a in state.assets}
        # Winner and video remain in timeline untouched
        assert by_id["00000000-0000-4000-8000-000000000001"]["visibility"] == "timeline"
        assert by_id["00000000-0000-4000-8000-000000000007"]["visibility"] == "timeline"
        # Losers archived
        for loser in (
            "00000000-0000-4000-8000-000000000002",
            "00000000-0000-4000-8000-000000000003",
            "00000000-0000-4000-8000-000000000004",
        ):
            assert by_id[loser]["visibility"] == "archive"


def test_cli_version_status_and_error_handling(tmp_path: Path) -> None:
    runner = CliRunner()
    res_ver = runner.invoke(cli_app, ["--version"])
    assert res_ver.exit_code == 0
    assert "immich-triage 1.0.0" in res_ver.stdout

    res_status = runner.invoke(cli_app, ["status", "--data-dir", str(tmp_path / "empty")])
    assert res_status.exit_code == 0
    assert "No triage database found" in res_status.stdout

    res_doctor = runner.invoke(
        cli_app,
        ["doctor", "--url", "http://127.0.0.1:9", "--api-key", "k", "--data-dir", str(tmp_path / "doc")],
    )
    assert res_doctor.exit_code == 1
    assert "Immich API: FAIL" in res_doctor.stdout

    res_scan_bad = runner.invoke(
        cli_app,
        ["scan", "--url", "not-a-url", "--api-key", "k", "--data-dir", str(tmp_path / "bad")],
    )
    assert res_scan_bad.exit_code == 1
    assert "Error:" in res_scan_bad.stderr


def test_offline_setting_resolution_and_undo_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMMICH_TRIAGE_OFFLINE", "1")
    s_env = resolve_settings(data_dir=tmp_path / "env_cfg")
    assert s_env.offline is True
    assert resolve_settings(data_dir=tmp_path / "env_cfg", offline=False).offline is False

    state = _build_worked_example_state()
    app = create_mock_immich_app(state)
    data_dir = tmp_path / "undo_data"
    settings = resolve_settings(data_dir=data_dir)
    if CACHED_FACE_MODEL.exists():
        settings.face_model_path = CACHED_FACE_MODEL

    async def _run_and_undo() -> None:
        async with ImmichClient(
            "http://mock.local",
            state.api_key,
            transport=httpx.ASGITransport(app=app),
        ) as client:
            await run_scan(
                settings,
                dry_run=False,
                archive_losers=True,
                client_override=client,
            )
            dry_undo = await undo_last_archive(settings, dry_run=True, client_override=client)
            assert dry_undo["undone"] is True
            assert dry_undo["count"] == 3
            assert dry_undo["dry_run"] is True
            by_id = {a["id"]: a for a in state.assets}
            assert by_id["00000000-0000-4000-8000-000000000002"]["visibility"] == "archive"

            live_undo = await undo_last_archive(settings, dry_run=False, client_override=client)
            assert live_undo["undone"] is True
            assert live_undo["count"] == 3
            by_id = {a["id"]: a for a in state.assets}
            assert by_id["00000000-0000-4000-8000-000000000002"]["visibility"] == "timeline"
            assert by_id["00000000-0000-4000-8000-000000000003"]["visibility"] == "timeline"
            assert by_id["00000000-0000-4000-8000-000000000004"]["visibility"] == "timeline"

            empty_undo = await undo_last_archive(settings, dry_run=False, client_override=client)
            assert empty_undo["undone"] is False
            assert empty_undo["count"] == 0

    asyncio.run(_run_and_undo())

    runner = CliRunner()
    cli_res = runner.invoke(cli_app, ["undo", "--data-dir", str(data_dir), "--json"])
    assert cli_res.exit_code == 0
    payload = json.loads(cli_res.stdout)
    assert payload["undone"] is False and payload["count"] == 0
