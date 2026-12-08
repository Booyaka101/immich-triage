"""End-to-end worked-example pipeline and CLI tests."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from typer.testing import CliRunner

from immich_triage import __version__
from immich_triage.cli import app as cli_app
from immich_triage.client import ImmichClient
from immich_triage.config import resolve_settings
from immich_triage.db import TriageDB
from immich_triage.pipeline import (
    execute_triage_action,
    run_scan,
    undo_last_action,
    undo_last_archive,
)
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
    assert f"immich-triage {__version__}" in res_ver.stdout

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

    res_serve_bad = runner.invoke(
        cli_app,
        ["serve", "--url", "not-a-url", "--api-key", "k", "--data-dir", str(tmp_path / "bad_srv")],
    )
    assert res_serve_bad.exit_code == 1
    assert "Error:" in res_serve_bad.stderr

    corrupt_dir = tmp_path / "corrupt_db"
    corrupt_dir.mkdir()
    (corrupt_dir / "triage.db").write_text("not a sqlite file", encoding="utf-8")
    res_bad_status = runner.invoke(cli_app, ["status", "--data-dir", str(corrupt_dir)])
    assert res_bad_status.exit_code == 1
    assert "Error:" in res_bad_status.stderr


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


@pytest.mark.asyncio
async def test_stack_bursts_skip_merge_live_photo_dry_run_and_undo(tmp_path: Path) -> None:
    b1_win = "10000000-0000-4000-8000-000000000001"
    b1_los = "10000000-0000-4000-8000-000000000002"
    b1_vid = "90000000-0000-4000-8000-000000000001"

    raw_primary = "10000000-0000-4000-8000-000000000010"
    b2_jpg1 = "10000000-0000-4000-8000-000000000011"
    b2_jpg2 = "10000000-0000-4000-8000-000000000012"

    s1_p = "10000000-0000-4000-8000-000000000021"
    s1_c = "10000000-0000-4000-8000-000000000022"
    s2_p = "10000000-0000-4000-8000-000000000023"
    s2_c = "10000000-0000-4000-8000-000000000024"

    state = MockImmichState(
        assets=[
            make_immich_asset_dto(
                b1_win,
                file_name="IMG_LP_1.jpg",
                file_created_at="2026-10-15T10:00:00.000Z",
                live_photo_video_id=b1_vid,
            ),
            make_immich_asset_dto(
                b1_los,
                file_name="IMG_LP_2.jpg",
                file_created_at="2026-10-15T10:00:01.000Z",
            ),
            make_immich_asset_dto(
                b1_vid,
                asset_type="VIDEO",
                file_name="IMG_LP_1.mov",
                file_created_at="2026-10-15T10:00:00.000Z",
            ),
            make_immich_asset_dto(
                raw_primary,
                file_name="DSC_2001.DNG",
                file_created_at="2026-10-15T11:00:00.000Z",
                stack_id="stk-raw",
                stack_primary_id=raw_primary,
                stack_asset_count=2,
            ),
            make_immich_asset_dto(
                b2_jpg1,
                file_name="DSC_2001.jpg",
                file_created_at="2026-10-15T11:05:00.000Z",
                stack_id="stk-raw",
                stack_primary_id=raw_primary,
                stack_asset_count=2,
            ),
            make_immich_asset_dto(
                b2_jpg2,
                file_name="DSC_2002.jpg",
                file_created_at="2026-10-15T11:05:02.000Z",
            ),
            make_immich_asset_dto(
                s1_p,
                file_name="BURST_A1.jpg",
                file_created_at="2026-10-15T12:00:00.000Z",
                stack_id="stk-diff-1",
                stack_primary_id=s1_p,
                stack_asset_count=2,
            ),
            make_immich_asset_dto(
                s1_c,
                file_name="BURST_A1_CHILD.jpg",
                file_created_at="2026-10-15T12:30:00.000Z",
                stack_id="stk-diff-1",
                stack_primary_id=s1_p,
                stack_asset_count=2,
            ),
            make_immich_asset_dto(
                s2_p,
                file_name="BURST_A2.jpg",
                file_created_at="2026-10-15T12:00:01.000Z",
                stack_id="stk-diff-2",
                stack_primary_id=s2_p,
                stack_asset_count=2,
            ),
            make_immich_asset_dto(
                s2_c,
                file_name="BURST_A2_CHILD.jpg",
                file_created_at="2026-10-15T12:35:00.000Z",
                stack_id="stk-diff-2",
                stack_primary_id=s2_p,
                stack_asset_count=2,
            ),
        ],
        thumbnails={
            b1_win: make_sharp_portrait_jpeg(eyes_open=True),
            b1_los: make_motion_blurred_jpeg(25),
            raw_primary: make_sharp_portrait_jpeg(eyes_open=True),
            b2_jpg1: make_sharp_portrait_jpeg(eyes_open=True),
            b2_jpg2: make_sharp_portrait_jpeg(eyes_open=False),
            s1_p: make_sharp_portrait_jpeg(eyes_open=True),
            s1_c: make_sharp_portrait_jpeg(eyes_open=True),
            s2_p: make_motion_blurred_jpeg(23),
            s2_c: make_sharp_portrait_jpeg(eyes_open=True),
        },
        duplicate_groups=[
            {"duplicateId": "dup-clean-lp", "assetIds": [b1_win, b1_los]},
            {"duplicateId": "dup-raw-overlap", "assetIds": [b2_jpg1, b2_jpg2]},
            {"duplicateId": "dup-diff-stacks", "assetIds": [s1_p, s2_p]},
        ],
        stacks={
            "stk-raw": {"id": "stk-raw", "primaryAssetId": raw_primary, "assetIds": [raw_primary, b2_jpg1]},
            "stk-diff-1": {"id": "stk-diff-1", "primaryAssetId": s1_p, "assetIds": [s1_p, s1_c]},
            "stk-diff-2": {"id": "stk-diff-2", "primaryAssetId": s2_p, "assetIds": [s2_p, s2_c]},
        },
    )
    app = create_mock_immich_app(state)
    settings = resolve_settings(data_dir=tmp_path / "stack_data")
    if CACHED_FACE_MODEL.exists():
        settings.face_model_path = CACHED_FACE_MODEL

    async with ImmichClient(
        "http://mock.local",
        state.api_key,
        transport=httpx.ASGITransport(app=app),
    ) as client:
        with pytest.raises(ValueError, match="Cannot combine --stack-bursts and --archive-losers"):
            await run_scan(
                settings,
                dry_run=True,
                stack_bursts=True,
                archive_losers=True,
                client_override=client,
            )

        dry_rep = await run_scan(
            settings,
            dry_run=True,
            stack_bursts=True,
            client_override=client,
        )
        assert dry_rep.dry_run is True
        assert dry_rep.stacks_created == 1
        assert dry_rep.stacks_skipped == 2
        assert dry_rep.live_photo_assets == 1
        assert dry_rep.live_photo_warnings
        assert set(state.stacks.keys()) == {"stk-raw", "stk-diff-1", "stk-diff-2"}

        live_skip = await run_scan(
            settings,
            dry_run=False,
            stack_bursts=True,
            on_existing_stack="skip",
            client_override=client,
        )
        assert live_skip.stacks_created == 1
        assert live_skip.stacks_skipped == 2
        created_entry = next(r for r in live_skip.stack_results if r["status"] == "created")
        created_sid = created_entry["stack_id"]
        assert created_sid in state.stacks
        assert state.stacks[created_sid]["primaryAssetId"] == b1_win
        assert state.stacks[created_sid]["assetIds"] == [b1_win, b1_los]
        assert b1_vid not in state.stacks[created_sid]["assetIds"]
        assert "stk-raw" in state.stacks
        assert "stk-diff-1" in state.stacks
        assert "stk-diff-2" in state.stacks

        async with TriageDB(settings.db_path) as db:
            cur = await db.conn.execute(
                "SELECT details_json FROM triage_actions WHERE action = 'stack' AND dry_run = 0"
            )
            rows = await cur.fetchall()
            assert len(rows) == 2
            assert json.loads(rows[0]["details_json"])["stack_id"] == created_sid

        dry_undo = await undo_last_action(
            settings, action="stack", dry_run=True, client_override=client
        )
        assert dry_undo["undone"] is True
        assert dry_undo["stacks_deleted"] == 1
        assert dry_undo["stack_ids"] == [created_sid]
        assert created_sid in state.stacks

        live_undo = await undo_last_archive(
            settings, action="stack", dry_run=False, client_override=client
        )
        assert live_undo["undone"] is True
        assert live_undo["stacks_deleted"] == 1
        assert live_undo["stack_ids"] == [created_sid]
        assert created_sid not in state.stacks
        assert all(not a["isTrashed"] for a in state.assets)

        second_undo = await undo_last_action(
            settings, action="stack", dry_run=False, client_override=client
        )
        assert second_undo["undone"] is False

        async with TriageDB(settings.db_path) as db:
            with pytest.raises(ValueError, match="Live Photo companion video"):
                await execute_triage_action(db, client, asset_ids=[b1_vid], action="trash", confirm_trash=True)

            trash_res = await execute_triage_action(
                db, client, asset_ids=[b1_los, b1_win], action="trash", confirm_trash=True
            )
            assert trash_res["live_photo_companion_count"] == 1
            assert trash_res["warnings"]
            for a in state.assets:
                a["isTrashed"] = False
            await db.update_asset_visibility([b1_los, b1_win], "timeline")

        live_merge = await run_scan(
            settings,
            dry_run=False,
            stack_bursts=True,
            on_existing_stack="merge",
            client_override=client,
        )
        assert live_merge.stacks_created == 3
        assert live_merge.stacks_skipped == 0
        all_stacked_ids = {aid for s in state.stacks.values() for aid in s["assetIds"]}
        assert {raw_primary, s1_c, s2_c}.issubset(all_stacked_ids)

        # Undoing merged batch deletes only the 3 newly created stacks, never superseded stack IDs
        undo_merged = await undo_last_action(
            settings, action="stack", dry_run=False, client_override=client
        )
        assert undo_merged["undone"] is True
        assert undo_merged["stacks_deleted"] == 3
        assert state.stacks == {}
        assert (await undo_last_action(settings, action="stack", dry_run=False, client_override=client))["undone"] is False

        # Direct execute_triage_action with on_existing_stack='skip' returns skipped cleanly on overlap
        state.stacks["stk-reseed"] = {"id": "stk-reseed", "primaryAssetId": raw_primary, "assetIds": [raw_primary, b2_jpg1]}
        async with TriageDB(settings.db_path) as db:
            await db.update_assets_stack([raw_primary, b2_jpg1], "stk-reseed", raw_primary, 2)
            skip_res = await execute_triage_action(
                db,
                client,
                asset_ids=[b2_jpg1, b2_jpg2],
                action="stack",
                on_existing_stack="skip",
                dry_run=True,
            )
            assert skip_res["skipped"] is True
            assert "existing stack" in skip_res["reason"]


def test_cli_stack_output_and_undo_options(tmp_path: Path) -> None:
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
            str(tmp_path / "c1"),
            "--stack-bursts",
            "--archive-losers",
        ],
    )
    assert res_conflict.exit_code == 1
    assert "Cannot combine --stack-bursts and --archive-losers" in res_conflict.stderr

    res_bad_policy = runner.invoke(
        cli_app,
        [
            "scan",
            "--url",
            "http://mock.local",
            "--api-key",
            "k",
            "--data-dir",
            str(tmp_path / "c2"),
            "--stack-bursts",
            "--on-existing-stack",
            "bogus",
        ],
    )
    assert res_bad_policy.exit_code == 1
    assert "Unsupported --on-existing-stack" in res_bad_policy.stderr

    res_undo_empty = runner.invoke(
        cli_app,
        ["undo", "--action", "stack", "--data-dir", str(tmp_path / "empty_undo")],
    )
    assert res_undo_empty.exit_code == 0
    assert "Nothing to undo: no live stack batch currently active." in res_undo_empty.stdout

    # Run real HTTP CLI scan --stack-bursts --dry-run -> live scan -> undo --action stack -> undo --action all
    b_win = "30000000-0000-4000-8000-000000000001"
    b_los = "30000000-0000-4000-8000-000000000002"
    ex_1 = "30000000-0000-4000-8000-000000000003"
    ex_2 = "30000000-0000-4000-8000-000000000004"
    state = MockImmichState(
        assets=[
            make_immich_asset_dto(b_win, file_name="CLI_1.jpg", file_created_at="2026-10-15T10:00:00.000Z"),
            make_immich_asset_dto(b_los, file_name="CLI_2.jpg", file_created_at="2026-10-15T10:00:01.000Z"),
            make_immich_asset_dto(
                ex_1,
                file_name="EX_1.jpg",
                file_created_at="2026-10-15T14:00:00.000Z",
                stack_id="stk-ex",
                stack_primary_id=ex_2,
                stack_asset_count=2,
            ),
            make_immich_asset_dto(
                ex_2,
                file_name="EX_2.jpg",
                file_created_at="2026-10-15T14:00:01.000Z",
                stack_id="stk-ex",
                stack_primary_id=ex_2,
                stack_asset_count=2,
            ),
        ],
        thumbnails={
            b_win: make_sharp_portrait_jpeg(eyes_open=True),
            b_los: make_motion_blurred_jpeg(25),
            ex_1: make_sharp_portrait_jpeg(eyes_open=True),
            ex_2: make_sharp_portrait_jpeg(eyes_open=False),
        },
        duplicate_groups=[
            {"duplicateId": "cli-clean", "assetIds": [b_win, b_los]},
            {"duplicateId": "cli-existing", "assetIds": [ex_1, ex_2]},
        ],
        stacks={"stk-ex": {"id": "stk-ex", "primaryAssetId": ex_2, "assetIds": [ex_2, ex_1]}},
    )
    mock_app = create_mock_immich_app(state)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    server = uvicorn.Server(uvicorn.Config(mock_app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started

    cli_data = tmp_path / "cli_stack_data"
    cli_env = {"IMMICH_FACE_MODEL_PATH": str(CACHED_FACE_MODEL)} if CACHED_FACE_MODEL.exists() else None
    try:
        base_args = ["--url", f"http://127.0.0.1:{port}", "--api-key", state.api_key, "--data-dir", str(cli_data)]
        dry_res = runner.invoke(cli_app, ["scan", *base_args, "--stack-bursts", "--dry-run"], env=cli_env)
        assert dry_res.exit_code == 0, dry_res.stderr
        assert "Stacks: 1 would be created (winner promoted), 1 skipped (existing stack)" in dry_res.stdout
        assert list(state.stacks.keys()) == ["stk-ex"]

        live_res = runner.invoke(cli_app, ["scan", *base_args, "--stack-bursts", "--with-stacked"], env=cli_env)
        assert live_res.exit_code == 0, live_res.stderr
        assert "Stacks: 1 created (winner promoted), 1 skipped (existing stack)" in live_res.stdout
        assert len(state.stacks) == 2

        status_res = runner.invoke(cli_app, ["status", "--data-dir", str(cli_data)], env=cli_env)
        assert status_res.exit_code == 0
        assert "Stacked: 4" in status_res.stdout

        undo_res = runner.invoke(cli_app, ["undo", *base_args, "--action", "stack"], env=cli_env)
        assert undo_res.exit_code == 0, undo_res.stderr
        assert "Deleted 1 stack(s)" in undo_res.stdout
        assert list(state.stacks.keys()) == ["stk-ex"]

        # Re-stack, archive ex_1, and verify `undo --action all` rolls back both batches
        live_res2 = runner.invoke(cli_app, ["scan", *base_args, "--stack-bursts"], env=cli_env)
        assert live_res2.exit_code == 0, live_res2.stderr
        assert len(state.stacks) == 2

        async def _archive_one() -> None:
            async with ImmichClient(f"http://127.0.0.1:{port}", state.api_key) as c, TriageDB(cli_data / "triage.db") as db:
                await execute_triage_action(db, c, asset_ids=[ex_1], action="archive")

        asyncio.run(_archive_one())
        undo_all = runner.invoke(cli_app, ["undo", *base_args, "--action", "all"], env=cli_env)
        assert undo_all.exit_code == 0, undo_all.stderr
        assert "Restored 1 asset(s)" in undo_all.stdout
        assert "Deleted 1 stack(s)" in undo_all.stdout
        assert list(state.stacks.keys()) == ["stk-ex"]
        assert state.assets[2]["visibility"] == "timeline"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


@pytest.mark.asyncio
async def test_rescan_without_with_stacked_preserves_hidden_stacked_children(
    tmp_path: Path,
) -> None:
    # Timestamp-only burst (no /duplicates entries) + Immich default withStacked=false hiding:
    # stacking hides ts2 from POST /search/metadata, yet incremental scan must keep ts2 active.
    ts1 = "40000000-0000-4000-8000-000000000001"
    ts2 = "40000000-0000-4000-8000-000000000002"
    state = MockImmichState(
        assets=[
            make_immich_asset_dto(ts1, file_name="TS_1.jpg", file_created_at="2026-10-16T11:00:00.000Z"),
            make_immich_asset_dto(ts2, file_name="TS_2.jpg", file_created_at="2026-10-16T11:00:01.000Z"),
        ],
        thumbnails={
            ts1: make_sharp_portrait_jpeg(eyes_open=True),
            ts2: make_motion_blurred_jpeg(25),
        },
        duplicate_groups=[],
        hide_non_primary_stacked=True,
    )
    app = create_mock_immich_app(state)
    settings = resolve_settings(immich_url="http://mock.local", api_key=state.api_key, data_dir=tmp_path)
    async with ImmichClient(
        "http://mock.local", state.api_key, transport=httpx.ASGITransport(app=app)
    ) as client:
        first = await run_scan(settings, stack_bursts=True, client_override=client)
        assert first.stacks_created == 1
        created_sid = next(iter(state.stacks))

        # Now run incremental scan with with_stacked=False: ts2 is omitted from /search/metadata,
        # yet GET /api/stacks proves it is still alive in created_sid on timeline.
        second = await run_scan(settings, with_stacked=False, client_override=client)
        assert second.burst_groups == 1

        async with TriageDB(settings.db_path) as db:
            rows = await db.get_assets_by_ids([ts1, ts2])
            assert rows[ts1]["visibility"] == "timeline"
            assert rows[ts2]["visibility"] == "timeline"
            assert rows[ts2]["stack_id"] == created_sid
            stats = await db.get_stats()
            assert stats["stacked_assets"] == 2
            assert stats["can_undo_stack"] is True

        # Even if the stack is removed on Immich directly before undo runs, undo completes cleanly
        await client.delete_stack(created_sid)
        assert state.stacks == {}
        undo_res = await undo_last_action(settings, action="stack", client_override=client)
        assert undo_res["undone"] is True
        assert undo_res["stacks_deleted"] == 1
