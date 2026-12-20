"""Edge-case tests for empty libraries, corrupt thumbnails, incremental updates, and winner overrides."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import aiosqlite
import httpx
import pytest
from typer.testing import CliRunner

from immich_triage.cli import app as cli_app
from immich_triage.client import ImmichClient
from immich_triage.config import resolve_settings
from immich_triage.db import TriageDB
from immich_triage.pipeline import (
    calibrate_thresholds,
    execute_triage_action,
    run_scan,
    undo_last_action,
)
from tests.fixtures import (
    make_immich_asset_dto,
    make_meme_jpeg,
    make_motion_blurred_jpeg,
    make_sharp_portrait_jpeg,
)
from tests.mock_immich import MockImmichState, create_mock_immich_app

CACHED_FACE_MODEL = Path(__file__).resolve().parent.parent / ".triage-data" / "models" / "face_landmarker.task"


@pytest.mark.asyncio
async def test_empty_library_scan_and_partial_errors(tmp_path: Path) -> None:
    empty_state = MockImmichState(assets=[], thumbnails={}, duplicate_groups=[])
    settings = resolve_settings(data_dir=tmp_path / "empty_data")
    if CACHED_FACE_MODEL.exists():
        settings.face_model_path = CACHED_FACE_MODEL

    async with ImmichClient(
        "http://mock.local",
        empty_state.api_key,
        transport=httpx.ASGITransport(app=create_mock_immich_app(empty_state)),
    ) as client:
        empty_report = await run_scan(settings, dry_run=True, client_override=client)
        assert empty_report.total_images == 0
        assert empty_report.burst_groups == 0
        assert empty_report.junk_flagged == 0

    # Library with 1 missing thumb (404), 1 corrupt bytes, and 2 valid frames whose updatedAt bumps
    id_ok1 = "00000000-0000-4000-8000-000000000101"
    id_ok2 = "00000000-0000-4000-8000-000000000102"
    id_missing = "00000000-0000-4000-8000-000000000103"
    id_corrupt = "00000000-0000-4000-8000-000000000104"

    state = MockImmichState(
        assets=[
            make_immich_asset_dto(id_ok1, file_name="ok1.jpg", updated_at="2026-10-15T10:00:00Z"),
            make_immich_asset_dto(id_ok2, file_name="ok2.jpg", updated_at="2026-10-15T10:00:00Z"),
            make_immich_asset_dto(id_missing, file_name="miss.jpg"),
            make_immich_asset_dto(id_corrupt, file_name="bad.jpg"),
        ],
        thumbnails={
            id_ok1: make_sharp_portrait_jpeg(eyes_open=True),
            id_ok2: make_sharp_portrait_jpeg(eyes_open=False),
            id_corrupt: b"corrupt-jpeg-payload",
        },
        duplicate_groups=[{"duplicateId": "dup-edge", "assetIds": [id_ok1, id_ok2]}],
    )

    settings2 = resolve_settings(data_dir=tmp_path / "edge_data")
    if CACHED_FACE_MODEL.exists():
        settings2.face_model_path = CACHED_FACE_MODEL

    async with ImmichClient(
        "http://mock.local",
        state.api_key,
        transport=httpx.ASGITransport(app=create_mock_immich_app(state)),
    ) as client:
        r1 = await run_scan(settings2, dry_run=True, client_override=client)
        assert r1.total_images == 4
        assert r1.newly_scored == 2
        assert r1.fetch_errors == 1
        assert r1.decode_errors == 1
        assert r1.burst_groups == 1

        # Override winner manually, then bump updatedAt on id_ok1 and remove missing/corrupt
        async with TriageDB(settings2.db_path) as db:
            ok = await db.set_burst_winner("dup:dup-edge", id_ok2)
            assert ok is True

        state.assets = [
            make_immich_asset_dto(id_ok1, file_name="ok1.jpg", updated_at="2026-10-16T10:00:00Z"),
            make_immich_asset_dto(id_ok2, file_name="ok2.jpg", updated_at="2026-10-15T10:00:00Z"),
        ]
        r2 = await run_scan(settings2, dry_run=True, client_override=client)
        assert r2.newly_scored == 1
        assert r2.cached_skipped == 1

        # Manual override must survive incremental rescan
        async with TriageDB(settings2.db_path) as db:
            bursts = await db.list_burst_groups()
            assert bursts["items"][0]["winner_asset_id"] == id_ok2


def test_doctor_json_offline_report(tmp_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        [
            "doctor",
            "--no-download-face-model",
            "--no-download-onnx-model",
            "--data-dir",
            str(tmp_path / "doc"),
            "--json",
        ],
    )
    assert res.exit_code == 1
    payload = json.loads(res.stdout)
    assert payload["checks"]["sqlite"]["ok"] is True
    assert payload["checks"]["onnx_fallback"]["ok"] is True
    assert payload["checks"]["immich"]["skipped"] is True


@pytest.mark.asyncio
async def test_restore_reappears_remote_sync_ignore_album_and_reclassify(tmp_path: Path) -> None:
    id_keep = "00000000-0000-4000-8000-000000000201"
    id_los = "00000000-0000-4000-8000-000000000202"
    id_meme = "00000000-0000-4000-8000-000000000203"
    id_alb = "00000000-0000-4000-8000-000000000204"

    state = MockImmichState(
        assets=[
            make_immich_asset_dto(id_keep, file_name="k1.jpg", is_favorite=True),
            make_immich_asset_dto(id_los, file_name="k2.jpg"),
            make_immich_asset_dto(
                id_meme,
                file_name="IMG-20261015-WA0010.jpg",
                original_path="/WhatsApp/IMG-20261015-WA0010.jpg",
                make=None,
                model=None,
            ),
            make_immich_asset_dto(
                id_alb,
                file_name="IMG-20261015-WA0011.jpg",
                original_path="/WhatsApp/IMG-20261015-WA0011.jpg",
                make=None,
                model=None,
            ),
        ],
        thumbnails={
            id_keep: make_sharp_portrait_jpeg(eyes_open=True),
            id_los: make_motion_blurred_jpeg(25),
            id_meme: make_meme_jpeg("CACHED", "MEME"),
            id_alb: make_meme_jpeg("ALBUM", "EXEMPT"),
        },
        duplicate_groups=[{"duplicateId": "dup-sync", "assetIds": [id_keep, id_los]}],
        albums=[{"id": "alb-1", "albumName": "Saved Art", "description": None}],
        album_assets={"alb-1": [id_alb]},
    )

    settings = resolve_settings(
        data_dir=tmp_path / "sync_data",
        ignore_albums=["Saved Art"],
    )
    if CACHED_FACE_MODEL.exists():
        settings.face_model_path = CACHED_FACE_MODEL

    async with ImmichClient(
        "http://mock.local",
        state.api_key,
        transport=httpx.ASGITransport(app=create_mock_immich_app(state)),
    ) as client:
        r1 = await run_scan(settings, dry_run=True, client_override=client)
        assert r1.total_images == 4
        flagged_ids = {j["asset_id"] for j in r1.junk_summaries}
        # id_alb is exempted via --ignore-album; id_meme is flagged
        assert id_alb not in flagged_ids
        assert id_meme in flagged_ids

        # Archive id_meme, then restore it -> restore must bring it back to unreviewed junk list
        async with TriageDB(settings.db_path) as db:
            await execute_triage_action(db, client, asset_ids=[id_meme], action="archive")
            junk_hidden = await db.list_junk_assets()
            assert id_meme not in {x["asset_id"] for x in junk_hidden["items"]}
            await execute_triage_action(db, client, asset_ids=[id_meme], action="restore")
            junk_restored = await db.list_junk_assets()
            assert id_meme in {x["asset_id"] for x in junk_restored["items"]}

        # Reclassify cached assets by moving id_meme into an ignored album without re-scoring
        state.album_assets["alb-1"].append(id_meme)
        r2 = await run_scan(settings, dry_run=True, client_override=client)
        assert r2.newly_scored == 0
        assert r2.cached_skipped == 4
        assert id_meme not in {j["asset_id"] for j in r2.junk_summaries}

        # Remove id_meme from ignored album again and verify cached reclassification restores flag
        state.album_assets["alb-1"].remove(id_meme)
        r2b = await run_scan(settings, dry_run=True, client_override=client)
        assert r2b.newly_scored == 0
        assert id_meme in {j["asset_id"] for j in r2b.junk_summaries}

        # Archive id_los directly on Immich -> next scan syncs visibility and drops active burst
        state.assets[1]["visibility"] = "archive"
        state.assets[1]["isArchived"] = True
        r3 = await run_scan(settings, dry_run=True, client_override=client)
        assert r3.burst_groups == 0
        async with TriageDB(settings.db_path) as db:
            bursts = await db.list_burst_groups()
            assert bursts["total"] == 0 and bursts["items"] == []


def test_calibrate_thresholds_and_cli(tmp_path: Path) -> None:
    runner = CliRunner()
    empty_res = runner.invoke(cli_app, ["calibrate", "--data-dir", str(tmp_path / "missing_db")])
    assert empty_res.exit_code == 1
    assert "Error:" in empty_res.stderr

    state = MockImmichState(
        assets=[
            make_immich_asset_dto("00000000-0000-4000-8000-000000000301", file_name="fav1.jpg", is_favorite=True),
            make_immich_asset_dto("00000000-0000-4000-8000-000000000302", file_name="fav2.jpg", is_favorite=True),
            make_immich_asset_dto(
                "00000000-0000-4000-8000-000000000303",
                file_name="IMG-20261015-WA0020.jpg",
                make=None,
                model=None,
                visibility="archive",
            ),
            make_immich_asset_dto(
                "00000000-0000-4000-8000-000000000304",
                file_name="blur_arch.jpg",
                visibility="archive",
            ),
        ],
        thumbnails={
            "00000000-0000-4000-8000-000000000301": make_sharp_portrait_jpeg(eyes_open=True),
            "00000000-0000-4000-8000-000000000302": make_sharp_portrait_jpeg(eyes_open=True, bokeh_bg=True),
            "00000000-0000-4000-8000-000000000303": make_meme_jpeg("ARCHIVED", "MEME"),
            "00000000-0000-4000-8000-000000000304": make_motion_blurred_jpeg(27),
        },
    )
    data_dir = tmp_path / "cal_data"
    settings = resolve_settings(data_dir=data_dir)
    if CACHED_FACE_MODEL.exists():
        settings.face_model_path = CACHED_FACE_MODEL

    async def _seed_and_calibrate():
        async with ImmichClient(
            "http://mock.local",
            state.api_key,
            transport=httpx.ASGITransport(app=create_mock_immich_app(state)),
        ) as client:
            await run_scan(settings, dry_run=True, include_archived=True, client_override=client)
        return await calibrate_thresholds(settings, save=True, min_samples=2)

    cal_rep = asyncio.run(_seed_and_calibrate())
    assert cal_rep.sufficient_data is True
    assert cal_rep.positive_keep_samples == 2
    assert cal_rep.negative_junk_samples == 2
    assert cal_rep.saved_config_path is not None
    assert Path(cal_rep.saved_config_path).exists()

    reloaded = resolve_settings(data_dir=data_dir)
    assert reloaded.meme_threshold == cal_rep.recommended_meme_threshold
    assert reloaded.blur_threshold == cal_rep.recommended_blur_threshold

    cli_res = runner.invoke(cli_app, ["calibrate", "--data-dir", str(data_dir), "--json"])
    assert cli_res.exit_code == 0
    cli_json = json.loads(cli_res.stdout)
    assert cli_json["sufficient_data"] is True


@pytest.mark.asyncio
async def test_legacy_db_migration_and_orphan_guard(tmp_path: Path) -> None:
    # Create a v1.0.0-style assets table lacking the new stack/Live Photo columns
    legacy_db_path = tmp_path / "legacy_triage.db"
    async with aiosqlite.connect(legacy_db_path) as raw_conn:
        await raw_conn.executescript(
            """
            CREATE TABLE assets (
                id TEXT PRIMARY KEY,
                updated_at TEXT NOT NULL,
                file_created_at TEXT NOT NULL,
                original_file_name TEXT NOT NULL,
                original_path TEXT NOT NULL,
                width INTEGER,
                height INTEGER,
                file_size_bytes INTEGER,
                exif_make TEXT,
                exif_model TEXT,
                is_favorite INTEGER NOT NULL DEFAULT 0,
                visibility TEXT NOT NULL DEFAULT 'timeline',
                duplicate_id TEXT,
                checksum TEXT,
                raw_meta_json TEXT NOT NULL,
                last_scanned_at TEXT NOT NULL
            );
            """
        )
        await raw_conn.commit()

    # Opening via TriageDB must migrate columns cleanly
    async with TriageDB(legacy_db_path) as db:
        cur = await db.conn.execute("PRAGMA table_info(assets)")
        cols = {str(r["name"]) for r in await cur.fetchall()}
        assert {"live_photo_video_id", "stack_id", "stack_primary_id", "stack_asset_count"}.issubset(cols)

    # Orphan guard test: an asset reports stack_asset_count=3 while only 1 member is known and GET /stacks/id 404s
    a1 = "20000000-0000-4000-8000-000000000001"
    a2 = "20000000-0000-4000-8000-000000000002"
    state = MockImmichState(
        assets=[
            make_immich_asset_dto(a1, file_name="orphan_w.jpg"),
            make_immich_asset_dto(
                a2,
                file_name="orphan_c.jpg",
                stack_id="stk-unlisted",
                stack_primary_id="missing-primary-id",
                stack_asset_count=3,
            ),
        ],
        thumbnails={
            a1: make_sharp_portrait_jpeg(eyes_open=True),
            a2: make_motion_blurred_jpeg(25),
        },
        duplicate_groups=[{"duplicateId": "dup-orphan", "assetIds": [a1, a2]}],
        stacks={},  # GET /stacks/stk-unlisted returns 404
    )
    settings = resolve_settings(data_dir=tmp_path / "orphan_data")
    if CACHED_FACE_MODEL.exists():
        settings.face_model_path = CACHED_FACE_MODEL

    async with ImmichClient(
        "http://mock.local",
        state.api_key,
        transport=httpx.ASGITransport(app=create_mock_immich_app(state)),
    ) as client:
        rep = await run_scan(
            settings,
            dry_run=False,
            stack_bursts=True,
            on_existing_stack="merge",
            client_override=client,
        )
        assert rep.stacks_created == 0
        assert rep.stacks_skipped == 1
        assert "orphan guard" in rep.stack_results[0]["reason"]
        # Direct execute_triage_action on the unverified stack must also enforce orphan guard
        async with TriageDB(settings.db_path) as db:
            with pytest.raises(ValueError, match="orphan guard"):
                await execute_triage_action(db, client, asset_ids=[a1, a2], action="stack", dry_run=True)
            # stackId-only asset with missing GET /stacks/{id} must also refuse merge
            a3 = "20000000-0000-4000-8000-000000000003"
            dto_top_only = make_immich_asset_dto(a3, file_name="top_only.jpg")
            dto_top_only["stackId"] = "stk-top-missing"
            from immich_triage.client import ImmichAsset

            await db.upsert_assets([ImmichAsset.from_api(dto_top_only)])
            with pytest.raises(ValueError, match="orphan guard"):
                await execute_triage_action(db, client, asset_ids=[a1, a3], action="stack", dry_run=True)
            dry_stack_res = await undo_last_action(settings, action="all", dry_run=True, client_override=client)
            assert dry_stack_res["undone"] is False


@pytest.mark.asyncio
async def test_dismissed_burst_and_kept_junk_preserved_across_stack_scans(
    tmp_path: Path,
) -> None:
    # Keep All dismissal must keep a burst excluded from subsequent stack_bursts/archive_losers scans,
    # and Keep disposition on a junk frame must survive stack/unstack audit events.
    k1 = "50000000-0000-4000-8000-000000000001"
    k2 = "50000000-0000-4000-8000-000000000002"
    state = MockImmichState(
        assets=[
            make_immich_asset_dto(k1, file_name="KEEP_1.jpg", file_created_at="2026-11-01T10:00:00.000Z"),
            make_immich_asset_dto(k2, file_name="KEEP_2_blur.jpg", file_created_at="2026-11-01T10:00:01.000Z"),
        ],
        thumbnails={
            k1: make_sharp_portrait_jpeg(eyes_open=True),
            k2: make_motion_blurred_jpeg(25),
        },
        duplicate_groups=[{"duplicateId": "dup-keep-all", "assetIds": [k1, k2]}],
    )
    app = create_mock_immich_app(state)
    settings = resolve_settings(immich_url="http://mock.local", api_key=state.api_key, data_dir=tmp_path)
    if CACHED_FACE_MODEL.exists():
        settings.face_model_path = CACHED_FACE_MODEL

    async with ImmichClient(
        "http://mock.local", state.api_key, transport=httpx.ASGITransport(app=app)
    ) as client:
        first = await run_scan(settings, client_override=client)
        assert first.burst_groups == 1

        async with TriageDB(settings.db_path) as db:
            # Mark blurry k2 as Keep Selected in Junk Quarantine, then stack & unstack
            await execute_triage_action(db, client, asset_ids=[k2], action="keep")
            assert await db.list_junk_assets(include_acted=False) == {"total": 0, "items": []}

            await execute_triage_action(db, client, asset_ids=[k1, k2], action="stack")
            # Recording 'stack' must NOT resurrect k2 into unreviewed junk
            assert await db.list_junk_assets(include_acted=False) == {"total": 0, "items": []}

            # Undo the stack via undo_last_action ('unstack') -> k2 must stay kept out of unreviewed junk
        undo_res = await undo_last_action(settings, action="stack", client_override=client)
        assert undo_res["undone"] is True
        async with TriageDB(settings.db_path) as db:
            assert await db.list_junk_assets(include_acted=False) == {"total": 0, "items": []}
            dismissed = await db.dismiss_burst_group("dup:dup-keep-all")
            assert dismissed is not None

        # Subsequent scans with --stack-bursts or --archive-losers must leave the dismissed burst untouched
        rep_stack = await run_scan(settings, stack_bursts=True, client_override=client)
        assert rep_stack.burst_groups == 0
        assert rep_stack.stacks_created == 0
        assert state.stacks == {}

        rep_arch = await run_scan(settings, archive_losers=True, client_override=client)
        assert rep_arch.archived_count == 0
        assert state.assets[1]["visibility"] == "timeline"


@pytest.mark.asyncio
async def test_v1_1_db_migration_adds_face_bbox_columns_idempotently(tmp_path: Path) -> None:
    from immich_triage.client import ImmichAsset
    from immich_triage.db import AssetScoreRecord, BurstGroupRecord, BurstMemberRecord

    legacy_db_path = tmp_path / "v1_1_triage.db"
    async with aiosqlite.connect(legacy_db_path) as raw_conn:
        await raw_conn.executescript(
            """
            CREATE TABLE assets (
                id TEXT PRIMARY KEY,
                updated_at TEXT NOT NULL,
                file_created_at TEXT NOT NULL,
                original_file_name TEXT NOT NULL,
                original_path TEXT NOT NULL,
                width INTEGER,
                height INTEGER,
                file_size_bytes INTEGER,
                exif_make TEXT,
                exif_model TEXT,
                is_favorite INTEGER NOT NULL DEFAULT 0,
                visibility TEXT NOT NULL DEFAULT 'timeline',
                duplicate_id TEXT,
                checksum TEXT,
                live_photo_video_id TEXT,
                stack_id TEXT,
                stack_primary_id TEXT,
                stack_asset_count INTEGER,
                raw_meta_json TEXT NOT NULL,
                last_scanned_at TEXT NOT NULL
            );
            CREATE TABLE asset_scores (
                asset_id TEXT PRIMARY KEY REFERENCES assets(id) ON DELETE CASCADE,
                scored_at TEXT NOT NULL,
                model_key TEXT NOT NULL,
                sharpness_subject REAL NOT NULL,
                sharpness_global REAL NOT NULL,
                face_count INTEGER NOT NULL,
                eyes_open_score REAL NOT NULL,
                blink_detected INTEGER NOT NULL,
                ear_min REAL,
                clip_quality_score REAL NOT NULL,
                luma_mean REAL NOT NULL,
                dark_clip_ratio REAL NOT NULL,
                bright_clip_ratio REAL NOT NULL,
                exposure_flag TEXT NOT NULL,
                meme_score REAL NOT NULL,
                screenshot_score REAL NOT NULL,
                receipt_score REAL NOT NULL,
                document_score REAL NOT NULL,
                junk_score REAL NOT NULL,
                junk_category TEXT,
                junk_reasons_json TEXT NOT NULL,
                composite_score REAL NOT NULL,
                clip_embedding BLOB,
                clip_probs_json TEXT NOT NULL DEFAULT '{}',
                asset_updated_at TEXT NOT NULL DEFAULT ''
            );
            """
        )
        await raw_conn.executescript(
            """
            CREATE TABLE burst_groups (
                group_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                winner_asset_id TEXT NOT NULL,
                member_count INTEGER NOT NULL,
                dismissed INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE TABLE burst_members (
                group_id TEXT NOT NULL REFERENCES burst_groups(group_id) ON DELETE CASCADE,
                asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
                rank INTEGER NOT NULL,
                composite_score REAL NOT NULL,
                is_winner INTEGER NOT NULL,
                is_user_override INTEGER NOT NULL DEFAULT 0,
                reasons_json TEXT NOT NULL,
                PRIMARY KEY (group_id, asset_id)
            );
            INSERT INTO assets (
                id, updated_at, file_created_at, original_file_name, original_path,
                width, height, file_size_bytes, exif_make, exif_model,
                is_favorite, visibility, duplicate_id, checksum,
                live_photo_video_id, stack_id, stack_primary_id, stack_asset_count,
                raw_meta_json, last_scanned_at
            ) VALUES
                ('legacy-1', '2026-10-01T00:00:00Z', '2026-10-01T00:00:00Z', 'old1.jpg', '/old1.jpg',
                 1000, 800, 100000, 'Sony', 'A7', 0, 'timeline', NULL, NULL,
                 NULL, NULL, NULL, NULL, '{"exifInfo":{"iso":"","fNumber":"bad","exposureTime":"  "}}', '2026-10-01T00:00:00Z'),
                ('legacy-2', '2026-10-01T00:00:01Z', '2026-10-01T00:00:01Z', 'old2.jpg', '/old2.jpg',
                 1000, 800, 100000, 'Sony', 'A7', 0, 'timeline', NULL, NULL,
                 NULL, NULL, NULL, NULL, '{}', '2026-10-01T00:00:01Z');
            INSERT INTO asset_scores (
                asset_id, scored_at, model_key, sharpness_subject, sharpness_global,
                face_count, eyes_open_score, blink_detected, ear_min, clip_quality_score,
                luma_mean, dark_clip_ratio, bright_clip_ratio, exposure_flag,
                meme_score, screenshot_score, receipt_score, document_score,
                junk_score, junk_category, junk_reasons_json, composite_score,
                clip_embedding, clip_probs_json, asset_updated_at
            ) VALUES
                ('legacy-1', '2026-10-01T00:00:00Z', 'test:v1', 150.0, 140.0, 1, 0.9, 0, 0.3, 0.85,
                 128.0, 0.0, 0.0, 'ok', 0.01, 0.01, 0.01, 0.01, 0.0, NULL, '[]', 85.0, NULL, '{}', '2026-10-01T00:00:00Z'),
                ('legacy-2', '2026-10-01T00:00:01Z', 'test:v1', 90.0, 80.0, 0, 0.5, 0, NULL, 0.7,
                 128.0, 0.0, 0.0, 'ok', 0.01, 0.01, 0.01, 0.01, 0.0, NULL, '[]', 60.0, NULL, '{}', '2026-10-01T00:00:01Z');
            INSERT INTO burst_groups (group_id, source, winner_asset_id, member_count, dismissed, created_at)
            VALUES ('dup:legacy', 'immich_duplicate', 'legacy-1', 2, 0, '2026-10-01T00:00:02Z');
            INSERT INTO burst_members (group_id, asset_id, rank, composite_score, is_winner, is_user_override, reasons_json)
            VALUES
                ('dup:legacy', 'legacy-1', 1, 85.0, 1, 0, '["KEEP #1"]'),
                ('dup:legacy', 'legacy-2', 2, 60.0, 0, 0, '["Softer"]');
            """
        )
        await raw_conn.commit()

    # Open twice to confirm ALTER TABLE migration is idempotent and pre-existing rows yield face_bbox: None
    async with TriageDB(legacy_db_path) as db:
        cur = await db.conn.execute("PRAGMA table_info(asset_scores)")
        cols = {str(r["name"]) for r in await cur.fetchall()}
        assert {"face_x", "face_y", "face_w", "face_h"}.issubset(cols)
        legacy_bursts = await db.list_burst_groups()
        legacy_members = {m["asset_id"]: m for m in legacy_bursts["items"][0]["members"]}
        assert legacy_members["legacy-1"]["face_bbox"] is None
        assert legacy_members["legacy-2"]["face_bbox"] is None
        assert legacy_members["legacy-1"]["exif_iso"] is None
        assert legacy_members["legacy-1"]["exif_f_number"] is None
        assert legacy_members["legacy-1"]["exif_exposure_time"] is None

    async with TriageDB(legacy_db_path) as db:
        a1 = ImmichAsset.from_api(make_immich_asset_dto("m-1", file_name="m1.jpg"))
        a2 = ImmichAsset.from_api(make_immich_asset_dto("m-2", file_name="m2.jpg"))
        await db.upsert_assets([a1, a2])
        await db.upsert_scores(
            [
                AssetScoreRecord(
                    asset_id="m-1",
                    model_key="test:v1",
                    sharpness_subject=140.0,
                    sharpness_global=120.0,
                    face_count=1,
                    eyes_open_score=0.9,
                    blink_detected=False,
                    ear_min=0.31,
                    clip_quality_score=0.85,
                    luma_mean=128.0,
                    dark_clip_ratio=0.0,
                    bright_clip_ratio=0.0,
                    exposure_flag="ok",
                    meme_score=0.05,
                    screenshot_score=0.02,
                    receipt_score=0.01,
                    document_score=0.01,
                    junk_score=0.0,
                    junk_category=None,
                    junk_reasons=[],
                    composite_score=85.0,
                    face_x=0.25,
                    face_y=0.2,
                    face_w=0.3,
                    face_h=0.4,
                ),
                AssetScoreRecord(
                    asset_id="m-2",
                    model_key="test:v1",
                    sharpness_subject=90.0,
                    sharpness_global=85.0,
                    face_count=0,
                    eyes_open_score=0.5,
                    blink_detected=False,
                    ear_min=None,
                    clip_quality_score=0.7,
                    luma_mean=125.0,
                    dark_clip_ratio=0.0,
                    bright_clip_ratio=0.0,
                    exposure_flag="ok",
                    meme_score=0.05,
                    screenshot_score=0.02,
                    receipt_score=0.01,
                    document_score=0.01,
                    junk_score=0.0,
                    junk_category=None,
                    junk_reasons=[],
                    composite_score=60.0,
                ),
            ]
        )
        await db.replace_burst_groups(
            [
                BurstGroupRecord(
                    group_id="dup:mig",
                    source="immich_duplicate",
                    winner_asset_id="m-1",
                    members=[
                        BurstMemberRecord("m-1", 1, 85.0, True, False, ["KEEP #1"]),
                        BurstMemberRecord("m-2", 2, 60.0, False, False, ["Softer"]),
                    ],
                )
            ]
        )
        bursts = await db.list_burst_groups()
        members = {m["asset_id"]: m for m in bursts["items"][0]["members"]}
        assert members["m-1"]["face_bbox"] == {"x": 0.25, "y": 0.2, "w": 0.3, "h": 0.4}
        assert members["m-2"]["face_bbox"] is None


def test_fullsize_cache_cap_resolution_guards_non_finite_and_config_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "cfg_cap"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "config.json").write_text('{"fullsize_cache_mb": 64}\n', encoding="utf-8")

    monkeypatch.delenv("IMMICH_TRIAGE_FULLSIZE_CACHE_MB", raising=False)
    s_cfg = resolve_settings(data_dir=cfg_dir)
    assert s_cfg.fullsize_cache_max_bytes == 64 * 1024 * 1024

    for bad_env in ("inf", "-inf", "nan", "not-a-number"):
        monkeypatch.setenv("IMMICH_TRIAGE_FULLSIZE_CACHE_MB", bad_env)
        s_bad = resolve_settings(data_dir=cfg_dir)
        assert s_bad.fullsize_cache_max_bytes == 128 * 1024 * 1024
