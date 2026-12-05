"""Shared scan and triage-action orchestration for CLI and FastAPI server."""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from immich_triage.bursts import cluster_and_rank_bursts
from immich_triage.client import DuplicateGroup, ExifInfo, ImmichAsset, ImmichClient
from immich_triage.config import TriageSettings, save_saved_config
from immich_triage.db import BurstGroupRecord, TriageDB, utc_now_iso

VALID_ACTIONS = frozenset({"keep", "quarantine", "archive", "restore", "trash"})

# Lazily created single-worker executor used only by server mode so MediaPipe stays on one thread
# without blocking FastAPI's event loop or triggering Windows exit crashes in CLI runs.
_SCORER_EXECUTOR: ThreadPoolExecutor | None = None


def _get_scorer_executor() -> ThreadPoolExecutor:
    global _SCORER_EXECUTOR
    if _SCORER_EXECUTOR is None:
        _SCORER_EXECUTOR = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="immich-triage-scorer"
        )
    return _SCORER_EXECUTOR


def cleanup_pipeline_resources(*, include_mediapipe: bool = False) -> None:
    """Shutdown background scorer executor and release cached CV/CUDA models cleanly."""
    global _SCORER_EXECUTOR
    if _SCORER_EXECUTOR is not None:
        _SCORER_EXECUTOR.shutdown(wait=True)
        _SCORER_EXECUTOR = None
    try:
        from immich_triage.scorer import release_cached_models

        release_cached_models(include_mediapipe=include_mediapipe)
    except Exception:  # noqa: BLE001
        pass


atexit.register(cleanup_pipeline_resources, include_mediapipe=True)


@dataclass(slots=True)
class CalibrationReport:
    db_path: str
    total_scored: int
    positive_keep_samples: int
    negative_junk_samples: int
    sufficient_data: bool
    current_meme_threshold: float
    current_junk_threshold: float
    current_blur_threshold: float
    recommended_meme_threshold: float
    recommended_junk_threshold: float
    recommended_blur_threshold: float
    saved_config_path: str | None = None
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ScanReport:
    run_id: str
    started_at: str
    finished_at: str
    total_images: int
    newly_scored: int
    cached_skipped: int
    fetch_errors: int
    decode_errors: int
    burst_groups: int
    burst_losers: int
    junk_flagged: int
    junk_by_category: dict[str, int]
    dry_run: bool
    staged_album_id: str | None = None
    staged_count: int = 0
    archived_count: int = 0
    errors: list[str] = field(default_factory=list)
    burst_summaries: list[dict[str, Any]] = field(default_factory=list)
    junk_summaries: list[dict[str, Any]] = field(default_factory=list)


def _safe_thumb_path(thumbs_dir: Path, asset_id: str) -> Path:
    safe_name = "".join(ch for ch in asset_id if ch.isalnum() or ch in ("-", "_"))
    if not safe_name:
        raise ValueError(f"Invalid asset id for cache path: {asset_id!r}")
    return thumbs_dir / f"{safe_name}.jpg"


def _score_batch_sync(
    settings: TriageSettings,
    ready_items: list[tuple[ImmichAsset, bytes]],
    ignored_asset_ids: set[str],
) -> tuple[list[Any], list[tuple[str, str]]]:
    if settings.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    from immich_triage.scorer import PhotoScorer

    scorer = PhotoScorer(settings, allow_face_model_download=not settings.offline)
    try:
        return scorer.score_batch(ready_items, ignored_asset_ids=ignored_asset_ids)
    finally:
        scorer.close()


async def _resolve_ignored_asset_ids(
    client: ImmichClient, ignore_albums: tuple[str, ...], *, include_archived: bool
) -> set[str]:
    if not ignore_albums:
        return set()
    wanted = {name.strip().lower() for name in ignore_albums if name.strip()}
    if not wanted:
        return set()
    albums = await client.list_albums()
    ignored_ids: set[str] = set()
    for album in albums:
        if album.album_name.strip().lower() in wanted:
            ignored_ids.update(
                await client.list_album_asset_ids(album.id, include_archived=include_archived)
            )
    return ignored_ids


async def _reclassify_cached_rows(
    db: TriageDB,
    settings: TriageSettings,
    scored_rows: list[dict[str, Any]],
    *,
    skip_asset_ids: set[str],
    ignored_asset_ids: set[str],
) -> None:
    from immich_triage.scorer import classify_and_score_from_metrics, compute_metadata_heuristics

    updates: list[tuple[float, float, float, float, float, str | None, str, float, str]] = []
    for r in scored_rows:
        aid = str(r["id"])
        if aid in skip_asset_ids:
            continue
        raw_probs = r.get("clip_probs") or {}
        if not raw_probs:
            # Older v1 DB rows without clip_probs_json cannot cleanly reverse EXIF/WA adjustments.
            if aid not in ignored_asset_ids and not settings.allow_cameras:
                continue
            raw_probs = {
                "meme": float(r.get("meme_score") or 0.0),
                "screenshot": float(r.get("screenshot_score") or 0.0),
                "receipt": float(r.get("receipt_score") or 0.0),
                "document": float(r.get("document_score") or 0.0),
            }

        raw_meta = json.loads(r.get("raw_meta_json") or "{}") if r.get("raw_meta_json") else {}
        if raw_meta and "id" in raw_meta:
            asset = ImmichAsset.from_api(raw_meta)
        else:
            asset = ImmichAsset(
                id=aid,
                type="IMAGE",
                original_file_name=str(r.get("original_file_name") or ""),
                original_path=str(r.get("original_path") or ""),
                created_at=str(r.get("file_created_at") or ""),
                file_created_at=str(r.get("file_created_at") or ""),
                updated_at=str(r.get("updated_at") or ""),
                width=r.get("width"),
                height=r.get("height"),
                exif_info=ExifInfo(make=r.get("exif_make"), model=r.get("exif_model")),
            )

        heuristics = compute_metadata_heuristics(
            asset, int(r.get("width") or 0), int(r.get("height") or 0)
        )
        (
            meme_s,
            scr_s,
            rec_s,
            doc_s,
            junk_cat,
            junk_s,
            junk_reasons,
            composite,
        ) = classify_and_score_from_metrics(
            settings=settings,
            asset=asset,
            heuristics=heuristics,
            probs=raw_probs,
            sharp_subj=float(r.get("sharpness_subject") or 0.0),
            clip_q=float(r.get("clip_quality_score") or 0.5),
            face_count=int(r.get("face_count") or 0),
            eyes_open_score=float(r.get("eyes_open_score") or 0.5),
            blink_detected=bool(r.get("blink_detected")),
            exposure_flag=str(r.get("exposure_flag") or "ok"),
            dark_ratio=float(r.get("dark_clip_ratio") or 0.0),
            bright_ratio=float(r.get("bright_clip_ratio") or 0.0),
            ignored_album=aid in ignored_asset_ids,
        )
        if (
            junk_cat != r.get("junk_category")
            or round(junk_s, 4) != round(float(r.get("junk_score") or 0.0), 4)
            or round(meme_s, 4) != round(float(r.get("meme_score") or 0.0), 4)
            or round(scr_s, 4) != round(float(r.get("screenshot_score") or 0.0), 4)
            or round(composite, 4) != round(float(r.get("composite_score") or 0.0), 4)
        ):
            r["meme_score"] = round(meme_s, 4)
            r["screenshot_score"] = round(scr_s, 4)
            r["receipt_score"] = round(rec_s, 4)
            r["document_score"] = round(doc_s, 4)
            r["junk_category"] = junk_cat
            r["junk_score"] = round(junk_s, 4)
            r["junk_reasons"] = junk_reasons
            r["composite_score"] = round(composite, 4)
            updates.append(
                (
                    r["meme_score"],
                    r["screenshot_score"],
                    r["receipt_score"],
                    r["document_score"],
                    r["junk_score"],
                    junk_cat,
                    json.dumps(junk_reasons),
                    r["composite_score"],
                    aid,
                )
            )
    if updates:
        await db.update_reclassified_scores(updates)


async def run_scan(
    settings: TriageSettings,
    *,
    dry_run: bool = False,
    limit: int | None = None,
    rescan: bool = False,
    stage_album: bool = False,
    archive_losers: bool = False,
    include_archived: bool = False,
    use_executor: bool = False,
    progress_cb: Callable[[str], None] | None = None,
    client_override: ImmichClient | None = None,
) -> ScanReport:
    """Pull photo metadata from Immich, score deltas on GPU, cluster bursts, and persist state."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    run_id = str(uuid.uuid4())
    started_at = utc_now_iso()

    def _emit(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    async with TriageDB(settings.db_path) as db:
        await db.record_scan_run(
            run_id=run_id,
            started_at=started_at,
            finished_at=None,
            total_images=0,
            newly_scored=0,
            cached_skipped=0,
            burst_groups_count=0,
            junk_flagged_count=0,
            status="running",
        )

        client = client_override or ImmichClient(settings.immich_url, settings.api_key)
        owns_client = client_override is None
        try:
            _emit("Fetching image metadata and duplicate groups from Immich...")
            assets = await client.list_image_assets(
                limit=limit, include_archived=include_archived
            )
            duplicates: list[DuplicateGroup] = await client.get_duplicates(
                include_archived=include_archived
            )
            ignored_asset_ids = await _resolve_ignored_asset_ids(
                client, settings.ignore_albums, include_archived=include_archived
            )

            # Ensure duplicate-cluster IMAGE assets outside a paginated limit are also present.
            known_ids = {a.id for a in assets}
            if limit is None:
                for grp in duplicates:
                    for dup_asset in grp.assets:
                        if dup_asset.id not in known_ids and dup_asset.type == "IMAGE":
                            assets.append(dup_asset)
                            known_ids.add(dup_asset.id)
                await db.sync_missing_assets_visibility(known_ids, include_archived=include_archived)

            checkpoints = {} if rescan else await db.get_cached_checkpoints()
            await db.upsert_assets(assets)

            to_score: list[ImmichAsset] = []
            cached_skipped = 0
            for asset in assets:
                cached = checkpoints.get(asset.id)
                if cached is not None and cached == (asset.updated_at, settings.model_key):
                    cached_skipped += 1
                else:
                    to_score.append(asset)

            errors: list[str] = []
            fetch_errors = 0
            decode_errors = 0
            newly_scored = 0
            newly_scored_ids: set[str] = set()

            if to_score:
                _emit(
                    f"Downloading {len(to_score)} preview thumbnails "
                    f"({cached_skipped} unchanged cached)..."
                )
                fetched = await client.fetch_thumbnails_many(
                    [a.id for a in to_score],
                    concurrency=settings.concurrency,
                    size="preview",
                )
                settings.thumbs_dir.mkdir(parents=True, exist_ok=True)
                ready_items: list[tuple[ImmichAsset, bytes]] = []
                updated_by_id = {a.id: a.updated_at for a in to_score}
                for asset in to_score:
                    payload = fetched.get(asset.id)
                    if isinstance(payload, Exception):
                        fetch_errors += 1
                        errors.append(f"{asset.id}: thumbnail fetch failed ({payload})")
                        continue
                    if isinstance(payload, bytes) and payload:
                        _safe_thumb_path(settings.thumbs_dir, asset.id).write_bytes(payload)
                        ready_items.append((asset, payload))

                if ready_items:
                    _emit(f"Scoring {len(ready_items)} images with OpenCLIP + Face Analyzer...")
                    if use_executor:
                        loop = asyncio.get_running_loop()
                        score_records, bad_imgs = await loop.run_in_executor(
                            _get_scorer_executor(),
                            _score_batch_sync,
                            settings,
                            ready_items,
                            ignored_asset_ids,
                        )
                    else:
                        score_records, bad_imgs = _score_batch_sync(
                            settings, ready_items, ignored_asset_ids
                        )
                    for rec in score_records:
                        rec.asset_updated_at = updated_by_id.get(rec.asset_id, "")
                        newly_scored_ids.add(rec.asset_id)
                    await db.upsert_scores(score_records)
                    newly_scored = len(score_records)
                    decode_errors = len(bad_imgs)
                    for bad_id, bad_msg in bad_imgs:
                        errors.append(f"{bad_id}: {bad_msg}")
            else:
                _emit(f"All {cached_skipped} images already cached at latest updatedAt.")

            scored_rows = await db.load_scored_assets(include_archived=include_archived)
            if limit is not None:
                active_ids = {a.id for a in assets}
                scored_rows = [r for r in scored_rows if r["id"] in active_ids]
            if cached_skipped > 0:
                await _reclassify_cached_rows(
                    db,
                    settings,
                    scored_rows,
                    skip_asset_ids=newly_scored_ids,
                    ignored_asset_ids=ignored_asset_ids,
                )

            groups: list[BurstGroupRecord] = cluster_and_rank_bursts(
                scored_rows,
                duplicates,
                window_seconds=settings.burst_window_seconds,
                clip_threshold=settings.burst_clip_threshold,
            )
            groups = await db.replace_burst_groups(groups)

            loser_ids = [
                m.asset_id for g in groups for m in g.members if not m.is_winner
            ]
            junk_rows = [r for r in scored_rows if r.get("junk_category")]
            junk_by_cat: dict[str, int] = {}
            for r in junk_rows:
                cat = str(r["junk_category"])
                junk_by_cat[cat] = junk_by_cat.get(cat, 0) + 1

            staged_album_id: str | None = None
            staged_count = 0
            archived_count = 0

            if stage_album:
                stage_targets = list(dict.fromkeys([*loser_ids, *(str(r["id"]) for r in junk_rows)]))
                staged_count = len(stage_targets)
                if stage_targets and not dry_run:
                    album = await client.ensure_album_and_add(
                        settings.review_album_name, stage_targets
                    )
                    staged_album_id = album.id
                    await db.record_actions(
                        stage_targets,
                        "quarantine",
                        album_id=album.id,
                        dry_run=False,
                        details={"album_name": settings.review_album_name},
                    )
                elif stage_targets and dry_run:
                    await db.record_actions(
                        stage_targets,
                        "quarantine",
                        dry_run=True,
                        details={"album_name": settings.review_album_name},
                    )

            if archive_losers and loser_ids:
                archived_count = len(loser_ids)
                if not dry_run:
                    await client.archive_assets(loser_ids)
                    await db.record_actions(loser_ids, "archive", dry_run=False)
                else:
                    await db.record_actions(loser_ids, "archive", dry_run=True)

            finished_at = utc_now_iso()
            await db.record_scan_run(
                run_id=run_id,
                started_at=started_at,
                finished_at=finished_at,
                total_images=len(assets),
                newly_scored=newly_scored,
                cached_skipped=cached_skipped,
                burst_groups_count=len(groups),
                junk_flagged_count=len(junk_rows),
                status="completed",
                error_message="; ".join(errors[:5]) if errors else None,
            )

            asset_lookup = {str(r["id"]): r for r in scored_rows}
            burst_summaries = [
                {
                    "group_id": g.group_id,
                    "source": g.source,
                    "winner_asset_id": g.winner_asset_id,
                    "members": [
                        {
                            "asset_id": m.asset_id,
                            "rank": m.rank,
                            "composite_score": m.composite_score,
                            "is_winner": m.is_winner,
                            "reasons": m.reasons,
                            "file_name": asset_lookup.get(m.asset_id, {}).get("original_file_name"),
                        }
                        for m in g.members
                    ],
                }
                for g in groups
            ]
            junk_summaries = [
                {
                    "asset_id": str(r["id"]),
                    "file_name": r.get("original_file_name"),
                    "category": r.get("junk_category"),
                    "junk_score": r.get("junk_score"),
                    "meme_score": r.get("meme_score"),
                    "screenshot_score": r.get("screenshot_score"),
                    "reasons": r.get("junk_reasons", []),
                }
                for r in sorted(junk_rows, key=lambda x: float(x.get("junk_score") or 0.0), reverse=True)
            ]

            return ScanReport(
                run_id=run_id,
                started_at=started_at,
                finished_at=finished_at,
                total_images=len(assets),
                newly_scored=newly_scored,
                cached_skipped=cached_skipped,
                fetch_errors=fetch_errors,
                decode_errors=decode_errors,
                burst_groups=len(groups),
                burst_losers=len(loser_ids),
                junk_flagged=len(junk_rows),
                junk_by_category=junk_by_cat,
                dry_run=dry_run,
                staged_album_id=staged_album_id,
                staged_count=staged_count,
                archived_count=archived_count,
                errors=errors,
                burst_summaries=burst_summaries,
                junk_summaries=junk_summaries,
            )
        except Exception as exc:
            await db.record_scan_run(
                run_id=run_id,
                started_at=started_at,
                finished_at=utc_now_iso(),
                total_images=0,
                newly_scored=0,
                cached_skipped=0,
                burst_groups_count=0,
                junk_flagged_count=0,
                status="failed",
                error_message=str(exc),
            )
            raise
        finally:
            if owns_client:
                await client.close()


async def execute_triage_action(
    db: TriageDB,
    client: ImmichClient | None,
    *,
    asset_ids: list[str],
    action: str,
    album_name: str = "Triage: Review",
    dry_run: bool = False,
    confirm_trash: bool = False,
) -> dict[str, Any]:
    """Apply a user triage decision (keep, quarantine, archive, restore, trash) safely."""
    clean_ids = list(dict.fromkeys(str(aid).strip() for aid in asset_ids if str(aid).strip()))
    if not clean_ids:
        raise ValueError("No asset IDs provided for action.")
    if action not in VALID_ACTIONS:
        raise ValueError(f"Unsupported action {action!r}. Must be one of {sorted(VALID_ACTIONS)}.")
    if action == "trash" and not confirm_trash:
        raise ValueError("Moving assets to Immich Trash requires explicit confirm_trash=True.")

    album_id: str | None = None
    if not dry_run and action != "keep":
        if client is None:
            raise ValueError(
                f"Cannot execute remote action {action!r} without Immich URL and API key configured."
            )
        if action == "quarantine":
            album = await client.ensure_album_and_add(album_name, clean_ids)
            album_id = album.id
        elif action == "archive":
            await client.archive_assets(clean_ids)
        elif action == "restore":
            await client.restore_assets(clean_ids)
        elif action == "trash":
            await client.trash_assets(clean_ids, confirm=True)

    await db.record_actions(
        clean_ids,
        action,
        album_id=album_id,
        dry_run=dry_run,
        details={"album_name": album_name} if action == "quarantine" else None,
    )
    return {
        "action": action,
        "count": len(clean_ids),
        "asset_ids": clean_ids,
        "album_id": album_id,
        "dry_run": dry_run,
    }


async def undo_last_archive(
    settings: TriageSettings,
    *,
    dry_run: bool = False,
    client_override: ImmichClient | None = None,
) -> dict[str, Any]:
    """Restore the most recent live archive batch back to the Immich timeline."""
    if not settings.db_path.exists():
        return {
            "undone": False,
            "count": 0,
            "batch_timestamp": None,
            "asset_ids": [],
            "dry_run": dry_run,
        }

    async with TriageDB(settings.db_path) as db:
        batch = await db.get_latest_undoable_batch()
        if batch is None:
            return {
                "undone": False,
                "count": 0,
                "batch_timestamp": None,
                "asset_ids": [],
                "dry_run": dry_run,
            }
        batch_ts, asset_ids = batch
        owns_client = client_override is None and not dry_run
        client = client_override
        if owns_client:
            client = ImmichClient(settings.immich_url, settings.api_key)
        try:
            await execute_triage_action(
                db,
                client,
                asset_ids=asset_ids,
                action="restore",
                album_name=settings.review_album_name,
                dry_run=dry_run,
            )
        finally:
            if owns_client and client is not None:
                await client.close()

    return {
        "undone": True,
        "count": len(asset_ids),
        "batch_timestamp": batch_ts,
        "asset_ids": asset_ids,
        "dry_run": dry_run,
    }


def _sweep_threshold(
    pos_vals: list[float],
    neg_vals: list[float],
    *,
    candidates: list[float],
    default: float,
    above_is_junk: bool,
) -> tuple[float, bool]:
    if not pos_vals or not neg_vals:
        return round(default, 2), False

    best_t = default
    best_loss = float("inf")
    for cand in candidates:
        if above_is_junk:
            fp = sum(1 for v in pos_vals if v >= cand)
            fn = sum(1 for v in neg_vals if v < cand)
        else:
            fp = sum(1 for v in pos_vals if v < cand)
            fn = sum(1 for v in neg_vals if v >= cand)
        loss = 3.0 * fp + float(fn) + 0.01 * abs(cand - default)
        if loss < best_loss:
            best_loss = loss
            best_t = cand
    return round(best_t, 2), True


async def calibrate_thresholds(
    settings: TriageSettings,
    *,
    save: bool = False,
    min_samples: int = 2,
) -> CalibrationReport:
    """Tune meme, junk, and blur thresholds from user favorites/keeps vs archived/trashed assets."""
    if not settings.db_path.exists():
        raise FileNotFoundError(
            f"No triage database found at {settings.db_path}. Run `immich-triage scan --include-archived` first."
        )

    async with TriageDB(settings.db_path) as db:
        samples = await db.load_calibration_samples()

    keeps: list[dict[str, Any]] = []
    junks: list[dict[str, Any]] = []
    for row in samples:
        last_act = row.get("last_action")
        if row["is_favorite"] or last_act in ("keep", "restore"):
            keeps.append(row)
        elif row.get("visibility") == "archive" or last_act in ("archive", "trash", "quarantine"):
            junks.append(row)

    notes: list[str] = []
    sufficient = len(keeps) >= min_samples and len(junks) >= min_samples
    if not sufficient:
        notes.append(
            f"Need at least {min_samples} kept/favorited and {min_samples} archived/trashed "
            f"photos in SQLite (found {len(keeps)} keep, {len(junks)} archived/junk). "
            "Run `immich-triage scan --include-archived` or triage a few items first."
        )
        return CalibrationReport(
            db_path=str(settings.db_path),
            total_scored=len(samples),
            positive_keep_samples=len(keeps),
            negative_junk_samples=len(junks),
            sufficient_data=False,
            current_meme_threshold=settings.meme_threshold,
            current_junk_threshold=settings.junk_threshold,
            current_blur_threshold=settings.blur_threshold,
            recommended_meme_threshold=settings.meme_threshold,
            recommended_junk_threshold=settings.junk_threshold,
            recommended_blur_threshold=settings.blur_threshold,
            notes=notes,
        )

    prob_grid = [round(0.50 + 0.02 * i, 2) for i in range(24)]
    blur_grid = [round(0.15 + 0.02 * i, 2) for i in range(36)]

    meme_negs = [
        float(r["meme_score"])
        for r in junks
        if float(r["meme_score"]) >= 0.50
        and float(r["meme_score"]) >= max(float(r["screenshot_score"]), float(r["receipt_score"]), float(r["document_score"]))
    ]
    rec_meme, tuned_meme = _sweep_threshold(
        [float(r["meme_score"]) for r in keeps],
        meme_negs,
        candidates=prob_grid,
        default=settings.meme_threshold,
        above_is_junk=True,
    )
    if not tuned_meme:
        notes.append("No archived memes observed; keeping current --meme-threshold.")

    def _non_meme_junk_score(r: dict[str, Any]) -> float:
        return max(
            float(r["screenshot_score"]),
            float(r["receipt_score"]),
            float(r["document_score"]),
        )

    other_junk_negs = [
        _non_meme_junk_score(r) for r in junks if _non_meme_junk_score(r) >= 0.50
    ]
    rec_junk, tuned_junk = _sweep_threshold(
        [_non_meme_junk_score(r) for r in keeps],
        other_junk_negs,
        candidates=prob_grid,
        default=settings.junk_threshold,
        above_is_junk=True,
    )
    if not tuned_junk:
        notes.append("No archived screenshots/receipts/docs observed; keeping current --junk-threshold.")

    blur_negs = [
        float(r["sharpness_subject"]) / 100.0
        for r in junks
        if float(r["clip_quality_score"]) < 0.55 and r.get("exposure_flag") == "ok"
    ]
    blur_pos = [
        float(r["sharpness_subject"]) / 100.0
        for r in keeps
        if float(r["clip_quality_score"]) < 0.55
    ] or [float(r["sharpness_subject"]) / 100.0 for r in keeps]
    rec_blur, tuned_blur = _sweep_threshold(
        blur_pos,
        blur_negs,
        candidates=blur_grid,
        default=settings.blur_threshold,
        above_is_junk=False,
    )
    if not tuned_blur:
        notes.append("No blurry archived shots observed; keeping current --blur-threshold.")

    saved_path: str | None = None
    if save:
        cfg_file = save_saved_config(
            settings.data_dir,
            {
                "meme_threshold": rec_meme,
                "junk_threshold": rec_junk,
                "blur_threshold": rec_blur,
            },
        )
        saved_path = str(cfg_file)

    return CalibrationReport(
        db_path=str(settings.db_path),
        total_scored=len(samples),
        positive_keep_samples=len(keeps),
        negative_junk_samples=len(junks),
        sufficient_data=True,
        current_meme_threshold=settings.meme_threshold,
        current_junk_threshold=settings.junk_threshold,
        current_blur_threshold=settings.blur_threshold,
        recommended_meme_threshold=rec_meme,
        recommended_junk_threshold=rec_junk,
        recommended_blur_threshold=rec_blur,
        saved_config_path=saved_path,
        notes=notes,
    )
