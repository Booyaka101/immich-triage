"""Shared scan and triage-action orchestration for CLI and FastAPI server."""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import sys
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from immich_triage.bursts import (
    apply_tier2_tiebreaker_to_group,
    cluster_and_rank_bursts,
    needs_tier2_tiebreaker,
    plan_best_eyes_composite,
)
from immich_triage.client import DuplicateGroup, ExifInfo, ImmichApiError, ImmichAsset, ImmichClient
from immich_triage.config import TriageSettings, save_saved_config
from immich_triage.db import BurstGroupRecord, TriageDB, utc_now_iso

VALID_ACTIONS = frozenset({"keep", "quarantine", "archive", "restore", "trash", "stack"})
VALID_STACK_POLICIES = frozenset({"skip", "merge"})
VALID_UNDO_ACTIONS = frozenset({"archive", "stack", "all", "auto"})

_RAW_EXTENSIONS = frozenset(
    {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2", ".pef", ".srw", ".sr2", ".kdc", ".mrw", ".3fr"}
)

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
    if "immich_triage.scorer" in sys.modules:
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
    stacks_created: int = 0
    stacks_skipped: int = 0
    stack_skip_reasons: dict[str, int] = field(default_factory=dict)
    stack_results: list[dict[str, Any]] = field(default_factory=list)
    live_photo_assets: int = 0
    live_photo_warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    burst_summaries: list[dict[str, Any]] = field(default_factory=list)
    junk_summaries: list[dict[str, Any]] = field(default_factory=list)
    tier2_tiebreakers_run: int = 0
    tier2_swaps: int = 0
    composites_created: int = 0
    composite_results: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class _StackPlan:
    action: str  # "create" | "skip"
    stack_asset_ids: list[str]
    primary_asset_id: str
    reason: str
    superseded_stack_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _is_raw_filename(file_name: str | None) -> bool:
    return bool(file_name and Path(file_name).suffix.lower() in _RAW_EXTENSIONS)


def _collect_live_photo_warnings(
    rows_by_id: dict[str, dict[str, Any]], asset_ids: list[str]
) -> tuple[int, list[str]]:
    count = sum(1 for aid in asset_ids if (rows_by_id.get(aid) or {}).get("live_photo_video_id"))
    if count <= 0:
        return 0, []
    return (
        count,
        [
            f"{count} Live Photo asset(s) have companion motion videos (livePhotoVideoId); "
            "companion videos are preserved untouched and never passed to trash_assets."
        ],
    )


async def _guard_no_live_photo_video_ids(db: TriageDB, asset_ids: list[str]) -> None:
    parents = await db.find_live_photo_parents_for_video_ids(asset_ids)
    if parents:
        vid_ids = [vid for _still, vid in parents]
        raise ValueError(
            f"Refusing to target Live Photo companion video ID(s) directly: {vid_ids}"
        )


async def _prepare_stack_plan(
    ordered_asset_ids: list[str],
    *,
    db: TriageDB,
    client: ImmichClient | None,
    on_existing_stack: str,
    local_assets_by_id: dict[str, dict[str, Any]] | None = None,
    local_assets_by_stack: dict[str, list[dict[str, Any]]] | None = None,
) -> _StackPlan:
    """Evaluate existing stack membership and guard against orphaning existing stack children."""
    if on_existing_stack not in VALID_STACK_POLICIES:
        raise ValueError(
            f"Unsupported on_existing_stack policy {on_existing_stack!r}. Must be 'skip' or 'merge'."
        )
    if len(ordered_asset_ids) < 2:
        raise ValueError("Stacking requires at least 2 distinct asset IDs.")

    db_metas = await db.get_assets_by_ids(ordered_asset_ids)
    meta_by_id: dict[str, dict[str, Any]] = {}
    for aid in ordered_asset_ids:
        merged_meta: dict[str, Any] = {}
        if local_assets_by_id and aid in local_assets_by_id:
            merged_meta.update(local_assets_by_id[aid])
        if aid in db_metas:
            merged_meta.update(db_metas[aid])
        meta_by_id[aid] = merged_meta

    existing_stack_ids = list(
        dict.fromkeys(
            str(meta_by_id[aid]["stack_id"])
            for aid in ordered_asset_ids
            if meta_by_id[aid].get("stack_id")
        )
    )
    primary_candidate = ordered_asset_ids[0]
    if not existing_stack_ids:
        return _StackPlan(
            action="create",
            stack_asset_ids=list(ordered_asset_ids),
            primary_asset_id=primary_candidate,
            reason="clean unstacked burst",
        )

    member_metas = [meta_by_id[aid] for aid in ordered_asset_ids]
    all_same_stack = (
        len(existing_stack_ids) == 1
        and all(m.get("stack_id") == existing_stack_ids[0] for m in member_metas)
    )
    all_winner_primary = all(m.get("stack_primary_id") == primary_candidate for m in member_metas)
    if all_same_stack and all_winner_primary:
        return _StackPlan(
            action="skip",
            stack_asset_ids=list(ordered_asset_ids),
            primary_asset_id=primary_candidate,
            reason="already stacked with winner on top",
        )

    db_by_stack = await db.get_assets_by_stack_ids(existing_stack_ids)
    known_by_stack: dict[str, dict[str, dict[str, Any]]] = {}
    for sid in existing_stack_ids:
        combined: dict[str, dict[str, Any]] = {}
        for row in db_by_stack.get(sid, []):
            combined[str(row["id"])] = row
        if local_assets_by_stack:
            for row in local_assets_by_stack.get(sid, []):
                combined[str(row["id"])] = row
        for aid in ordered_asset_ids:
            if meta_by_id[aid].get("stack_id") == sid:
                combined[aid] = meta_by_id[aid]
        known_by_stack[sid] = combined

    ordered_set = set(ordered_asset_ids)
    if on_existing_stack == "skip":
        if len(existing_stack_ids) > 1:
            reason = "differing existing stacks"
        else:
            only_sid = existing_stack_ids[0]
            siblings = list(known_by_stack.get(only_sid, {}).values())
            primary_ids = {str(s["stack_primary_id"]) for s in siblings if s.get("stack_primary_id")}
            has_raw = any(_is_raw_filename(s.get("original_file_name")) for s in siblings)
            foreign_primary = bool(primary_ids and not primary_ids.issubset(ordered_set))
            if has_raw or foreign_primary:
                reason = "existing stack (RAW+JPEG/external primary)"
            else:
                reason = "existing stack"
        return _StackPlan(
            action="skip",
            stack_asset_ids=list(ordered_asset_ids),
            primary_asset_id=primary_candidate,
            reason=reason,
        )

    # on_existing_stack == "merge": resolve full stack membership before POST /stacks so no child is orphaned.
    companion_ids: list[str] = []
    warnings: list[str] = []
    for sid in existing_stack_ids:
        known_map = known_by_stack.get(sid, {})
        resolved_ids: list[str] = []
        verified_remote = False
        if client is not None:
            try:
                remote_stack = await client.get_stack(sid)
                remote_assets = remote_stack.get("assets") or []
                if isinstance(remote_assets, list) and remote_assets:
                    for item in remote_assets:
                        if isinstance(item, dict) and item.get("id"):
                            resolved_ids.append(str(item["id"]))
                    remote_primary = remote_stack.get("primaryAssetId")
                    if remote_primary and str(remote_primary) not in resolved_ids:
                        resolved_ids.append(str(remote_primary))
                    verified_remote = bool(resolved_ids)
            except ImmichApiError as exc:
                if exc.status_code not in (404, 405, 501):
                    raise

        if not verified_remote:
            resolved_ids = list(known_map.keys())
            primary_refs = {
                str(m["stack_primary_id"])
                for m in known_map.values()
                if m.get("stack_primary_id")
            }
            expected_counts = [
                int(m["stack_asset_count"])
                for m in known_map.values()
                if m.get("stack_asset_count") is not None
            ]
            max_expected = max(expected_counts, default=len(resolved_ids))
            missing_primary = any(pid not in known_map for pid in primary_refs)
            if missing_primary or max_expected > len(resolved_ids) or (not primary_refs and not expected_counts):
                return _StackPlan(
                    action="skip",
                    stack_asset_ids=list(ordered_asset_ids),
                    primary_asset_id=primary_candidate,
                    reason="existing stack has unverified children (orphan guard)",
                    warnings=[
                        f"Skipped merging stack {sid}: could not verify all members without risk of orphaning a child asset."
                    ],
                )

        for rid in resolved_ids:
            if rid not in ordered_set and rid not in companion_ids:
                companion_ids.append(rid)

    merged_ids = list(dict.fromkeys([*ordered_asset_ids, *companion_ids]))
    if companion_ids:
        warnings.append(
            f"Included {len(companion_ids)} companion asset(s) from existing stack(s) so no child asset is orphaned."
        )
    return _StackPlan(
        action="create",
        stack_asset_ids=merged_ids,
        primary_asset_id=primary_candidate,
        reason="merged existing stack(s)",
        superseded_stack_ids=existing_stack_ids,
        warnings=warnings,
    )


async def _apply_stack_plan(
    db: TriageDB,
    client: ImmichClient | None,
    plan: _StackPlan,
    *,
    dry_run: bool,
    executed_at: str | None = None,
    extra_details: dict[str, Any] | None = None,
) -> tuple[str | None, str, list[str]]:
    """Execute or simulate one _StackPlan, persisting stack metadata and audit details."""
    target_ids = list(plan.stack_asset_ids)
    primary_id = target_ids[0]
    created_sid: str | None = None

    if not dry_run:
        if client is None:
            raise ValueError(
                "Cannot execute remote action 'stack' without Immich URL and API key configured."
            )
        stack_resp = await client.create_stack(target_ids)
        created_sid = str(stack_resp.get("id") or "").strip() or None
        primary_id = str(stack_resp.get("primaryAssetId") or primary_id).strip() or primary_id
        resp_assets = stack_resp.get("assets") or []
        if isinstance(resp_assets, list):
            for item in resp_assets:
                if isinstance(item, dict) and item.get("id"):
                    rid = str(item["id"]).strip()
                    if rid and rid not in target_ids:
                        target_ids.append(rid)

    details: dict[str, Any] = {
        **(extra_details or {}),
        "primary_asset_id": primary_id,
        "stack_asset_ids": target_ids,
    }
    superseded = [sid for sid in plan.superseded_stack_ids if sid and sid != created_sid]
    if superseded:
        details["superseded_stack_ids"] = superseded
    if created_sid:
        details["stack_id"] = created_sid

    await db.record_actions(
        target_ids,
        "stack",
        dry_run=dry_run,
        executed_at=executed_at,
        details=details,
    )
    return created_sid, primary_id, target_ids


def _safe_thumb_path(thumbs_dir: Path, asset_id: str) -> Path:
    safe_name = "".join(ch for ch in asset_id if ch.isalnum() or ch in ("-", "_"))
    if not safe_name:
        raise ValueError(f"Invalid asset id for cache path: {asset_id!r}")
    return thumbs_dir / f"{safe_name}.jpg"


def _extract_normalized_face_bbox(
    row: dict[str, Any] | None,
) -> tuple[float, float, float, float] | None:
    if not row:
        return None
    vals = (row.get("face_x"), row.get("face_y"), row.get("face_w"), row.get("face_h"))
    if any(v is None for v in vals):
        return None
    fx, fy, fw, fh = (float(v) for v in vals)
    if fw <= 0.0 or fh <= 0.0:
        return None
    return (fx, fy, fw, fh)


async def _run_tier2_focus_tiebreakers(
    groups: list[BurstGroupRecord],
    asset_lookup: dict[str, dict[str, Any]],
    client: ImmichClient,
    settings: TriageSettings,
    *,
    emit: Callable[[str], None] | None = None,
) -> tuple[list[BurstGroupRecord], int, int]:
    """Invoke Tier-2 full-res ROI Tenengrad/PSF focus tiebreaker strictly when top-2 gap < threshold."""
    threshold = float(settings.tier2_score_gap_threshold)
    qualifying: dict[int, float] = {}
    needed_ids: list[str] = []
    seen_ids: set[str] = set()

    for idx, group in enumerate(groups):
        should_run, gap = needs_tier2_tiebreaker(group, score_gap_threshold=threshold)
        if not should_run:
            continue
        qualifying[idx] = gap
        for member in group.members[:2]:
            if member.asset_id not in seen_ids:
                seen_ids.add(member.asset_id)
                needed_ids.append(member.asset_id)

    if not qualifying:
        return groups, 0, 0

    if emit is not None:
        emit(
            f"Running Tier-2 full-res ROI focus tiebreaker on {len(qualifying)} close burst(s) "
            f"({len(needed_ids)} top-2 frames)..."
        )

    fetched_full = await client.fetch_thumbnails_many(
        needed_ids,
        concurrency=settings.concurrency,
        size="fullsize",
    )

    from immich_triage.scorer import compare_fullres_focus_pair

    updated = list(groups)
    tiebreakers_run = 0
    swaps = 0
    for idx, gap in qualifying.items():
        group = updated[idx]
        first_id = group.members[0].asset_id
        second_id = group.members[1].asset_id
        bytes_a = fetched_full.get(first_id)
        bytes_b = fetched_full.get(second_id)
        if not (isinstance(bytes_a, bytes) and bytes_a and isinstance(bytes_b, bytes) and bytes_b):
            fallback_tb = {
                "applied": False,
                "swapped": False,
                "winner_asset_id": first_id,
                "runner_up_asset_id": second_id,
                "initial_score_gap": round(gap, 4),
                "focus_margin": 0.0,
                "reason": "fullsize unavailable for top-2 tiebreaker",
                "metrics": {},
            }
            updated[idx] = apply_tier2_tiebreaker_to_group(group, fallback_tb)
            continue

        row_a = asset_lookup.get(first_id)
        row_b = asset_lookup.get(second_id)
        try:
            tb_res = compare_fullres_focus_pair(
                first_id,
                bytes_a,
                second_id,
                bytes_b,
                initial_score_gap=gap,
                face_qa_a=row_a.get("face_qa") if row_a else None,
                face_qa_b=row_b.get("face_qa") if row_b else None,
                face_bbox_a=_extract_normalized_face_bbox(row_a),
                face_bbox_b=_extract_normalized_face_bbox(row_b),
                score_gap_threshold=threshold,
            )
        except Exception as exc:  # noqa: BLE001
            fallback_tb = {
                "applied": False,
                "swapped": False,
                "winner_asset_id": first_id,
                "runner_up_asset_id": second_id,
                "initial_score_gap": round(gap, 4),
                "focus_margin": 0.0,
                "reason": f"tier2 focus evaluation failed ({exc})",
                "metrics": {},
            }
            updated[idx] = apply_tier2_tiebreaker_to_group(group, fallback_tb)
            continue

        updated[idx] = apply_tier2_tiebreaker_to_group(group, tb_res)
        if tb_res.applied:
            tiebreakers_run += 1
            if tb_res.swapped:
                swaps += 1

    return updated, tiebreakers_run, swaps


async def _load_local_or_remote_image_bytes(
    asset_id: str,
    settings: TriageSettings,
    client: ImmichClient | None,
) -> bytes | None:
    thumb_path = _safe_thumb_path(settings.thumbs_dir, asset_id)
    if thumb_path.exists():
        try:
            data = thumb_path.read_bytes()
            if data:
                return data
        except OSError:
            pass
    if client is None:
        return None
    try:
        return await client.fetch_thumbnail(asset_id, size="preview")
    except Exception:  # noqa: BLE001
        return None


async def _run_opt_in_best_eyes_composites(
    active_groups: list[BurstGroupRecord],
    asset_lookup: dict[str, dict[str, Any]],
    db: TriageDB,
    client: ImmichClient | None,
    settings: TriageSettings,
    *,
    dry_run: bool = False,
    emit: Callable[[str], None] | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    """Generate opt-in local Poisson-blended best-eyes composites when a burst winner has a blink."""
    from PIL import Image

    from immich_triage.scorer import composite_best_eyes

    created = 0
    results: list[dict[str, Any]] = []
    for group in active_groups:
        plan = plan_best_eyes_composite(group, asset_lookup)
        if plan is None:
            continue
        base_id, donor_ids = plan
        base_bytes = await _load_local_or_remote_image_bytes(base_id, settings, client)
        if not base_bytes:
            continue

        donor_tuples: list[tuple[str, bytes, list[dict[str, Any]]]] = []
        for donor_id in donor_ids:
            donor_bytes = await _load_local_or_remote_image_bytes(donor_id, settings, client)
            if not donor_bytes:
                continue
            donor_qa = (asset_lookup.get(donor_id) or {}).get("face_qa") or []
            if donor_qa:
                donor_tuples.append((donor_id, donor_bytes, donor_qa))
        if not donor_tuples:
            continue

        base_qa = (asset_lookup.get(base_id) or {}).get("face_qa") or []
        comp_res = composite_best_eyes(
            base_id,
            base_bytes,
            base_qa,
            donor_tuples,
            enabled=True,
        )
        if not comp_res.applied or comp_res.image_rgb is None:
            continue

        safe_gid = "".join(ch for ch in group.group_id if ch.isalnum() or ch in ("-", "_")) or "burst"
        out_path = settings.composites_dir / f"{safe_gid}_best_eyes.jpg"
        if not dry_run:
            settings.composites_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(comp_res.image_rgb).save(out_path, format="JPEG", quality=95)
            comp_res.output_path = str(out_path)
            if emit is not None:
                emit(f"Saved opt-in best-eyes composite for {group.group_id} -> {out_path}")

        meta = comp_res.to_metadata_dict()
        group.composite = meta
        await db.update_burst_composite(group.group_id, meta)
        created += 1
        results.append(
            {
                "group_id": group.group_id,
                "status": "would_create" if dry_run else "created",
                "planned_output_path": str(out_path),
                **meta,
            }
        )

    return created, results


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
    stack_bursts: bool = False,
    on_existing_stack: str = "skip",
    include_archived: bool = False,
    with_stacked: bool = False,
    best_eyes_composite: bool | None = None,
    use_executor: bool = False,
    progress_cb: Callable[[str], None] | None = None,
    client_override: ImmichClient | None = None,
) -> ScanReport:
    """Pull photo metadata from Immich, score deltas on GPU, cluster bursts, and persist state."""
    if on_existing_stack not in VALID_STACK_POLICIES:
        raise ValueError(
            f"Unsupported --on-existing-stack policy {on_existing_stack!r}. Must be 'skip' or 'merge'."
        )
    if stack_bursts and archive_losers:
        raise ValueError(
            "Cannot combine --stack-bursts and --archive-losers in one scan: choose "
            "--stack-bursts to keep burst losers stacked non-destructively under KEEP #1, "
            "or --archive-losers to move them to Archive."
        )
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
                limit=limit,
                include_archived=include_archived,
                with_stacked=with_stacked,
            )
            duplicates: list[DuplicateGroup] = await client.get_duplicates(
                include_archived=include_archived
            )
            ignored_asset_ids = await _resolve_ignored_asset_ids(
                client, settings.ignore_albums, include_archived=include_archived
            )

            # Ensure duplicate-cluster IMAGE assets outside a paginated limit are also present.
            known_ids = {a.id for a in assets}
            stacked_sync_updates: list[tuple[str, str, str | None, int]] = []
            if limit is None:
                for grp in duplicates:
                    for dup_asset in grp.assets:
                        if dup_asset.id not in known_ids and dup_asset.type == "IMAGE":
                            assets.append(dup_asset)
                            known_ids.add(dup_asset.id)
                stale_candidates = set(
                    await db.get_missing_active_asset_ids(
                        known_ids, include_archived=include_archived
                    )
                )
                # Immich hides non-primary stacked children when withStacked=false; verify via /stacks
                # so active stacked children are not falsely marked remote_inactive on incremental scans.
                if stale_candidates and not with_stacked:
                    try:
                        remote_stacks = await client.search_stacks()
                    except ImmichApiError as exc:
                        if exc.status_code not in (404, 405, 501):
                            raise
                        remote_stacks = []
                    for stk in remote_stacks:
                        sid = str(stk.get("id") or "").strip()
                        raw_pid = stk.get("primaryAssetId")
                        pid = str(raw_pid).strip() or None if raw_pid else None
                        stk_assets = stk.get("assets") or []
                        stk_count = len(stk_assets) if isinstance(stk_assets, list) else None
                        for raw_item in stk_assets if isinstance(stk_assets, list) else []:
                            accepted = client.accept_triage_asset(
                                raw_item, include_archived=include_archived
                            )
                            if accepted is not None and accepted.id in stale_candidates:
                                known_ids.add(accepted.id)
                                effective_sid = sid or accepted.stack_id or ""
                                effective_pid = pid or accepted.stack_primary_id
                                if effective_sid:
                                    stacked_sync_updates.append(
                                        (accepted.id, effective_sid, effective_pid, stk_count or 1)
                                    )
                await db.sync_missing_assets_visibility(known_ids, include_archived=include_archived)

            checkpoints = {} if rescan else await db.get_cached_checkpoints()
            await db.upsert_assets(assets)
            if stacked_sync_updates:
                sync_ts = utc_now_iso()
                for aid, sid, pid, cnt in stacked_sync_updates:
                    await db.update_assets_stack(
                        [aid], sid, pid, cnt, last_scanned_at=sync_ts, commit=False
                    )
                await db.conn.commit()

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

            asset_lookup = {str(r["id"]): r for r in scored_rows}
            groups: list[BurstGroupRecord] = cluster_and_rank_bursts(
                scored_rows,
                duplicates,
                window_seconds=settings.burst_window_seconds,
                clip_threshold=settings.burst_clip_threshold,
            )
            groups, tier2_tiebreakers_run, tier2_swaps = await _run_tier2_focus_tiebreakers(
                groups,
                asset_lookup,
                client,
                settings,
                emit=_emit,
            )
            groups = await db.replace_burst_groups(groups)
            active_groups = [g for g in groups if not g.dismissed]

            effective_best_eyes = (
                settings.best_eyes_composite
                if best_eyes_composite is None
                else bool(best_eyes_composite)
            )
            composites_created = 0
            composite_results: list[dict[str, Any]] = []
            if effective_best_eyes and active_groups:
                composites_created, composite_results = await _run_opt_in_best_eyes_composites(
                    active_groups,
                    asset_lookup,
                    db,
                    client,
                    settings,
                    dry_run=dry_run,
                    emit=_emit,
                )

            loser_ids = [
                m.asset_id for g in active_groups for m in g.members if not m.is_winner
            ]
            junk_rows = [r for r in scored_rows if r.get("junk_category")]
            junk_by_cat: dict[str, int] = {}
            for r in junk_rows:
                cat = str(r["junk_category"])
                junk_by_cat[cat] = junk_by_cat.get(cat, 0) + 1

            staged_album_id: str | None = None
            staged_count = 0
            archived_count = 0
            stacks_created = 0
            stacks_skipped = 0
            stack_skip_reasons: dict[str, int] = {}
            stack_results: list[dict[str, Any]] = []
            live_photo_warnings: list[str] = []

            live_photo_assets = sum(
                1 for r in scored_rows if r.get("live_photo_video_id")
            )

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
                _, lp_warns = _collect_live_photo_warnings(asset_lookup, loser_ids)
                live_photo_warnings.extend(lp_warns)
                if not dry_run:
                    await client.archive_assets(loser_ids)
                    await db.record_actions(loser_ids, "archive", dry_run=False)
                else:
                    await db.record_actions(loser_ids, "archive", dry_run=True)

            if stack_bursts and active_groups:
                local_by_stack: dict[str, list[dict[str, Any]]] = {}
                for row in scored_rows:
                    sid = row.get("stack_id")
                    if sid:
                        local_by_stack.setdefault(str(sid), []).append(row)

                stack_batch_ts = utc_now_iso()
                touched_lp_ids: list[str] = []
                for g in active_groups:
                    ordered_ids = [
                        g.winner_asset_id,
                        *(m.asset_id for m in g.members if m.asset_id != g.winner_asset_id),
                    ]
                    plan = await _prepare_stack_plan(
                        ordered_ids,
                        db=db,
                        client=client,
                        on_existing_stack=on_existing_stack,
                        local_assets_by_id=asset_lookup,
                        local_assets_by_stack=local_by_stack,
                    )
                    if plan.warnings:
                        live_photo_warnings.extend(plan.warnings)
                    if plan.action == "skip":
                        stacks_skipped += 1
                        stack_skip_reasons[plan.reason] = stack_skip_reasons.get(plan.reason, 0) + 1
                        stack_results.append(
                            {
                                "group_id": g.group_id,
                                "status": "skipped",
                                "stack_id": None,
                                "primary_asset_id": ordered_ids[0],
                                "asset_ids": ordered_ids,
                                "reason": plan.reason,
                            }
                        )
                        continue

                    touched_lp_ids.extend(plan.stack_asset_ids)
                    created_sid, primary_id, effective_ids = await _apply_stack_plan(
                        db,
                        client,
                        plan,
                        dry_run=dry_run,
                        executed_at=stack_batch_ts,
                        extra_details={
                            "group_id": g.group_id,
                            "run_id": run_id,
                            "on_existing_stack": on_existing_stack,
                        },
                    )
                    if not dry_run:
                        for aid in effective_ids:
                            if aid in asset_lookup:
                                asset_lookup[aid]["stack_id"] = created_sid
                                asset_lookup[aid]["stack_primary_id"] = primary_id
                                asset_lookup[aid]["stack_asset_count"] = len(effective_ids)
                                if created_sid:
                                    local_by_stack.setdefault(created_sid, []).append(
                                        asset_lookup[aid]
                                    )
                    stacks_created += 1
                    stack_results.append(
                        {
                            "group_id": g.group_id,
                            "status": "would_create" if dry_run else "created",
                            "stack_id": created_sid,
                            "primary_asset_id": primary_id,
                            "asset_ids": effective_ids,
                            "reason": plan.reason,
                        }
                    )

                if touched_lp_ids:
                    _, lp_warns = _collect_live_photo_warnings(
                        asset_lookup, list(dict.fromkeys(touched_lp_ids))
                    )
                    live_photo_warnings.extend(lp_warns)

            finished_at = utc_now_iso()
            await db.record_scan_run(
                run_id=run_id,
                started_at=started_at,
                finished_at=finished_at,
                total_images=len(assets),
                newly_scored=newly_scored,
                cached_skipped=cached_skipped,
                burst_groups_count=len(active_groups),
                junk_flagged_count=len(junk_rows),
                status="completed",
                error_message="; ".join(errors[:5]) if errors else None,
            )

            burst_summaries = [
                {
                    "group_id": g.group_id,
                    "source": g.source,
                    "winner_asset_id": g.winner_asset_id,
                    "tiebreaker": g.tiebreaker,
                    "composite": g.composite,
                    "members": [
                        {
                            "asset_id": m.asset_id,
                            "rank": m.rank,
                            "composite_score": m.composite_score,
                            "is_winner": m.is_winner,
                            "reasons": m.reasons,
                            "file_name": asset_lookup.get(m.asset_id, {}).get("original_file_name"),
                            "live_photo_video_id": asset_lookup.get(m.asset_id, {}).get("live_photo_video_id"),
                            "stack_id": asset_lookup.get(m.asset_id, {}).get("stack_id"),
                            "stack_primary_id": asset_lookup.get(m.asset_id, {}).get("stack_primary_id"),
                        }
                        for m in g.members
                    ],
                }
                for g in active_groups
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
                burst_groups=len(active_groups),
                burst_losers=len(loser_ids),
                junk_flagged=len(junk_rows),
                junk_by_category=junk_by_cat,
                dry_run=dry_run,
                staged_album_id=staged_album_id,
                staged_count=staged_count,
                archived_count=archived_count,
                stacks_created=stacks_created,
                stacks_skipped=stacks_skipped,
                stack_skip_reasons=stack_skip_reasons,
                stack_results=stack_results,
                live_photo_assets=live_photo_assets,
                live_photo_warnings=list(dict.fromkeys(live_photo_warnings)),
                errors=errors,
                burst_summaries=burst_summaries,
                junk_summaries=junk_summaries,
                tier2_tiebreakers_run=tier2_tiebreakers_run,
                tier2_swaps=tier2_swaps,
                composites_created=composites_created,
                composite_results=composite_results,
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
    on_existing_stack: str = "merge",
) -> dict[str, Any]:
    """Apply a user triage decision (keep, quarantine, archive, restore, trash, stack) safely."""
    clean_ids = list(dict.fromkeys(str(aid).strip() for aid in asset_ids if str(aid).strip()))
    if not clean_ids:
        raise ValueError("No asset IDs provided for action.")
    if action not in VALID_ACTIONS:
        raise ValueError(f"Unsupported action {action!r}. Must be one of {sorted(VALID_ACTIONS)}.")
    if action == "trash" and not confirm_trash:
        raise ValueError("Moving assets to Immich Trash requires explicit confirm_trash=True.")

    await _guard_no_live_photo_video_ids(db, clean_ids)
    rows_by_id = await db.get_assets_by_ids(clean_ids)
    if client is not None:
        client.register_live_photo_video_ids(
            [str(row["live_photo_video_id"]) for row in rows_by_id.values() if row.get("live_photo_video_id")]
        )
    lp_count, warnings = _collect_live_photo_warnings(rows_by_id, clean_ids)

    if action == "stack":
        if len(clean_ids) < 2:
            raise ValueError("Stacking requires at least 2 distinct asset IDs.")
        plan = await _prepare_stack_plan(
            clean_ids,
            db=db,
            client=client,
            on_existing_stack=on_existing_stack,
            local_assets_by_id=rows_by_id,
        )
        warnings.extend(plan.warnings)
        if plan.action == "skip":
            if "orphan guard" in plan.reason:
                raise ValueError(f"Refusing to stack: {plan.reason}.")
            existing_sid = str((rows_by_id.get(clean_ids[0]) or {}).get("stack_id") or "") or None
            return {
                "action": "stack",
                "count": len(clean_ids),
                "asset_ids": clean_ids,
                "primary_asset_id": clean_ids[0],
                "stack_id": existing_sid,
                "album_id": None,
                "dry_run": dry_run,
                "skipped": True,
                "reason": plan.reason,
                "live_photo_companion_count": lp_count,
                "warnings": list(dict.fromkeys(warnings)),
            }

        extra: dict[str, Any] = {"asset_ids": clean_ids}
        if lp_count:
            extra["live_photo_companion_count"] = lp_count
        created_stack_id, primary_id, target_ids = await _apply_stack_plan(
            db,
            client,
            plan,
            dry_run=dry_run,
            extra_details=extra,
        )
        return {
            "action": "stack",
            "count": len(target_ids),
            "asset_ids": target_ids,
            "primary_asset_id": primary_id,
            "stack_id": created_stack_id,
            "album_id": None,
            "dry_run": dry_run,
            "live_photo_companion_count": lp_count,
            "warnings": list(dict.fromkeys(warnings)),
        }

    album_id: str | None = None
    if action in ("archive", "trash"):
        stacked_hits = sum(1 for aid in clean_ids if (rows_by_id.get(aid) or {}).get("stack_id"))
        if stacked_hits > 0:
            warnings.append(
                f"{stacked_hits} selected asset(s) belong to an existing Immich stack; "
                "sibling stack members are left untouched."
            )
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

    action_details: dict[str, Any] | None = None
    if action == "quarantine" or lp_count:
        action_details = {}
        if action == "quarantine":
            action_details["album_name"] = album_name
        if lp_count:
            action_details["live_photo_companion_count"] = lp_count
    await db.record_actions(
        clean_ids,
        action,
        album_id=album_id,
        dry_run=dry_run,
        details=action_details,
    )
    return {
        "action": action,
        "count": len(clean_ids),
        "asset_ids": clean_ids,
        "album_id": album_id,
        "dry_run": dry_run,
        "live_photo_companion_count": lp_count,
        "warnings": list(dict.fromkeys(warnings)),
    }


def _empty_undo_result(action: str, dry_run: bool) -> dict[str, Any]:
    return {
        "undone": False,
        "action": action,
        "count": 0,
        "batch_timestamp": None,
        "asset_ids": [],
        "restored_count": 0,
        "archive_asset_ids": [],
        "archive_batch_timestamp": None,
        "stacks_deleted": 0,
        "stack_ids": [],
        "stack_asset_ids": [],
        "stack_batch_timestamp": None,
        "dry_run": dry_run,
    }


async def undo_last_action(
    settings: TriageSettings,
    *,
    action: str = "auto",
    dry_run: bool = False,
    client_override: ImmichClient | None = None,
) -> dict[str, Any]:
    """Roll back the most recent live archive and/or stack batch cleanly."""
    if action not in VALID_UNDO_ACTIONS:
        raise ValueError(
            f"Unsupported undo action {action!r}. Must be one of {sorted(VALID_UNDO_ACTIONS)}."
        )
    if not settings.db_path.exists():
        return _empty_undo_result(action, dry_run)

    async with TriageDB(settings.db_path) as db:
        archive_batch = (
            await db.get_latest_undoable_batch()
            if action in ("archive", "all", "auto")
            else None
        )
        stack_batch = (
            await db.get_latest_undoable_stack_batch()
            if action in ("stack", "all", "auto")
            else None
        )

        if action == "auto" and archive_batch is not None and stack_batch is not None:
            if stack_batch[0] > archive_batch[0]:
                archive_batch = None
            elif archive_batch[0] > stack_batch[0]:
                stack_batch = None

        if archive_batch is None and stack_batch is None:
            return _empty_undo_result(action, dry_run)

        archive_ts: str | None = None
        archive_ids: list[str] = []
        stack_ts: str | None = None
        stack_ids: list[str] = []
        stack_asset_ids: list[str] = []

        owns_client = client_override is None and not dry_run
        client = client_override
        if owns_client:
            client = ImmichClient(settings.immich_url, settings.api_key)
        try:
            if archive_batch is not None:
                archive_ts, archive_ids = archive_batch
                await execute_triage_action(
                    db,
                    client,
                    asset_ids=archive_ids,
                    action="restore",
                    album_name=settings.review_album_name,
                    dry_run=dry_run,
                )
            if stack_batch is not None:
                stack_ts, stack_ids, stack_asset_ids = stack_batch
                if not dry_run:
                    if client is None:
                        raise ValueError(
                            "Cannot undo live stacks without Immich URL and API key configured."
                        )
                    await client.delete_stacks(stack_ids)
                await db.record_actions(
                    stack_asset_ids,
                    "unstack",
                    dry_run=dry_run,
                    details={"stack_ids": stack_ids, "undone_batch": stack_ts},
                )
        finally:
            if owns_client and client is not None:
                await client.close()

    effective_action = (
        "all"
        if (archive_batch is not None and stack_batch is not None)
        else ("stack" if stack_batch is not None else "archive")
    )
    combined_assets = list(dict.fromkeys([*archive_ids, *stack_asset_ids]))
    return {
        "undone": True,
        "action": effective_action,
        "count": len(combined_assets),
        "batch_timestamp": archive_ts or stack_ts,
        "asset_ids": combined_assets,
        "restored_count": len(archive_ids),
        "archive_asset_ids": archive_ids,
        "archive_batch_timestamp": archive_ts,
        "stacks_deleted": len(stack_ids),
        "stack_ids": stack_ids,
        "stack_asset_ids": stack_asset_ids,
        "stack_batch_timestamp": stack_ts,
        "dry_run": dry_run,
    }


async def undo_last_archive(
    settings: TriageSettings,
    *,
    dry_run: bool = False,
    action: str = "archive",
    client_override: ImmichClient | None = None,
) -> dict[str, Any]:
    """Restore the most recent live archive batch (or stack batch when action='stack'/'all')."""
    return await undo_last_action(
        settings,
        action=action,
        dry_run=dry_run,
        client_override=client_override,
    )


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
