"""Typer CLI for Immich Triage (`scan`, `serve`, `doctor`, `status`)."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import sys
import webbrowser
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

import typer

from immich_triage import __version__
from immich_triage.client import ImmichClient, ImmichError, normalize_api_base_url
from immich_triage.config import resolve_settings
from immich_triage.db import TriageDB

app = typer.Typer(
    name="immich-triage",
    help="Rank Immich burst duplicates and triage blurry, dark, and meme/screenshot photos locally.",
    no_args_is_help=True,
)


def _check_onnx_runtime(onnx_path: Path, *, download: bool) -> dict[str, Any]:
    from immich_triage.scorer import ensure_onnx_face_model

    try:
        import onnxruntime as ort

        providers = list(ort.get_available_providers())
        ort_ver = getattr(ort, "__version__", "unknown")
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"onnxruntime unavailable: {exc}", "providers": []}

    if download and not onnx_path.exists():
        ensure_onnx_face_model(onnx_path, allow_download=True)
    return {
        "ok": True,
        "version": ort_ver,
        "providers": providers,
        "cuda_ep": "CUDAExecutionProvider" in providers,
        "model_ready": onnx_path.exists(),
        "model_path": str(onnx_path),
    }


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"immich-triage {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", "-V", callback=_version_callback, is_eager=True),
    ] = False,
) -> None:
    """Immich Triage CLI."""
    _ = version


@app.command()
def doctor(
    url: Annotated[str | None, typer.Option("--url", help="Immich server URL.")] = None,
    api_key: Annotated[str | None, typer.Option("--api-key", help="Immich API key.")] = None,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Local cache and SQLite directory.")
    ] = None,
    download_face_model: Annotated[
        bool,
        typer.Option(
            "--download-face-model/--no-download-face-model",
            help="Download MediaPipe face_landmarker.task if absent.",
        ),
    ] = False,
    download_onnx_model: Annotated[
        bool,
        typer.Option(
            "--download-onnx-model/--no-download-onnx-model",
            help="Download YuNet ONNX fallback face model if absent.",
        ),
    ] = False,
    face_backend: Annotated[
        str | None, typer.Option("--face-backend", help="auto, mediapipe, onnx, or haar.")
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Verify local GPU, vision dependencies, SQLite storage, and Immich API connectivity."""
    import torch

    from immich_triage.scorer import ensure_face_landmarker_model

    settings = resolve_settings(
        immich_url=url, api_key=api_key, data_dir=data_dir, face_backend=face_backend
    )
    report: dict[str, Any] = {
        "version": __version__,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "data_dir": str(settings.data_dir),
        "face_backend": settings.face_backend,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "checks": {},
        "ok": True,
    }

    # Check data_dir writability + SQLite init
    try:
        asyncio.run(_init_db_check(settings.db_path))
        report["checks"]["sqlite"] = {"ok": True, "path": str(settings.db_path)}
    except Exception as exc:  # noqa: BLE001
        report["checks"]["sqlite"] = {"ok": False, "error": str(exc)}
        report["ok"] = False

    # Check face_landmarker.task
    face_path = settings.resolved_face_model_path
    if download_face_model and not face_path.exists():
        ensure_face_landmarker_model(face_path, allow_download=True)
    report["checks"]["mediapipe_face_landmarker"] = {
        "ok": face_path.exists(),
        "path": str(face_path),
        "note": (
            "Ready"
            if face_path.exists()
            else "Will auto-download on first scan (ONNX YuNet / OpenCV Haar fallback available)"
        ),
    }

    # Check ONNX Runtime + YuNet fallback model
    report["checks"]["onnx_fallback"] = _check_onnx_runtime(
        settings.resolved_onnx_face_model_path, download=download_onnx_model
    )

    # Check Immich connectivity if configured
    if settings.immich_url and settings.api_key:
        immich_info = asyncio.run(_check_immich(settings.immich_url, settings.api_key))
        report["checks"]["immich"] = immich_info
        if not immich_info.get("ok"):
            report["ok"] = False
    else:
        report["checks"]["immich"] = {
            "ok": False,
            "skipped": True,
            "error": "IMMICH_URL or IMMICH_API_KEY not set (pass --url and --api-key).",
        }
        report["ok"] = False

    if json_out:
        typer.echo(json.dumps(report, indent=2))
    else:
        typer.echo(f"immich-triage {__version__} | Python {report['python']}")
        gpu_label = report["gpu_name"] or "CPU fallback (CUDA not available)"
        typer.echo(f"GPU:        {gpu_label}")
        sql_chk = report["checks"]["sqlite"]
        typer.echo(f"SQLite DB:  {'OK' if sql_chk['ok'] else 'FAIL'} ({sql_chk.get('path') or sql_chk.get('error')})")
        mp_chk = report["checks"]["mediapipe_face_landmarker"]
        typer.echo(f"Face Model: {'OK' if mp_chk['ok'] else 'PENDING'} ({mp_chk['note']})")
        ort_chk = report["checks"]["onnx_fallback"]
        if ort_chk.get("ok"):
            ep_label = "CUDA+CPU" if ort_chk.get("cuda_ep") else "CPU"
            model_state = "ready" if ort_chk.get("model_ready") else "on-demand"
            typer.echo(f"ONNX Fallb: OK (ort {ort_chk['version']}, {ep_label}, model {model_state})")
        else:
            typer.echo(f"ONNX Fallb: UNAVAILABLE ({ort_chk.get('error')})")
        im_chk = report["checks"]["immich"]
        if im_chk.get("ok"):
            schema_label = im_chk.get("search_schema") or "unknown"
            typer.echo(
                f"Immich API: OK | version={im_chk.get('server_version')} | "
                f"schema={schema_label} | user={im_chk.get('user_email')} | "
                f"duplicate_groups={im_chk.get('duplicate_groups')}"
            )
            features = im_chk.get("features") or {}
            if features:
                feat_str = ", ".join(
                    f"{k}={'on' if v else 'off'}" for k, v in features.items()
                )
                typer.echo(f"Features:   {feat_str}")
            elif not im_chk.get("features_available"):
                typer.echo("Features:   unavailable (GET /server/features returned 404)")
        else:
            typer.echo(f"Immich API: FAIL | {im_chk.get('error')}")

    if not report["ok"]:
        raise typer.Exit(code=1)


async def _init_db_check(db_path: Path) -> None:
    async with TriageDB(db_path):
        pass


_DOCTOR_FEATURE_KEYS = (
    "duplicateDetection",
    "facialRecognition",
    "search",
    "smartSearch",
    "sidecar",
    "trash",
    "ocr",
)


async def _check_immich(url: str, api_key: str) -> dict[str, Any]:
    try:
        async with ImmichClient(url, api_key, timeout=15.0, max_retries=1) as client:
            ping = await client.ping()
            ver = await client.get_server_version()
            user = await client.get_my_user()
            dups = await client.get_duplicates()
            features_raw = await client.get_server_features()
            search_schema = await client.probe_search_schema()
            ver_str = (
                f"{ver.get('major')}.{ver.get('minor')}.{ver.get('patch')}"
                if "major" in ver
                else str(ver.get("version") or "unknown")
            )
            relevant_features = {
                key: bool(features_raw[key])
                for key in _DOCTOR_FEATURE_KEYS
                if key in features_raw
            }
            return {
                "ok": True,
                "ping": ping.get("res"),
                "server_version": ver_str,
                "search_schema": search_schema,
                "features_available": bool(features_raw),
                "features": relevant_features,
                "user_email": user.get("email"),
                "duplicate_groups": len(dups),
            }
    except ImmichError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"Unexpected connectivity error: {exc}"}


@app.command()
def scan(
    url: Annotated[str | None, typer.Option("--url", help="Immich server URL.")] = None,
    api_key: Annotated[str | None, typer.Option("--api-key", help="Immich API key.")] = None,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Local cache and SQLite directory.")
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Score and cluster locally without mutating Immich."),
    ] = False,
    limit: Annotated[
        int | None, typer.Option("--limit", min=1, help="Limit number of images fetched.")
    ] = None,
    rescan: Annotated[
        bool, typer.Option("--rescan", help="Re-download and re-score all images ignoring cache.")
    ] = False,
    stage_album: Annotated[
        bool,
        typer.Option("--stage-album", help="Add burst losers and junk into the review album."),
    ] = False,
    archive_losers: Annotated[
        bool,
        typer.Option("--archive-losers", help="Move burst losers to Immich Archive (visibility=archive)."),
    ] = False,
    stack_bursts: Annotated[
        bool,
        typer.Option(
            "--stack-bursts",
            help="Group each burst into a native Immich Stack with KEEP #1 as primaryAssetId.",
        ),
    ] = False,
    on_existing_stack: Annotated[
        str,
        typer.Option(
            "--on-existing-stack",
            help="Policy when burst members already belong to a stack: skip or merge.",
        ),
    ] = "skip",
    include_archived: Annotated[
        bool, typer.Option("--include-archived", help="Include already-archived photos in scan.")
    ] = False,
    with_stacked: Annotated[
        bool,
        typer.Option(
            "--with-stacked",
            help="Request non-primary stacked child assets from Immich metadata search too.",
        ),
    ] = False,
    album_name: Annotated[
        str | None, typer.Option("--album-name", help="Target review album name.")
    ] = None,
    burst_window: Annotated[
        float | None, typer.Option("--burst-window", min=0.5, help="Burst window in seconds.")
    ] = None,
    burst_clip_threshold: Annotated[
        float | None,
        typer.Option("--burst-clip-threshold", min=0.0, max=1.0),
    ] = None,
    meme_threshold: Annotated[
        float | None, typer.Option("--meme-threshold", min=0.0, max=1.0)
    ] = None,
    junk_threshold: Annotated[
        float | None, typer.Option("--junk-threshold", min=0.0, max=1.0)
    ] = None,
    blur_threshold: Annotated[
        float | None, typer.Option("--blur-threshold", min=0.0, max=2.0)
    ] = None,
    batch_size: Annotated[int | None, typer.Option("--batch-size", min=1, max=256)] = None,
    concurrency: Annotated[int | None, typer.Option("--concurrency", min=1, max=64)] = None,
    face_backend: Annotated[
        str | None, typer.Option("--face-backend", help="auto, mediapipe, onnx, or haar.")
    ] = None,
    allow_camera: Annotated[
        list[str] | None,
        typer.Option("--allow-camera", help="Camera make/model pattern exempt from meme/screenshot/doc flags."),
    ] = None,
    ignore_album: Annotated[
        list[str] | None,
        typer.Option("--ignore-album", help="Immich album name whose assets are exempt from junk flagging."),
    ] = None,
    device: Annotated[str | None, typer.Option("--device", help="auto, cuda, or cpu.")] = None,
    offline: Annotated[
        bool | None,
        typer.Option("--offline/--no-offline", help="Skip HuggingFace and face model network downloads."),
    ] = None,
    tier2_score_gap: Annotated[
        float | None,
        typer.Option(
            "--tier2-score-gap",
            min=0.0,
            help="Invoke Tier-2 full-res ROI focus tiebreaker only when burst top-2 gap is strictly below this threshold (default 8.0).",
        ),
    ] = None,
    best_eyes_composite: Annotated[
        bool | None,
        typer.Option(
            "--best-eyes-composite/--no-best-eyes-composite",
            help="Opt-in local Poisson-blended best-eyes composite when a burst winner has a blink fixable from another burst frame (disabled by default).",
        ),
    ] = None,
    preserve_metadata: Annotated[
        bool | None,
        typer.Option(
            "--preserve-metadata/--no-preserve-metadata",
            help="Preserve favorite, albums, tags, description, rating, and GPS from culled burst losers onto KEEP #1 (enabled by default).",
        ),
    ] = None,
    prefer_raw: Annotated[
        bool,
        typer.Option(
            "--prefer-raw",
            help="Prefer RAW files (.DNG/.CR3/.ARW/.NEF/etc.) as KEEP #1 in mixed RAW+JPEG bursts.",
        ),
    ] = False,
    prefer_jpeg: Annotated[
        bool,
        typer.Option(
            "--prefer-jpeg",
            help="Prefer JPEG/HEIC files as KEEP #1 in mixed RAW+JPEG bursts.",
        ),
    ] = False,
    pair_raw_jpeg: Annotated[
        bool | None,
        typer.Option(
            "--pair-raw-jpeg/--no-pair-raw-jpeg",
            help="Pair standalone RAW+JPEG files sharing the same filename stem (e.g. DSC_0001.DNG + DSC_0001.jpg).",
        ),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON summary.")] = False,
) -> None:
    """Scan Immich photos, score blur/blinks/exposure/memes on GPU, and rank burst groups."""
    if prefer_raw and prefer_jpeg:
        msg = "Cannot combine --prefer-raw and --prefer-jpeg."
        if json_out:
            typer.echo(json.dumps({"error": msg}))
        else:
            typer.echo(f"Error: {msg}", err=True)
        raise typer.Exit(code=1)

    raw_jpeg_pref: str | None = "raw" if prefer_raw else ("jpeg" if prefer_jpeg else None)
    settings = resolve_settings(
        immich_url=url,
        api_key=api_key,
        data_dir=data_dir,
        batch_size=batch_size,
        concurrency=concurrency,
        burst_window_seconds=burst_window,
        burst_clip_threshold=burst_clip_threshold,
        junk_threshold=junk_threshold,
        meme_threshold=meme_threshold,
        blur_threshold=blur_threshold,
        review_album_name=album_name,
        face_backend=face_backend,
        allow_cameras=allow_camera,
        ignore_albums=ignore_album,
        device=device,
        offline=offline,
        tier2_score_gap_threshold=tier2_score_gap,
        best_eyes_composite=best_eyes_composite,
        preserve_metadata=preserve_metadata,
        raw_jpeg_preference=raw_jpeg_pref,
        pair_raw_jpeg=pair_raw_jpeg,
    )

    def _progress(msg: str) -> None:
        if not json_out:
            typer.echo(msg, err=True)

    try:
        from immich_triage.pipeline import run_scan

        report = asyncio.run(
            run_scan(
                settings,
                dry_run=dry_run,
                limit=limit,
                rescan=rescan,
                stage_album=stage_album,
                archive_losers=archive_losers,
                stack_bursts=stack_bursts,
                on_existing_stack=on_existing_stack.strip().lower(),
                include_archived=include_archived,
                with_stacked=with_stacked,
                best_eyes_composite=best_eyes_composite,
                preserve_metadata=preserve_metadata,
                raw_jpeg_preference=raw_jpeg_pref,
                pair_raw_jpeg=pair_raw_jpeg,
                progress_cb=_progress,
            )
        )
    except (ImmichError, RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
        if json_out:
            typer.echo(json.dumps({"error": str(exc)}))
        else:
            typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_out:
        typer.echo(json.dumps(asdict(report), indent=2))
        return

    mode = "DRY RUN" if report.dry_run else "LIVE"
    typer.echo(
        f"\nImmich Triage Scan Complete [{mode}] | images={report.total_images} "
        f"| newly_scored={report.newly_scored} | cached={report.cached_skipped}"
    )
    typer.echo(
        f"Bursts: {report.burst_groups} group(s), {report.burst_losers} loser(s) | "
        f"Junk flagged: {report.junk_flagged} {report.junk_by_category}"
    )
    if (
        report.tier2_tiebreakers_run > 0
        or report.tier2_unavailable > 0
        or report.tier2_eval_errors > 0
    ):
        parts = [
            f"{report.tier2_tiebreakers_run} evaluated",
            f"{report.tier2_swaps} winner swap(s)",
        ]
        if report.tier2_unavailable > 0:
            parts.append(f"{report.tier2_unavailable} failed (fullsize unavailable)")
        if report.tier2_eval_errors > 0:
            parts.append(f"{report.tier2_eval_errors} evaluation error(s)")
        typer.echo(f"Tier-2 ROI focus tiebreakers: {', '.join(parts)}.")
    if report.composites_created > 0:
        verb = "would be created" if report.dry_run else "created"
        typer.echo(f"Best-eyes composites: {report.composites_created} {verb}.")
    if stage_album:
        verb = "Would stage" if report.dry_run else "Staged"
        typer.echo(f"{verb} {report.staged_count} asset(s) into '{settings.review_album_name}'.")
    if archive_losers:
        verb = "Would archive" if report.dry_run else "Archived"
        typer.echo(f"{verb} {report.archived_count} burst loser(s).")
        merge_entries = (
            [p for p in report.metadata_merge_plans if p.get("has_changes")]
            if report.dry_run
            else [m for m in report.metadata_merges if m.get("applied")]
        )
        if merge_entries:
            favs = sum(1 for p in merge_entries if p.get("promoted_favorite"))
            albs = sum(len(p.get("album_ids") or []) for p in merge_entries)
            tags = sum(len(p.get("tag_ids") or []) for p in merge_entries)
            descs = sum(1 for p in merge_entries if p.get("copied_description") is not None)
            ratings = sum(1 for p in merge_entries if p.get("copied_rating") is not None)
            gps = sum(
                1
                for p in merge_entries
                if p.get("copied_latitude") is not None and p.get("copied_longitude") is not None
            )
            m_verb = "would update" if report.dry_run else "updated"
            extra = ""
            if ratings > 0:
                extra += f", ratings={ratings}"
            if gps > 0:
                extra += f", gps={gps}"
            typer.echo(
                f"Metadata merge: {m_verb} {len(merge_entries)} winner(s) "
                f"(favorites={favs}, albums={albs}, tags={tags}, descriptions={descs}{extra})."
            )
        for note in report.metadata_merge_warnings:
            typer.echo(f"Note: {note}")
    if stack_bursts:
        verb = "would be created" if report.dry_run else "created"
        if report.stacks_skipped > 0:
            if len(report.stack_skip_reasons) == 1:
                only_reason = next(iter(report.stack_skip_reasons))
                skip_detail = f"{report.stacks_skipped} skipped ({only_reason})"
            else:
                reason_summary = ", ".join(
                    f"{cnt} {rsn}" for rsn, cnt in report.stack_skip_reasons.items()
                )
                skip_detail = f"{report.stacks_skipped} skipped ({reason_summary})"
        else:
            skip_detail = "0 skipped"
        typer.echo(f"Stacks: {report.stacks_created} {verb} (winner promoted), {skip_detail}")
    for note in report.live_photo_warnings:
        typer.echo(f"Note: {note}")

    if report.burst_summaries:
        typer.echo("\nBurst Rankings:")
        for b in report.burst_summaries[:10]:
            typer.echo(f"  Group {b['group_id']} ({b['source']}, {len(b['members'])} frames):")
            for m in b["members"]:
                tag = "KEEP #1" if m["is_winner"] else f"#{m['rank']}     "
                fname = m.get("file_name") or m["asset_id"]
                badges = []
                if m.get("live_photo_video_id"):
                    badges.append("Live Photo")
                if m.get("stack_id"):
                    badges.append(
                        "Stack primary"
                        if m.get("stack_primary_id") == m["asset_id"]
                        else "Stacked"
                    )
                badge_str = f" [{' | '.join(badges)}]" if badges else ""
                reasons = ", ".join(m["reasons"])
                typer.echo(
                    f"    [{tag}] {fname}{badge_str} (score={m['composite_score']:.1f}) - {reasons}"
                )

    if report.junk_summaries:
        typer.echo("\nFlagged Junk / Low-Quality Photos:")
        for j in report.junk_summaries[:15]:
            fname = j.get("file_name") or j["asset_id"]
            reasons = ", ".join(j["reasons"])
            typer.echo(
                f"  [{str(j['category']).upper():<12}] {fname} "
                f"(score={float(j['junk_score']):.2f}) - {reasons}"
            )

    if report.errors:
        typer.echo(f"\nWarnings ({len(report.errors)}):", err=True)
        for err in report.errors[:10]:
            typer.echo(f"  - {err}", err=True)


@app.command()
def serve(
    url: Annotated[str | None, typer.Option("--url", help="Immich server URL.")] = None,
    api_key: Annotated[str | None, typer.Option("--api-key", help="Immich API key.")] = None,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Local cache and SQLite directory.")
    ] = None,
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", min=1, max=65535)] = 8765,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Simulate actions without mutating Immich.")
    ] = False,
    open_browser: Annotated[
        bool, typer.Option("--open/--no-open", help="Open the triage UI in your browser.")
    ] = False,
    face_backend: Annotated[
        str | None, typer.Option("--face-backend", help="auto, mediapipe, onnx, or haar.")
    ] = None,
    device: Annotated[str | None, typer.Option("--device", help="auto, cuda, or cpu.")] = None,
    offline: Annotated[
        bool | None,
        typer.Option("--offline/--no-offline", help="Skip HuggingFace and face model network downloads."),
    ] = None,
) -> None:
    """Start the local FastAPI Burst Ranker and Junk Quarantine web UI."""
    import uvicorn

    from immich_triage.server import create_app

    settings = resolve_settings(
        immich_url=url,
        api_key=api_key,
        data_dir=data_dir,
        face_backend=face_backend,
        device=device,
        offline=offline,
    )
    if settings.immich_url:
        try:
            normalize_api_base_url(settings.immich_url)
        except ImmichError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
    if settings.immich_url and not settings.api_key:
        typer.echo("Error: Immich API key is not configured. Pass --api-key or set IMMICH_API_KEY.", err=True)
        raise typer.Exit(code=1)
    fastapi_app = create_app(settings, dry_run=dry_run)
    target_url = f"http://{host}:{port}"
    typer.echo(f"Serving Immich Triage UI at {target_url} (data_dir={settings.data_dir})")
    if open_browser:
        webbrowser.open(target_url)

    run_kwargs: dict[str, Any] = {
        "host": host,
        "port": port,
        "log_level": "info",
    }
    if os.name == "nt":
        run_kwargs["loop"] = "asyncio:SelectorEventLoop"
    uvicorn.run(fastapi_app, **run_kwargs)


@app.command()
def status(
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Local cache and SQLite directory.")
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Print cached scan statistics from the local SQLite database."""
    settings = resolve_settings(data_dir=data_dir)
    if not settings.db_path.exists():
        msg = f"No triage database found at {settings.db_path}. Run `immich-triage scan` first."
        if json_out:
            typer.echo(json.dumps({"exists": False, "db_path": str(settings.db_path)}))
        else:
            typer.echo(msg)
        return

    async def _read() -> dict[str, Any]:
        async with TriageDB(settings.db_path) as db:
            return await db.get_stats()

    try:
        stats_data = asyncio.run(_read())
    except (OSError, sqlite3.Error) as exc:
        if json_out:
            typer.echo(json.dumps({"error": str(exc)}))
        else:
            typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if json_out:
        typer.echo(json.dumps(stats_data, indent=2))
        return

    typer.echo(f"Database: {settings.db_path}")
    typer.echo(
        f"Assets: {stats_data['total_assets']} cached, {stats_data['scored_assets']} scored"
    )
    typer.echo(
        f"Bursts: {stats_data['burst_groups']} group(s), {stats_data['burst_losers']} active loser(s) | "
        f"Stacked: {stats_data['stacked_assets']} | Live Photos: {stats_data['live_photo_assets']}"
    )
    typer.echo(
        f"Junk:   {stats_data['junk_total']} active flagged {stats_data['junk_by_category']}"
    )
    if stats_data["actions_by_type"]:
        typer.echo(f"Actions: {stats_data['actions_by_type']}")
    if settings.config_path.exists():
        typer.echo(
            f"Config:  {settings.config_path} "
            f"(meme={settings.meme_threshold:.2f}, junk={settings.junk_threshold:.2f}, blur={settings.blur_threshold:.2f})"
        )


@app.command()
def calibrate(
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Local cache and SQLite directory.")
    ] = None,
    save: Annotated[
        bool,
        typer.Option("--save", help="Save calibrated thresholds into data_dir/config.json."),
    ] = False,
    min_samples: Annotated[
        int,
        typer.Option("--min-samples", min=1, help="Minimum keep and archived samples required."),
    ] = 2,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Tune meme, junk, and blur thresholds from favorites/keeps vs archived/trashed photos."""
    from immich_triage.pipeline import calibrate_thresholds

    settings = resolve_settings(data_dir=data_dir)
    try:
        report = asyncio.run(calibrate_thresholds(settings, save=save, min_samples=min_samples))
    except (FileNotFoundError, OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        if json_out:
            typer.echo(json.dumps({"error": str(exc)}))
        else:
            typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_out:
        typer.echo(json.dumps(asdict(report), indent=2))
        if save and not report.sufficient_data:
            raise typer.Exit(code=1)
        return

    typer.echo(
        f"Calibration samples: {report.positive_keep_samples} keep/favorite, "
        f"{report.negative_junk_samples} archived/junk (from {report.total_scored} scored)"
    )
    if not report.sufficient_data:
        for note in report.notes:
            typer.echo(note)
        if save:
            raise typer.Exit(code=1)
        return

    typer.echo(
        f"Current:     meme={report.current_meme_threshold:.2f} | "
        f"junk={report.current_junk_threshold:.2f} | blur={report.current_blur_threshold:.2f}"
    )
    typer.echo(
        f"Recommended: meme={report.recommended_meme_threshold:.2f} | "
        f"junk={report.recommended_junk_threshold:.2f} | blur={report.recommended_blur_threshold:.2f}"
    )
    for note in report.notes:
        typer.echo(f"Note: {note}")
    if report.saved_config_path:
        typer.echo(f"Saved calibrated thresholds to {report.saved_config_path}")
    else:
        typer.echo(
            "Apply with: immich-triage scan "
            f"--meme-threshold {report.recommended_meme_threshold:.2f} "
            f"--junk-threshold {report.recommended_junk_threshold:.2f} "
            f"--blur-threshold {report.recommended_blur_threshold:.2f} "
            "(or pass --save)"
        )


@app.command()
def undo(
    url: Annotated[str | None, typer.Option("--url", help="Immich server URL.")] = None,
    api_key: Annotated[str | None, typer.Option("--api-key", help="Immich API key.")] = None,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Local cache and SQLite directory.")
    ] = None,
    action: Annotated[
        str,
        typer.Option(
            "--action",
            help="Batch kind to roll back: auto (latest), stack, archive, or all.",
        ),
    ] = "auto",
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Preview the batch that would be rolled back without mutating Immich.")
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Roll back the most recent live archive or stack batch in Immich."""
    from immich_triage.pipeline import undo_last_action

    settings = resolve_settings(immich_url=url, api_key=api_key, data_dir=data_dir)
    norm_action = action.strip().lower()
    try:
        result = asyncio.run(undo_last_action(settings, action=norm_action, dry_run=dry_run))
    except (ImmichError, RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
        if json_out:
            typer.echo(json.dumps({"error": str(exc)}))
        else:
            typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_out:
        typer.echo(json.dumps(result, indent=2))
        return

    if not result["undone"]:
        if norm_action == "archive":
            typer.echo("Nothing to undo: no live archived batch currently on timeline.")
        elif norm_action == "stack":
            typer.echo("Nothing to undo: no live stack batch currently active.")
        else:
            typer.echo("Nothing to undo: no live archive or stack batch currently active.")
        return

    if result["restored_count"] > 0:
        verb = "Would restore" if result["dry_run"] else "Restored"
        typer.echo(
            f"{verb} {result['restored_count']} asset(s) from archive batch "
            f"{result['archive_batch_timestamp']} to timeline."
        )
    if result["stacks_deleted"] > 0:
        verb = "Would delete" if result["dry_run"] else "Deleted"
        typer.echo(
            f"{verb} {result['stacks_deleted']} stack(s) ({len(result['stack_asset_ids'])} asset(s)) "
            f"from stack batch {result['stack_batch_timestamp']}."
        )
