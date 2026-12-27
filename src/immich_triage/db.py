"""Async SQLite persistence for incremental scan caches, scores, bursts, and triage decisions."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite
import numpy as np

from immich_triage.client import ImmichAsset, _as_float, _as_int


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(slots=True)
class AssetScoreRecord:
    """Computed computer-vision and metadata triage metrics for one IMAGE asset."""

    asset_id: str
    model_key: str
    sharpness_subject: float
    sharpness_global: float
    face_count: int
    eyes_open_score: float
    blink_detected: bool
    ear_min: float | None
    clip_quality_score: float
    luma_mean: float
    dark_clip_ratio: float
    bright_clip_ratio: float
    exposure_flag: str
    meme_score: float
    screenshot_score: float
    receipt_score: float
    document_score: float
    junk_score: float
    junk_category: str | None
    junk_reasons: list[str]
    composite_score: float
    clip_embedding: np.ndarray | None = None
    clip_probs: dict[str, float] | None = None
    scored_at: str = ""
    asset_updated_at: str = ""
    face_x: float | None = None
    face_y: float | None = None
    face_w: float | None = None
    face_h: float | None = None
    face_qa: list[dict[str, Any]] | None = None


@dataclass(slots=True)
class BurstMemberRecord:
    asset_id: str
    rank: int
    composite_score: float
    is_winner: bool
    is_user_override: bool
    reasons: list[str]


@dataclass(slots=True)
class BurstGroupRecord:
    group_id: str
    source: str
    winner_asset_id: str
    members: list[BurstMemberRecord]
    dismissed: bool = False
    tiebreaker: dict[str, Any] | None = None
    composite: dict[str, Any] | None = None


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS assets (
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

CREATE TABLE IF NOT EXISTS asset_scores (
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
    asset_updated_at TEXT NOT NULL DEFAULT '',
    face_x REAL,
    face_y REAL,
    face_w REAL,
    face_h REAL,
    face_qa_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS burst_groups (
    group_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    winner_asset_id TEXT NOT NULL,
    member_count INTEGER NOT NULL,
    dismissed INTEGER NOT NULL DEFAULT 0,
    tiebreaker_json TEXT,
    composite_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS burst_members (
    group_id TEXT NOT NULL REFERENCES burst_groups(group_id) ON DELETE CASCADE,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    rank INTEGER NOT NULL,
    composite_score REAL NOT NULL,
    is_winner INTEGER NOT NULL,
    is_user_override INTEGER NOT NULL DEFAULT 0,
    reasons_json TEXT NOT NULL,
    PRIMARY KEY (group_id, asset_id)
);

CREATE TABLE IF NOT EXISTS triage_actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id TEXT NOT NULL,
    action TEXT NOT NULL,
    album_id TEXT,
    dry_run INTEGER NOT NULL DEFAULT 0,
    executed_at TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS scan_runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    total_images INTEGER NOT NULL DEFAULT 0,
    newly_scored INTEGER NOT NULL DEFAULT 0,
    cached_skipped INTEGER NOT NULL DEFAULT 0,
    burst_groups_count INTEGER NOT NULL DEFAULT 0,
    junk_flagged_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    error_message TEXT
);

CREATE INDEX IF NOT EXISTS idx_assets_created ON assets(file_created_at);
CREATE INDEX IF NOT EXISTS idx_scores_junk ON asset_scores(junk_category, junk_score DESC);
CREATE INDEX IF NOT EXISTS idx_actions_asset ON triage_actions(asset_id, executed_at DESC);
"""


def encode_embedding(vec: np.ndarray | None) -> bytes | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float16).ravel()
    return arr.tobytes()


def decode_embedding(blob: bytes | None) -> np.ndarray | None:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float16).astype(np.float32)


_TRIAGE_DISPOSITION_ACTIONS_SQL = "('keep', 'quarantine', 'archive', 'restore', 'trash')"

_UNREVIEWED_JUNK_SQL = (
    "a.visibility = 'timeline' "
    "AND COALESCE((SELECT t.action FROM triage_actions t "
    f"WHERE t.asset_id = a.id AND t.action IN {_TRIAGE_DISPOSITION_ACTIONS_SQL} "
    "ORDER BY t.id DESC LIMIT 1), '') "
    "NOT IN ('keep', 'archive', 'trash')"
)

_ACTIVE_BURST_FILTER_SQL = (
    "g.dismissed = 0 AND ("
    "SELECT COUNT(*) FROM burst_members bm "
    "JOIN assets ba ON ba.id = bm.asset_id "
    "WHERE bm.group_id = g.group_id AND ba.visibility = 'timeline'"
    ") >= 2"
)


_LATEST_LIVE_ARCHIVE_CLAUSE = (
    "NOT EXISTS ("
    "SELECT 1 FROM triage_actions t2 "
    "WHERE t2.asset_id = t.asset_id "
    "AND t2.dry_run = 0 "
    "AND t2.action IN ('restore', 'archive', 'trash') "
    "AND t2.id > t.id"
    ")"
)


class TriageDB:
    """Async SQLite repository backing incremental scans and interactive triage."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def __aenter__(self) -> TriageDB:
        await self.open()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def open(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        try:
            self._conn.row_factory = aiosqlite.Row
            await self._conn.executescript(SCHEMA_SQL)
            await self._ensure_column("assets", "live_photo_video_id", "TEXT")
            await self._ensure_column("assets", "stack_id", "TEXT")
            await self._ensure_column("assets", "stack_primary_id", "TEXT")
            await self._ensure_column("assets", "stack_asset_count", "INTEGER")
            await self._conn.execute("CREATE INDEX IF NOT EXISTS idx_assets_stack ON assets(stack_id)")
            await self._ensure_column("asset_scores", "clip_probs_json", "TEXT NOT NULL DEFAULT '{}'")
            await self._ensure_column("asset_scores", "face_x", "REAL")
            await self._ensure_column("asset_scores", "face_y", "REAL")
            await self._ensure_column("asset_scores", "face_w", "REAL")
            await self._ensure_column("asset_scores", "face_h", "REAL")
            await self._ensure_column("asset_scores", "face_qa_json", "TEXT NOT NULL DEFAULT '[]'")
            await self._ensure_column("burst_groups", "dismissed", "INTEGER NOT NULL DEFAULT 0")
            await self._ensure_column("burst_groups", "tiebreaker_json", "TEXT")
            await self._ensure_column("burst_groups", "composite_json", "TEXT")
            await self._conn.commit()
        except Exception:
            await self.close()
            raise

    async def _ensure_column(self, table: str, column: str, definition: str) -> None:
        cur = await self.conn.execute(f"PRAGMA table_info({table})")
        cols = {str(r["name"]) for r in await cur.fetchall()}
        if column not in cols:
            await self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("TriageDB is not open.")
        return self._conn

    async def get_cached_checkpoints(self) -> dict[str, tuple[str, str]]:
        """Return {asset_id: (asset_updated_at, model_key)} for assets already scored."""
        cursor = await self.conn.execute(
            """
            SELECT asset_id, asset_updated_at, model_key
            FROM asset_scores
            """
        )
        rows = await cursor.fetchall()
        return {str(r["asset_id"]): (str(r["asset_updated_at"]), str(r["model_key"])) for r in rows}

    async def upsert_assets(self, assets: list[ImmichAsset]) -> None:
        if not assets:
            return
        now = utc_now_iso()
        rows = [
            (
                a.id,
                a.updated_at,
                a.file_created_at,
                a.original_file_name,
                a.original_path,
                a.width,
                a.height,
                a.exif_info.file_size_in_bytes,
                a.exif_info.make,
                a.exif_info.model,
                1 if a.is_favorite else 0,
                a.visibility,
                a.duplicate_id,
                a.checksum,
                a.live_photo_video_id,
                a.stack_id,
                a.stack_primary_id,
                a.stack_asset_count,
                json.dumps(a.raw),
                now,
            )
            for a in assets
        ]
        await self.conn.executemany(
            """
            INSERT INTO assets (
                id, updated_at, file_created_at, original_file_name, original_path,
                width, height, file_size_bytes, exif_make, exif_model,
                is_favorite, visibility, duplicate_id, checksum,
                live_photo_video_id, stack_id, stack_primary_id, stack_asset_count,
                raw_meta_json, last_scanned_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                updated_at = excluded.updated_at,
                file_created_at = excluded.file_created_at,
                original_file_name = excluded.original_file_name,
                original_path = excluded.original_path,
                width = excluded.width,
                height = excluded.height,
                file_size_bytes = excluded.file_size_bytes,
                exif_make = excluded.exif_make,
                exif_model = excluded.exif_model,
                is_favorite = excluded.is_favorite,
                visibility = excluded.visibility,
                duplicate_id = excluded.duplicate_id,
                checksum = excluded.checksum,
                live_photo_video_id = excluded.live_photo_video_id,
                stack_id = excluded.stack_id,
                stack_primary_id = excluded.stack_primary_id,
                stack_asset_count = excluded.stack_asset_count,
                raw_meta_json = excluded.raw_meta_json,
                last_scanned_at = excluded.last_scanned_at
            """,
            rows,
        )
        await self.conn.commit()

    async def upsert_scores(self, scores: list[AssetScoreRecord]) -> None:
        if not scores:
            return
        now = utc_now_iso()
        rows = [
            (
                s.asset_id,
                s.scored_at or now,
                s.model_key,
                float(s.sharpness_subject),
                float(s.sharpness_global),
                int(s.face_count),
                float(s.eyes_open_score),
                1 if s.blink_detected else 0,
                float(s.ear_min) if s.ear_min is not None else None,
                float(s.clip_quality_score),
                float(s.luma_mean),
                float(s.dark_clip_ratio),
                float(s.bright_clip_ratio),
                s.exposure_flag,
                float(s.meme_score),
                float(s.screenshot_score),
                float(s.receipt_score),
                float(s.document_score),
                float(s.junk_score),
                s.junk_category,
                json.dumps(s.junk_reasons),
                float(s.composite_score),
                encode_embedding(s.clip_embedding),
                json.dumps(s.clip_probs or {}),
                s.asset_updated_at,
                float(s.face_x) if s.face_x is not None else None,
                float(s.face_y) if s.face_y is not None else None,
                float(s.face_w) if s.face_w is not None else None,
                float(s.face_h) if s.face_h is not None else None,
                json.dumps(s.face_qa or []),
            )
            for s in scores
        ]
        await self.conn.executemany(
            """
            INSERT INTO asset_scores (
                asset_id, scored_at, model_key, sharpness_subject, sharpness_global,
                face_count, eyes_open_score, blink_detected, ear_min, clip_quality_score,
                luma_mean, dark_clip_ratio, bright_clip_ratio, exposure_flag,
                meme_score, screenshot_score, receipt_score, document_score,
                junk_score, junk_category, junk_reasons_json, composite_score, clip_embedding,
                clip_probs_json, asset_updated_at, face_x, face_y, face_w, face_h, face_qa_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(asset_id) DO UPDATE SET
                scored_at = excluded.scored_at,
                model_key = excluded.model_key,
                sharpness_subject = excluded.sharpness_subject,
                sharpness_global = excluded.sharpness_global,
                face_count = excluded.face_count,
                eyes_open_score = excluded.eyes_open_score,
                blink_detected = excluded.blink_detected,
                ear_min = excluded.ear_min,
                clip_quality_score = excluded.clip_quality_score,
                luma_mean = excluded.luma_mean,
                dark_clip_ratio = excluded.dark_clip_ratio,
                bright_clip_ratio = excluded.bright_clip_ratio,
                exposure_flag = excluded.exposure_flag,
                meme_score = excluded.meme_score,
                screenshot_score = excluded.screenshot_score,
                receipt_score = excluded.receipt_score,
                document_score = excluded.document_score,
                junk_score = excluded.junk_score,
                junk_category = excluded.junk_category,
                junk_reasons_json = excluded.junk_reasons_json,
                composite_score = excluded.composite_score,
                clip_embedding = excluded.clip_embedding,
                clip_probs_json = excluded.clip_probs_json,
                asset_updated_at = excluded.asset_updated_at,
                face_x = excluded.face_x,
                face_y = excluded.face_y,
                face_w = excluded.face_w,
                face_h = excluded.face_h,
                face_qa_json = excluded.face_qa_json
            """,
            rows,
        )
        await self.conn.commit()

    async def load_scored_assets(
        self, *, include_archived: bool = False
    ) -> list[dict[str, Any]]:
        """Load joined asset metadata + scores for clustering and ranking."""
        where = (
            "WHERE a.visibility IN ('timeline', 'archive')"
            if include_archived
            else "WHERE a.visibility = 'timeline'"
        )
        cursor = await self.conn.execute(
            f"""
            SELECT a.*, s.scored_at, s.model_key, s.sharpness_subject, s.sharpness_global,
                   s.face_count, s.eyes_open_score, s.blink_detected, s.ear_min,
                   s.clip_quality_score, s.luma_mean, s.dark_clip_ratio, s.bright_clip_ratio,
                   s.exposure_flag, s.meme_score, s.screenshot_score, s.receipt_score,
                   s.document_score, s.junk_score, s.junk_category, s.junk_reasons_json,
                   s.composite_score, s.clip_embedding, s.clip_probs_json,
                   s.face_x, s.face_y, s.face_w, s.face_h, s.face_qa_json
            FROM assets a
            JOIN asset_scores s ON s.asset_id = a.id
            {where}
            ORDER BY a.file_created_at ASC, a.id ASC
            """
        )
        rows = await cursor.fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["junk_reasons"] = json.loads(item.pop("junk_reasons_json") or "[]")
            item["clip_probs"] = json.loads(item.pop("clip_probs_json") or "{}")
            try:
                raw_face_qa = json.loads(item.pop("face_qa_json", None) or "[]")
                item["face_qa"] = raw_face_qa if isinstance(raw_face_qa, list) else []
            except ValueError:
                item["face_qa"] = []
            item["clip_embedding"] = decode_embedding(item.get("clip_embedding"))
            item["is_favorite"] = bool(item["is_favorite"])
            item["blink_detected"] = bool(item["blink_detected"])
            results.append(item)
        return results

    async def update_reclassified_scores(
        self,
        updates: list[tuple[float, float, float, float, float, str | None, str, float, str]],
    ) -> None:
        if not updates:
            return
        await self.conn.executemany(
            """
            UPDATE asset_scores
            SET meme_score = ?,
                screenshot_score = ?,
                receipt_score = ?,
                document_score = ?,
                junk_score = ?,
                junk_category = ?,
                junk_reasons_json = ?,
                composite_score = ?
            WHERE asset_id = ?
            """,
            updates,
        )
        await self.conn.commit()

    async def get_missing_active_asset_ids(
        self, seen_ids: set[str], *, include_archived: bool
    ) -> list[str]:
        """Return active cached asset IDs not seen in the current metadata/duplicate scan."""
        target_vis = ("timeline", "archive") if include_archived else ("timeline",)
        placeholders = ",".join("?" for _ in target_vis)
        cur = await self.conn.execute(
            f"SELECT id FROM assets WHERE visibility IN ({placeholders})",
            target_vis,
        )
        return [str(r["id"]) for r in await cur.fetchall() if str(r["id"]) not in seen_ids]

    async def sync_missing_assets_visibility(
        self, seen_ids: set[str], *, include_archived: bool
    ) -> int:
        """Mark assets missing from a full Immich scan so stale bursts/junk do not linger."""
        stale_ids = await self.get_missing_active_asset_ids(
            seen_ids, include_archived=include_archived
        )
        if not stale_ids:
            return 0
        new_vis = "trashed" if include_archived else "remote_inactive"
        await self.update_asset_visibility(stale_ids, new_vis, commit=True)
        return len(stale_ids)

    async def replace_burst_groups(
        self, groups: list[BurstGroupRecord]
    ) -> list[BurstGroupRecord]:
        now = utc_now_iso()
        # Preserve explicit user winner overrides and dismissed groups when members are unchanged.
        override_cursor = await self.conn.execute(
            "SELECT group_id, asset_id FROM burst_members WHERE is_user_override = 1 AND is_winner = 1"
        )
        overrides = {str(r["group_id"]): str(r["asset_id"]) for r in await override_cursor.fetchall()}

        dismissed_cur = await self.conn.execute(
            """
            SELECT g.group_id, m.asset_id
            FROM burst_groups g
            JOIN burst_members m ON m.group_id = g.group_id
            WHERE g.dismissed = 1
            """
        )
        dismissed_members: dict[str, set[str]] = {}
        for r in await dismissed_cur.fetchall():
            dismissed_members.setdefault(str(r["group_id"]), set()).add(str(r["asset_id"]))

        await self.conn.execute("DELETE FROM burst_members")
        await self.conn.execute("DELETE FROM burst_groups")

        reconciled: list[BurstGroupRecord] = []
        group_rows: list[tuple[Any, ...]] = []
        member_rows: list[tuple[Any, ...]] = []
        for g in groups:
            member_ids = {m.asset_id for m in g.members}
            winner_id = g.winner_asset_id
            override_used = False
            if g.group_id in overrides and overrides[g.group_id] in member_ids:
                winner_id = overrides[g.group_id]
                override_used = True

            is_dismissed = 1 if dismissed_members.get(g.group_id) == member_ids else 0
            reconciled_members: list[BurstMemberRecord] = []
            tiebreaker_json = json.dumps(g.tiebreaker) if g.tiebreaker is not None else None
            composite_json = json.dumps(g.composite) if g.composite is not None else None
            group_rows.append(
                (
                    g.group_id,
                    g.source,
                    winner_id,
                    len(g.members),
                    is_dismissed,
                    tiebreaker_json,
                    composite_json,
                    now,
                )
            )
            for m in g.members:
                is_win = m.asset_id == winner_id
                is_ovr = bool(is_win and (override_used or m.is_user_override))
                reconciled_members.append(
                    BurstMemberRecord(
                        asset_id=m.asset_id,
                        rank=m.rank,
                        composite_score=m.composite_score,
                        is_winner=is_win,
                        is_user_override=is_ovr,
                        reasons=m.reasons,
                    )
                )
                member_rows.append(
                    (
                        g.group_id,
                        m.asset_id,
                        m.rank,
                        float(m.composite_score),
                        1 if is_win else 0,
                        1 if is_ovr else 0,
                        json.dumps(m.reasons),
                    )
                )
            reconciled.append(
                BurstGroupRecord(
                    group_id=g.group_id,
                    source=g.source,
                    winner_asset_id=winner_id,
                    members=reconciled_members,
                    dismissed=bool(is_dismissed),
                    tiebreaker=g.tiebreaker,
                    composite=g.composite,
                )
            )

        if group_rows:
            await self.conn.executemany(
                """
                INSERT INTO burst_groups (
                    group_id, source, winner_asset_id, member_count, dismissed,
                    tiebreaker_json, composite_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                group_rows,
            )
            await self.conn.executemany(
                """
                INSERT INTO burst_members (
                    group_id, asset_id, rank, composite_score, is_winner, is_user_override, reasons_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                member_rows,
            )
        await self.conn.commit()
        return reconciled

    async def dismiss_burst_group(self, group_id: str) -> list[str] | None:
        """Mark a burst group as Keep All / dismissed so it leaves active burst triage."""
        cur = await self.conn.execute(
            "SELECT asset_id FROM burst_members WHERE group_id = ?",
            (group_id,),
        )
        member_ids = [str(r["asset_id"]) for r in await cur.fetchall()]
        if not member_ids:
            return None
        await self.conn.execute(
            "UPDATE burst_groups SET dismissed = 1 WHERE group_id = ?",
            (group_id,),
        )
        await self.record_actions(member_ids, "keep", details={"dismissed_group": group_id})
        return member_ids

    async def update_burst_composite(
        self, group_id: str, composite: dict[str, Any] | None
    ) -> None:
        """Persist opt-in best-eyes composite metadata on an existing burst group row."""
        await self.conn.execute(
            "UPDATE burst_groups SET composite_json = ? WHERE group_id = ?",
            (json.dumps(composite) if composite is not None else None, group_id),
        )
        await self.conn.commit()

    async def set_burst_winner(self, group_id: str, asset_id: str) -> bool:
        cursor = await self.conn.execute(
            "SELECT 1 FROM burst_members WHERE group_id = ? AND asset_id = ?",
            (group_id, asset_id),
        )
        if await cursor.fetchone() is None:
            return False
        await self.conn.execute(
            "UPDATE burst_groups SET winner_asset_id = ? WHERE group_id = ?",
            (asset_id, group_id),
        )
        await self.conn.execute(
            """
            UPDATE burst_members
            SET is_winner = CASE WHEN asset_id = ? THEN 1 ELSE 0 END,
                is_user_override = CASE WHEN asset_id = ? THEN 1 ELSE 0 END
            WHERE group_id = ?
            """,
            (asset_id, asset_id, group_id),
        )
        await self.conn.commit()
        return True

    async def list_burst_groups(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        include_archived_losers: bool = False,
    ) -> dict[str, Any]:
        where_sql = "g.dismissed = 0" if include_archived_losers else _ACTIVE_BURST_FILTER_SQL
        total_cur = await self.conn.execute(
            f"SELECT COUNT(*) AS cnt FROM burst_groups g WHERE {where_sql}"
        )
        total = int((await total_cur.fetchone())["cnt"])

        grp_cur = await self.conn.execute(
            f"""
            SELECT g.group_id, g.source, g.winner_asset_id, g.member_count,
                   g.tiebreaker_json, g.composite_json, g.created_at
            FROM burst_groups g
            WHERE {where_sql}
            ORDER BY g.created_at DESC, g.group_id ASC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        )
        group_rows: list[dict[str, Any]] = []
        for raw_g in await grp_cur.fetchall():
            g_dict = dict(raw_g)
            for col, out_key in (("tiebreaker_json", "tiebreaker"), ("composite_json", "composite")):
                raw_json = g_dict.pop(col, None)
                if raw_json:
                    try:
                        parsed = json.loads(raw_json)
                        g_dict[out_key] = parsed if isinstance(parsed, dict) else None
                    except ValueError:
                        g_dict[out_key] = None
                else:
                    g_dict[out_key] = None
            group_rows.append(g_dict)
        if not group_rows:
            return {"total": total, "items": []}

        group_ids = [g["group_id"] for g in group_rows]
        placeholders = ",".join("?" for _ in group_ids)
        mem_cur = await self.conn.execute(
            f"""
            SELECT m.group_id, m.asset_id, m.rank, m.composite_score, m.is_winner,
                   m.is_user_override, m.reasons_json,
                   a.original_file_name, a.original_path, a.file_created_at,
                   a.width, a.height, a.file_size_bytes, a.exif_make, a.exif_model,
                   a.is_favorite, a.visibility,
                   a.live_photo_video_id, a.stack_id, a.stack_primary_id, a.stack_asset_count,
                   a.raw_meta_json,
                   s.sharpness_subject, s.sharpness_global, s.face_count,
                   s.eyes_open_score, s.blink_detected, s.ear_min,
                   s.face_x, s.face_y, s.face_w, s.face_h,
                   s.clip_quality_score, s.luma_mean, s.exposure_flag,
                   s.junk_score, s.junk_category
            FROM burst_members m
            JOIN assets a ON a.id = m.asset_id
            JOIN asset_scores s ON s.asset_id = m.asset_id
            WHERE m.group_id IN ({placeholders})
            ORDER BY m.group_id ASC, m.rank ASC
            """,
            group_ids,
        )
        by_group: dict[str, list[dict[str, Any]]] = {gid: [] for gid in group_ids}
        for row in await mem_cur.fetchall():
            item = dict(row)
            if not include_archived_losers and item["visibility"] != "timeline" and not item["is_winner"]:
                continue
            item["reasons"] = json.loads(item.pop("reasons_json") or "[]")
            item["is_winner"] = bool(item["is_winner"])
            item["is_user_override"] = bool(item["is_user_override"])
            item["is_favorite"] = bool(item["is_favorite"])
            item["blink_detected"] = bool(item["blink_detected"])
            fx = item.pop("face_x", None)
            fy = item.pop("face_y", None)
            fw = item.pop("face_w", None)
            fh = item.pop("face_h", None)
            face_bbox: dict[str, float] | None = None
            if fx is not None and fy is not None and fw is not None and fh is not None:
                nfx, nfy, nfw, nfh = float(fx), float(fy), float(fw), float(fh)
                if (
                    all(math.isfinite(v) for v in (nfx, nfy, nfw, nfh))
                    and 0.0 <= nfx <= 1.0
                    and 0.0 <= nfy <= 1.0
                    and 0.0 < nfw <= 1.0
                    and 0.0 < nfh <= 1.0
                ):
                    face_bbox = {"x": nfx, "y": nfy, "w": nfw, "h": nfh}
            item["face_bbox"] = face_bbox

            raw_meta_str = item.pop("raw_meta_json", None) or "{}"
            try:
                raw_meta = json.loads(raw_meta_str)
            except ValueError:
                raw_meta = {}
            exif_info = raw_meta.get("exifInfo") if isinstance(raw_meta, dict) else None
            if not isinstance(exif_info, dict):
                exif_info = {}
            raw_exp = exif_info.get("exposureTime")
            item["exif_exposure_time"] = str(raw_exp).strip() or None if raw_exp is not None else None
            item["exif_iso"] = _as_int(exif_info.get("iso"))
            item["exif_f_number"] = _as_float(exif_info.get("fNumber"))
            item["exif_focal_length"] = _as_float(exif_info.get("focalLength"))
            by_group[item["group_id"]].append(item)

        items: list[dict[str, Any]] = []
        for g in group_rows:
            members = by_group.get(g["group_id"], [])
            if len(members) < 2 and not include_archived_losers:
                continue
            loser_ids = [m["asset_id"] for m in members if not m["is_winner"]]
            items.append(
                {
                    **g,
                    "members": members,
                    "loser_asset_ids": loser_ids,
                }
            )
        return {"total": total, "items": items}

    async def list_junk_assets(
        self,
        *,
        category: str | None = None,
        min_score: float = 0.0,
        include_acted: bool = False,
        limit: int = 200,
        offset: int = 0,
    ) -> dict[str, Any]:
        clauses = ["s.junk_category IS NOT NULL", "s.junk_score >= ?"]
        params: list[Any] = [min_score]
        if category and category != "all":
            if category == "exposure":
                clauses.append("s.junk_category IN ('underexposed', 'overexposed')")
            elif category == "docs":
                clauses.append("s.junk_category IN ('receipt', 'document')")
            else:
                clauses.append("s.junk_category = ?")
                params.append(category)
        if not include_acted:
            clauses.append(_UNREVIEWED_JUNK_SQL)

        where_sql = " AND ".join(clauses)
        count_cur = await self.conn.execute(
            f"SELECT COUNT(*) AS cnt FROM asset_scores s JOIN assets a ON a.id = s.asset_id WHERE {where_sql}",
            params,
        )
        total = int((await count_cur.fetchone())["cnt"])

        cur = await self.conn.execute(
            f"""
            SELECT a.id AS asset_id, a.original_file_name, a.original_path, a.file_created_at,
                   a.width, a.height, a.file_size_bytes, a.exif_make, a.exif_model,
                   a.visibility, a.is_favorite,
                   a.live_photo_video_id, a.stack_id, a.stack_primary_id, a.stack_asset_count,
                   s.sharpness_subject, s.sharpness_global, s.face_count, s.eyes_open_score,
                   s.blink_detected, s.clip_quality_score, s.luma_mean, s.dark_clip_ratio,
                   s.bright_clip_ratio, s.exposure_flag, s.meme_score, s.screenshot_score,
                   s.receipt_score, s.document_score, s.junk_score, s.junk_category,
                   s.junk_reasons_json, s.composite_score,
                   (SELECT t.action FROM triage_actions t
                    WHERE t.asset_id = a.id AND t.action IN {_TRIAGE_DISPOSITION_ACTIONS_SQL}
                    ORDER BY t.id DESC LIMIT 1) AS last_action
            FROM asset_scores s
            JOIN assets a ON a.id = s.asset_id
            WHERE {where_sql}
            ORDER BY s.junk_score DESC, a.file_created_at DESC
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        )
        items: list[dict[str, Any]] = []
        for row in await cur.fetchall():
            item = dict(row)
            item["junk_reasons"] = json.loads(item.pop("junk_reasons_json") or "[]")
            item["is_favorite"] = bool(item["is_favorite"])
            item["blink_detected"] = bool(item["blink_detected"])
            items.append(item)
        return {"total": total, "items": items}

    async def _fetch_asset_meta_by_column(
        self, column: str, values: list[str]
    ) -> tuple[list[str], list[dict[str, Any]]]:
        if column not in {"id", "stack_id"}:
            raise ValueError(f"Unsupported asset lookup column: {column!r}")
        clean = list(dict.fromkeys(str(v).strip() for v in values if str(v).strip()))
        if not clean:
            return [], []
        placeholders = ",".join("?" for _ in clean)
        cur = await self.conn.execute(
            f"""
            SELECT id, original_file_name, original_path, visibility, is_favorite,
                   live_photo_video_id, stack_id, stack_primary_id, stack_asset_count,
                   raw_meta_json
            FROM assets
            WHERE {column} IN ({placeholders})
            """,
            clean,
        )
        return clean, [dict(row) for row in await cur.fetchall()]

    async def get_assets_by_ids(self, asset_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Fetch asset metadata rows keyed by asset ID."""
        _, rows = await self._fetch_asset_meta_by_column("id", asset_ids)
        return {str(row["id"]): row for row in rows}

    async def get_assets_by_stack_ids(self, stack_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        """Fetch all cached assets belonging to any of the provided stack IDs."""
        clean, rows = await self._fetch_asset_meta_by_column("stack_id", stack_ids)
        grouped: dict[str, list[dict[str, Any]]] = {sid: [] for sid in clean}
        for row in rows:
            grouped.setdefault(str(row["stack_id"]), []).append(row)
        return grouped

    async def find_live_photo_parents_for_video_ids(
        self, candidate_ids: list[str]
    ) -> list[tuple[str, str]]:
        """Return (still_asset_id, live_photo_video_id) pairs matching any ID in candidate_ids."""
        clean = list(dict.fromkeys(str(cid).strip() for cid in candidate_ids if str(cid).strip()))
        if not clean:
            return []
        placeholders = ",".join("?" for _ in clean)
        cur = await self.conn.execute(
            f"""
            SELECT id, live_photo_video_id
            FROM assets
            WHERE live_photo_video_id IN ({placeholders})
            """,
            clean,
        )
        return [(str(r["id"]), str(r["live_photo_video_id"])) for r in await cur.fetchall()]

    async def update_assets_stack(
        self,
        asset_ids: list[str],
        stack_id: str | None,
        stack_primary_id: str | None,
        stack_asset_count: int | None = None,
        *,
        last_scanned_at: str | None = None,
        commit: bool = True,
    ) -> None:
        clean = list(dict.fromkeys(str(aid).strip() for aid in asset_ids if str(aid).strip()))
        if not clean:
            return
        placeholders = ",".join("?" for _ in clean)
        await self.conn.execute(
            f"""
            UPDATE assets
            SET stack_id = ?, stack_primary_id = ?, stack_asset_count = ?,
                last_scanned_at = COALESCE(?, last_scanned_at)
            WHERE id IN ({placeholders})
            """,
            [stack_id, stack_primary_id, stack_asset_count, last_scanned_at, *clean],
        )
        if commit:
            await self.conn.commit()

    async def clear_stacks_by_stack_ids(
        self, stack_ids: list[str], *, commit: bool = True
    ) -> list[str]:
        clean = list(dict.fromkeys(str(sid).strip() for sid in stack_ids if str(sid).strip()))
        if not clean:
            return []
        placeholders = ",".join("?" for _ in clean)
        cur = await self.conn.execute(
            f"SELECT id FROM assets WHERE stack_id IN ({placeholders})",
            clean,
        )
        cleared_ids = [str(r["id"]) for r in await cur.fetchall()]
        await self.conn.execute(
            f"""
            UPDATE assets
            SET stack_id = NULL, stack_primary_id = NULL, stack_asset_count = NULL
            WHERE stack_id IN ({placeholders})
            """,
            clean,
        )
        if commit:
            await self.conn.commit()
        return cleared_ids

    async def record_actions(
        self,
        asset_ids: list[str],
        action: str,
        *,
        album_id: str | None = None,
        dry_run: bool = False,
        details: dict[str, Any] | None = None,
        executed_at: str | None = None,
    ) -> None:
        if not asset_ids:
            return
        now = executed_at or utc_now_iso()
        details_payload = details or {}
        details_str = json.dumps(details_payload)
        await self.conn.executemany(
            """
            INSERT INTO triage_actions (asset_id, action, album_id, dry_run, executed_at, details_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [(aid, action, album_id, 1 if dry_run else 0, now, details_str) for aid in asset_ids],
        )
        if not dry_run:
            if action == "archive":
                await self.update_asset_visibility(asset_ids, "archive", commit=False)
            elif action == "restore":
                await self.update_asset_visibility(asset_ids, "timeline", commit=False)
            elif action == "trash":
                await self.update_asset_visibility(asset_ids, "trashed", commit=False)
            elif action == "stack":
                stack_id = str(details_payload.get("stack_id") or "").strip() or None
                primary_id = str(details_payload.get("primary_asset_id") or asset_ids[0]).strip() or None
                if stack_id:
                    target_ids = [
                        str(aid)
                        for aid in (details_payload.get("stack_asset_ids") or asset_ids)
                        if str(aid).strip()
                    ]
                    await self.update_assets_stack(
                        target_ids, stack_id, primary_id, len(target_ids), commit=False
                    )
            elif action == "unstack":
                undone_sids = [
                    str(sid)
                    for sid in (details_payload.get("stack_ids") or [])
                    if str(sid).strip()
                ]
                if undone_sids:
                    await self.clear_stacks_by_stack_ids(undone_sids, commit=False)
        await self.conn.commit()

    async def update_asset_visibility(
        self, asset_ids: list[str], visibility: str, *, commit: bool = True
    ) -> None:
        if not asset_ids:
            return
        placeholders = ",".join("?" for _ in asset_ids)
        await self.conn.execute(
            f"UPDATE assets SET visibility = ? WHERE id IN ({placeholders})",
            [visibility, *asset_ids],
        )
        if commit:
            await self.conn.commit()

    async def update_asset_favorite(
        self, asset_id: str, is_favorite: bool, *, commit: bool = True
    ) -> None:
        cleaned = asset_id.strip()
        if not cleaned:
            return
        await self.conn.execute(
            "UPDATE assets SET is_favorite = ? WHERE id = ?",
            (1 if is_favorite else 0, cleaned),
        )
        if commit:
            await self.conn.commit()

    async def find_burst_winners_for_losers(self, asset_ids: list[str]) -> list[dict[str, Any]]:
        """Map target loser asset IDs to active burst groups whose winner is not being culled."""
        clean = list(dict.fromkeys(str(aid).strip() for aid in asset_ids if str(aid).strip()))
        if not clean:
            return []
        target_set = set(clean)
        placeholders = ",".join("?" for _ in clean)
        cur = await self.conn.execute(
            f"""
            SELECT g.group_id, g.winner_asset_id, m.asset_id, m.rank, w.visibility AS winner_visibility
            FROM burst_members m
            JOIN burst_groups g ON g.group_id = m.group_id
            LEFT JOIN assets w ON w.id = g.winner_asset_id
            WHERE g.dismissed = 0
              AND m.is_winner = 0
              AND m.asset_id IN ({placeholders})
            ORDER BY g.group_id ASC, m.rank ASC, m.asset_id ASC
            """,
            clean,
        )
        by_group: dict[str, dict[str, Any]] = {}
        for row in await cur.fetchall():
            winner_id = str(row["winner_asset_id"] or "").strip()
            if not winner_id or winner_id in target_set:
                continue
            winner_vis = row["winner_visibility"]
            if winner_vis is not None and str(winner_vis) != "timeline":
                continue
            gid = str(row["group_id"])
            entry = by_group.setdefault(
                gid,
                {
                    "group_id": gid,
                    "winner_asset_id": winner_id,
                    "loser_asset_ids": [],
                    "loser_ranks": {},
                },
            )
            aid = str(row["asset_id"])
            if aid not in entry["loser_asset_ids"]:
                entry["loser_asset_ids"].append(aid)
                entry["loser_ranks"][aid] = int(row["rank"])
        return list(by_group.values())

    async def get_burst_group_members(self, group_id: str) -> dict[str, Any] | None:
        """Return winner and ordered active loser IDs for one burst group."""
        grp_row = await (
            await self.conn.execute(
                """
                SELECT g.group_id, g.winner_asset_id, g.dismissed, w.visibility AS winner_visibility
                FROM burst_groups g
                LEFT JOIN assets w ON w.id = g.winner_asset_id
                WHERE g.group_id = ?
                """,
                (group_id,),
            )
        ).fetchone()
        if grp_row is None:
            return None
        winner_id = str(grp_row["winner_asset_id"] or "").strip()
        winner_vis = grp_row["winner_visibility"]
        # Match find_burst_winners_for_losers: dismissed bursts or non-timeline winners never merge.
        if bool(grp_row["dismissed"]) or (winner_vis is not None and str(winner_vis) != "timeline"):
            return {
                "group_id": str(grp_row["group_id"]),
                "winner_asset_id": winner_id,
                "loser_asset_ids": [],
                "loser_ranks": {},
            }
        cur = await self.conn.execute(
            """
            SELECT m.asset_id, m.rank, m.is_winner, a.visibility
            FROM burst_members m
            JOIN assets a ON a.id = m.asset_id
            WHERE m.group_id = ?
            ORDER BY m.rank ASC, m.asset_id ASC
            """,
            (group_id,),
        )
        loser_ids: list[str] = []
        loser_ranks: dict[str, int] = {}
        for row in await cur.fetchall():
            aid = str(row["asset_id"])
            if aid == winner_id or bool(row["is_winner"]):
                continue
            if str(row["visibility"]) != "timeline":
                continue
            loser_ids.append(aid)
            loser_ranks[aid] = int(row["rank"])
        return {
            "group_id": str(grp_row["group_id"]),
            "winner_asset_id": winner_id,
            "loser_asset_ids": loser_ids,
            "loser_ranks": loser_ranks,
        }

    async def get_latest_undoable_batch(
        self, *, executed_at: str | None = None
    ) -> tuple[str, list[str]] | None:
        """Return (executed_at, asset_ids) for the most recent (or specified) live archive batch still archived."""
        if executed_at is not None:
            batch_ts = executed_at.strip()
            if not batch_ts:
                return None
        else:
            row = await (
                await self.conn.execute(
                    f"""
                    SELECT t.executed_at
                    FROM triage_actions t
                    JOIN assets a ON a.id = t.asset_id
                    WHERE t.action = 'archive'
                      AND t.dry_run = 0
                      AND a.visibility = 'archive'
                      AND {_LATEST_LIVE_ARCHIVE_CLAUSE}
                    ORDER BY t.executed_at DESC, t.id DESC
                    LIMIT 1
                    """
                )
            ).fetchone()
            if row is None:
                return None
            batch_ts = str(row["executed_at"])
        cur = await self.conn.execute(
            f"""
            SELECT DISTINCT t.asset_id
            FROM triage_actions t
            JOIN assets a ON a.id = t.asset_id
            WHERE t.action = 'archive'
              AND t.dry_run = 0
              AND t.executed_at = ?
              AND a.visibility = 'archive'
              AND {_LATEST_LIVE_ARCHIVE_CLAUSE}
            ORDER BY t.id ASC
            """,
            (batch_ts,),
        )
        asset_ids = [str(r["asset_id"]) for r in await cur.fetchall()]
        return (batch_ts, asset_ids) if asset_ids else None

    async def _compute_undone_stack_watermarks(self) -> tuple[dict[str, int], list[Any]]:
        unstack_cur = await self.conn.execute(
            """
            SELECT id, details_json
            FROM triage_actions
            WHERE action = 'unstack' AND dry_run = 0
            ORDER BY id ASC
            """
        )
        undone_after: dict[str, int] = {}
        for urow in await unstack_cur.fetchall():
            uid = int(urow["id"])
            try:
                udata = json.loads(urow["details_json"] or "{}")
            except ValueError:
                udata = {}
            for sid in udata.get("stack_ids") or []:
                s = str(sid).strip()
                if s:
                    undone_after[s] = max(undone_after.get(s, 0), uid)
            single_sid = str(udata.get("stack_id") or "").strip()
            if single_sid:
                undone_after[single_sid] = max(undone_after.get(single_sid, 0), uid)

        stack_cur = await self.conn.execute(
            """
            SELECT t.id, t.asset_id, t.executed_at, t.details_json,
                   a.stack_id AS current_stack_id, a.last_scanned_at
            FROM triage_actions t
            LEFT JOIN assets a ON a.id = t.asset_id
            WHERE t.action = 'stack' AND t.dry_run = 0
            ORDER BY t.executed_at DESC, t.id DESC
            """
        )
        rows = list(await stack_cur.fetchall())
        for srow in rows:
            s_row_id = int(srow["id"])
            try:
                sdata = json.loads(srow["details_json"] or "{}")
            except ValueError:
                sdata = {}
            own_sid = str(sdata.get("stack_id") or "").strip()
            for sup_sid in sdata.get("superseded_stack_ids") or []:
                sup = str(sup_sid).strip()
                if sup and sup != own_sid:
                    undone_after[sup] = max(undone_after.get(sup, 0), s_row_id)
        return undone_after, rows

    async def get_latest_undoable_stack_batch(
        self, *, executed_at: str | None = None
    ) -> tuple[str, list[str], list[str]] | None:
        """Return (executed_at, stack_ids, asset_ids) for the most recent (or specified) live stack batch."""
        undone_after, rows = await self._compute_undone_stack_watermarks()
        requested_ts = executed_at.strip() if executed_at is not None else None
        if executed_at is not None and not requested_ts:
            return None

        target_ts: str | None = None
        batch_stack_ids: list[str] = []
        batch_asset_ids: list[str] = []
        seen_sids: set[str] = set()
        seen_aids: set[str] = set()

        for row in rows:
            ts = str(row["executed_at"])
            if requested_ts is not None:
                if ts != requested_ts:
                    continue
            elif target_ts is not None and ts != target_ts:
                break
            try:
                details = json.loads(row["details_json"] or "{}")
            except ValueError:
                details = {}
            sid = str(details.get("stack_id") or "").strip()
            if not sid:
                continue
            row_id = int(row["id"])
            if undone_after.get(sid, 0) > row_id:
                continue
            # If a subsequent full scan explicitly saw this asset unstacked/re-stacked, skip stale stack.
            last_scanned = row["last_scanned_at"]
            cur_sid = row["current_stack_id"]
            if last_scanned and str(last_scanned) > ts and cur_sid != sid:
                continue

            if target_ts is None:
                target_ts = ts
            if sid not in seen_sids:
                seen_sids.add(sid)
                batch_stack_ids.append(sid)
            aid = str(row["asset_id"])
            if aid not in seen_aids:
                seen_aids.add(aid)
                batch_asset_ids.append(aid)

        if target_ts is None or not batch_stack_ids:
            return None
        return target_ts, batch_stack_ids, batch_asset_ids

    async def list_action_batches(self, *, limit: int = 40) -> list[dict[str, Any]]:
        """List recent triage_actions batches with metadata-merge audit details and rollback status."""
        undone_after, _stack_rows = await self._compute_undone_stack_watermarks()
        cur = await self.conn.execute(
            f"""
            WITH recent_batches AS (
                SELECT executed_at, action, dry_run, MAX(id) AS max_id
                FROM triage_actions
                GROUP BY executed_at, action, dry_run
                ORDER BY executed_at DESC, max_id DESC
                LIMIT ?
            )
            SELECT t.id, t.asset_id, t.action, t.album_id, t.dry_run, t.executed_at, t.details_json,
                   a.original_file_name, a.visibility, a.stack_id AS current_stack_id, a.last_scanned_at,
                   CASE
                     WHEN t.action = 'archive' AND t.dry_run = 0 AND a.visibility = 'archive'
                          AND {_LATEST_LIVE_ARCHIVE_CLAUSE}
                     THEN 1 ELSE 0
                   END AS archive_undoable
            FROM triage_actions t
            JOIN recent_batches rb
              ON rb.executed_at = t.executed_at
             AND rb.action = t.action
             AND rb.dry_run = t.dry_run
            LEFT JOIN assets a ON a.id = t.asset_id
            ORDER BY rb.executed_at DESC, rb.max_id DESC, t.id ASC
            """,
            (max(1, limit),),
        )
        rows = await cur.fetchall()
        batches: dict[tuple[str, str, int], dict[str, Any]] = {}
        for row in rows:
            key = (str(row["executed_at"]), str(row["action"]), int(row["dry_run"]))
            if key not in batches:
                batches[key] = {
                    "batch_id": f"{key[0]}|{key[1]}|{key[2]}",
                    "executed_at": key[0],
                    "action": key[1],
                    "dry_run": bool(key[2]),
                    "album_id": row["album_id"],
                    "album_name": None,
                    "asset_ids": [],
                    "sample_files": [],
                    "stack_ids": [],
                    "metadata_merges": [],
                    "_merge_keys": set(),
                    "_active_archive": False,
                    "_active_stack": False,
                }
            b = batches[key]
            aid = str(row["asset_id"])
            if aid not in b["asset_ids"]:
                b["asset_ids"].append(aid)
                fname = str(row["original_file_name"] or "").strip()
                if fname and len(b["sample_files"]) < 5:
                    b["sample_files"].append(fname)

            try:
                details = json.loads(row["details_json"] or "{}")
                if not isinstance(details, dict):
                    details = {}
            except ValueError:
                details = {}

            if not b["album_name"] and details.get("album_name"):
                b["album_name"] = str(details["album_name"])

            if bool(row["archive_undoable"]):
                b["_active_archive"] = True

            if key[1] == "stack" and key[2] == 0:
                sid = str(details.get("stack_id") or "").strip()
                if sid:
                    if sid not in b["stack_ids"]:
                        b["stack_ids"].append(sid)
                    row_id = int(row["id"])
                    last_scanned = row["last_scanned_at"]
                    cur_sid = row["current_stack_id"]
                    still_live = undone_after.get(sid, 0) <= row_id and not (
                        last_scanned and str(last_scanned) > key[0] and cur_sid != sid
                    )
                    if still_live:
                        b["_active_stack"] = True

            merge_raw = details.get("metadata_merge") if isinstance(details.get("metadata_merge"), dict) else None
            if merge_raw is None and details.get("winner_asset_id"):
                merge_raw = details
            if merge_raw is not None:
                win_id = str(merge_raw.get("winner_asset_id") or "").strip()
                has_any_merge = bool(
                    merge_raw.get("promoted_favorite")
                    or merge_raw.get("album_ids")
                    or merge_raw.get("tag_ids")
                    or merge_raw.get("copied_description") is not None
                    or merge_raw.get("copied_rating") is not None
                    or (
                        merge_raw.get("copied_latitude") is not None
                        and merge_raw.get("copied_longitude") is not None
                    )
                )
                if win_id and has_any_merge and win_id not in b["_merge_keys"]:
                    b["_merge_keys"].add(win_id)
                    b["metadata_merges"].append(
                        {
                            "winner_asset_id": win_id,
                            "promoted_favorite": bool(merge_raw.get("promoted_favorite")),
                            "album_ids": list(merge_raw.get("album_ids") or []),
                            "album_names": list(merge_raw.get("album_names") or []),
                            "tag_ids": list(merge_raw.get("tag_ids") or []),
                            "tag_names": list(merge_raw.get("tag_names") or []),
                            "copied_description": merge_raw.get("copied_description"),
                            "copied_rating": merge_raw.get("copied_rating"),
                            "copied_latitude": merge_raw.get("copied_latitude"),
                            "copied_longitude": merge_raw.get("copied_longitude"),
                        }
                    )

        output: list[dict[str, Any]] = []
        for b in batches.values():
            can_undo = (not b["dry_run"]) and (
                (b["action"] == "archive" and b["_active_archive"])
                or (b["action"] == "stack" and b["_active_stack"])
            )
            output.append(
                {
                    "batch_id": b["batch_id"],
                    "executed_at": b["executed_at"],
                    "action": b["action"],
                    "dry_run": b["dry_run"],
                    "asset_count": len(b["asset_ids"]),
                    "asset_ids": b["asset_ids"],
                    "sample_files": b["sample_files"],
                    "album_id": b["album_id"],
                    "album_name": b["album_name"],
                    "stack_ids": b["stack_ids"],
                    "metadata_merges": b["metadata_merges"],
                    "can_undo": can_undo,
                }
            )
        return output

    async def record_scan_run(
        self,
        *,
        run_id: str,
        started_at: str,
        finished_at: str | None,
        total_images: int,
        newly_scored: int,
        cached_skipped: int,
        burst_groups_count: int,
        junk_flagged_count: int,
        status: str,
        error_message: str | None = None,
    ) -> None:
        await self.conn.execute(
            """
            INSERT INTO scan_runs (
                run_id, started_at, finished_at, total_images, newly_scored,
                cached_skipped, burst_groups_count, junk_flagged_count, status, error_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                finished_at = excluded.finished_at,
                total_images = excluded.total_images,
                newly_scored = excluded.newly_scored,
                cached_skipped = excluded.cached_skipped,
                burst_groups_count = excluded.burst_groups_count,
                junk_flagged_count = excluded.junk_flagged_count,
                status = excluded.status,
                error_message = excluded.error_message
            """,
            (
                run_id,
                started_at,
                finished_at,
                total_images,
                newly_scored,
                cached_skipped,
                burst_groups_count,
                junk_flagged_count,
                status,
                error_message,
            ),
        )
        await self.conn.commit()

    async def load_calibration_samples(self) -> list[dict[str, Any]]:
        """Load scored assets joined with their latest triage action for threshold calibration."""
        cur = await self.conn.execute(
            """
            SELECT a.id AS asset_id, a.is_favorite, a.visibility, a.exif_make, a.exif_model,
                   s.sharpness_subject, s.clip_quality_score, s.exposure_flag,
                   s.meme_score, s.screenshot_score, s.receipt_score, s.document_score,
                   s.junk_category, s.junk_score,
                   (SELECT t.action FROM triage_actions t
                    WHERE t.asset_id = a.id ORDER BY t.id DESC LIMIT 1) AS last_action
            FROM assets a
            JOIN asset_scores s ON s.asset_id = a.id
            """
        )
        rows = []
        for row in await cur.fetchall():
            item = dict(row)
            item["is_favorite"] = bool(item["is_favorite"])
            rows.append(item)
        return rows

    async def get_stats(self) -> dict[str, Any]:
        total_assets = int(
            (await (await self.conn.execute("SELECT COUNT(*) AS c FROM assets")).fetchone())["c"]
        )
        scored_assets = int(
            (await (await self.conn.execute("SELECT COUNT(*) AS c FROM asset_scores")).fetchone())["c"]
        )
        burst_groups = int(
            (
                await (
                    await self.conn.execute(
                        f"SELECT COUNT(*) AS c FROM burst_groups g WHERE {_ACTIVE_BURST_FILTER_SQL}"
                    )
                ).fetchone()
            )["c"]
        )
        burst_losers = int(
            (
                await (
                    await self.conn.execute(
                        f"""
                        SELECT COUNT(*) AS c
                        FROM burst_members m
                        JOIN burst_groups g ON g.group_id = m.group_id
                        JOIN assets a ON a.id = m.asset_id
                        WHERE m.is_winner = 0 AND a.visibility = 'timeline' AND {_ACTIVE_BURST_FILTER_SQL}
                        """
                    )
                ).fetchone()
            )["c"]
        )
        cat_rows = await (
            await self.conn.execute(
                f"""
                SELECT s.junk_category AS category, COUNT(*) AS cnt
                FROM asset_scores s
                JOIN assets a ON a.id = s.asset_id
                WHERE s.junk_category IS NOT NULL
                  AND {_UNREVIEWED_JUNK_SQL}
                GROUP BY s.junk_category
                """
            )
        ).fetchall()
        categories = {str(r["category"]): int(r["cnt"]) for r in cat_rows}

        action_rows = await (
            await self.conn.execute(
                """
                SELECT action, COUNT(*) AS cnt
                FROM triage_actions
                GROUP BY action
                """
            )
        ).fetchall()
        actions = {str(r["action"]): int(r["cnt"]) for r in action_rows}

        last_scan_row = await (
            await self.conn.execute(
                "SELECT * FROM scan_runs ORDER BY started_at DESC LIMIT 1"
            )
        ).fetchone()
        stacked_assets = int(
            (
                await (
                    await self.conn.execute(
                        "SELECT COUNT(*) AS c FROM assets WHERE stack_id IS NOT NULL AND visibility = 'timeline'"
                    )
                ).fetchone()
            )["c"]
        )
        live_photo_assets = int(
            (
                await (
                    await self.conn.execute(
                        "SELECT COUNT(*) AS c FROM assets WHERE live_photo_video_id IS NOT NULL"
                    )
                ).fetchone()
            )["c"]
        )
        undo_archive = await self.get_latest_undoable_batch()
        undo_stack = await self.get_latest_undoable_stack_batch()
        latest_undo_action: str | None = None
        latest_undo_count = 0
        if undo_archive is not None and undo_stack is not None:
            if undo_stack[0] > undo_archive[0]:
                latest_undo_action = "stack"
                latest_undo_count = len(undo_stack[1])
            elif undo_archive[0] > undo_stack[0]:
                latest_undo_action = "archive"
                latest_undo_count = len(undo_archive[1])
            else:
                latest_undo_action = "all"
                latest_undo_count = len(undo_stack[1]) + len(undo_archive[1])
        elif undo_stack is not None:
            latest_undo_action = "stack"
            latest_undo_count = len(undo_stack[1])
        elif undo_archive is not None:
            latest_undo_action = "archive"
            latest_undo_count = len(undo_archive[1])

        return {
            "total_assets": total_assets,
            "scored_assets": scored_assets,
            "burst_groups": burst_groups,
            "burst_losers": burst_losers,
            "stacked_assets": stacked_assets,
            "live_photo_assets": live_photo_assets,
            "junk_total": sum(categories.values()),
            "junk_by_category": categories,
            "actions_by_type": actions,
            "last_scan": dict(last_scan_row) if last_scan_row else None,
            "latest_undo_action": latest_undo_action,
            "latest_undo_count": latest_undo_count,
            "can_undo_stack": undo_stack is not None,
            "can_undo_archive": undo_archive is not None,
        }
