"""Burst clustering and per-group winner ranking."""

from __future__ import annotations

import hashlib
import math
from datetime import datetime
from typing import Any

import numpy as np

from immich_triage.client import DuplicateGroup
from immich_triage.db import BurstGroupRecord, BurstMemberRecord

NON_BURST_JUNK_CATEGORIES = frozenset({"meme", "screenshot", "receipt", "document"})


def _parse_timestamp_seconds(ts: str | None) -> float | None:
    if not ts:
        return None
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = f"{cleaned[:-1]}+00:00"
    try:
        return datetime.fromisoformat(cleaned).timestamp()
    except ValueError:
        return None


def _cosine_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-8 or nb <= 1e-8:
        return None
    return float(np.dot(a, b) / (na * nb))


class _DisjointSet:
    def __init__(self, items: list[str]) -> None:
        self.parent: dict[str, str] = {x: x for x in items}

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            # Deterministic canonical root ordering.
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def cluster_and_rank_bursts(
    scored_assets: list[dict[str, Any]],
    duplicates: list[DuplicateGroup] | None = None,
    *,
    window_seconds: float = 10.0,
    clip_threshold: float = 0.82,
) -> list[BurstGroupRecord]:
    """Merge Immich duplicate groups with timestamp+CLIP bursts and rank each cluster."""
    by_id: dict[str, dict[str, Any]] = {
        str(a["id"]): a for a in scored_assets if a.get("visibility", "timeline") != "archive"
    }
    if len(by_id) < 2:
        return []

    dsu = _DisjointSet(list(by_id.keys()))
    dup_edges: set[str] = set()
    ts_edges: set[str] = set()
    dup_ids_by_asset: dict[str, set[str]] = {}

    # 1. Immich server-reported duplicate groups.
    for grp in duplicates or []:
        present = [a.id for a in grp.assets if a.id in by_id]
        if len(present) < 2:
            continue
        anchor = present[0]
        dup_ids_by_asset.setdefault(anchor, set()).add(grp.duplicate_id)
        dup_edges.add(anchor)
        for other in present[1:]:
            dsu.union(anchor, other)
            dup_edges.add(other)
            if grp.duplicate_id:
                dup_ids_by_asset.setdefault(other, set()).add(grp.duplicate_id)

    # 2. Narrow-timestamp + CLIP visual similarity bursts (excluding memes/screenshots/docs).
    timed: list[tuple[float, dict[str, Any]]] = []
    for asset in by_id.values():
        if asset.get("junk_category") in NON_BURST_JUNK_CATEGORIES:
            continue
        ts = _parse_timestamp_seconds(asset.get("file_created_at") or asset.get("created_at"))
        if ts is not None:
            timed.append((ts, asset))
    timed.sort(key=lambda pair: (pair[0], str(pair[1]["id"])))

    for idx, (ts_i, asset_i) in enumerate(timed):
        id_i = str(asset_i["id"])
        emb_i = asset_i.get("clip_embedding")
        make_i = (asset_i.get("exif_make") or "").strip().lower()
        model_i = (asset_i.get("exif_model") or "").strip().lower()
        for j in range(idx + 1, len(timed)):
            ts_j, asset_j = timed[j]
            delta = ts_j - ts_i
            if delta > window_seconds:
                break
            id_j = str(asset_j["id"])
            if dsu.find(id_i) == dsu.find(id_j):
                continue
            sim = _cosine_similarity(emb_i, asset_j.get("clip_embedding"))
            if sim is not None:
                if sim >= clip_threshold:
                    dsu.union(id_i, id_j)
                    ts_edges.update((id_i, id_j))
            else:
                make_j = (asset_j.get("exif_make") or "").strip().lower()
                model_j = (asset_j.get("exif_model") or "").strip().lower()
                if delta <= 2.0 and make_i and make_i == make_j and model_i == model_j:
                    dsu.union(id_i, id_j)
                    ts_edges.update((id_i, id_j))

    components: dict[str, list[dict[str, Any]]] = {}
    for asset_id, asset in by_id.items():
        root = dsu.find(asset_id)
        components.setdefault(root, []).append(asset)

    groups: list[BurstGroupRecord] = []
    for members in components.values():
        if len(members) < 2:
            continue
        sorted_ids = sorted(str(m["id"]) for m in members)
        has_dup = any(aid in dup_edges for aid in sorted_ids)
        has_ts = any(aid in ts_edges for aid in sorted_ids)
        if has_dup and has_ts:
            source = "merged"
        elif has_dup:
            source = "immich_duplicate"
        else:
            source = "timestamp_clip"

        unique_dup_ids: set[str] = set()
        for aid in sorted_ids:
            unique_dup_ids.update(dup_ids_by_asset.get(aid, ()))
        if source == "immich_duplicate" and len(unique_dup_ids) == 1:
            only_id = next(iter(unique_dup_ids))
            group_id = f"dup:{only_id}" if only_id else _stable_burst_id(sorted_ids)
        else:
            group_id = _stable_burst_id(sorted_ids)

        ranked = rank_burst_members(members)
        groups.append(
            BurstGroupRecord(
                group_id=group_id,
                source=source,
                winner_asset_id=ranked[0].asset_id,
                members=ranked,
            )
        )

    groups.sort(key=lambda g: g.group_id)
    return groups


def _stable_burst_id(sorted_ids: list[str]) -> str:
    digest = hashlib.sha1("|".join(sorted_ids).encode("utf-8")).hexdigest()[:16]
    return f"burst:{digest}"


def rank_burst_members(members: list[dict[str, Any]]) -> list[BurstMemberRecord]:
    """Score and rank burst candidates so the sharpest open-eyed frame crowns #1."""
    max_subj = max((float(m.get("sharpness_subject") or 0.0) for m in members), default=0.0)
    max_subj = max(max_subj, 1.0)
    max_pixels = max(
        ((int(m.get("width") or 0) * int(m.get("height") or 0)) for m in members),
        default=1,
    )
    max_pixels = max(max_pixels, 1)
    max_bytes = max((int(m.get("file_size_bytes") or 0) for m in members), default=1)
    max_bytes = max(max_bytes, 1)
    group_has_faces = any(int(m.get("face_count") or 0) > 0 for m in members)

    scored_rows: list[tuple[float, str, dict[str, Any]]] = []
    for m in members:
        subj = float(m.get("sharpness_subject") or 0.0)
        rel_sharp = subj / max_subj
        abs_sharp_bonus = min(8.0, math.log1p(max(0.0, subj)) * 0.9)
        clip_q = float(m.get("clip_quality_score") or 0.5)
        face_count = int(m.get("face_count") or 0)
        eyes_open = float(m.get("eyes_open_score") or 0.5)
        blink = bool(m.get("blink_detected"))
        exposure_flag = str(m.get("exposure_flag") or "ok")

        score = rel_sharp * 48.0 + abs_sharp_bonus + clip_q * 18.0

        if face_count > 0:
            score += eyes_open * 18.0
            if blink:
                score -= 26.0
        elif group_has_faces:
            # A group with detected faces in another frame likely blurred/turned away here.
            score -= 6.0

        if exposure_flag in ("underexposed", "overexposed"):
            score -= 42.0

        if m.get("junk_category") == "blurry":
            score -= 12.0

        pixels = int(m.get("width") or 0) * int(m.get("height") or 0)
        file_bytes = int(m.get("file_size_bytes") or 0)
        score += (pixels / max_pixels) * 4.0 + (file_bytes / max_bytes) * 2.0
        if m.get("is_favorite"):
            score += 5.0

        scored_rows.append((round(score, 4), str(m["id"]), m))

    scored_rows.sort(key=lambda item: (-item[0], item[1]))
    winner_subj = float(scored_rows[0][2].get("sharpness_subject") or 0.0)
    winner_pixels = int(scored_rows[0][2].get("width") or 0) * int(
        scored_rows[0][2].get("height") or 0
    )

    ranked: list[BurstMemberRecord] = []
    for rank, (score, asset_id, m) in enumerate(scored_rows, start=1):
        reasons = _build_member_reasons(
            m,
            rank=rank,
            winner_subj=winner_subj,
            winner_pixels=winner_pixels,
        )
        ranked.append(
            BurstMemberRecord(
                asset_id=asset_id,
                rank=rank,
                composite_score=score,
                is_winner=(rank == 1),
                is_user_override=False,
                reasons=reasons,
            )
        )
    return ranked


def _build_member_reasons(
    member: dict[str, Any],
    *,
    rank: int,
    winner_subj: float,
    winner_pixels: int,
) -> list[str]:
    reasons: list[str] = []
    subj = float(member.get("sharpness_subject") or 0.0)
    face_count = int(member.get("face_count") or 0)
    blink = bool(member.get("blink_detected"))
    ear_min = member.get("ear_min")
    exposure = str(member.get("exposure_flag") or "ok")
    pixels = int(member.get("width") or 0) * int(member.get("height") or 0)

    if rank == 1:
        reasons.append("KEEP #1 best frame")
        if face_count > 0 and not blink:
            if ear_min is not None:
                reasons.append(f"Eyes open (EAR {ear_min:.2f})")
            else:
                reasons.append("Eyes open")
        if winner_subj > 0:
            reasons.append(f"Subject sharpness {subj:.0f}")
        if member.get("is_favorite"):
            reasons.append("Immich favorite")
        return reasons

    if blink:
        if ear_min is not None:
            reasons.append(f"Blink detected (EAR {ear_min:.2f})")
        else:
            reasons.append("Blink / closed eyes")
    if exposure == "underexposed":
        reasons.append("Underexposed / dark")
    elif exposure == "overexposed":
        reasons.append("Overexposed / blown out")
    if winner_subj > 1.0 and subj < winner_subj * 0.85:
        pct = round((1.0 - subj / winner_subj) * 100)
        reasons.append(f"Softer subject (-{pct}% vs #1)")
    if member.get("junk_category") == "blurry":
        reasons.append("Blurry frame")
    if winner_pixels > 0 and 0 < pixels < winner_pixels * 0.9:
        reasons.append("Lower resolution than #1")
    if not reasons:
        reasons.append("Near-duplicate frame")
    return reasons
