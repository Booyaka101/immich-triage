"""Burst clustering and per-group winner ranking."""

from __future__ import annotations

import hashlib
import math
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from immich_triage.client import DuplicateGroup
from immich_triage.db import BurstGroupRecord, BurstMemberRecord

NON_BURST_JUNK_CATEGORIES = frozenset({"meme", "screenshot", "receipt", "document"})
TIER2_TIEBREAKER_SCORE_GAP = 8.0
_EAR_BLINK_THRESHOLD = 0.165
_EYES_OPEN_THRESHOLD = 0.55

RAW_EXTENSIONS = frozenset(
    {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2", ".pef", ".srw", ".sr2", ".kdc", ".mrw", ".3fr"}
)
JPEG_EXTENSIONS = frozenset({".jpg", ".jpeg", ".jpe", ".heic", ".heif", ".webp"})
VALID_RAW_JPEG_PREFERENCES = frozenset({"auto", "raw", "jpeg"})


def is_raw_filename(file_name: str | None) -> bool:
    return bool(file_name and Path(file_name).suffix.lower() in RAW_EXTENSIONS)


def is_jpeg_filename(file_name: str | None) -> bool:
    return bool(file_name and Path(file_name).suffix.lower() in JPEG_EXTENSIONS)


def filename_stem_key(file_name: str | None) -> str | None:
    if not file_name:
        return None
    stem = Path(file_name).stem.strip().lower()
    return stem or None


def _normalized_parent_dir(original_path: str | None) -> str:
    raw = (original_path or "").strip().replace("\\", "/")
    if not raw:
        return ""
    parent = str(PurePosixPath(raw).parent).strip().lower()
    if parent in ("", ".", "/"):
        return ""
    return parent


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
    raw_jpeg_preference: str = "auto",
    pair_raw_jpeg: bool = False,
) -> list[BurstGroupRecord]:
    """Merge Immich duplicates, timestamp+CLIP bursts, and optional RAW+JPEG stem pairs."""
    pref = raw_jpeg_preference.strip().lower()
    if pref not in VALID_RAW_JPEG_PREFERENCES:
        raise ValueError(
            f"Unsupported raw_jpeg_preference {raw_jpeg_preference!r}. Must be one of {sorted(VALID_RAW_JPEG_PREFERENCES)}."
        )
    by_id: dict[str, dict[str, Any]] = {
        str(a["id"]): a for a in scored_assets if a.get("visibility", "timeline") != "archive"
    }
    if len(by_id) < 2:
        return []

    dsu = _DisjointSet(list(by_id.keys()))
    dup_edges: set[str] = set()
    ts_edges: set[str] = set()
    raw_jpeg_edges: set[str] = set()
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

    # 3. Optional filename-stem RAW+JPEG pairing (e.g. DSC_0001.DNG + DSC_0001.jpg).
    if pair_raw_jpeg:
        pair_window = max(float(window_seconds), 60.0)
        by_stem: dict[str, list[dict[str, Any]]] = {}
        for asset in by_id.values():
            if asset.get("junk_category") in NON_BURST_JUNK_CATEGORIES:
                continue
            fname = asset.get("original_file_name")
            if not (is_raw_filename(fname) or is_jpeg_filename(fname)):
                continue
            stem = filename_stem_key(fname)
            if stem:
                by_stem.setdefault(stem, []).append(asset)
        for bucket in by_stem.values():
            raws = [a for a in bucket if is_raw_filename(a.get("original_file_name"))]
            jpegs = [a for a in bucket if is_jpeg_filename(a.get("original_file_name"))]
            if not raws or not jpegs:
                continue
            for raw_a in raws:
                raw_id = str(raw_a["id"])
                ts_r = _parse_timestamp_seconds(raw_a.get("file_created_at") or raw_a.get("created_at"))
                dir_r = _normalized_parent_dir(raw_a.get("original_path"))
                emb_r = raw_a.get("clip_embedding")
                for jpg_a in jpegs:
                    jpg_id = str(jpg_a["id"])
                    if dsu.find(raw_id) == dsu.find(jpg_id):
                        continue
                    ts_j = _parse_timestamp_seconds(jpg_a.get("file_created_at") or jpg_a.get("created_at"))
                    if ts_r is not None and ts_j is not None:
                        matches = abs(ts_r - ts_j) <= pair_window
                    else:
                        dir_j = _normalized_parent_dir(jpg_a.get("original_path"))
                        sim = _cosine_similarity(emb_r, jpg_a.get("clip_embedding"))
                        matches = (bool(dir_r) and dir_r == dir_j) or (
                            sim is not None and sim >= clip_threshold
                        )
                    if matches:
                        dsu.union(raw_id, jpg_id)
                        raw_jpeg_edges.update((raw_id, jpg_id))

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
        has_raw_jpeg = any(aid in raw_jpeg_edges for aid in sorted_ids)
        edge_kinds = int(has_dup) + int(has_ts) + int(has_raw_jpeg)
        if edge_kinds > 1:
            source = "merged"
        elif has_dup:
            source = "immich_duplicate"
        elif has_raw_jpeg:
            source = "raw_jpeg_pair"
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

        ranked = rank_burst_members(members, raw_jpeg_preference=pref)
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


def summarize_member_eyes(
    member: dict[str, Any], *, open_threshold: float = _EYES_OPEN_THRESHOLD
) -> dict[str, Any]:
    """Compute worst-person eye openness and blink status using per-person 5-point face QA when present."""
    raw_qa = member.get("face_qa")
    if not isinstance(raw_qa, list):
        raw_qa = member.get("faces") if isinstance(member.get("faces"), list) else []

    per_person_open: list[float] = []
    per_person_ears: list[float] = []
    per_person_blinks: list[bool] = []

    for face in raw_qa:
        if not isinstance(face, dict):
            continue
        raw_ear = face.get("ear")
        ear_val = (
            float(raw_ear)
            if isinstance(raw_ear, (int, float)) and not isinstance(raw_ear, bool) and math.isfinite(raw_ear)
            else None
        )
        raw_open = face.get("eyes_open_score")
        if (
            isinstance(raw_open, (int, float))
            and not isinstance(raw_open, bool)
            and math.isfinite(raw_open)
        ):
            open_val = max(0.0, min(1.0, float(raw_open)))
        elif ear_val is not None:
            open_val = max(0.0, min(1.0, (ear_val - 0.12) / 0.14))
        else:
            open_val = 0.5
        blink_val = bool(face.get("blink_detected")) or (
            ear_val is not None and ear_val < _EAR_BLINK_THRESHOLD
        ) or (open_val < 0.35)
        per_person_open.append(open_val)
        if ear_val is not None:
            per_person_ears.append(ear_val)
        per_person_blinks.append(blink_val)

    if per_person_open:
        face_count = max(int(member.get("face_count") or 0), len(per_person_open))
        worst_open = min(per_person_open)
        worst_ear = min(per_person_ears) if per_person_ears else member.get("ear_min")
        blinking_count = sum(1 for b in per_person_blinks if b)
        any_blink = blinking_count > 0
        return {
            "face_count": face_count,
            "worst_eyes_open": worst_open,
            "worst_ear": worst_ear,
            "any_blink": any_blink,
            "blinking_count": blinking_count,
            "all_eyes_open": (not any_blink) and (worst_open >= open_threshold),
            "has_per_person_qa": True,
        }

    face_count = int(member.get("face_count") or 0)
    worst_open = max(0.0, min(1.0, float(member.get("eyes_open_score") or 0.5)))
    raw_ear_min = member.get("ear_min")
    worst_ear = (
        float(raw_ear_min)
        if isinstance(raw_ear_min, (int, float))
        and not isinstance(raw_ear_min, bool)
        and math.isfinite(raw_ear_min)
        else None
    )
    any_blink = bool(member.get("blink_detected")) or (
        face_count > 0 and worst_ear is not None and worst_ear < _EAR_BLINK_THRESHOLD
    )
    blinking_count = 1 if (face_count > 0 and any_blink) else 0
    return {
        "face_count": face_count,
        "worst_eyes_open": worst_open,
        "worst_ear": worst_ear,
        "any_blink": any_blink,
        "blinking_count": blinking_count,
        "all_eyes_open": face_count > 0 and (not any_blink) and (worst_open >= open_threshold),
        "has_per_person_qa": False,
    }


def rank_burst_members(
    members: list[dict[str, Any]],
    *,
    raw_jpeg_preference: str = "auto",
) -> list[BurstMemberRecord]:
    """Score and rank burst candidates by sharpness, worst-person eyes-open, and optional RAW/JPEG preference."""
    pref = raw_jpeg_preference.strip().lower()
    if pref not in VALID_RAW_JPEG_PREFERENCES:
        raise ValueError(
            f"Unsupported raw_jpeg_preference {raw_jpeg_preference!r}. Must be one of {sorted(VALID_RAW_JPEG_PREFERENCES)}."
        )
    max_subj = max((float(m.get("sharpness_subject") or 0.0) for m in members), default=0.0)
    max_subj = max(max_subj, 1.0)
    max_pixels = max(
        ((int(m.get("width") or 0) * int(m.get("height") or 0)) for m in members),
        default=1,
    )
    max_pixels = max(max_pixels, 1)
    max_bytes = max((int(m.get("file_size_bytes") or 0) for m in members), default=1)
    max_bytes = max(max_bytes, 1)

    eye_by_id: dict[str, dict[str, Any]] = {
        str(m["id"]): summarize_member_eyes(m) for m in members
    }
    max_group_faces = max((info["face_count"] for info in eye_by_id.values()), default=0)
    group_has_faces = max_group_faces > 0
    is_multi_person = max_group_faces >= 2

    scored_rows: list[tuple[float, str, dict[str, Any], dict[str, Any]]] = []
    for m in members:
        aid = str(m["id"])
        eye_info = eye_by_id[aid]
        subj = float(m.get("sharpness_subject") or 0.0)
        rel_sharp = subj / max_subj
        abs_sharp_bonus = min(8.0, math.log1p(max(0.0, subj)) * 0.9)
        clip_q = float(m.get("clip_quality_score") or 0.5)
        face_count = int(eye_info["face_count"])
        worst_eyes_open = float(eye_info["worst_eyes_open"])
        blink = bool(eye_info["any_blink"])
        blinking_count = int(eye_info["blinking_count"])
        exposure_flag = str(m.get("exposure_flag") or "ok")

        score = rel_sharp * 48.0 + abs_sharp_bonus + clip_q * 18.0

        if face_count > 0:
            if is_multi_person:
                # Multi-person burst: rank by worst-person eyes-open so a single blink cannot beat all-open.
                score += worst_eyes_open * 24.0
                if blink:
                    score -= 32.0 + 6.0 * max(0, blinking_count - 1)
                missing_faces = max(0, max_group_faces - face_count)
                if missing_faces > 0:
                    score -= 5.0 * min(3, missing_faces)
            else:
                score += worst_eyes_open * 18.0
                if blink:
                    score -= 26.0
        elif group_has_faces:
            # A group with detected faces in another frame likely blurred/turned away here.
            score -= 6.0 if not is_multi_person else 10.0

        if exposure_flag in ("underexposed", "overexposed"):
            score -= 42.0

        if m.get("junk_category") == "blurry":
            score -= 12.0

        pixels = int(m.get("width") or 0) * int(m.get("height") or 0)
        file_bytes = int(m.get("file_size_bytes") or 0)
        score += (pixels / max_pixels) * 4.0 + (file_bytes / max_bytes) * 2.0
        if m.get("is_favorite"):
            score += 5.0

        scored_rows.append((round(score, 4), aid, m, eye_info))

    scored_rows.sort(key=lambda item: (-item[0], item[1]))
    pref_reason: str | None = None
    if pref in ("raw", "jpeg"):
        raw_rows = [row for row in scored_rows if is_raw_filename(row[2].get("original_file_name"))]
        jpeg_rows = [row for row in scored_rows if is_jpeg_filename(row[2].get("original_file_name"))]
        if raw_rows and jpeg_rows:
            if pref == "raw":
                non_raw = [row for row in scored_rows if not is_raw_filename(row[2].get("original_file_name"))]
                scored_rows = [*raw_rows, *non_raw]
                pref_reason = "Preferred RAW primary (--prefer-raw)"
            else:
                non_jpeg = [row for row in scored_rows if not is_jpeg_filename(row[2].get("original_file_name"))]
                scored_rows = [*jpeg_rows, *non_jpeg]
                pref_reason = "Preferred JPEG primary (--prefer-jpeg)"

    winner_subj = float(scored_rows[0][2].get("sharpness_subject") or 0.0)
    winner_pixels = int(scored_rows[0][2].get("width") or 0) * int(
        scored_rows[0][2].get("height") or 0
    )

    ranked: list[BurstMemberRecord] = []
    for rank, (score, asset_id, m, eye_info) in enumerate(scored_rows, start=1):
        reasons = _build_member_reasons(
            m,
            rank=rank,
            winner_subj=winner_subj,
            winner_pixels=winner_pixels,
            eye_info=eye_info,
        )
        if rank == 1 and pref_reason:
            reasons.append(pref_reason)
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
    eye_info: dict[str, Any] | None = None,
) -> list[str]:
    reasons: list[str] = []
    info = eye_info or summarize_member_eyes(member)
    subj = float(member.get("sharpness_subject") or 0.0)
    face_count = int(info["face_count"])
    blink = bool(info["any_blink"])
    blinking_count = int(info["blinking_count"])
    ear_min = info["worst_ear"]
    worst_open = float(info["worst_eyes_open"])
    exposure = str(member.get("exposure_flag") or "ok")
    pixels = int(member.get("width") or 0) * int(member.get("height") or 0)

    if rank == 1:
        reasons.append("KEEP #1 best frame")
        if face_count > 0 and not blink:
            if face_count >= 2:
                if ear_min is not None:
                    reasons.append(f"All {face_count} eyes open (worst EAR {ear_min:.2f})")
                else:
                    reasons.append(f"All {face_count} eyes open (worst {worst_open:.2f})")
            elif ear_min is not None:
                reasons.append(f"Eyes open (EAR {ear_min:.2f})")
            else:
                reasons.append("Eyes open")
        if winner_subj > 0:
            reasons.append(f"Subject sharpness {subj:.0f}")
        if member.get("is_favorite"):
            reasons.append("Immich favorite")
        return reasons

    if blink:
        if face_count >= 2:
            if ear_min is not None:
                reasons.append(
                    f"Blink detected ({blinking_count}/{face_count} person(s), worst EAR {ear_min:.2f})"
                )
            else:
                reasons.append(f"Blink detected ({blinking_count}/{face_count} person(s))")
        elif ear_min is not None:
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


def needs_tier2_tiebreaker(
    group: BurstGroupRecord,
    *,
    score_gap_threshold: float = TIER2_TIEBREAKER_SCORE_GAP,
) -> tuple[bool, float]:
    """Return (should_invoke, score_gap), gating strictly on top-2 score_gap < threshold."""
    if len(group.members) < 2:
        return False, float("inf")
    gap = max(0.0, float(group.members[0].composite_score - group.members[1].composite_score))
    return (gap < float(score_gap_threshold)), round(gap, 4)


def apply_tier2_tiebreaker_to_group(
    group: BurstGroupRecord, tiebreaker_result: Any
) -> BurstGroupRecord:
    """Attach Tier-2 tiebreaker diagnostics and swap top-2 ranks deterministically when needed."""
    tb_dict = (
        tiebreaker_result.to_dict()
        if hasattr(tiebreaker_result, "to_dict")
        else dict(tiebreaker_result)
    )
    if len(group.members) < 2 or not tb_dict.get("applied"):
        return BurstGroupRecord(
            group_id=group.group_id,
            source=group.source,
            winner_asset_id=group.winner_asset_id,
            members=list(group.members),
            dismissed=group.dismissed,
            tiebreaker=tb_dict,
            composite=group.composite,
        )

    metrics = tb_dict.get("metrics") or {}
    swapped = bool(tb_dict.get("swapped"))
    first = group.members[0]
    second = group.members[1]
    rest = list(group.members[2:])

    if swapped:
        win_m = metrics.get(second.asset_id) or {}
        los_m = metrics.get(first.asset_id) or {}
        win_note = (
            f"Tier-2 full-res ROI focus winner "
            f"(Tenengrad {float(win_m.get('tenengrad', 0.0)):.0f}, "
            f"PSF {float(win_m.get('psf_blur_width', 0.0)):.2f}px)"
        )
        los_note = (
            f"Tier-2 full-res ROI softer focus "
            f"(Tenengrad {float(los_m.get('tenengrad', 0.0)):.0f}, "
            f"PSF {float(los_m.get('psf_blur_width', 0.0)):.2f}px)"
        )
        promoted_reasons = ["KEEP #1 best frame", win_note] + [
            r for r in second.reasons if r != "KEEP #1 best frame" and not r.startswith("Near-duplicate")
        ]
        demoted_reasons = [los_note] + [
            r for r in first.reasons if r != "KEEP #1 best frame"
        ]
        new_members = [
            BurstMemberRecord(
                asset_id=second.asset_id,
                rank=1,
                composite_score=second.composite_score,
                is_winner=True,
                is_user_override=False,
                reasons=promoted_reasons,
            ),
            BurstMemberRecord(
                asset_id=first.asset_id,
                rank=2,
                composite_score=first.composite_score,
                is_winner=False,
                is_user_override=False,
                reasons=demoted_reasons,
            ),
            *rest,
        ]
        new_winner_id = second.asset_id
    else:
        win_m = metrics.get(first.asset_id) or {}
        win_note = (
            f"Tier-2 full-res ROI focus confirmed "
            f"(Tenengrad {float(win_m.get('tenengrad', 0.0)):.0f}, "
            f"PSF {float(win_m.get('psf_blur_width', 0.0)):.2f}px)"
        )
        new_members = [
            BurstMemberRecord(
                asset_id=first.asset_id,
                rank=first.rank,
                composite_score=first.composite_score,
                is_winner=first.is_winner,
                is_user_override=first.is_user_override,
                reasons=[*first.reasons, win_note],
            ),
            second,
            *rest,
        ]
        new_winner_id = group.winner_asset_id

    return BurstGroupRecord(
        group_id=group.group_id,
        source=group.source,
        winner_asset_id=new_winner_id,
        members=new_members,
        dismissed=group.dismissed,
        tiebreaker=tb_dict,
        composite=group.composite,
    )


def plan_best_eyes_composite(
    group: BurstGroupRecord,
    asset_lookup: dict[str, dict[str, Any]],
    *,
    open_threshold: float = _EYES_OPEN_THRESHOLD,
) -> tuple[str, list[str]] | None:
    """Identify (base_asset_id, donor_asset_ids) when base frame has a blink fixable by burst donors."""
    if len(group.members) < 2:
        return None
    base_id = group.winner_asset_id
    base_row = asset_lookup.get(base_id)
    if not base_row:
        return None
    base_qa = base_row.get("face_qa") or []
    if not isinstance(base_qa, list) or not base_qa:
        return None
    base_eye = summarize_member_eyes(base_row, open_threshold=open_threshold)
    if base_eye["all_eyes_open"]:
        return None

    donor_ids: list[str] = []
    for member in group.members:
        if member.asset_id == base_id:
            continue
        row = asset_lookup.get(member.asset_id)
        if not row:
            continue
        qa = row.get("face_qa") or []
        if not isinstance(qa, list) or not qa:
            continue
        # Any donor containing at least one open-eyed face is a viable candidate.
        if any(
            isinstance(f, dict)
            and not bool(f.get("blink_detected"))
            and float(f.get("eyes_open_score") or 0.0) >= open_threshold
            for f in qa
        ):
            donor_ids.append(member.asset_id)

    return (base_id, donor_ids) if donor_ids else None
