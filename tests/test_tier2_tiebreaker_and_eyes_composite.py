"""Tests for Tier-2 full-res ROI focus tiebreaker, worst-person eyes-open ranking, and opt-in Poisson eyes composite."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from immich_triage.bursts import (
    TIER2_TIEBREAKER_SCORE_GAP,
    apply_tier2_tiebreaker_to_group,
    cluster_and_rank_bursts,
    needs_tier2_tiebreaker,
    rank_burst_members,
)
from immich_triage.cli import app as cli_app
from immich_triage.client import ImmichClient
from immich_triage.config import resolve_settings
from immich_triage.db import BurstGroupRecord, BurstMemberRecord, TriageDB
from immich_triage.pipeline import run_scan
from immich_triage.scorer import (
    FaceAnalyzer,
    FaceLandmarkQA,
    compare_fullres_focus_pair,
    composite_best_eyes,
    denormalize_face_qa_records,
    estimate_psf_blur_width,
    measure_roi_focus,
    normalize_face_qa_records,
)
from tests.fixtures import (
    make_bokeh_flower_jpeg,
    make_immich_asset_dto,
    make_motion_blurred_jpeg,
    make_portrait_array,
    make_sharp_portrait_jpeg,
)
from tests.mock_immich import MockImmichState, create_mock_immich_app

REPO_MODEL_CACHE = Path(__file__).resolve().parent.parent / ".triage-data" / "models"


def _encode_rgb_jpeg(rgb: np.ndarray, quality: int = 95) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _draw_synthetic_face(
    img: np.ndarray,
    cx: int,
    cy: int,
    *,
    eyes_open: bool,
    rng: np.random.Generator,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Draw a face with crisp eye details and return its normalized 5-point FaceLandmarkQA dict."""
    h, w = img.shape[:2]
    rx_face = int(round(88 * scale))
    ry_face = int(round(115 * scale))

    # Hair + skin oval with fine texture
    cv2.ellipse(img, (cx, cy - int(10 * scale)), (int(rx_face * 1.18), int(ry_face * 1.15)), 0, 0, 360, (44, 32, 26), -1)
    skin = np.zeros_like(img)
    cv2.ellipse(skin, (cx, cy + int(4 * scale)), (rx_face, ry_face), 0, 0, 360, (222, 180, 152), -1)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (cx, cy + int(4 * scale)), (rx_face, ry_face), 0, 0, 360, 255, -1)
    noise = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    textured = np.clip(skin.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img[mask > 0] = textured[mask > 0]

    eye_dx = int(round(34 * scale))
    eye_y = cy - int(round(16 * scale))
    le = (float(cx - eye_dx), float(eye_y))
    re = (float(cx + eye_dx), float(eye_y))
    nose = (float(cx), float(cy + int(round(16 * scale))))
    lm = (float(cx - int(round(22 * scale))), float(cy + int(round(48 * scale))))
    rm = (float(cx + int(round(22 * scale))), float(cy + int(round(48 * scale))))

    # Eyebrows
    cv2.line(img, (int(le[0] - 18 * scale), int(eye_y - 20 * scale)), (int(le[0] + 16 * scale), int(eye_y - 22 * scale)), (48, 34, 28), max(2, int(4 * scale)))
    cv2.line(img, (int(re[0] - 16 * scale), int(eye_y - 22 * scale)), (int(re[0] + 18 * scale), int(eye_y - 20 * scale)), (48, 34, 28), max(2, int(4 * scale)))

    # Eyes
    for ex_f, ey_f in (le, re):
        ex, ey = int(round(ex_f)), int(round(ey_f))
        if eyes_open:
            cv2.ellipse(img, (ex, ey), (int(16 * scale), int(9 * scale)), 0, 0, 360, (246, 246, 246), -1)
            cv2.circle(img, (ex, ey), max(3, int(6 * scale)), (56, 86, 134), -1)
            cv2.circle(img, (ex, ey), max(2, int(3 * scale)), (14, 14, 18), -1)
            cv2.circle(img, (ex - 2, ey - 2), 1, (255, 255, 255), -1)
            cv2.ellipse(img, (ex, ey), (int(16 * scale), int(9 * scale)), 0, 0, 360, (34, 24, 20), 2)
        else:
            cv2.line(
                img,
                (ex - int(15 * scale), ey + 1),
                (ex + int(15 * scale), ey + 1),
                (44, 30, 24),
                max(2, int(3 * scale)),
            )

    # Nose + mouth
    cv2.line(img, (cx, eye_y + int(6 * scale)), (cx - 4, int(nose[1])), (184, 142, 118), 2)
    cv2.ellipse(img, (cx, int(lm[1])), (int(24 * scale), int(8 * scale)), 0, 0, 180, (172, 82, 86), 3)

    bbox_px = (
        max(0, cx - int(rx_face * 1.15)),
        max(0, cy - int(ry_face * 1.15)),
        min(w, cx + int(rx_face * 1.15)),
        min(h, cy + int(ry_face * 1.15)),
    )
    qa_obj = FaceLandmarkQA(
        bbox=bbox_px,
        left_eye=le,
        right_eye=re,
        nose=nose,
        left_mouth=lm,
        right_mouth=rm,
        eyes_open_score=0.92 if eyes_open else 0.14,
        blink_detected=not eyes_open,
        ear=0.31 if eyes_open else 0.11,
    )
    return normalize_face_qa_records([qa_obj], w, h)[0]


def _make_two_person_scene(
    *,
    p1_open: bool,
    p2_open: bool,
    width: int = 960,
    height: int = 640,
    p2_offset: tuple[int, int] = (0, 0),
    p2_tilt_deg: float = 0.0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Create a synthetic two-person group photo and exact normalized 5-point face QA."""
    rng = np.random.default_rng(101)
    img = np.full((height, width, 3), (78, 102, 128), dtype=np.uint8)
    for y in range(0, height, 32):
        cv2.line(img, (0, y), (width, y), (88, 112, 138), 1)
    for x in range(0, width, 32):
        cv2.line(img, (x, 0), (x, height), (70, 94, 120), 1)

    p1_qa = _draw_synthetic_face(img, 280, 310, eyes_open=p1_open, rng=rng, scale=1.0)
    p2_cx = 680 + p2_offset[0]
    p2_cy = 310 + p2_offset[1]
    p2_qa = _draw_synthetic_face(img, p2_cx, p2_cy, eyes_open=p2_open, rng=rng, scale=1.0)

    if abs(p2_tilt_deg) > 1e-3:
        # Gently rotate the right half around Person 2's center to exercise landmark similarity alignment.
        rot_m = cv2.getRotationMatrix2D((float(p2_cx), float(p2_cy)), p2_tilt_deg, 1.0)
        rotated = cv2.warpAffine(img, rot_m, (width, height), borderMode=cv2.BORDER_REFLECT_101)
        img[:, width // 2 :] = rotated[:, width // 2 :]
        # Rotate Person 2's 5 landmarks accordingly
        for key in ("left_eye", "right_eye", "nose", "left_mouth", "right_mouth"):
            px = p2_qa[key][0] * width
            py = p2_qa[key][1] * height
            nx = rot_m[0, 0] * px + rot_m[0, 1] * py + rot_m[0, 2]
            ny = rot_m[1, 0] * px + rot_m[1, 1] * py + rot_m[1, 2]
            p2_qa[key] = [round(nx / width, 6), round(ny / height, 6)]

    p1_qa["person_index"] = 0
    p2_qa["person_index"] = 1
    return img, [p1_qa, p2_qa]


def _make_burst_group_with_gap(gap: float) -> BurstGroupRecord:
    return BurstGroupRecord(
        group_id="dup:test-gap",
        source="immich_duplicate",
        winner_asset_id="a-1",
        members=[
            BurstMemberRecord("a-1", 1, 80.0, True, False, ["KEEP #1 best frame"]),
            BurstMemberRecord("a-2", 2, round(80.0 - gap, 4), False, False, ["Near-duplicate frame"]),
            BurstMemberRecord("a-3", 3, 55.0, False, False, ["Softer subject"]),
        ],
    )


def test_tier2_tiebreaker_gating_strictly_below_8() -> None:
    assert TIER2_TIEBREAKER_SCORE_GAP == 8.0
    assert needs_tier2_tiebreaker(_make_burst_group_with_gap(0.0)) == (True, 0.0)
    assert needs_tier2_tiebreaker(_make_burst_group_with_gap(3.25)) == (True, 3.25)
    assert needs_tier2_tiebreaker(_make_burst_group_with_gap(7.99)) == (True, 7.99)
    assert needs_tier2_tiebreaker(_make_burst_group_with_gap(8.0)) == (False, 8.0)
    assert needs_tier2_tiebreaker(_make_burst_group_with_gap(15.0)) == (False, 15.0)

    solo = BurstGroupRecord("dup:solo", "immich_duplicate", "a-1", [BurstMemberRecord("a-1", 1, 80.0, True, False, [])])
    should_run, _ = needs_tier2_tiebreaker(solo)
    assert should_run is False

    # Passing corrupt bytes with score_gap >= 8 must NOT decode or raise because the gate short-circuits.
    skipped = compare_fullres_focus_pair(
        "a-1",
        b"not-an-image",
        "a-2",
        b"also-not-an-image",
        initial_score_gap=8.0,
    )
    assert skipped.applied is False
    assert skipped.swapped is False
    assert skipped.winner_asset_id == "a-1"
    assert "score_gap" in skipped.reason


def test_tenengrad_and_psf_sharpness_discriminate_sharp_vs_blurred_rois() -> None:
    sharp_rgb = make_portrait_array(width=1080, height=1080, eyes_open=True)
    blur_mild = cv2.GaussianBlur(sharp_rgb, (0, 0), sigmaX=2.2, sigmaY=2.2)
    blur_heavy = cv2.GaussianBlur(sharp_rgb, (0, 0), sigmaX=4.8, sigmaY=4.8)

    # 1. Eye-landmark ROI extraction
    face_qa = [
        {
            "person_index": 0,
            "bbox": [0.30, 0.24, 0.40, 0.50],
            "left_eye": [0.43, 0.47],
            "right_eye": [0.57, 0.47],
            "nose": [0.50, 0.52],
            "left_mouth": [0.45, 0.60],
            "right_mouth": [0.55, 0.60],
            "eyes_open_score": 0.92,
            "blink_detected": False,
            "ear": 0.30,
        }
    ]
    m_sharp = measure_roi_focus(sharp_rgb, face_qa=face_qa)
    m_mild = measure_roi_focus(blur_mild, face_qa=face_qa)
    m_heavy = measure_roi_focus(blur_heavy, face_qa=face_qa)

    assert m_sharp.roi_source == "eye_landmarks"
    assert len(m_sharp.roi_boxes) == 2
    assert m_sharp.tenengrad > m_mild.tenengrad > m_heavy.tenengrad
    assert m_sharp.psf_blur_width < m_mild.psf_blur_width < m_heavy.psf_blur_width
    assert m_sharp.psf_sharpness > m_mild.psf_sharpness > m_heavy.psf_sharpness
    assert m_sharp.focus_score > m_mild.focus_score > m_heavy.focus_score

    # 2. Contrast-invariance check for PSF blur width
    sharp_gray = cv2.cvtColor(sharp_rgb, cv2.COLOR_RGB2GRAY)[420:580, 400:680]
    low_contrast = (sharp_gray.astype(np.float32) * 0.45 + 60.0).astype(np.uint8)
    psf_orig, _ = estimate_psf_blur_width(sharp_gray)
    psf_lowc, _ = estimate_psf_blur_width(low_contrast)
    psf_blur, _ = estimate_psf_blur_width(cv2.GaussianBlur(sharp_gray, (0, 0), 3.0))
    assert abs(psf_orig - psf_lowc) < 0.25
    assert psf_blur > psf_orig * 1.8

    # 3. Face-box fallback ROI
    m_facebox = measure_roi_focus(sharp_rgb, normalized_face_bbox=(0.30, 0.24, 0.40, 0.50))
    assert m_facebox.roi_source == "face_box"
    assert m_facebox.focus_score > measure_roi_focus(blur_mild, normalized_face_bbox=(0.30, 0.24, 0.40, 0.50)).focus_score

    # 4. Salient/center fallback ROI (no faces) + deterministic tiebreak swap
    flower_sharp = make_bokeh_flower_jpeg()
    with Image.open(io.BytesIO(flower_sharp)) as pil_f:
        flower_arr = np.asarray(pil_f.convert("RGB"), dtype=np.uint8)
    flower_blur = _encode_rgb_jpeg(cv2.GaussianBlur(flower_arr, (0, 0), sigmaX=3.2, sigmaY=3.2))

    tb = compare_fullres_focus_pair(
        "frame-blur",
        flower_blur,
        "frame-sharp",
        flower_sharp,
        initial_score_gap=2.5,
    )
    assert tb.applied is True
    assert tb.swapped is True
    assert tb.winner_asset_id == "frame-sharp"
    assert tb.runner_up_asset_id == "frame-blur"
    assert tb.metrics["frame-sharp"]["roi_source"] == "salient_center"
    assert tb.metrics["frame-sharp"]["tenengrad"] > tb.metrics["frame-blur"]["tenengrad"]
    assert tb.metrics["frame-sharp"]["psf_blur_width"] < tb.metrics["frame-blur"]["psf_blur_width"]

    # Applying tiebreaker updates ranks, winner, and diagnostics cleanly
    group = BurstGroupRecord(
        group_id="dup:flower",
        source="immich_duplicate",
        winner_asset_id="frame-blur",
        members=[
            BurstMemberRecord("frame-blur", 1, 78.0, True, False, ["KEEP #1 best frame"]),
            BurstMemberRecord("frame-sharp", 2, 75.5, False, False, ["Near-duplicate frame"]),
        ],
    )
    updated = apply_tier2_tiebreaker_to_group(group, tb)
    assert updated.winner_asset_id == "frame-sharp"
    assert [m.asset_id for m in updated.members] == ["frame-sharp", "frame-blur"]
    assert updated.members[0].rank == 1 and updated.members[0].is_winner is True
    assert updated.members[1].rank == 2 and updated.members[1].is_winner is False
    assert any("Tier-2 full-res ROI focus winner" in r for r in updated.members[0].reasons)
    assert updated.tiebreaker is not None and updated.tiebreaker["swapped"] is True


def test_5point_face_qa_roundtrip_and_worst_person_eyes_open_ranking() -> None:
    # Verify 5-point landmark extraction on local ONNX YuNet model (no internet download)
    onnx_model = REPO_MODEL_CACHE / "face_detection_yunet_2026may.onnx"
    if onnx_model.exists():
        analyzer = FaceAnalyzer(
            model_path=None,
            onnx_model_path=onnx_model,
            face_backend="onnx",
            allow_download=False,
        )
        try:
            rgb = make_portrait_array(eyes_open=True)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            res = analyzer.analyze(rgb, gray)
            assert res.face_count >= 1
            assert len(res.face_qa) == res.face_count
            first = res.face_qa[0]
            assert first.left_eye[0] < first.right_eye[0]
            assert first.left_mouth[0] < first.right_mouth[0]
            norm = normalize_face_qa_records(res.face_qa, rgb.shape[1], rgb.shape[0])
            assert set(norm[0].keys()) >= {
                "person_index",
                "bbox",
                "left_eye",
                "right_eye",
                "nose",
                "left_mouth",
                "right_mouth",
                "eyes_open_score",
                "blink_detected",
                "ear",
            }
            denorm = denormalize_face_qa_records(norm, rgb.shape[1], rgb.shape[0])
            assert abs(denorm[0].left_eye[0] - first.left_eye[0]) < 1.0
            assert abs(denorm[0].nose[1] - first.nose[1]) < 1.0
        finally:
            analyzer.close()

    # Multi-person 3-face group burst: 1 person blinking must NEVER beat all-3-eyes-open frame,
    # even when the blinking frame is slightly sharper, marked favorite, and has a high mean eyes score.
    def _face(pidx: int, x_center: float, eyes_open: float, ear: float, blink: bool) -> dict[str, Any]:
        return {
            "person_index": pidx,
            "bbox": [x_center - 0.1, 0.25, 0.2, 0.4],
            "left_eye": [x_center - 0.04, 0.40],
            "right_eye": [x_center + 0.04, 0.40],
            "nose": [x_center, 0.47],
            "left_mouth": [x_center - 0.03, 0.55],
            "right_mouth": [x_center + 0.03, 0.55],
            "eyes_open_score": eyes_open,
            "ear": ear,
            "blink_detected": blink,
        }

    members = [
        {
            "id": "frame-one-blinked",
            "sharpness_subject": 152.0,
            "clip_quality_score": 0.88,
            "face_count": 3,
            # Deliberately optimistic frame-level average to prove per-person face_qa worst-person wins.
            "eyes_open_score": 0.72,
            "blink_detected": False,
            "ear_min": 0.25,
            "exposure_flag": "ok",
            "width": 4000,
            "height": 3000,
            "file_size_bytes": 5_000_000,
            "is_favorite": True,
            "face_qa": [
                _face(0, 0.22, 0.96, 0.33, False),
                _face(1, 0.50, 0.12, 0.11, True),
                _face(2, 0.78, 0.95, 0.32, False),
            ],
        },
        {
            "id": "frame-all-open",
            "sharpness_subject": 136.0,
            "clip_quality_score": 0.85,
            "face_count": 3,
            "eyes_open_score": 0.84,
            "blink_detected": False,
            "ear_min": 0.28,
            "exposure_flag": "ok",
            "width": 4000,
            "height": 3000,
            "file_size_bytes": 4_800_000,
            "is_favorite": False,
            "face_qa": [
                _face(0, 0.22, 0.88, 0.30, False),
                _face(1, 0.50, 0.84, 0.28, False),
                _face(2, 0.78, 0.89, 0.31, False),
            ],
        },
        {
            "id": "frame-missing-person",
            "sharpness_subject": 144.0,
            "clip_quality_score": 0.86,
            "face_count": 2,
            "eyes_open_score": 0.90,
            "blink_detected": False,
            "ear_min": 0.30,
            "exposure_flag": "ok",
            "width": 4000,
            "height": 3000,
            "file_size_bytes": 4_900_000,
            "is_favorite": False,
            "face_qa": [
                _face(0, 0.22, 0.91, 0.30, False),
                _face(1, 0.78, 0.90, 0.30, False),
            ],
        },
    ]

    ranked = rank_burst_members(members)
    assert ranked[0].asset_id == "frame-all-open"
    assert ranked[0].is_winner is True
    assert any("All 3 eyes open (worst EAR 0.28)" in r for r in ranked[0].reasons)

    blinked_rec = next(m for m in ranked if m.asset_id == "frame-one-blinked")
    assert blinked_rec.rank > 1
    assert any("1/3 person(s)" in r and "0.11" in r for r in blinked_rec.reasons)
    assert ranked[0].composite_score - blinked_rec.composite_score > 15.0

    # Also confirm cluster_and_rank_bursts produces identical winner ordering
    emb = np.ones(16, dtype=np.float32)
    for idx, m in enumerate(members):
        m["file_created_at"] = f"2026-10-20T10:00:0{idx}.000Z"
        m["visibility"] = "timeline"
        m["clip_embedding"] = emb
    groups = cluster_and_rank_bursts(members, window_seconds=10.0, clip_threshold=0.8)
    assert len(groups) == 1
    assert groups[0].winner_asset_id == "frame-all-open"


def test_opt_in_poisson_best_eyes_composite_opencv_and_numpy_fallback() -> None:
    # Base frame: Person 1 open, Person 2 blinking.
    # Donor frame: Person 1 blinking, Person 2 open (slightly shifted + tilted to exercise alignment).
    base_rgb, base_qa = _make_two_person_scene(p1_open=True, p2_open=False)
    donor_rgb, donor_qa = _make_two_person_scene(
        p1_open=False,
        p2_open=True,
        p2_offset=(4, -3),
        p2_tilt_deg=3.0,
    )

    # 1. Strictly opt-in: default enabled=False must be a total no-op
    disabled = composite_best_eyes(
        "base-1",
        base_rgb,
        base_qa,
        [("donor-2", donor_rgb, donor_qa)],
    )
    assert disabled.applied is False
    assert disabled.method == "none"
    assert disabled.image_rgb is None
    assert "disabled" in disabled.reason

    # 2. Already all-open base frame -> no-op even when enabled=True
    all_open_rgb, all_open_qa = _make_two_person_scene(p1_open=True, p2_open=True)
    no_need = composite_best_eyes(
        "open-1",
        all_open_rgb,
        all_open_qa,
        [("donor-2", donor_rgb, donor_qa)],
        enabled=True,
    )
    assert no_need.applied is False
    assert "already has all eyes open" in no_need.reason

    # 3. Both OpenCV seamlessClone and pure-NumPy Poisson fallback transplant ONLY Person 2's eyes
    for mode, expected_method in (("opencv", "cv2.seamlessClone"), ("numpy", "numpy_poisson")):
        res = composite_best_eyes(
            "base-1",
            base_rgb,
            base_qa,
            [("donor-2", donor_rgb, donor_qa)],
            enabled=True,
            blend_mode=mode,
        )
        assert res.applied is True
        assert res.method == expected_method
        assert res.donor_asset_ids == ["donor-2"]
        assert len(res.transplanted_faces) == 1
        assert res.transplanted_faces[0]["person_index"] == 1
        assert res.image_rgb is not None and res.image_rgb.shape == base_rgb.shape

        # Person 1's region (left half) must remain completely untouched
        assert np.array_equal(res.image_rgb[:, :460], base_rgb[:, :460])

        # Person 2's eye ROI must now contain bright open-eye sclera pixels absent in the closed-eye base
        h, w = base_rgb.shape[:2]
        p2_le_x = int(round(base_qa[1]["left_eye"][0] * w))
        p2_le_y = int(round(base_qa[1]["left_eye"][1] * h))
        base_eye_patch = base_rgb[p2_le_y - 12 : p2_le_y + 13, p2_le_x - 18 : p2_le_x + 19]
        comp_eye_patch = res.image_rgb[p2_le_y - 12 : p2_le_y + 13, p2_le_x - 18 : p2_le_x + 19]
        diff = np.abs(comp_eye_patch.astype(np.float32) - base_eye_patch.astype(np.float32)).mean()
        assert diff > 8.0
        # Open eye introduces bright sclera highlights (>225) that were not present on the closed-eye base line
        assert int((comp_eye_patch.mean(axis=2) > 225).sum()) > int((base_eye_patch.mean(axis=2) > 225).sum()) + 20


def test_poisson_eyes_composite_auto_falls_back_to_numpy_on_cv2_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_rgb, base_qa = _make_two_person_scene(p1_open=True, p2_open=False)
    donor_rgb, donor_qa = _make_two_person_scene(p1_open=False, p2_open=True)

    def _boom(*_args: Any, **_kwargs: Any) -> np.ndarray:
        raise cv2.error("simulated seamlessClone failure")

    monkeypatch.setattr(cv2, "seamlessClone", _boom)
    res = composite_best_eyes(
        "base-1",
        base_rgb,
        base_qa,
        [("donor-2", donor_rgb, donor_qa)],
        enabled=True,
        blend_mode="auto",
    )
    assert res.applied is True
    assert res.method == "numpy_poisson"
    assert res.image_rgb is not None and res.image_rgb.shape == base_rgb.shape
    assert np.array_equal(res.image_rgb[:, :460], base_rgb[:, :460])


@pytest.mark.asyncio
async def test_pipeline_tier2_strict_gating_swap_and_opt_in_eyes_composite(tmp_path: Path) -> None:
    # Build two bursts + one solo photo:
    # 1) Close burst (c1, c2, c3): identical sharp previews for c1 & c2 (score_gap ~ 0 < 8), blurry c3.
    #    At fullsize, c1 is blurred while c2 is razor sharp -> Tier-2 MUST fetch fullsize ONLY for c1 & c2 and promote c2!
    # 2) Clear burst (w1, w2): sharp open w1 vs heavily blurred w2 (score_gap >> 8) -> ZERO fullsize fetches!
    # 3) Solo non-burst asset (solo1): ZERO fullsize fetches!
    c1 = "60000000-0000-4000-8000-000000000001"
    c2 = "60000000-0000-4000-8000-000000000002"
    c3 = "60000000-0000-4000-8000-000000000003"
    w1 = "60000000-0000-4000-8000-000000000011"
    w2 = "60000000-0000-4000-8000-000000000012"
    solo1 = "60000000-0000-4000-8000-000000000021"

    preview_sharp = make_sharp_portrait_jpeg(eyes_open=True)
    preview_blur = make_motion_blurred_jpeg(27)
    full_sharp_arr = make_portrait_array(width=1200, height=1200, eyes_open=True)
    full_sharp_jpg = _encode_rgb_jpeg(full_sharp_arr)
    full_soft_jpg = _encode_rgb_jpeg(cv2.GaussianBlur(full_sharp_arr, (0, 0), sigmaX=3.6, sigmaY=3.6))

    state = MockImmichState(
        assets=[
            make_immich_asset_dto(c1, file_name="CLOSE_1.jpg", file_created_at="2026-10-20T10:00:00.000Z"),
            make_immich_asset_dto(c2, file_name="CLOSE_2.jpg", file_created_at="2026-10-20T10:00:01.000Z"),
            make_immich_asset_dto(c3, file_name="CLOSE_3.jpg", file_created_at="2026-10-20T10:00:02.000Z"),
            make_immich_asset_dto(w1, file_name="CLEAR_1.jpg", file_created_at="2026-10-20T11:00:00.000Z"),
            make_immich_asset_dto(w2, file_name="CLEAR_2.jpg", file_created_at="2026-10-20T11:00:01.000Z"),
            make_immich_asset_dto(solo1, file_name="SOLO_1.jpg", file_created_at="2026-10-20T12:00:00.000Z"),
        ],
        thumbnails={
            c1: preview_sharp,
            c2: preview_sharp,
            c3: preview_blur,
            w1: preview_sharp,
            w2: preview_blur,
            solo1: make_bokeh_flower_jpeg(),
        },
        fullsize_thumbnails={
            c1: full_soft_jpg,
            c2: full_sharp_jpg,
            c3: full_soft_jpg,
            w1: full_sharp_jpg,
            w2: full_soft_jpg,
            solo1: make_bokeh_flower_jpeg(),
        },
        duplicate_groups=[
            {"duplicateId": "close-burst", "assetIds": [c1, c2, c3]},
            {"duplicateId": "clear-burst", "assetIds": [w1, w2]},
        ],
    )

    settings = resolve_settings(data_dir=tmp_path / "tier2_data", device="cpu", offline=True)
    if (REPO_MODEL_CACHE / "face_landmarker.task").exists():
        settings.face_model_path = REPO_MODEL_CACHE / "face_landmarker.task"
    if (REPO_MODEL_CACHE / "face_detection_yunet_2026may.onnx").exists():
        settings.onnx_face_model_path = REPO_MODEL_CACHE / "face_detection_yunet_2026may.onnx"
    assert settings.best_eyes_composite is False
    assert settings.tier2_score_gap_threshold == 8.0

    async with ImmichClient(
        "http://mock.local",
        state.api_key,
        transport=httpx.ASGITransport(app=create_mock_immich_app(state)),
    ) as client:
        report = await run_scan(settings, dry_run=True, client_override=client)
        assert report.tier2_tiebreakers_run == 1
        assert report.tier2_swaps == 1
        assert report.composites_created == 0
        assert not settings.composites_dir.exists()

        # Verify STRICT gating: ONLY c1 & c2 were fetched at size=fullsize (and followed 302 -> original?)!
        fullsize_reqs = [
            path for _method, path, _body in state.recorded_requests if "size=fullsize" in path
        ]
        assert sorted(fullsize_reqs) == sorted(
            [
                f"/api/assets/{c1}/thumbnail?size=fullsize",
                f"/api/assets/{c2}/thumbnail?size=fullsize",
            ]
        )
        original_reqs = [
            path for _method, path, _body in state.recorded_requests if path.endswith("/original")
        ]
        assert sorted(original_reqs) == sorted(
            [
                f"/api/assets/{c1}/original",
                f"/api/assets/{c2}/original",
            ]
        )
        assert report.tier2_unavailable == 0
        assert report.tier2_eval_errors == 0

        by_gid = {b["group_id"]: b for b in report.burst_summaries}
        close_summary = by_gid["dup:close-burst"]
        clear_summary = by_gid["dup:clear-burst"]
        assert close_summary["winner_asset_id"] == c2
        assert close_summary["tiebreaker"]["applied"] is True
        assert close_summary["tiebreaker"]["swapped"] is True
        assert close_summary["tiebreaker"]["metrics"][c2]["focus_score"] > close_summary["tiebreaker"]["metrics"][c1]["focus_score"]
        assert clear_summary["winner_asset_id"] == w1
        assert clear_summary["tiebreaker"] is None

        # Verify SQLite persisted tiebreaker diagnostics cleanly
        async with TriageDB(settings.db_path) as db:
            db_bursts = await db.list_burst_groups()
            db_by_gid = {g["group_id"]: g for g in db_bursts["items"]}
            assert db_by_gid["dup:close-burst"]["winner_asset_id"] == c2
            assert db_by_gid["dup:close-burst"]["tiebreaker"]["swapped"] is True
            assert db_by_gid["dup:clear-burst"]["tiebreaker"] is None

        # Verify graceful fallback and explicit failure reporting when fullsize endpoint returns 404
        state.recorded_requests.clear()
        state.fullsize_status_code = 404
        rep_404 = await run_scan(settings, dry_run=True, client_override=client)
        assert rep_404.tier2_tiebreakers_run == 0
        assert rep_404.tier2_swaps == 0
        assert rep_404.tier2_unavailable == 1
        assert rep_404.tier2_eval_errors == 0
        assert any("Tier-2 focus tiebreaker skipped 1/1" in msg for msg in rep_404.errors)
        by_gid_404 = {b["group_id"]: b for b in rep_404.burst_summaries}
        assert by_gid_404["dup:close-burst"]["tiebreaker"]["applied"] is False

        # Verify HEIC burst where fullsize redirects 302 -> /api/assets/{id}/thumbnail?size=preview
        state.fullsize_status_code = None
        state.recorded_requests.clear()
        state.fullsize_thumbnails.clear()
        for asset in state.assets:
            if asset["id"] in (c1, c2):
                asset["originalFileName"] = asset["originalFileName"].replace(".jpg", ".HEIC")
        rep_heic = await run_scan(settings, dry_run=True, client_override=client)
        assert rep_heic.tier2_tiebreakers_run == 1
        assert rep_heic.tier2_unavailable == 0
        assert f"/api/assets/{c1}/thumbnail?size=preview" in [p for _, p, _ in state.recorded_requests]
        assert f"/api/assets/{c2}/thumbnail?size=preview" in [p for _, p, _ in state.recorded_requests]

    # Now test opt-in best-eyes composite end-to-end in run_scan with a 2-person burst where each frame has 1 blink
    g1 = "70000000-0000-4000-8000-000000000001"
    g2 = "70000000-0000-4000-8000-000000000002"
    img_g1, qa_g1 = _make_two_person_scene(p1_open=True, p2_open=False)
    img_g2, qa_g2 = _make_two_person_scene(p1_open=False, p2_open=True, p2_offset=(3, -2))
    jpg_g1 = _encode_rgb_jpeg(img_g1)
    jpg_g2 = _encode_rgb_jpeg(img_g2)

    comp_state = MockImmichState(
        assets=[
            make_immich_asset_dto(g1, file_name="GRP_1.jpg", width=960, height=640, file_created_at="2026-10-21T10:00:00.000Z"),
            make_immich_asset_dto(g2, file_name="GRP_2.jpg", width=960, height=640, file_created_at="2026-10-21T10:00:01.000Z"),
        ],
        thumbnails={g1: jpg_g1, g2: jpg_g2},
        duplicate_groups=[{"duplicateId": "group-eyes", "assetIds": [g1, g2]}],
    )
    comp_settings = resolve_settings(data_dir=tmp_path / "comp_data", device="cpu", offline=True)
    # Seed cached scores with explicit 5-point face_qa so the test is deterministic regardless of detector backend
    async with TriageDB(comp_settings.db_path) as db:
        from immich_triage.client import ImmichAsset
        from immich_triage.db import AssetScoreRecord

        await db.upsert_assets([ImmichAsset.from_api(a) for a in comp_state.assets])
        await db.upsert_scores(
            [
                AssetScoreRecord(
                    asset_id=g1,
                    model_key=comp_settings.model_key,
                    sharpness_subject=160.0,
                    sharpness_global=150.0,
                    face_count=2,
                    eyes_open_score=0.14,
                    blink_detected=True,
                    ear_min=0.11,
                    clip_quality_score=0.86,
                    luma_mean=128.0,
                    dark_clip_ratio=0.0,
                    bright_clip_ratio=0.0,
                    exposure_flag="ok",
                    meme_score=0.01,
                    screenshot_score=0.01,
                    receipt_score=0.01,
                    document_score=0.01,
                    junk_score=0.0,
                    junk_category=None,
                    junk_reasons=[],
                    composite_score=62.0,
                    asset_updated_at=comp_state.assets[0]["updatedAt"],
                    face_qa=qa_g1,
                ),
                AssetScoreRecord(
                    asset_id=g2,
                    model_key=comp_settings.model_key,
                    sharpness_subject=120.0,
                    sharpness_global=115.0,
                    face_count=2,
                    eyes_open_score=0.14,
                    blink_detected=True,
                    ear_min=0.11,
                    clip_quality_score=0.82,
                    luma_mean=128.0,
                    dark_clip_ratio=0.0,
                    bright_clip_ratio=0.0,
                    exposure_flag="ok",
                    meme_score=0.01,
                    screenshot_score=0.01,
                    receipt_score=0.01,
                    document_score=0.01,
                    junk_score=0.0,
                    junk_category=None,
                    junk_reasons=[],
                    composite_score=50.0,
                    asset_updated_at=comp_state.assets[1]["updatedAt"],
                    face_qa=qa_g2,
                ),
            ]
        )

    async with ImmichClient(
        "http://mock.local",
        comp_state.api_key,
        transport=httpx.ASGITransport(app=create_mock_immich_app(comp_state)),
    ) as client:
        # Default run_scan: opt-in composite stays disabled
        default_rep = await run_scan(comp_settings, dry_run=False, client_override=client)
        assert default_rep.composites_created == 0
        assert not comp_settings.composites_dir.exists()

        # Opt-in dry_run: plans composite without writing file
        dry_comp = await run_scan(
            comp_settings, dry_run=True, best_eyes_composite=True, client_override=client
        )
        assert dry_comp.composites_created == 1
        assert dry_comp.composite_results[0]["status"] == "would_create"
        assert not comp_settings.composites_dir.exists()

        # Opt-in live run: writes JPEG composite and persists metadata in SQLite
        live_comp = await run_scan(
            comp_settings, dry_run=False, best_eyes_composite=True, client_override=client
        )
        assert live_comp.composites_created == 1
        out_file = Path(live_comp.composite_results[0]["output_path"])
        assert out_file.exists() and out_file.stat().st_size > 1000
        assert live_comp.burst_summaries[0]["composite"]["applied"] is True
        assert live_comp.burst_summaries[0]["composite"]["donor_asset_ids"] == [g2]

        async with TriageDB(comp_settings.db_path) as db:
            bursts = await db.list_burst_groups()
            assert bursts["items"][0]["composite"]["applied"] is True
            assert bursts["items"][0]["composite"]["output_path"] == str(out_file)


def test_config_env_and_cli_flags_for_tier2_and_composite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMMICH_TRIAGE_TIER2_SCORE_GAP", "6.5")
    monkeypatch.setenv("IMMICH_TRIAGE_BEST_EYES_COMPOSITE", "1")
    s_env = resolve_settings(data_dir=tmp_path / "env_t2")
    assert s_env.tier2_score_gap_threshold == 6.5
    assert s_env.best_eyes_composite is True

    s_override = resolve_settings(
        data_dir=tmp_path / "env_t2",
        tier2_score_gap_threshold=9.0,
        best_eyes_composite=False,
    )
    assert s_override.tier2_score_gap_threshold == 9.0
    assert s_override.best_eyes_composite is False

    import re

    import typer.main

    runner = CliRunner()
    help_res = runner.invoke(
        cli_app,
        ["scan", "--help"],
        env={"COLUMNS": "240", "NO_COLOR": "1", "TERM": "dumb"},
    )
    assert help_res.exit_code == 0
    clean_out = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", help_res.stdout)
    assert "--tier2-score-gap" in clean_out

    click_cmd = typer.main.get_command(cli_app)
    scan_cmd = click_cmd.commands["scan"]
    option_names = {opt for param in scan_cmd.params for opt in (*param.opts, *param.secondary_opts)}
    assert "--tier2-score-gap" in option_names
    assert "--best-eyes-composite" in option_names
    assert "--no-best-eyes-composite" in option_names


def test_cli_scan_reports_tier2_unavailable_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from immich_triage import pipeline as pipeline_mod
    from immich_triage.pipeline import ScanReport

    async def _fake_scan(*_args: Any, **_kwargs: Any) -> ScanReport:
        return ScanReport(
            run_id="run-t2-fail",
            started_at="2027-01-02T00:00:00Z",
            finished_at="2027-01-02T00:00:01Z",
            total_images=4,
            newly_scored=0,
            cached_skipped=4,
            fetch_errors=0,
            decode_errors=0,
            burst_groups=2,
            burst_losers=2,
            junk_flagged=0,
            junk_by_category={},
            dry_run=True,
            tier2_tiebreakers_run=0,
            tier2_swaps=0,
            tier2_unavailable=2,
            tier2_eval_errors=0,
            errors=[
                "Tier-2 focus tiebreaker skipped 2/2 close burst(s): "
                "fullsize image unavailable (first error: Immich API error (404): Not found)."
            ],
        )

    monkeypatch.setattr(pipeline_mod, "run_scan", _fake_scan)
    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        ["scan", "--dry-run", "--data-dir", str(tmp_path / "cli_t2")],
        env={"COLUMNS": "240", "NO_COLOR": "1", "TERM": "dumb"},
    )
    assert res.exit_code == 0
    assert "Tier-2 ROI focus tiebreakers: 0 evaluated, 0 winner swap(s), 2 failed (fullsize unavailable)." in res.output
    assert "Tier-2 focus tiebreaker skipped 2/2 close burst(s)" in res.output
