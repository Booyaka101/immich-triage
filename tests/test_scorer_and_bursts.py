"""Tests for GPU/CV photo triage scoring and burst duplicate ranking."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np

from immich_triage.bursts import cluster_and_rank_bursts
from immich_triage.client import DuplicateGroup, ExifInfo, ImmichAsset
from immich_triage.config import resolve_settings
from immich_triage.scorer import (
    _CLIP_CACHE,
    _FACE_LANDMARKER_CACHE,
    _ONNX_SESSION_CACHE,
    FaceAnalyzer,
    PhotoScorer,
    _classify_junk,
    normalize_primary_face_bbox,
    release_cached_models,
)
from tests.fixtures import (
    make_black_pocket_jpeg,
    make_bokeh_flower_jpeg,
    make_meme_jpeg,
    make_motion_blurred_jpeg,
    make_overexposed_jpeg,
    make_portrait_array,
    make_receipt_jpeg,
    make_screenshot_jpeg,
    make_sharp_portrait_jpeg,
)

REPO_MODEL_CACHE = Path(__file__).resolve().parent.parent / ".triage-data" / "models"


def _test_model_cache_dir() -> Path:
    if (REPO_MODEL_CACHE / "face_landmarker.task").exists():
        return REPO_MODEL_CACHE
    cache_dir = Path(tempfile.gettempdir()) / "immich-triage-test-models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _make_asset(
    asset_id: str,
    file_name: str,
    *,
    make: str | None = "Apple",
    model: str | None = "iPhone 15 Pro",
    width: int = 720,
    height: int = 720,
    file_created_at: str = "2026-10-15T10:00:00.000Z",
) -> ImmichAsset:
    return ImmichAsset(
        id=asset_id,
        type="IMAGE",
        original_file_name=file_name,
        original_path=f"/library/{file_name}",
        created_at=file_created_at,
        file_created_at=file_created_at,
        updated_at="2026-10-15T10:01:00.000Z",
        width=width,
        height=height,
        exif_info=ExifInfo(make=make, model=model, file_size_in_bytes=350_000),
    )


def test_scorer_classifies_fixtures_and_protects_bokeh(tmp_path: Path) -> None:
    cache_dir = _test_model_cache_dir()
    settings = resolve_settings(data_dir=tmp_path / "data")
    settings.face_model_path = cache_dir / "face_landmarker.task"
    settings.onnx_face_model_path = cache_dir / "face_detection_yunet_2026may.onnx"
    scorer = PhotoScorer(settings, allow_face_model_download=True)
    try:
        items = [
            (_make_asset("sharp_open", "IMG_001.jpg"), make_sharp_portrait_jpeg(eyes_open=True)),
            (
                _make_asset("sharp_bokeh", "IMG_002.jpg", make="Sony", model="A7IV"),
                make_sharp_portrait_jpeg(eyes_open=True, bokeh_bg=True),
            ),
            (
                _make_asset("bokeh_flower", "IMG_003.jpg", make="Sony", model="A7IV", width=800, height=600),
                make_bokeh_flower_jpeg(),
            ),
            (_make_asset("blink", "IMG_004.jpg"), make_sharp_portrait_jpeg(eyes_open=False)),
            (_make_asset("blur", "IMG_005.jpg"), make_motion_blurred_jpeg()),
            (_make_asset("black", "IMG_006.jpg", width=640, height=480), make_black_pocket_jpeg()),
            (_make_asset("overexp", "IMG_007.jpg", width=640, height=480), make_overexposed_jpeg()),
            (
                _make_asset("meme", "IMG-20261015-WA0001.jpg", make=None, model=None),
                make_meme_jpeg(),
            ),
            (
                _make_asset("screenshot", "Screenshot_20261015.png", make=None, model=None, width=1080, height=2340),
                make_screenshot_jpeg(),
            ),
            (
                _make_asset("receipt", "receipt.jpg", width=640, height=960),
                make_receipt_jpeg(),
            ),
            (_make_asset("corrupt", "broken.jpg"), b"not-a-valid-jpeg"),
        ]

        records, errors = scorer.score_batch(items)
        assert len(errors) == 1 and errors[0][0] == "corrupt"
        by_id = {r.asset_id: r for r in records}

        assert by_id["sharp_open"].junk_category is None
        assert by_id["sharp_bokeh"].junk_category is None
        assert by_id["sharp_bokeh"].sharpness_subject > by_id["sharp_bokeh"].sharpness_global * 2.0

        assert by_id["bokeh_flower"].junk_category is None
        assert by_id["bokeh_flower"].blink_detected is False
        assert by_id["bokeh_flower"].sharpness_subject > by_id["bokeh_flower"].sharpness_global * 4.0

        if by_id["sharp_open"].face_count > 0 and by_id["blink"].face_count > 0:
            assert by_id["sharp_open"].blink_detected is False
            assert by_id["blink"].blink_detected is True
            assert by_id["sharp_open"].eyes_open_score > by_id["blink"].eyes_open_score
            for key in ("sharp_open", "blink"):
                rec = by_id[key]
                assert rec.face_x is not None and 0.0 <= rec.face_x <= 1.0
                assert rec.face_y is not None and 0.0 <= rec.face_y <= 1.0
                assert rec.face_w is not None and 0.0 < rec.face_w <= 1.0
                assert rec.face_h is not None and 0.0 < rec.face_h <= 1.0
                assert rec.face_x + rec.face_w <= 1.000001
                assert rec.face_y + rec.face_h <= 1.000001

        assert by_id["black"].face_count == 0
        assert (
            by_id["black"].face_x is None
            and by_id["black"].face_y is None
            and by_id["black"].face_w is None
            and by_id["black"].face_h is None
        )
        assert by_id["bokeh_flower"].face_count == 0
        assert by_id["bokeh_flower"].face_x is None

        assert by_id["blur"].junk_category == "blurry"
        assert by_id["blur"].sharpness_subject < by_id["sharp_open"].sharpness_subject * 0.2

        assert by_id["black"].exposure_flag == "underexposed"
        assert by_id["black"].junk_category == "underexposed"
        assert by_id["overexp"].exposure_flag == "overexposed"
        assert by_id["overexp"].junk_category == "overexposed"

        assert by_id["meme"].meme_score >= 0.80
        assert by_id["meme"].junk_category == "meme"

        assert by_id["screenshot"].screenshot_score >= 0.72
        assert by_id["screenshot"].junk_category == "screenshot"

        assert by_id["receipt"].exposure_flag == "ok"
        assert by_id["receipt"].receipt_score >= 0.72
        assert by_id["receipt"].junk_category == "receipt"
    finally:
        scorer.close()


def test_burst_clustering_and_ranking_crowns_sharp_eyes_open(tmp_path: Path) -> None:
    cache_dir = _test_model_cache_dir()
    settings = resolve_settings(data_dir=tmp_path / "data")
    settings.face_model_path = cache_dir / "face_landmarker.task"
    settings.onnx_face_model_path = cache_dir / "face_detection_yunet_2026may.onnx"
    scorer = PhotoScorer(settings, allow_face_model_download=True)
    try:
        items = [
            (
                _make_asset("b-sharp", "IMG_101.jpg", file_created_at="2026-10-15T12:00:00.000Z"),
                make_sharp_portrait_jpeg(eyes_open=True),
            ),
            (
                _make_asset("b-blink", "IMG_102.jpg", file_created_at="2026-10-15T12:00:01.000Z"),
                make_sharp_portrait_jpeg(eyes_open=False),
            ),
            (
                _make_asset("b-blur1", "IMG_103.jpg", file_created_at="2026-10-15T12:00:02.000Z"),
                make_motion_blurred_jpeg(21),
            ),
            (
                _make_asset("b-blur2", "IMG_104.jpg", file_created_at="2026-10-15T12:00:03.000Z"),
                make_motion_blurred_jpeg(29),
            ),
            # Timestamp+CLIP burst pair (no Immich duplicate entry)
            (
                _make_asset("t-1", "IMG_201.jpg", file_created_at="2026-10-15T13:00:00.000Z"),
                make_bokeh_flower_jpeg(),
            ),
            (
                _make_asset("t-2", "IMG_202.jpg", file_created_at="2026-10-15T13:00:04.000Z"),
                make_bokeh_flower_jpeg(),
            ),
            # Distant timestamp photo should not merge into t-1/t-2
            (
                _make_asset("solo", "IMG_301.jpg", file_created_at="2026-10-15T13:05:00.000Z"),
                make_bokeh_flower_jpeg(),
            ),
        ]
        records, _ = scorer.score_batch(items)
    finally:
        scorer.close()

    asset_map = {a.id: a for a, _ in items}
    scored_dicts = [
        {
            "id": r.asset_id,
            "file_created_at": asset_map[r.asset_id].file_created_at,
            "exif_make": asset_map[r.asset_id].exif_info.make,
            "exif_model": asset_map[r.asset_id].exif_info.model,
            "width": 720,
            "height": 720,
            "file_size_bytes": 350_000,
            "is_favorite": False,
            "visibility": "timeline",
            "sharpness_subject": r.sharpness_subject,
            "sharpness_global": r.sharpness_global,
            "face_count": r.face_count,
            "eyes_open_score": r.eyes_open_score,
            "blink_detected": r.blink_detected,
            "ear_min": r.ear_min,
            "clip_quality_score": r.clip_quality_score,
            "exposure_flag": r.exposure_flag,
            "junk_category": r.junk_category,
            "clip_embedding": r.clip_embedding.astype(np.float32),
        }
        for r in records
    ]

    dup_group = DuplicateGroup(
        duplicate_id="dup-burst-1",
        assets=[asset_map["b-sharp"], asset_map["b-blink"], asset_map["b-blur1"], asset_map["b-blur2"]],
        suggested_keep_asset_ids=["b-blur1"],  # Intentionally wrong server suggestion to prove CV ranking overrides it
    )

    groups = cluster_and_rank_bursts(
        scored_dicts, [dup_group], window_seconds=10.0, clip_threshold=0.82
    )
    assert len(groups) == 2

    dup_res = next(g for g in groups if g.group_id == "dup:dup-burst-1")
    assert dup_res.winner_asset_id == "b-sharp"
    assert [m.asset_id for m in dup_res.members][:2] == ["b-sharp", "b-blink"]

    ts_res = next(g for g in groups if g.source == "timestamp_clip")
    assert sorted(m.asset_id for m in ts_res.members) == ["t-1", "t-2"]


def test_onnx_yunet_fallback_detects_faces_and_blinks() -> None:
    onnx_model_path = _test_model_cache_dir() / "face_detection_yunet_2026may.onnx"
    analyzer = FaceAnalyzer(
        model_path=None,
        onnx_model_path=onnx_model_path,
        face_backend="onnx",
        allow_download=True,
    )
    assert analyzer.active_backend == "onnxruntime"
    try:
        open_rgb = make_portrait_array(eyes_open=True)
        open_gray = cv2.cvtColor(open_rgb, cv2.COLOR_RGB2GRAY)
        blink_rgb = make_portrait_array(eyes_open=False)
        blink_gray = cv2.cvtColor(blink_rgb, cv2.COLOR_RGB2GRAY)

        res_open = analyzer.analyze(open_rgb, open_gray)
        res_blink = analyzer.analyze(blink_rgb, blink_gray)

        assert res_open.backend == "onnxruntime"
        assert res_open.face_count >= 1
        assert res_open.blink_detected is False
        assert res_blink.face_count >= 1
        assert res_blink.blink_detected is True
        assert res_open.eyes_open_score > res_blink.eyes_open_score
    finally:
        analyzer.close()


def test_classify_junk_threshold_and_allow_camera_regression(tmp_path: Path) -> None:
    settings = resolve_settings(data_dir=tmp_path / "data", meme_threshold=0.95, junk_threshold=0.72)
    # High meme_score below meme_threshold must not mask screenshot_score passing junk_threshold.
    cat, score, _ = _classify_junk(
        settings=settings,
        sharp_subj=120.0,
        clip_q=0.75,
        exposure_flag="ok",
        dark_ratio=0.01,
        bright_ratio=0.01,
        meme_score=0.85,
        screenshot_score=0.82,
        receipt_score=0.05,
        document_score=0.05,
        probs={"meme": 0.55, "screenshot": 0.50, "receipt": 0.05, "document": 0.05},
        heuristics={
            "no_camera_exif": True,
            "is_whatsapp": False,
            "is_screenshot_name": True,
            "is_screenshot_aspect": True,
        },
        camera_allowed=False,
    )
    assert cat == "screenshot" and abs(score - 0.82) < 1e-6

    # Allowlisted camera suppresses meme/screenshot/document classification.
    cat_allowed, score_allowed, _ = _classify_junk(
        settings=settings,
        sharp_subj=120.0,
        clip_q=0.75,
        exposure_flag="ok",
        dark_ratio=0.01,
        bright_ratio=0.01,
        meme_score=0.85,
        screenshot_score=0.82,
        receipt_score=0.05,
        document_score=0.05,
        probs={"meme": 0.55, "screenshot": 0.50, "receipt": 0.05, "document": 0.05},
        heuristics={
            "no_camera_exif": False,
            "is_whatsapp": False,
            "is_screenshot_name": False,
            "is_screenshot_aspect": False,
        },
        camera_allowed=True,
    )
    assert cat_allowed is None and score_allowed == 0.0


def test_normalize_primary_face_bbox_clamping_and_zero_faces() -> None:
    assert normalize_primary_face_bbox([], 1000, 800) is None
    assert normalize_primary_face_bbox([(100, 100, 100, 200)], 1000, 800) is None
    assert normalize_primary_face_bbox([(100, 100, 200, 200)], 0, 800) is None

    # Selects largest face among multiple boxes and normalizes to [0.0, 1.0]
    boxes = [
        (50, 50, 150, 150),       # 100x100 = 10_000
        (200, 100, 600, 500),     # 400x400 = 160_000 (largest)
        (700, 200, 850, 350),     # 150x150 = 22_500
    ]
    bbox = normalize_primary_face_bbox(boxes, 1000, 800)
    assert bbox == (0.2, 0.125, 0.4, 0.5)

    # Clamps out-of-frame pixel coordinates into [0.0, 1.0]
    clamped = normalize_primary_face_bbox([(-40, -20, 1200, 900)], 1000, 800)
    assert clamped == (0.0, 0.0, 1.0, 1.0)

    # Inverted boxes and non-finite coordinates are safely ignored
    assert normalize_primary_face_bbox([(300, 300, 100, 100)], 1000, 800) is None
    non_finite = normalize_primary_face_bbox(
        [(float("nan"), 0, 200, 200), (100, 100, 300, 300)],  # type: ignore[list-item]
        1000,
        800,
    )
    assert non_finite == (0.1, 0.125, 0.2, 0.25)

    # Deterministic tie-breaking for equal-area faces: closest to image center regardless of order
    edge_box = (0, 0, 200, 200)
    center_box = (400, 300, 600, 500)
    assert normalize_primary_face_bbox([edge_box, center_box], 1000, 800) == (0.4, 0.375, 0.2, 0.25)
    assert normalize_primary_face_bbox([center_box, edge_box], 1000, 800) == (0.4, 0.375, 0.2, 0.25)


def test_release_cached_models_preserves_mediapipe_when_requested() -> None:
    class _DummyLandmarker:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    dummy_mp = _DummyLandmarker()
    _FACE_LANDMARKER_CACHE["dummy-key"] = (dummy_mp, object())
    _ONNX_SESSION_CACHE["dummy-onnx"] = (object(), "CPUExecutionProvider")
    _CLIP_CACHE[("ViT-B-32", "test", "cpu")] = object()  # type: ignore[assignment]
    try:
        release_cached_models(include_mediapipe=False)
        assert dummy_mp.closed is False
        assert "dummy-key" in _FACE_LANDMARKER_CACHE
        assert "dummy-onnx" not in _ONNX_SESSION_CACHE
        assert ("ViT-B-32", "test", "cpu") not in _CLIP_CACHE
    finally:
        _FACE_LANDMARKER_CACHE.pop("dummy-key", None)
