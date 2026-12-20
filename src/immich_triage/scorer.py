"""Batched RTX 4090 GPU + computer vision triage scorer."""

from __future__ import annotations

import contextlib
import io
import math
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import open_clip
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from immich_triage.client import ImmichAsset
from immich_triage.config import TriageSettings
from immich_triage.db import AssetScoreRecord

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
YUNET_ONNX_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2026may.onnx"
)

_LEFT_EYE_IDX = (33, 160, 158, 133, 153, 144)
_RIGHT_EYE_IDX = (362, 385, 387, 263, 373, 380)
_NOSE_TIP_IDX = 1
_LEFT_MOUTH_IDX = 61
_RIGHT_MOUTH_IDX = 291

TIER2_TIEBREAKER_SCORE_GAP = 8.0

_WHATSAPP_RE = re.compile(r"(?i)(?:-wa\d+|whatsapp|[/\\]whatsapp\b)")
_SCREENSHOT_RE = re.compile(r"(?i)(?:screenshot|screen[_ -]?shot|screencap|screenclip|snip)")

_COMMON_SCREEN_SIZES = frozenset(
    {
        (1080, 1920),
        (1080, 2340),
        (1080, 2400),
        (1170, 2532),
        (1179, 2556),
        (1206, 2622),
        (1242, 2688),
        (1284, 2778),
        (1290, 2796),
        (1320, 2868),
        (1440, 3120),
        (1440, 3200),
        (1920, 1080),
        (2560, 1440),
        (3440, 1440),
        (3840, 2160),
    }
)

_QUALITY_POSITIVE_PROMPTS = [
    "a sharp in-focus high quality photograph",
    "a crisp detailed camera photo with clear focus",
    "a well-lit natural photograph",
]
_QUALITY_NEGATIVE_PROMPTS = [
    "a blurry out-of-focus photograph",
    "a motion blurred smeared camera photo",
    "an accidental shaky blurry low quality photo",
]

_CLASS_PROMPTS: dict[str, list[str]] = {
    "photo": [
        "a real-world camera photograph of people, landscapes, or everyday life",
        "an unedited natural photo captured by a smartphone or DSLR camera",
        "a candid photograph with no overlaid meme captions or user interface",
    ],
    "meme": [
        "an internet meme image with bold overlaid caption text",
        "a funny social media meme or reaction image shared in chat",
        "a humorous meme macro or joke graphic with text",
        "a WhatsApp forwarded meme picture with overlaid caption",
    ],
    "screenshot": [
        "a smartphone screen capture showing mobile app UI, icons, and text",
        "a chat conversation screenshot from WhatsApp, Telegram, or iMessage",
        "a computer desktop screenshot showing windows, menus, and buttons",
    ],
    "receipt": [
        "a photo or scan of a paper shopping receipt showing itemized prices and total",
        "a printed store invoice, bill, or thermal paper receipt",
    ],
    "document": [
        "a scanned paper document page filled with printed text",
        "a photograph of a printed form, letter, contract, or notes page",
    ],
}


@dataclass(slots=True)
class FaceLandmarkQA:
    """Per-person 5-point face/eye landmark and eye-openness QA record."""

    bbox: tuple[int, int, int, int]
    left_eye: tuple[float, float]
    right_eye: tuple[float, float]
    nose: tuple[float, float]
    left_mouth: tuple[float, float]
    right_mouth: tuple[float, float]
    eyes_open_score: float
    blink_detected: bool
    ear: float | None = None
    person_index: int = 0


@dataclass(slots=True)
class FaceAnalysisResult:
    face_count: int
    face_boxes: list[tuple[int, int, int, int]]
    eyes_open_score: float
    blink_detected: bool
    ear_min: float | None
    backend: str
    face_qa: list[FaceLandmarkQA] = field(default_factory=list)


def _clamp_norm(val: float) -> float:
    return round(max(0.0, min(1.0, float(val))), 6)


def _normalize_point(pt: tuple[float, float], width: int, height: int) -> list[float]:
    fw = float(max(1, width))
    fh = float(max(1, height))
    return [_clamp_norm(pt[0] / fw), _clamp_norm(pt[1] / fh)]


def normalize_face_qa_records(
    faces: list[FaceLandmarkQA], width: int, height: int
) -> list[dict[str, Any]]:
    """Serialize pixel-space FaceLandmarkQA items into normalized [0.0, 1.0] JSON-ready dicts."""
    if not faces or width <= 0 or height <= 0:
        return []
    fw = float(width)
    fh = float(height)
    records: list[dict[str, Any]] = []
    for idx, face in enumerate(faces):
        x1, y1, x2, y2 = face.bbox
        nx1 = _clamp_norm(x1 / fw)
        ny1 = _clamp_norm(y1 / fh)
        nx2 = _clamp_norm(x2 / fw)
        ny2 = _clamp_norm(y2 / fh)
        nw = round(max(0.0, nx2 - nx1), 6)
        nh = round(max(0.0, ny2 - ny1), 6)
        records.append(
            {
                "person_index": idx,
                "bbox": [nx1, ny1, nw, nh],
                "left_eye": _normalize_point(face.left_eye, width, height),
                "right_eye": _normalize_point(face.right_eye, width, height),
                "nose": _normalize_point(face.nose, width, height),
                "left_mouth": _normalize_point(face.left_mouth, width, height),
                "right_mouth": _normalize_point(face.right_mouth, width, height),
                "eyes_open_score": round(float(np.clip(face.eyes_open_score, 0.0, 1.0)), 4),
                "blink_detected": bool(face.blink_detected),
                "ear": round(float(face.ear), 4) if face.ear is not None else None,
            }
        )
    return records


def _denorm_point(raw: Any, width: int, height: int) -> tuple[float, float] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    try:
        x, y = float(raw[0]), float(raw[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    # Treat values in [0, 1.0001] as normalized coordinates; larger values as pixel coordinates.
    if 0.0 <= x <= 1.0001 and 0.0 <= y <= 1.0001:
        return (max(0.0, min(float(width), x * width)), max(0.0, min(float(height), y * height)))
    return (max(0.0, min(float(width), x)), max(0.0, min(float(height), y)))


def denormalize_face_qa_records(
    face_qa: list[dict[str, Any]] | list[FaceLandmarkQA] | None,
    width: int,
    height: int,
) -> list[FaceLandmarkQA]:
    """Convert normalized JSON face QA dicts (or FaceLandmarkQA objects) into pixel-space records."""
    if not face_qa or width <= 0 or height <= 0:
        return []
    out: list[FaceLandmarkQA] = []
    for idx, entry in enumerate(face_qa):
        if isinstance(entry, FaceLandmarkQA):
            out.append(entry)
            continue
        if not isinstance(entry, dict):
            continue
        le = _denorm_point(entry.get("left_eye"), width, height)
        re = _denorm_point(entry.get("right_eye"), width, height)
        if le is None or re is None:
            continue
        nose = _denorm_point(entry.get("nose"), width, height) or (
            (le[0] + re[0]) * 0.5,
            (le[1] + re[1]) * 0.5 + abs(re[0] - le[0]) * 0.45,
        )
        lm = _denorm_point(entry.get("left_mouth"), width, height) or (
            le[0] + (re[0] - le[0]) * 0.15,
            nose[1] + abs(re[0] - le[0]) * 0.45,
        )
        rm = _denorm_point(entry.get("right_mouth"), width, height) or (
            re[0] - (re[0] - le[0]) * 0.15,
            nose[1] + abs(re[0] - le[0]) * 0.45,
        )
        raw_bbox = entry.get("bbox")
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
            bx, by, bw, bh = (float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3]))
            if 0.0 <= bx <= 1.0001 and 0.0 <= by <= 1.0001 and 0.0 < bw <= 1.0001 and 0.0 < bh <= 1.0001:
                bbox = (
                    max(0, int(round(bx * width))),
                    max(0, int(round(by * height))),
                    min(width, int(round((bx + bw) * width))),
                    min(height, int(round((by + bh) * height))),
                )
            else:
                # Accept pixel (x1, y1, x2, y2) if x2 > x1 and y2 > y1, else (x, y, w, h)
                x2_px = bw if bw > bx else bx + bw
                y2_px = bh if bh > by else by + bh
                bbox = (
                    max(0, int(round(bx))),
                    max(0, int(round(by))),
                    min(width, int(round(x2_px))),
                    min(height, int(round(y2_px))),
                )
        else:
            iod = max(8.0, math.hypot(re[0] - le[0], re[1] - le[1]))
            cx = (le[0] + re[0]) * 0.5
            cy = (le[1] + re[1]) * 0.5 + iod * 0.35
            bbox = (
                max(0, int(round(cx - iod * 1.1))),
                max(0, int(round(cy - iod * 1.2))),
                min(width, int(round(cx + iod * 1.1))),
                min(height, int(round(cy + iod * 1.2))),
            )
        ear_raw = entry.get("ear")
        ear_val = float(ear_raw) if isinstance(ear_raw, (int, float)) and math.isfinite(ear_raw) else None
        raw_open = entry.get("eyes_open_score")
        if isinstance(raw_open, (int, float)) and math.isfinite(raw_open):
            eyes_open = float(np.clip(raw_open, 0.0, 1.0))
        elif ear_val is not None:
            eyes_open = float(np.clip((ear_val - 0.12) / 0.14, 0.0, 1.0))
        else:
            eyes_open = 0.5
        blink = bool(entry.get("blink_detected")) or (ear_val is not None and ear_val < 0.165)
        out.append(
            FaceLandmarkQA(
                bbox=bbox,
                left_eye=le,
                right_eye=re,
                nose=nose,
                left_mouth=lm,
                right_mouth=rm,
                eyes_open_score=eyes_open,
                blink_detected=blink,
                ear=ear_val,
                person_index=int(entry.get("person_index", idx)),
            )
        )
    return out


def _sort_face_qa_left_to_right(faces: list[FaceLandmarkQA]) -> list[FaceLandmarkQA]:
    ordered = sorted(
        faces,
        key=lambda f: ((f.bbox[0] + f.bbox[2]) * 0.5, (f.bbox[1] + f.bbox[3]) * 0.5),
    )
    for idx, f in enumerate(ordered):
        f.person_index = idx
    return ordered


def normalize_primary_face_bbox(
    face_boxes: list[tuple[int, int, int, int]],
    width: int,
    height: int,
) -> tuple[float, float, float, float] | None:
    """Normalize the largest `(x1, y1, x2, y2)` pixel face box to `(x, y, w, h)` in `[0.0, 1.0]`."""
    if not face_boxes or width <= 0 or height <= 0:
        return None
    fw_img = float(width)
    fh_img = float(height)
    img_cx = fw_img * 0.5
    img_cy = fh_img * 0.5
    best_box: tuple[float, float, float, float] | None = None
    best_rank: tuple[float, float, float, float] | None = None
    for x1, y1, x2, y2 in face_boxes:
        vals = (float(x1), float(y1), float(x2), float(y2))
        if not all(math.isfinite(v) for v in vals):
            continue
        cx1 = max(0.0, min(fw_img, vals[0]))
        cy1 = max(0.0, min(fh_img, vals[1]))
        cx2 = max(0.0, min(fw_img, vals[2]))
        cy2 = max(0.0, min(fh_img, vals[3]))
        bw = cx2 - cx1
        bh = cy2 - cy1
        if bw <= 0.0 or bh <= 0.0:
            continue
        area = bw * bh
        # Deterministic tie-breaking: largest area, then closest to image center, then top-left.
        dist_sq = ((cx1 + bw * 0.5) - img_cx) ** 2 + ((cy1 + bh * 0.5) - img_cy) ** 2
        rank = (area, -dist_sq, -cx1, -cy1)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_box = (cx1, cy1, bw, bh)
    if best_box is None:
        return None
    cx1, cy1, bw, bh = best_box
    nx = round(max(0.0, min(1.0, cx1 / fw_img)), 6)
    ny = round(max(0.0, min(1.0, cy1 / fh_img)), 6)
    nw = round(max(0.0, min(1.0 - nx, bw / fw_img)), 6)
    nh = round(max(0.0, min(1.0 - ny, bh / fh_img)), 6)
    if nw <= 0.0 or nh <= 0.0:
        return None
    return (nx, ny, nw, nh)


def _ensure_model_file(
    model_path: Path, url: str, *, min_bytes: int, allow_download: bool = True
) -> Path | None:
    if model_path.exists() and model_path.stat().st_size > min_bytes:
        return model_path
    if not allow_download:
        return None
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".tmp")
    try:
        with httpx.Client(follow_redirects=True, timeout=60.0) as client:
            resp = client.get(url)
            resp.raise_for_status()
            tmp_path.write_bytes(resp.content)
        tmp_path.replace(model_path)
        return model_path
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return None


def ensure_face_landmarker_model(model_path: Path, *, allow_download: bool = True) -> Path | None:
    """Ensure MediaPipe face_landmarker.task exists locally, downloading once if permitted."""
    return _ensure_model_file(
        model_path, FACE_LANDMARKER_URL, min_bytes=100_000, allow_download=allow_download
    )


def ensure_onnx_face_model(model_path: Path, *, allow_download: bool = True) -> Path | None:
    """Ensure YuNet ONNX face model exists locally, downloading once if permitted."""
    return _ensure_model_file(
        model_path, YUNET_ONNX_URL, min_bytes=50_000, allow_download=allow_download
    )


def resolve_torch_device(requested: str = "auto") -> str:
    req = requested.strip().lower()
    if req == "cpu":
        return "cpu"
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested (--device cuda) but torch.cuda.is_available() is False.")
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _eye_aspect_ratio(
    landmarks: list[Any], indices: tuple[int, int, int, int, int, int], width: int, height: int
) -> float:
    pts = [
        np.array([landmarks[i].x * width, landmarks[i].y * height], dtype=np.float32)
        for i in indices
    ]
    vert_a = float(np.linalg.norm(pts[1] - pts[5]))
    vert_b = float(np.linalg.norm(pts[2] - pts[4]))
    horiz = float(np.linalg.norm(pts[0] - pts[3]))
    if horiz <= 1e-6:
        return 0.0
    return (vert_a + vert_b) / (2.0 * horiz)


_FACE_LOCK = threading.Lock()
_ONNX_LOCK = threading.Lock()
_FACE_LANDMARKER_CACHE: dict[str, tuple[Any, Any]] = {}
_ONNX_SESSION_CACHE: dict[str, tuple[Any, str]] = {}
_CLIP_CACHE: dict[tuple[str, str, str], ClipBatchEncoder] = {}


def _get_shared_face_landmarker(model_path: Path) -> tuple[Any, Any] | None:
    key = str(model_path.resolve())
    with _FACE_LOCK:
        if key in _FACE_LANDMARKER_CACHE:
            return _FACE_LANDMARKER_CACHE[key]
        # Import MediaPipe after open_clip/pyarrow to avoid Windows TxF WinError 6714.
        # Keep one shared landmarker per model path; closing and recreating triggers 0xc0000008 on Windows.
        os.environ.setdefault("GLOG_minloglevel", "2")
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=5,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
            output_face_blendshapes=True,
        )
        landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        _FACE_LANDMARKER_CACHE[key] = (landmarker, mp)
        return landmarker, mp


def _get_shared_onnx_session(model_path: Path) -> tuple[Any, str] | None:
    key = str(model_path.resolve())
    with _ONNX_LOCK:
        if key in _ONNX_SESSION_CACHE:
            return _ONNX_SESSION_CACHE[key]
        import onnxruntime as ort

        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        if not providers:
            providers = ["CPUExecutionProvider"]
        session = ort.InferenceSession(str(model_path), providers=providers)
        active = session.get_providers()[0] if session.get_providers() else "CPUExecutionProvider"
        _ONNX_SESSION_CACHE[key] = (session, active)
        return session, active


def release_cached_models(*, include_mediapipe: bool = False) -> None:
    """Release cached CLIP and ONNX sessions, optionally closing MediaPipe on exit."""
    if include_mediapipe:
        with _FACE_LOCK:
            for landmarker, _mp in list(_FACE_LANDMARKER_CACHE.values()):
                with contextlib.suppress(Exception):
                    landmarker.close()
            _FACE_LANDMARKER_CACHE.clear()
    with _ONNX_LOCK:
        _ONNX_SESSION_CACHE.clear()
    _CLIP_CACHE.clear()
    if torch.cuda.is_available():
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()


def _nms_boxes(
    boxes: list[tuple[Any, ...]],
    iou_threshold: float = 0.3,
) -> list[tuple[Any, ...]]:
    ordered = sorted(boxes, key=lambda item: item[0], reverse=True)
    kept: list[tuple[Any, ...]] = []
    for cand in ordered:
        _, cx1, cy1, cw, ch, *_ = cand
        cx2, cy2 = cx1 + cw, cy1 + ch
        c_area = max(1e-6, cw * ch)
        overlap = False
        for prev in kept:
            _, px1, py1, pw, ph, *_ = prev
            ix1 = max(cx1, px1)
            iy1 = max(cy1, py1)
            ix2 = min(cx2, px1 + pw)
            iy2 = min(cy2, py1 + ph)
            iw = max(0.0, ix2 - ix1)
            ih = max(0.0, iy2 - iy1)
            inter = iw * ih
            union = c_area + max(1e-6, pw * ph) - inter
            if union > 0 and (inter / union) > iou_threshold:
                overlap = True
                break
        if not overlap:
            kept.append(cand)
    return kept


class _OnnxYuNetFaceBackend:
    """YuNet ONNX face + 5-landmark detector executed on CUDAExecutionProvider or CPU."""

    def __init__(self, model_path: Path, eye_cascade: Any, eye_glass_cascade: Any) -> None:
        pair = _get_shared_onnx_session(model_path)
        if pair is None:
            raise RuntimeError("Failed to initialize ONNX Runtime session.")
        self.session, self.provider = pair
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self._eye_cascade = eye_cascade
        self._eye_glass_cascade = eye_glass_cascade

    def detect(self, rgb: np.ndarray, gray: np.ndarray) -> FaceAnalysisResult | None:
        h, w = rgb.shape[:2]
        scale = min(1.0, 640.0 / float(max(h, w)))
        sw = max(32, int(round(w * scale)))
        sh = max(32, int(round(h * scale)))
        resized = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
        pad_h = (32 - sh % 32) % 32
        pad_w = (32 - sw % 32) % 32
        bgr = cv2.copyMakeBorder(
            resized[:, :, ::-1], 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0
        )
        ph, pw = bgr.shape[:2]
        inp = bgr.astype(np.float32).transpose(2, 0, 1)[None, ...]

        with _ONNX_LOCK:
            raw_outs = self.session.run(None, {self.input_name: inp})
        outs = dict(zip(self.output_names, raw_outs, strict=True))

        raw_dets: list[tuple[Any, ...]] = []
        for stride in (8, 16, 32):
            cls_map = np.clip(outs[f"cls_{stride}"][0, :, 0], 0.0, 1.0)
            obj_map = np.clip(outs[f"obj_{stride}"][0, :, 0], 0.0, 1.0)
            scores = np.sqrt(cls_map * obj_map)
            mask = scores >= 0.55
            if not np.any(mask):
                continue
            gw, gh = pw // stride, ph // stride
            gy, gx = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
            anchors = np.stack([gx.ravel(), gy.ravel()], axis=1)[mask]
            bbox = outs[f"bbox_{stride}"][0][mask]
            kps = outs[f"kps_{stride}"][0][mask]
            sel_scores = scores[mask]
            for i in range(len(sel_scores)):
                cx = (anchors[i, 0] + bbox[i, 0]) * stride / scale
                cy = (anchors[i, 1] + bbox[i, 1]) * stride / scale
                bw = float(np.exp(bbox[i, 2]) * stride / scale)
                bh = float(np.exp(bbox[i, 3]) * stride / scale)
                kps5 = tuple(
                    (
                        float((anchors[i, 0] + kps[i, k_idx * 2]) * stride / scale),
                        float((anchors[i, 1] + kps[i, k_idx * 2 + 1]) * stride / scale),
                    )
                    for k_idx in range(5)
                )
                raw_dets.append((float(sel_scores[i]), cx - bw / 2.0, cy - bh / 2.0, bw, bh, kps5))

        kept = _nms_boxes(raw_dets, iou_threshold=0.3)[:5]
        if not kept:
            return None

        face_qa_list: list[FaceLandmarkQA] = []
        for _score, x1, y1, bw, bh, kps5 in kept:
            left_eye, right_eye, nose, left_mouth, right_mouth = kps5
            pad_x = int(bw * 0.12)
            pad_y = int(bh * 0.12)
            bx1 = max(0, int(x1) - pad_x)
            by1 = max(0, int(y1) - pad_y)
            bx2 = min(w, int(x1 + bw) + pad_x)
            by2 = min(h, int(y1 + bh) + pad_y)

            open_score, blinked = self._estimate_eye_openness(
                gray, int(x1), int(y1), bw, bh, left_eye, right_eye
            )
            face_qa_list.append(
                FaceLandmarkQA(
                    bbox=(bx1, by1, bx2, by2),
                    left_eye=left_eye,
                    right_eye=right_eye,
                    nose=nose,
                    left_mouth=left_mouth,
                    right_mouth=right_mouth,
                    eyes_open_score=open_score,
                    blink_detected=blinked,
                    ear=None,
                )
            )

        ordered_qa = _sort_face_qa_left_to_right(face_qa_list)
        boxes = [f.bbox for f in ordered_qa]
        eye_open_vals = [f.eyes_open_score for f in ordered_qa]
        any_blink = any(f.blink_detected for f in ordered_qa)

        return FaceAnalysisResult(
            face_count=len(boxes),
            face_boxes=boxes,
            eyes_open_score=min(eye_open_vals) if eye_open_vals else 0.65,
            blink_detected=any_blink,
            ear_min=None,
            backend="onnxruntime",
            face_qa=ordered_qa,
        )

    def _estimate_eye_openness(
        self,
        gray: np.ndarray,
        fx: int,
        fy: int,
        bw: float,
        bh: float,
        re: tuple[float, float],
        le: tuple[float, float],
    ) -> tuple[float, bool]:
        h, w = gray.shape[:2]
        rx = max(8, int(bw * 0.11))
        ry = max(6, int(bh * 0.07))
        ratios: list[float] = []
        for ex, ey in (re, le):
            px1, py1 = max(0, int(ex - rx)), max(0, int(ey - ry))
            px2, py2 = min(w, int(ex + rx)), min(h, int(ey + ry))
            patch = gray[py1:py2, px1:px2].astype(np.float32)
            if patch.size >= 16:
                gy_p = float(np.abs(cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)).mean())
                gx_p = float(np.abs(cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)).mean())
                ratios.append(gx_p / max(1e-3, gy_p))

        mean_ratio = float(sum(ratios) / len(ratios)) if ratios else 0.5
        ux1, uy1 = max(0, fx), max(0, fy)
        ux2, uy2 = min(w, int(fx + bw)), min(h, int(fy + bh * 0.6))
        upper = gray[uy1:uy2, ux1:ux2]
        min_eye = (max(10, int(bw * 0.08)), max(8, int(bh * 0.05)))
        eye_hits = 0
        if upper.size > 0:
            if self._eye_cascade is not None and not self._eye_cascade.empty():
                eye_hits = len(
                    self._eye_cascade.detectMultiScale(upper, 1.1, 3, minSize=min_eye)
                )
            if eye_hits == 0 and self._eye_glass_cascade is not None and not self._eye_glass_cascade.empty():
                eye_hits = len(
                    self._eye_glass_cascade.detectMultiScale(upper, 1.1, 3, minSize=min_eye)
                )

        grad_open = float(np.clip((mean_ratio - 0.20) / 0.40, 0.0, 1.0))
        cascade_open = min(1.0, eye_hits / 2.0)
        open_score = float(np.clip(0.65 * grad_open + 0.35 * cascade_open, 0.0, 1.0))
        blinked = (eye_hits == 0 and mean_ratio < 0.36) or (mean_ratio < 0.28)
        return open_score, blinked


class FaceAnalyzer:
    """Face, eye-openness, and blink detector (MediaPipe -> ONNX Runtime YuNet -> OpenCV Haar)."""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        onnx_model_path: Path | None = None,
        face_backend: str = "auto",
        allow_download: bool = True,
    ) -> None:
        self._landmarker: Any = None
        self._mp: Any = None
        self._onnx_backend: _OnnxYuNetFaceBackend | None = None
        self.model_loaded = False
        self.active_backend = "opencv_haar"

        cascades_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
        self._face_cascade = (
            cv2.CascadeClassifier(f"{cascades_dir}haarcascade_frontalface_default.xml")
            if cascades_dir
            else None
        )
        self._eye_cascade = (
            cv2.CascadeClassifier(f"{cascades_dir}haarcascade_eye.xml") if cascades_dir else None
        )
        self._eye_glass_cascade = (
            cv2.CascadeClassifier(f"{cascades_dir}haarcascade_eye_tree_eyeglasses.xml")
            if cascades_dir
            else None
        )

        req = face_backend.strip().lower()
        if req in ("auto", "mediapipe") and model_path is not None:
            resolved_model = ensure_face_landmarker_model(model_path, allow_download=allow_download)
            if resolved_model is not None:
                try:
                    pair = _get_shared_face_landmarker(resolved_model)
                    if pair is not None:
                        self._landmarker, self._mp = pair
                        self.model_loaded = True
                        self.active_backend = "mediapipe"
                except Exception:
                    self._landmarker = None
                    self._mp = None

        if not self.model_loaded and req in ("auto", "onnx") and onnx_model_path is not None:
            resolved_onnx = ensure_onnx_face_model(onnx_model_path, allow_download=allow_download)
            if resolved_onnx is not None:
                try:
                    self._onnx_backend = _OnnxYuNetFaceBackend(
                        resolved_onnx, self._eye_cascade, self._eye_glass_cascade
                    )
                    self.model_loaded = True
                    self.active_backend = "onnxruntime"
                except Exception:
                    self._onnx_backend = None

    def close(self) -> None:
        # Shared FaceLandmarker and ORT sessions stay alive for process lifetime on Windows.
        self._landmarker = None
        self._mp = None
        self._onnx_backend = None

    def analyze(self, rgb: np.ndarray, gray: np.ndarray) -> FaceAnalysisResult:
        height, width = rgb.shape[:2]
        if self._landmarker is not None and self._mp is not None:
            mp_img = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)
            )
            with _FACE_LOCK:
                result = self._landmarker.detect(mp_img)
            if result.face_landmarks:
                face_qa_list: list[FaceLandmarkQA] = []
                for idx, landmarks in enumerate(result.face_landmarks):
                    xs = [lm.x * width for lm in landmarks]
                    ys = [lm.y * height for lm in landmarks]
                    x1 = max(0, int(min(xs)))
                    y1 = max(0, int(min(ys)))
                    x2 = min(width, int(max(xs)))
                    y2 = min(height, int(max(ys)))
                    pad_x = int((x2 - x1) * 0.12)
                    pad_y = int((y2 - y1) * 0.12)
                    bbox = (
                        max(0, x1 - pad_x),
                        max(0, y1 - pad_y),
                        min(width, x2 + pad_x),
                        min(height, y2 + pad_y),
                    )
                    ear_l = _eye_aspect_ratio(landmarks, _LEFT_EYE_IDX, width, height)
                    ear_r = _eye_aspect_ratio(landmarks, _RIGHT_EYE_IDX, width, height)
                    person_ear = min(ear_l, ear_r)
                    person_blink_prob = 0.0
                    if result.face_blendshapes and idx < len(result.face_blendshapes):
                        bs_map = {b.category_name: float(b.score) for b in result.face_blendshapes[idx]}
                        person_blink_prob = max(
                            bs_map.get("eyeBlinkLeft", 0.0), bs_map.get("eyeBlinkRight", 0.0)
                        )
                    ear_open = float(np.clip((person_ear - 0.12) / 0.14, 0.0, 1.0))
                    bs_open = 1.0 - person_blink_prob
                    person_eyes_open = float(np.clip(0.55 * bs_open + 0.45 * ear_open, 0.0, 1.0))
                    person_blinked = (person_blink_prob >= 0.42) or (person_ear < 0.165)

                    le_center = (
                        float(sum(landmarks[i].x * width for i in _LEFT_EYE_IDX) / len(_LEFT_EYE_IDX)),
                        float(sum(landmarks[i].y * height for i in _LEFT_EYE_IDX) / len(_LEFT_EYE_IDX)),
                    )
                    re_center = (
                        float(sum(landmarks[i].x * width for i in _RIGHT_EYE_IDX) / len(_RIGHT_EYE_IDX)),
                        float(sum(landmarks[i].y * height for i in _RIGHT_EYE_IDX) / len(_RIGHT_EYE_IDX)),
                    )
                    nose_pt = (landmarks[_NOSE_TIP_IDX].x * width, landmarks[_NOSE_TIP_IDX].y * height)
                    lm_pt = (landmarks[_LEFT_MOUTH_IDX].x * width, landmarks[_LEFT_MOUTH_IDX].y * height)
                    rm_pt = (landmarks[_RIGHT_MOUTH_IDX].x * width, landmarks[_RIGHT_MOUTH_IDX].y * height)

                    face_qa_list.append(
                        FaceLandmarkQA(
                            bbox=bbox,
                            left_eye=le_center,
                            right_eye=re_center,
                            nose=nose_pt,
                            left_mouth=lm_pt,
                            right_mouth=rm_pt,
                            eyes_open_score=person_eyes_open,
                            blink_detected=person_blinked,
                            ear=person_ear,
                        )
                    )

                ordered_qa = _sort_face_qa_left_to_right(face_qa_list)
                boxes = [f.bbox for f in ordered_qa]
                ears = [f.ear for f in ordered_qa if f.ear is not None]
                ear_min = min(ears) if ears else None
                eyes_open = min(f.eyes_open_score for f in ordered_qa)
                blink_detected = any(f.blink_detected for f in ordered_qa)
                return FaceAnalysisResult(
                    face_count=len(boxes),
                    face_boxes=boxes,
                    eyes_open_score=eyes_open,
                    blink_detected=blink_detected,
                    ear_min=ear_min,
                    backend="mediapipe",
                    face_qa=ordered_qa,
                )
            return FaceAnalysisResult(
                face_count=0,
                face_boxes=[],
                eyes_open_score=0.5,
                blink_detected=False,
                ear_min=None,
                backend="none",
            )

        if self._onnx_backend is not None:
            onnx_res = self._onnx_backend.detect(rgb, gray)
            if onnx_res is not None:
                return onnx_res
            return FaceAnalysisResult(
                face_count=0,
                face_boxes=[],
                eyes_open_score=0.5,
                blink_detected=False,
                ear_min=None,
                backend="none",
            )

        # Fallback to OpenCV Haar only when neither MediaPipe nor ONNX YuNet could be loaded.
        if self._face_cascade is not None and not self._face_cascade.empty():
            min_face = max(48, min(width, height) // 8)
            detected = self._face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=6, minSize=(min_face, min_face)
            )
            if len(detected) > 0:
                haar_qa: list[FaceLandmarkQA] = []
                for x, y, w_box, h_box in detected:
                    x1, y1, x2, y2 = int(x), int(y), int(x + w_box), int(y + h_box)
                    haar_qa.append(
                        FaceLandmarkQA(
                            bbox=(x1, y1, x2, y2),
                            left_eye=(x1 + 0.32 * w_box, y1 + 0.38 * h_box),
                            right_eye=(x1 + 0.68 * w_box, y1 + 0.38 * h_box),
                            nose=(x1 + 0.50 * w_box, y1 + 0.56 * h_box),
                            left_mouth=(x1 + 0.36 * w_box, y1 + 0.76 * h_box),
                            right_mouth=(x1 + 0.64 * w_box, y1 + 0.76 * h_box),
                            eyes_open_score=0.65,
                            blink_detected=False,
                            ear=None,
                        )
                    )
                ordered_haar = _sort_face_qa_left_to_right(haar_qa)
                return FaceAnalysisResult(
                    face_count=len(ordered_haar),
                    face_boxes=[f.bbox for f in ordered_haar],
                    eyes_open_score=0.65,
                    blink_detected=False,
                    ear_min=None,
                    backend="opencv_haar",
                    face_qa=ordered_haar,
                )

        return FaceAnalysisResult(
            face_count=0,
            face_boxes=[],
            eyes_open_score=0.5,
            blink_detected=False,
            ear_min=None,
            backend="none",
        )


def compute_exposure_metrics(
    gray: np.ndarray, face_boxes: list[tuple[int, int, int, int]]
) -> tuple[float, float, float, str]:
    """Return (luma_mean, dark_clip_ratio, bright_clip_ratio, exposure_flag)."""
    luma_mean = float(gray.mean())
    luma_std = float(gray.std())
    p1 = float(np.percentile(gray, 1))
    p95 = float(np.percentile(gray, 95))
    dark_ratio = float((gray <= 14).mean())
    bright_ratio = float((gray >= 246).mean())

    # If a detected face is reasonably lit, don't flag high-key backdrops as blown out.
    face_luma: float | None = None
    if face_boxes:
        vals = [
            float(gray[y1:y2, x1:x2].mean())
            for x1, y1, x2, y2 in face_boxes
            if x2 > x1 and y2 > y1
        ]
        if vals:
            face_luma = max(vals)

    if (dark_ratio >= 0.85 and p95 <= 30.0) or (luma_mean <= 14.0 and luma_std <= 12.0):
        flag = "underexposed"
    elif ((bright_ratio >= 0.88 and p1 >= 200.0 and luma_std <= 16.0) or (luma_mean >= 244.0 and luma_std <= 12.0)) and (
        face_luma is None or face_luma >= 235.0
    ):
        flag = "overexposed"
    else:
        flag = "ok"

    return luma_mean, dark_ratio, bright_ratio, flag


def compute_sharpness_metrics(
    gray: np.ndarray, face_boxes: list[tuple[int, int, int, int]]
) -> tuple[float, float]:
    """Return (sharpness_subject, sharpness_global) protecting shallow-DOF portrait/object bokeh."""
    h, w = gray.shape[:2]
    scale = 1.0
    max_side = max(h, w)
    if max_side > 1280:
        scale = 1280.0 / float(max_side)
        work = cv2.resize(
            gray,
            (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = gray

    work_f = work.astype(np.float32)
    gx = cv2.Sobel(work_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(work_f, cv2.CV_32F, 0, 1, ksize=3)
    ten_map = (gx * gx + gy * gy) / 100.0
    lap_map = cv2.Laplacian(work_f, cv2.CV_32F)

    global_ten = float(ten_map.mean())
    global_lap = float(lap_map.var())
    sharpness_global = 0.65 * global_ten + 0.35 * global_lap

    wh, ww = work.shape[:2]
    if face_boxes:
        region_scores: list[float] = []
        for x1, y1, x2, y2 in face_boxes:
            sx1 = max(0, int(x1 * scale))
            sy1 = max(0, int(y1 * scale))
            sx2 = min(ww, int(x2 * scale))
            sy2 = min(wh, int(y2 * scale))
            if sx2 - sx1 < 8 or sy2 - sy1 < 8:
                continue
            r_ten = float(ten_map[sy1:sy2, sx1:sx2].mean())
            r_lap = float(lap_map[sy1:sy2, sx1:sx2].var())
            region_scores.append(0.65 * r_ten + 0.35 * r_lap)
        if region_scores:
            return max(region_scores), sharpness_global

    # No faces: divide into an 8x8 tile grid and score the sharpest foreground 20% of tiles.
    tile_scores: list[float] = []
    rows, cols = 8, 8
    step_y = max(4, wh // rows)
    step_x = max(4, ww // cols)
    for r in range(rows):
        y1 = r * step_y
        y2 = wh if r == rows - 1 else min(wh, (r + 1) * step_y)
        if y2 <= y1:
            continue
        for c in range(cols):
            x1 = c * step_x
            x2 = ww if c == cols - 1 else min(ww, (c + 1) * step_x)
            if x2 <= x1:
                continue
            t_ten = float(ten_map[y1:y2, x1:x2].mean())
            t_lap = float(lap_map[y1:y2, x1:x2].var())
            tile_scores.append(0.65 * t_ten + 0.35 * t_lap)

    if not tile_scores:
        return sharpness_global, sharpness_global

    tile_scores.sort(reverse=True)
    top_k = max(4, math.ceil(len(tile_scores) * 0.20))
    sharpness_subject = float(sum(tile_scores[:top_k]) / top_k)
    return sharpness_subject, sharpness_global


def compute_metadata_heuristics(
    asset: ImmichAsset, width: int, height: int
) -> dict[str, Any]:
    """Extract missing-EXIF, screenshot resolution/aspect, and -WA/Screenshot path clues."""
    make = (asset.exif_info.make or "").strip()
    model = (asset.exif_info.model or "").strip()
    no_camera_exif = not make and not model
    path_text = f"{asset.original_file_name} {asset.original_path}"
    is_whatsapp = bool(_WHATSAPP_RE.search(path_text))
    is_screenshot_name = bool(_SCREENSHOT_RE.search(path_text))

    w = asset.width or width
    h = asset.height or height
    is_screenshot_aspect = False
    if w > 0 and h > 0:
        if (w, h) in _COMMON_SCREEN_SIZES or (h, w) in _COMMON_SCREEN_SIZES:
            is_screenshot_aspect = True
        else:
            ratio = max(w, h) / min(w, h)
            # Modern phone screens (19.5:9 / 20:9 / 21:9) or exact 16:9 / 16:10 without EXIF.
            if no_camera_exif and (ratio >= 1.90 or abs(ratio - (16.0 / 9.0)) <= 0.03 or abs(ratio - 1.6) <= 0.03):
                is_screenshot_aspect = True

    return {
        "no_camera_exif": no_camera_exif,
        "is_whatsapp": is_whatsapp,
        "is_screenshot_name": is_screenshot_name,
        "is_screenshot_aspect": is_screenshot_aspect,
    }


class ClipBatchEncoder:
    """OpenCLIP zero-shot scorer and embedding extractor running batched on GPU/CPU."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str = "auto",
    ) -> None:
        self.device = resolve_torch_device(device)
        self.model_name = model_name
        self.pretrained = pretrained
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        model.eval()
        self.model = model
        self.preprocess = preprocess
        tokenizer = open_clip.get_tokenizer(model_name)

        with torch.inference_mode():
            self._sharp_vec = self._encode_mean_text(tokenizer, _QUALITY_POSITIVE_PROMPTS)
            self._blur_vec = self._encode_mean_text(tokenizer, _QUALITY_NEGATIVE_PROMPTS)
            self._class_names = list(_CLASS_PROMPTS.keys())
            class_vecs = [
                self._encode_mean_text(tokenizer, _CLASS_PROMPTS[name])
                for name in self._class_names
            ]
            # Shape: (5, D)
            self._class_matrix = torch.stack(class_vecs, dim=0)

    def _encode_mean_text(self, tokenizer: Any, prompts: list[str]) -> torch.Tensor:
        tokens = tokenizer(prompts).to(self.device)
        feats = self.model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        mean_vec = feats.mean(dim=0)
        return mean_vec / mean_vec.norm().clamp(min=1e-8)

    def encode_and_score(
        self, images: list[Image.Image], *, batch_size: int = 32
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]]]:
        """Return (embeddings [N,D], quality_scores [N], class_probs list[dict])."""
        if not images:
            return np.zeros((0, 1), dtype=np.float32), np.zeros((0,), dtype=np.float32), []

        all_embs: list[np.ndarray] = []
        all_qual: list[float] = []
        all_probs: list[dict[str, float]] = []

        idx = 0
        cur_batch = max(1, batch_size)
        while idx < len(images):
            chunk = images[idx : idx + cur_batch]
            try:
                tensors = torch.stack([self.preprocess(img) for img in chunk]).to(self.device)
                with torch.inference_mode():
                    if self.device == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            img_feats = self.model.encode_image(tensors)
                    else:
                        img_feats = self.model.encode_image(tensors)

                    img_feats = img_feats.float()
                    img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)

                    cos_sharp = img_feats @ self._sharp_vec
                    cos_blur = img_feats @ self._blur_vec
                    qual_prob = torch.sigmoid((cos_sharp - cos_blur) * 24.0)

                    class_cos = img_feats @ self._class_matrix.float().T
                    # Temperature 35.0 preserves sharp cosine margin without saturating all classes.
                    class_probs = torch.softmax(class_cos * 35.0, dim=-1)

                all_embs.append(img_feats.cpu().numpy())
                all_qual.extend(float(x) for x in qual_prob.cpu().tolist())
                for row in class_probs.cpu().tolist():
                    all_probs.append(
                        {name: float(prob) for name, prob in zip(self._class_names, row, strict=True)}
                    )
                idx += len(chunk)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if "out of memory" in str(exc).lower() and cur_batch > 1:
                    if self.device == "cuda":
                        torch.cuda.empty_cache()
                    cur_batch = max(1, cur_batch // 2)
                    continue
                raise

        embs = np.concatenate(all_embs, axis=0)
        quals = np.asarray(all_qual, dtype=np.float32)
        return embs, quals, all_probs


class PhotoScorer:
    """End-to-end batched GPU + CV photo triage scorer."""

    def __init__(
        self,
        settings: TriageSettings,
        *,
        allow_face_model_download: bool = True,
    ) -> None:
        self.settings = settings
        device = resolve_torch_device(settings.device)
        cache_key = (settings.clip_model, settings.clip_pretrained, device)
        if cache_key not in _CLIP_CACHE:
            _CLIP_CACHE[cache_key] = ClipBatchEncoder(
                model_name=settings.clip_model,
                pretrained=settings.clip_pretrained,
                device=device,
            )
        self.clip = _CLIP_CACHE[cache_key]
        self.faces = FaceAnalyzer(
            settings.resolved_face_model_path,
            onnx_model_path=settings.resolved_onnx_face_model_path,
            face_backend=settings.face_backend,
            allow_download=allow_face_model_download,
        )

    def close(self) -> None:
        self.faces.close()

    def score_batch(
        self,
        items: list[tuple[ImmichAsset, bytes]],
        *,
        ignored_asset_ids: set[str] | None = None,
    ) -> tuple[list[AssetScoreRecord], list[tuple[str, str]]]:
        """Score a batch of (ImmichAsset, thumbnail_bytes). Returns (records, decode_errors)."""
        decoded: list[tuple[ImmichAsset, Image.Image, np.ndarray, np.ndarray]] = []
        errors: list[tuple[str, str]] = []

        for asset, raw_bytes in items:
            try:
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    pil_rgb = ImageOps.exif_transpose(img).convert("RGB")
                rgb = np.asarray(pil_rgb, dtype=np.uint8)
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                decoded.append((asset, pil_rgb, rgb, gray))
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                errors.append((asset.id, f"Corrupt or unreadable image bytes: {exc}"))

        if not decoded:
            return [], errors

        pil_images = [d[1] for d in decoded]
        embeddings, clip_qualities, clip_probs = self.clip.encode_and_score(
            pil_images, batch_size=self.settings.batch_size
        )

        ignored = ignored_asset_ids or set()
        records: list[AssetScoreRecord] = []
        for idx, (asset, _pil_rgb, rgb, gray) in enumerate(decoded):
            h, w = gray.shape[:2]
            face_res = self.faces.analyze(rgb, gray)
            luma_mean, dark_ratio, bright_ratio, exposure_flag = compute_exposure_metrics(
                gray, face_res.face_boxes
            )
            sharp_subj, sharp_global = compute_sharpness_metrics(gray, face_res.face_boxes)
            clip_q = float(clip_qualities[idx])
            probs = clip_probs[idx]
            heuristics = compute_metadata_heuristics(asset, w, h)

            (
                meme_score,
                screenshot_score,
                receipt_score,
                document_score,
                junk_category,
                junk_score,
                junk_reasons,
                composite,
            ) = classify_and_score_from_metrics(
                settings=self.settings,
                asset=asset,
                heuristics=heuristics,
                probs=probs,
                sharp_subj=sharp_subj,
                clip_q=clip_q,
                face_count=face_res.face_count,
                eyes_open_score=face_res.eyes_open_score,
                blink_detected=face_res.blink_detected,
                exposure_flag=exposure_flag,
                dark_ratio=dark_ratio,
                bright_ratio=bright_ratio,
                ignored_album=asset.id in ignored,
            )

            primary_face = (
                normalize_primary_face_bbox(face_res.face_boxes, w, h)
                if face_res.face_count > 0
                else None
            )
            face_x, face_y, face_w, face_h = (
                primary_face if primary_face is not None else (None, None, None, None)
            )

            records.append(
                AssetScoreRecord(
                    asset_id=asset.id,
                    model_key=self.settings.model_key,
                    sharpness_subject=round(sharp_subj, 3),
                    sharpness_global=round(sharp_global, 3),
                    face_count=face_res.face_count,
                    eyes_open_score=round(face_res.eyes_open_score, 4),
                    blink_detected=face_res.blink_detected,
                    ear_min=round(face_res.ear_min, 4) if face_res.ear_min is not None else None,
                    clip_quality_score=round(clip_q, 4),
                    luma_mean=round(luma_mean, 2),
                    dark_clip_ratio=round(dark_ratio, 4),
                    bright_clip_ratio=round(bright_ratio, 4),
                    exposure_flag=exposure_flag,
                    meme_score=round(meme_score, 4),
                    screenshot_score=round(screenshot_score, 4),
                    receipt_score=round(receipt_score, 4),
                    document_score=round(document_score, 4),
                    junk_score=round(junk_score, 4),
                    junk_category=junk_category,
                    junk_reasons=junk_reasons,
                    composite_score=round(composite, 4),
                    clip_embedding=embeddings[idx],
                    clip_probs={k: round(float(v), 5) for k, v in probs.items()},
                    face_x=face_x,
                    face_y=face_y,
                    face_w=face_w,
                    face_h=face_h,
                    face_qa=normalize_face_qa_records(face_res.face_qa, w, h),
                )
            )

        return records, errors


def is_allowlisted_camera(
    make: str | None, model: str | None, allow_cameras: tuple[str, ...]
) -> bool:
    """Return True if an asset's camera make/model matches any configured allowlist pattern."""
    if not allow_cameras:
        return False
    make_s = (make or "").strip().lower()
    model_s = (model or "").strip().lower()
    combined = f"{make_s} {model_s}".strip()
    if not combined:
        return False
    return any(
        pat.lower() in combined or pat.lower() == make_s or pat.lower() == model_s
        for pat in allow_cameras
        if pat.strip()
    )


def classify_and_score_from_metrics(
    *,
    settings: TriageSettings,
    asset: ImmichAsset,
    heuristics: dict[str, Any],
    probs: dict[str, float],
    sharp_subj: float,
    clip_q: float,
    face_count: int,
    eyes_open_score: float,
    blink_detected: bool,
    exposure_flag: str,
    dark_ratio: float,
    bright_ratio: float,
    ignored_album: bool = False,
) -> tuple[float, float, float, float, str | None, float, list[str], float]:
    """Compute junk scores, category, reasons, and composite rank score from CV metrics."""
    camera_allowed = is_allowlisted_camera(
        asset.exif_info.make, asset.exif_info.model, settings.allow_cameras
    )
    meme_score = _combine_meme_score(probs.get("meme", 0.0), heuristics)
    screenshot_score = _combine_screenshot_score(probs.get("screenshot", 0.0), heuristics)
    receipt_score = float(np.clip(probs.get("receipt", 0.0), 0.0, 1.0))
    doc_boost = 0.04 if (heuristics["no_camera_exif"] and not camera_allowed) else 0.0
    document_score = float(np.clip(probs.get("document", 0.0) + doc_boost, 0.0, 1.0))

    if ignored_album:
        junk_category, junk_score, junk_reasons = None, 0.0, []
    else:
        junk_category, junk_score, junk_reasons = _classify_junk(
            settings=settings,
            sharp_subj=sharp_subj,
            clip_q=clip_q,
            exposure_flag=exposure_flag,
            dark_ratio=dark_ratio,
            bright_ratio=bright_ratio,
            meme_score=meme_score,
            screenshot_score=screenshot_score,
            receipt_score=receipt_score,
            document_score=document_score,
            probs=probs,
            heuristics=heuristics,
            camera_allowed=camera_allowed,
        )

    composite = _compute_composite_quality(
        sharp_subj=sharp_subj,
        clip_q=clip_q,
        face_count=face_count,
        eyes_open_score=eyes_open_score,
        blink_detected=blink_detected,
        exposure_flag=exposure_flag,
        junk_category=junk_category,
    )
    return (
        meme_score,
        screenshot_score,
        receipt_score,
        document_score,
        junk_category,
        junk_score,
        junk_reasons,
        composite,
    )


def _combine_meme_score(clip_meme: float, heuristics: dict[str, Any]) -> float:
    score = clip_meme
    if heuristics["is_whatsapp"]:
        score += 0.22
    if heuristics["no_camera_exif"]:
        score += 0.08
    else:
        score -= 0.08
    return float(np.clip(score, 0.0, 1.0))


def _combine_screenshot_score(clip_screenshot: float, heuristics: dict[str, Any]) -> float:
    score = clip_screenshot
    if heuristics["is_screenshot_name"]:
        score += 0.28
    if heuristics["no_camera_exif"]:
        score += 0.08
    else:
        score -= 0.12
    if heuristics["is_screenshot_aspect"] and heuristics["no_camera_exif"]:
        score += 0.10
    return float(np.clip(score, 0.0, 1.0))


def _classify_junk(
    *,
    settings: TriageSettings,
    sharp_subj: float,
    clip_q: float,
    exposure_flag: str,
    dark_ratio: float,
    bright_ratio: float,
    meme_score: float,
    screenshot_score: float,
    receipt_score: float,
    document_score: float,
    probs: dict[str, float],
    heuristics: dict[str, Any],
    camera_allowed: bool = False,
) -> tuple[str | None, float, list[str]]:
    reasons: list[str] = []

    if exposure_flag == "underexposed":
        return (
            "underexposed",
            max(dark_ratio, 0.90),
            [f"Severely underexposed ({dark_ratio * 100:.0f}% near-black pixels)"],
        )
    if exposure_flag == "overexposed":
        return (
            "overexposed",
            max(bright_ratio, 0.90),
            [f"Severely overexposed ({bright_ratio * 100:.0f}% blown-out pixels)"],
        )

    if not camera_allowed:
        candidates: list[tuple[str, float, float]] = [
            ("meme", meme_score, settings.meme_threshold),
            ("screenshot", screenshot_score, settings.junk_threshold),
            ("receipt", receipt_score, settings.junk_threshold),
            ("document", document_score, settings.junk_threshold),
        ]
        passing = [item for item in candidates if item[1] >= item[2]]
        if passing:
            best_cat, best_score, _ = max(passing, key=lambda item: item[1])
            reasons.append(f"OpenCLIP {best_cat} {probs.get(best_cat, best_score):.2f}")
            if heuristics["is_whatsapp"] and best_cat == "meme":
                reasons.append("WhatsApp filename/path (-WA)")
            if heuristics["is_screenshot_name"] and best_cat == "screenshot":
                reasons.append("Screenshot filename/path")
            if heuristics["is_screenshot_aspect"] and best_cat == "screenshot":
                reasons.append("Screen aspect ratio")
            if heuristics["no_camera_exif"]:
                reasons.append("Missing camera EXIF")
            return best_cat, best_score, reasons

    # Blur check uses normalized sharpness_subject (~0..200 scale) alongside CLIP quality.
    # Normalized blur_score maps low subject sharpness into [0, 1] for threshold comparison.
    blur_score = float(np.clip(1.0 - (sharp_subj / 80.0), 0.0, 1.0))
    if sharp_subj < settings.blur_threshold * 100.0 and clip_q < 0.55:
        reasons.append(f"Low subject sharpness ({sharp_subj:.1f})")
        reasons.append(f"CLIP quality {clip_q:.2f}")
        return "blurry", max(blur_score, 1.0 - clip_q), reasons

    return None, 0.0, []


def _compute_composite_quality(
    *,
    sharp_subj: float,
    clip_q: float,
    face_count: int,
    eyes_open_score: float,
    blink_detected: bool,
    exposure_flag: str,
    junk_category: str | None,
) -> float:
    score = min(40.0, math.log1p(max(0.0, sharp_subj)) * 7.0) + clip_q * 30.0
    if face_count > 0:
        score += eyes_open_score * 20.0
        if blink_detected:
            score -= 25.0
    if exposure_flag in ("underexposed", "overexposed"):
        score -= 40.0
    if junk_category == "blurry":
        score -= 15.0
    return float(score)


@dataclass(slots=True)
class RoiFocusMetrics:
    """Full-resolution ROI Tenengrad gradient energy and PSF blur-width focus metrics."""

    tenengrad: float
    psf_blur_width: float
    psf_sharpness: float
    focus_score: float
    roi_source: str
    roi_boxes: list[tuple[int, int, int, int]]
    image_size: tuple[int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenengrad": round(self.tenengrad, 3),
            "psf_blur_width": round(self.psf_blur_width, 4),
            "psf_sharpness": round(self.psf_sharpness, 4),
            "focus_score": round(self.focus_score, 4),
            "roi_source": self.roi_source,
            "roi_boxes": [list(box) for box in self.roi_boxes],
            "image_size": list(self.image_size),
        }


@dataclass(slots=True)
class Tier2TiebreakerResult:
    """Deterministic Tier-2 full-resolution ROI focus tiebreaker decision."""

    applied: bool
    swapped: bool
    winner_asset_id: str
    runner_up_asset_id: str
    initial_score_gap: float
    focus_margin: float
    reason: str
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "swapped": self.swapped,
            "winner_asset_id": self.winner_asset_id,
            "runner_up_asset_id": self.runner_up_asset_id,
            "initial_score_gap": round(self.initial_score_gap, 4),
            "focus_margin": round(self.focus_margin, 4),
            "reason": self.reason,
            "metrics": self.metrics,
        }


@dataclass(slots=True)
class EyesCompositeResult:
    """Result of an opt-in local Poisson-blended best-eyes burst composite."""

    applied: bool
    base_asset_id: str
    donor_asset_ids: list[str]
    transplanted_faces: list[dict[str, Any]]
    method: str
    reason: str
    output_path: str | None = None
    image_rgb: np.ndarray | None = None

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "base_asset_id": self.base_asset_id,
            "donor_asset_ids": list(self.donor_asset_ids),
            "transplanted_faces": list(self.transplanted_faces),
            "method": self.method,
            "reason": self.reason,
            "output_path": self.output_path,
        }


def _decode_image_rgb(image: np.ndarray | bytes) -> np.ndarray:
    """Decode raw image bytes or normalize a NumPy image array to contiguous uint8 RGB."""
    if isinstance(image, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(image))) as pil_img:
            rgb = np.asarray(ImageOps.exif_transpose(pil_img).convert("RGB"), dtype=np.uint8)
        return np.ascontiguousarray(rgb)
    arr = np.asarray(image)
    if arr.ndim == 2:
        u8 = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB))
    if arr.ndim == 3 and arr.shape[2] == 4:
        u8 = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(cv2.cvtColor(u8, cv2.COLOR_RGBA2RGB))
    if arr.ndim == 3 and arr.shape[2] == 3:
        return np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))
    raise ValueError(f"Unsupported image array shape for RGB conversion: {arr.shape}")


def _to_grayscale(image: np.ndarray | bytes) -> np.ndarray:
    if isinstance(image, np.ndarray) and image.ndim == 2:
        return np.ascontiguousarray(np.clip(image, 0, 255).astype(np.uint8))
    rgb = _decode_image_rgb(image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _clamp_roi_box(
    x1: float, y1: float, x2: float, y2: float, width: int, height: int
) -> tuple[int, int, int, int] | None:
    cx1 = max(0, min(width, int(round(x1))))
    cy1 = max(0, min(height, int(round(y1))))
    cx2 = max(0, min(width, int(round(x2))))
    cy2 = max(0, min(height, int(round(y2))))
    if cx2 - cx1 < 8 or cy2 - cy1 < 8:
        return None
    return (cx1, cy1, cx2, cy2)


def extract_focus_rois(
    gray: np.ndarray,
    *,
    face_boxes: list[tuple[int, int, int, int]] | None = None,
    face_qa: list[dict[str, Any]] | list[FaceLandmarkQA] | None = None,
    normalized_face_bbox: tuple[float, float, float, float] | None = None,
) -> tuple[list[tuple[int, int, int, int]], str]:
    """Select high-value focus ROIs: eye landmarks -> face boxes -> salient/center crop."""
    h, w = gray.shape[:2]
    if h < 8 or w < 8:
        return [(0, 0, w, h)], "salient_center"

    parsed_faces = denormalize_face_qa_records(face_qa, w, h)
    eye_rois: list[tuple[int, int, int, int]] = []
    for face in parsed_faces:
        iod = math.hypot(
            face.right_eye[0] - face.left_eye[0],
            face.right_eye[1] - face.left_eye[1],
        )
        if iod < 4.0:
            continue
        rx = max(16.0, iod * 0.42)
        ry = max(12.0, iod * 0.30)
        for ex, ey in (face.left_eye, face.right_eye):
            box = _clamp_roi_box(ex - rx, ey - ry, ex + rx, ey + ry, w, h)
            if box is not None:
                eye_rois.append(box)
    if eye_rois:
        return eye_rois, "eye_landmarks"

    candidate_face_boxes: list[tuple[int, int, int, int]] = []
    if face_boxes:
        for x1, y1, x2, y2 in face_boxes:
            box = _clamp_roi_box(x1, y1, x2, y2, w, h)
            if box is not None:
                candidate_face_boxes.append(box)
    elif normalized_face_bbox is not None:
        nx, ny, nw, nh = normalized_face_bbox
        if all(math.isfinite(v) for v in (nx, ny, nw, nh)) and nw > 0.0 and nh > 0.0:
            box = _clamp_roi_box(nx * w, ny * h, (nx + nw) * w, (ny + nh) * h, w, h)
            if box is not None:
                candidate_face_boxes.append(box)

    if candidate_face_boxes:
        eye_band_boxes: list[tuple[int, int, int, int]] = []
        for x1, y1, x2, y2 in candidate_face_boxes:
            bh = y2 - y1
            if bh >= 32:
                band = _clamp_roi_box(x1, y1 + bh * 0.12, x2, y1 + bh * 0.68, w, h)
                eye_band_boxes.append(band or (x1, y1, x2, y2))
            else:
                eye_band_boxes.append((x1, y1, x2, y2))
        return eye_band_boxes, "face_box"

    # Fallback: center-weighted salient ROI across a 5x5 overlapping grid, or exact center crop.
    gray_f = gray.astype(np.float32)
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_energy = gx * gx + gy * gy

    crop_w = max(16, int(round(w * 0.36)))
    crop_h = max(16, int(round(h * 0.36)))
    xs = np.linspace(0, max(0, w - crop_w), 5)
    ys = np.linspace(0, max(0, h - crop_h), 5)
    img_cx, img_cy = w * 0.5, h * 0.5
    best_score = 0.0
    best_box: tuple[int, int, int, int] | None = None
    for y_start in ys:
        cy1 = int(round(y_start))
        cy2 = min(h, cy1 + crop_h)
        for x_start in xs:
            cx1 = int(round(x_start))
            cx2 = min(w, cx1 + crop_w)
            if cx2 - cx1 < 8 or cy2 - cy1 < 8:
                continue
            dx = ((cx1 + cx2) * 0.5 - img_cx) / max(1.0, img_cx)
            dy = ((cy1 + cy2) * 0.5 - img_cy) / max(1.0, img_cy)
            center_weight = math.exp(-0.5 * ((dx / 0.65) ** 2 + (dy / 0.65) ** 2))
            salience = float(grad_energy[cy1:cy2, cx1:cx2].mean()) * center_weight
            if salience > best_score:
                best_score = salience
                best_box = (cx1, cy1, cx2, cy2)

    if best_box is not None and best_score > 1e-3:
        return [best_box], "salient_center"

    cx1 = max(0, int(round(w * 0.30)))
    cy1 = max(0, int(round(h * 0.30)))
    cx2 = min(w, max(cx1 + 8, int(round(w * 0.70))))
    cy2 = min(h, max(cy1 + 8, int(round(h * 0.70))))
    return [(cx1, cy1, cx2, cy2)], "salient_center"


def estimate_psf_blur_width(
    roi_gray: np.ndarray, *, probe_sigma: float = 1.5
) -> tuple[float, float]:
    """Estimate contrast-invariant Gaussian PSF blur width (px) and sharpness score in (0, 1]."""
    if roi_gray.size < 64 or roi_gray.shape[0] < 8 or roi_gray.shape[1] < 8:
        return 16.0, round(1.0 / 17.0, 4)

    roi_f = roi_gray.astype(np.float32)
    gx_o = cv2.Sobel(roi_f, cv2.CV_32F, 1, 0, ksize=3)
    gy_o = cv2.Sobel(roi_f, cv2.CV_32F, 0, 1, ksize=3)
    mag_o = np.hypot(gx_o, gy_o)

    max_mag = float(mag_o.max())
    if max_mag < 1e-3:
        return 16.0, round(1.0 / 17.0, 4)

    reblurred = cv2.GaussianBlur(roi_f, (0, 0), sigmaX=probe_sigma, sigmaY=probe_sigma)
    gx_r = cv2.Sobel(reblurred, cv2.CV_32F, 1, 0, ksize=3)
    gy_r = cv2.Sobel(reblurred, cv2.CV_32F, 0, 1, ksize=3)
    mag_r = np.hypot(gx_r, gy_r)

    edge_thresh = max(float(np.percentile(mag_o, 85)), max_mag * 0.15)
    edge_mask = mag_o >= edge_thresh
    if int(edge_mask.sum()) < 4:
        edge_mask = mag_o > 0

    rms_o = float(np.sqrt(np.mean(mag_o[edge_mask] ** 2)))
    rms_r = float(np.sqrt(np.mean(mag_r[edge_mask] ** 2)))
    ratio = rms_o / max(rms_r, 1e-6)
    if ratio <= 1.001:
        psf_width = 16.0
    else:
        psf_width = float(np.clip(probe_sigma / math.sqrt(ratio * ratio - 1.0), 0.2, 16.0))
    psf_sharpness = 1.0 / (1.0 + psf_width)
    return round(psf_width, 4), round(psf_sharpness, 4)


def measure_roi_focus(
    image: np.ndarray | bytes,
    *,
    face_boxes: list[tuple[int, int, int, int]] | None = None,
    face_qa: list[dict[str, Any]] | list[FaceLandmarkQA] | None = None,
    normalized_face_bbox: tuple[float, float, float, float] | None = None,
    roi_boxes_override: list[tuple[int, int, int, int]] | None = None,
    roi_source_override: str | None = None,
) -> RoiFocusMetrics:
    """Measure Tenengrad gradient energy and PSF sharpness over high-value full-res ROIs."""
    gray = _to_grayscale(image)
    h, w = gray.shape[:2]
    if roi_boxes_override:
        rois = [
            box
            for x1, y1, x2, y2 in roi_boxes_override
            if (box := _clamp_roi_box(x1, y1, x2, y2, w, h)) is not None
        ]
        roi_source = roi_source_override or "override"
        if not rois:
            rois, roi_source = extract_focus_rois(
                gray,
                face_boxes=face_boxes,
                face_qa=face_qa,
                normalized_face_bbox=normalized_face_bbox,
            )
    else:
        rois, roi_source = extract_focus_rois(
            gray,
            face_boxes=face_boxes,
            face_qa=face_qa,
            normalized_face_bbox=normalized_face_bbox,
        )

    ten_vals: list[float] = []
    psf_widths: list[float] = []
    for x1, y1, x2, y2 in rois:
        patch = gray[y1:y2, x1:x2]
        if patch.size < 16:
            continue
        patch_f = patch.astype(np.float32)
        gx = cv2.Sobel(patch_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch_f, cv2.CV_32F, 0, 1, ksize=3)
        ten_vals.append(float(np.mean(gx * gx + gy * gy)))
        psf_w, _ = estimate_psf_blur_width(patch)
        psf_widths.append(psf_w)

    tenengrad = float(sum(ten_vals) / len(ten_vals)) if ten_vals else 0.0
    psf_blur_width = float(sum(psf_widths) / len(psf_widths)) if psf_widths else 16.0
    psf_sharpness = 1.0 / (1.0 + psf_blur_width)
    focus_score = 0.60 * math.log1p(max(0.0, tenengrad)) + 0.40 * (psf_sharpness * 10.0)
    return RoiFocusMetrics(
        tenengrad=round(tenengrad, 3),
        psf_blur_width=round(psf_blur_width, 4),
        psf_sharpness=round(psf_sharpness, 4),
        focus_score=round(focus_score, 4),
        roi_source=roi_source,
        roi_boxes=rois,
        image_size=(w, h),
    )


def compare_fullres_focus_pair(
    asset_a_id: str,
    image_a: np.ndarray | bytes,
    asset_b_id: str,
    image_b: np.ndarray | bytes,
    *,
    initial_score_gap: float,
    face_qa_a: list[dict[str, Any]] | list[FaceLandmarkQA] | None = None,
    face_qa_b: list[dict[str, Any]] | list[FaceLandmarkQA] | None = None,
    face_bbox_a: tuple[float, float, float, float] | None = None,
    face_bbox_b: tuple[float, float, float, float] | None = None,
    score_gap_threshold: float = TIER2_TIEBREAKER_SCORE_GAP,
    min_margin: float = 0.05,
) -> Tier2TiebreakerResult:
    """Break a close burst tie (strictly initial_score_gap < threshold) using full-res ROI focus."""
    gap = float(initial_score_gap)
    if gap >= score_gap_threshold:
        return Tier2TiebreakerResult(
            applied=False,
            swapped=False,
            winner_asset_id=asset_a_id,
            runner_up_asset_id=asset_b_id,
            initial_score_gap=gap,
            focus_margin=0.0,
            reason=f"skipped (score_gap {gap:.2f} >= {score_gap_threshold:.2f})",
            metrics={},
        )

    gray_a = _to_grayscale(image_a)
    gray_b = _to_grayscale(image_b)
    metrics_a = measure_roi_focus(
        gray_a, face_qa=face_qa_a, normalized_face_bbox=face_bbox_a
    )
    metrics_b = measure_roi_focus(
        gray_b, face_qa=face_qa_b, normalized_face_bbox=face_bbox_b
    )

    # For non-face same-size bursts, re-evaluate both on the sharper frame's salient ROI for parity.
    if (
        metrics_a.roi_source == "salient_center"
        and metrics_b.roi_source == "salient_center"
        and metrics_a.image_size == metrics_b.image_size
        and metrics_a.roi_boxes != metrics_b.roi_boxes
    ):
        shared_boxes = (
            metrics_b.roi_boxes
            if metrics_b.tenengrad > metrics_a.tenengrad
            else metrics_a.roi_boxes
        )
        metrics_a = measure_roi_focus(
            gray_a, roi_boxes_override=shared_boxes, roi_source_override="salient_center"
        )
        metrics_b = measure_roi_focus(
            gray_b, roi_boxes_override=shared_boxes, roi_source_override="salient_center"
        )

    margin = round(metrics_b.focus_score - metrics_a.focus_score, 4)
    swapped = margin > min_margin
    if swapped:
        winner_id, runner_up_id = asset_b_id, asset_a_id
        reason = (
            f"full-res ROI tiebreaker promoted {asset_b_id} "
            f"(focus {metrics_b.focus_score:.2f} vs {metrics_a.focus_score:.2f}, "
            f"PSF {metrics_b.psf_blur_width:.2f}px vs {metrics_a.psf_blur_width:.2f}px)"
        )
    else:
        winner_id, runner_up_id = asset_a_id, asset_b_id
        reason = (
            f"full-res ROI tiebreaker confirmed {asset_a_id} "
            f"(focus {metrics_a.focus_score:.2f} vs {metrics_b.focus_score:.2f}, "
            f"PSF {metrics_a.psf_blur_width:.2f}px vs {metrics_b.psf_blur_width:.2f}px)"
        )

    return Tier2TiebreakerResult(
        applied=True,
        swapped=swapped,
        winner_asset_id=winner_id,
        runner_up_asset_id=runner_up_id,
        initial_score_gap=gap,
        focus_margin=margin,
        reason=reason,
        metrics={
            asset_a_id: metrics_a.to_dict(),
            asset_b_id: metrics_b.to_dict(),
        },
    )


def _estimate_eye_similarity_transform(
    src_left: tuple[float, float],
    src_right: tuple[float, float],
    dst_left: tuple[float, float],
    dst_right: tuple[float, float],
) -> np.ndarray | None:
    """Compute a bounded 2D similarity matrix mapping donor eyes onto base frame eyes."""
    sdx = src_right[0] - src_left[0]
    sdy = src_right[1] - src_left[1]
    ddx = dst_right[0] - dst_left[0]
    ddy = dst_right[1] - dst_left[1]
    src_dist = math.hypot(sdx, sdy)
    dst_dist = math.hypot(ddx, ddy)
    if src_dist < 4.0 or dst_dist < 4.0:
        return None

    scale = dst_dist / src_dist
    if scale < 0.6 or scale > 1.6:
        return None

    angle = math.atan2(ddy, ddx) - math.atan2(sdy, sdx)
    angle = (angle + math.pi) % (2.0 * math.pi) - math.pi
    if abs(math.degrees(angle)) > 25.0:
        return None

    cos_a = scale * math.cos(angle)
    sin_a = scale * math.sin(angle)
    tx = dst_left[0] - (cos_a * src_left[0] - sin_a * src_left[1])
    ty = dst_left[1] - (sin_a * src_left[0] + cos_a * src_left[1])
    return np.array([[cos_a, -sin_a, tx], [sin_a, cos_a, ty]], dtype=np.float32)


def _poisson_blend_patch_numpy(
    src_patch: np.ndarray,
    dst_patch: np.ndarray,
    mask_patch: np.ndarray,
    *,
    iterations: int = 120,
    omega: float = 1.65,
) -> np.ndarray:
    """Pure-NumPy red-black SOR discrete Poisson solver for local gradient-domain blending."""
    src_f = src_patch.astype(np.float32)
    dst_f = dst_patch.astype(np.float32)
    mask_bool = mask_patch > 0
    # Ensure a 1px Dirichlet boundary ring so interior indices [1:-1, 1:-1] stay strictly in-bounds.
    mask_bool[0, :] = False
    mask_bool[-1, :] = False
    mask_bool[:, 0] = False
    mask_bool[:, -1] = False
    mask_inner = mask_bool[1:-1, 1:-1]
    if not np.any(mask_inner):
        return dst_patch.copy()

    div_g = (
        4.0 * src_f[1:-1, 1:-1]
        - src_f[:-2, 1:-1]
        - src_f[2:, 1:-1]
        - src_f[1:-1, :-2]
        - src_f[1:-1, 2:]
    )

    # Warm-start interior with donor shifted by mean boundary color offset for fast convergence.
    u = dst_f.copy()
    dilated = np.zeros_like(mask_bool)
    dilated[1:-1, 1:-1] = (
        mask_bool[:-2, 1:-1]
        | mask_bool[2:, 1:-1]
        | mask_bool[1:-1, :-2]
        | mask_bool[1:-1, 2:]
    )
    boundary = dilated & (~mask_bool)
    if np.any(boundary):
        offset = (dst_f[boundary] - src_f[boundary]).mean(axis=0)
    else:
        offset = np.zeros(3, dtype=np.float32)
    u[mask_bool] = np.clip(src_f[mask_bool] + offset, 0.0, 255.0)

    ih, iw = mask_inner.shape
    yy, xx = np.indices((ih, iw))
    parity_masks = [
        mask_inner & (((yy + xx) & 1) == 0),
        mask_inner & (((yy + xx) & 1) == 1),
    ]
    u_inner = u[1:-1, 1:-1]
    for _ in range(iterations):
        for pmask in parity_masks:
            if not np.any(pmask):
                continue
            target = 0.25 * (
                u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:] + div_g
            )
            u_inner[pmask] = (1.0 - omega) * u_inner[pmask] + omega * target[pmask]

    return np.clip(np.rint(u), 0, 255).astype(np.uint8)


def _blend_local_eye_patch(
    warped_donor_rgb: np.ndarray,
    target_rgb: np.ndarray,
    center_xy: tuple[float, float],
    radii_xy: tuple[int, int],
    *,
    blend_mode: str = "auto",
) -> tuple[np.ndarray, str] | None:
    """Poisson-blend one eye ellipse from warped donor into target_rgb on a symmetric local crop."""
    h, w = target_rgb.shape[:2]
    cx = int(round(center_xy[0]))
    cy = int(round(center_xy[1]))
    rx = max(6, int(radii_xy[0]))
    ry = max(5, int(radii_xy[1]))
    pad = max(8, min(rx, ry) // 2)

    half_w = min(rx + pad, cx, w - 1 - cx)
    half_h = min(ry + pad, cy, h - 1 - cy)
    if half_w < 8 or half_h < 6:
        return None
    eff_rx = min(rx, half_w - 3)
    eff_ry = min(ry, half_h - 3)
    if eff_rx < 4 or eff_ry < 3:
        return None

    x1, x2 = cx - half_w, cx + half_w + 1
    y1, y2 = cy - half_h, cy + half_h + 1
    src_patch = np.ascontiguousarray(warped_donor_rgb[y1:y2, x1:x2])
    dst_patch = np.ascontiguousarray(target_rgb[y1:y2, x1:x2])
    mask_patch = np.zeros(src_patch.shape[:2], dtype=np.uint8)
    cv2.ellipse(mask_patch, (half_w, half_h), (eff_rx, eff_ry), 0, 0, 360, 255, -1)

    mode = blend_mode.strip().lower()
    if mode not in ("auto", "opencv", "numpy"):
        raise ValueError(f"Unsupported blend_mode {blend_mode!r}. Must be 'auto', 'opencv', or 'numpy'.")

    blended_patch: np.ndarray | None = None
    used_method = "numpy_poisson"
    if mode in ("auto", "opencv"):
        try:
            blended_patch = cv2.seamlessClone(
                src_patch,
                dst_patch,
                mask_patch,
                (half_w, half_h),
                cv2.NORMAL_CLONE,
            )
            used_method = "cv2.seamlessClone"
        except cv2.error:
            if mode == "opencv":
                raise
            blended_patch = None

    if blended_patch is None:
        blended_patch = _poisson_blend_patch_numpy(src_patch, dst_patch, mask_patch)
        used_method = "numpy_poisson"

    out = target_rgb.copy()
    out[y1:y2, x1:x2] = blended_patch
    return out, used_method


def _face_center_norm(face: FaceLandmarkQA, width: int, height: int) -> tuple[float, float]:
    cx = (face.left_eye[0] + face.right_eye[0]) * 0.5 / max(1.0, float(width))
    cy = (face.left_eye[1] + face.right_eye[1]) * 0.5 / max(1.0, float(height))
    return cx, cy


def composite_best_eyes(
    base_asset_id: str,
    base_image: np.ndarray | bytes,
    base_face_qa: list[dict[str, Any]] | list[FaceLandmarkQA],
    donors: list[tuple[str, np.ndarray | bytes, list[dict[str, Any]] | list[FaceLandmarkQA]]],
    *,
    enabled: bool = False,
    blend_mode: str = "auto",
    open_threshold: float = 0.55,
    min_improvement: float = 0.15,
    max_match_distance: float = 0.18,
) -> EyesCompositeResult:
    """Opt-in local Poisson-blended eye transplant from donor burst frame(s) into base frame."""
    if not enabled:
        return EyesCompositeResult(
            applied=False,
            base_asset_id=base_asset_id,
            donor_asset_ids=[],
            transplanted_faces=[],
            method="none",
            reason="disabled (opt-in)",
        )

    base_rgb = _decode_image_rgb(base_image)
    h, w = base_rgb.shape[:2]
    base_faces = denormalize_face_qa_records(base_face_qa, w, h)
    if not base_faces:
        return EyesCompositeResult(
            applied=False,
            base_asset_id=base_asset_id,
            donor_asset_ids=[],
            transplanted_faces=[],
            method="none",
            reason="no face landmarks available on base frame",
        )

    blinking_faces = [
        f for f in base_faces if f.blink_detected or f.eyes_open_score < open_threshold
    ]
    if not blinking_faces:
        return EyesCompositeResult(
            applied=False,
            base_asset_id=base_asset_id,
            donor_asset_ids=[],
            transplanted_faces=[],
            method="none",
            reason="base frame already has all eyes open",
        )

    decoded_donors: list[tuple[str, np.ndarray, list[FaceLandmarkQA]]] = []
    for donor_id, donor_img, donor_qa in donors:
        if donor_id == base_asset_id or not donor_qa:
            continue
        donor_rgb = _decode_image_rgb(donor_img)
        dh, dw = donor_rgb.shape[:2]
        donor_faces = denormalize_face_qa_records(donor_qa, dw, dh)
        if donor_faces:
            decoded_donors.append((donor_id, donor_rgb, donor_faces))

    if not decoded_donors:
        return EyesCompositeResult(
            applied=False,
            base_asset_id=base_asset_id,
            donor_asset_ids=[],
            transplanted_faces=[],
            method="none",
            reason="no usable donor frames with face landmarks",
        )

    result_rgb = base_rgb.copy()
    used_donors: list[str] = []
    transplanted: list[dict[str, Any]] = []
    methods_used: set[str] = set()

    for b_face in blinking_faces:
        bx, by = _face_center_norm(b_face, w, h)
        best_candidate: tuple[float, str, np.ndarray, FaceLandmarkQA] | None = None
        for donor_id, donor_rgb, donor_faces in decoded_donors:
            dh, dw = donor_rgb.shape[:2]
            for d_face in donor_faces:
                if d_face.blink_detected or d_face.eyes_open_score < open_threshold:
                    continue
                if d_face.eyes_open_score < b_face.eyes_open_score + min_improvement:
                    continue
                dx, dy = _face_center_norm(d_face, dw, dh)
                dist = math.hypot(dx - bx, dy - by)
                if dist > max_match_distance:
                    continue
                # Prefer highest donor eye-openness, breaking ties by closest landmark alignment.
                rank_val = d_face.eyes_open_score - 0.25 * dist
                if best_candidate is None or rank_val > best_candidate[0]:
                    best_candidate = (rank_val, donor_id, donor_rgb, d_face)

        if best_candidate is None:
            continue
        _, donor_id, donor_rgb, d_face = best_candidate
        matrix = _estimate_eye_similarity_transform(
            d_face.left_eye, d_face.right_eye, b_face.left_eye, b_face.right_eye
        )
        if matrix is None:
            continue

        warped_donor = cv2.warpAffine(
            donor_rgb,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        iod = math.hypot(
            b_face.right_eye[0] - b_face.left_eye[0],
            b_face.right_eye[1] - b_face.left_eye[1],
        )
        rx = max(8, int(round(iod * 0.28)))
        ry = max(6, int(round(iod * 0.19)))

        face_updated = result_rgb
        blended_eyes = 0
        eye_method = "none"
        for eye_pt in (b_face.left_eye, b_face.right_eye):
            res_eye = _blend_local_eye_patch(
                warped_donor, face_updated, eye_pt, (rx, ry), blend_mode=blend_mode
            )
            if res_eye is not None:
                face_updated, eye_method = res_eye
                blended_eyes += 1

        if blended_eyes == 2:
            result_rgb = face_updated
            methods_used.add(eye_method)
            if donor_id not in used_donors:
                used_donors.append(donor_id)
            transplanted.append(
                {
                    "person_index": b_face.person_index,
                    "donor_asset_id": donor_id,
                    "base_eyes_open_score": round(b_face.eyes_open_score, 4),
                    "donor_eyes_open_score": round(d_face.eyes_open_score, 4),
                    "left_eye": [round(b_face.left_eye[0], 2), round(b_face.left_eye[1], 2)],
                    "right_eye": [round(b_face.right_eye[0], 2), round(b_face.right_eye[1], 2)],
                    "method": eye_method,
                }
            )

    if not transplanted:
        return EyesCompositeResult(
            applied=False,
            base_asset_id=base_asset_id,
            donor_asset_ids=[],
            transplanted_faces=[],
            method="none",
            reason="no matching open-eyed donor face satisfied alignment and openness criteria",
        )

    method_label = (
        next(iter(methods_used))
        if len(methods_used) == 1
        else ",".join(sorted(methods_used))
    )
    return EyesCompositeResult(
        applied=True,
        base_asset_id=base_asset_id,
        donor_asset_ids=used_donors,
        transplanted_faces=transplanted,
        method=method_label,
        reason=(
            f"transplanted open eyes for {len(transplanted)} face(s) "
            f"from {len(used_donors)} donor frame(s) via {method_label}"
        ),
        image_rgb=result_rgb,
    )
