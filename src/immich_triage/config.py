"""Configuration resolution for Immich Triage."""

from __future__ import annotations

import contextlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def default_data_dir() -> Path:
    """Return the platform-appropriate local data directory for cache and SQLite state."""
    override = os.environ.get("IMMICH_TRIAGE_DATA_DIR")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
        return base / "ImmichTriage"
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data).expanduser() if xdg_data else Path.home() / ".local" / "share"
    return base / "ImmichTriage"


def _parse_csv_list(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def load_saved_config(data_dir: Path) -> dict[str, Any]:
    """Load persisted thresholds and allowlists from data_dir/config.json if present."""
    cfg_path = data_dir / "config.json"
    if not cfg_path.exists():
        return {}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_saved_config(data_dir: Path, payload: dict[str, Any]) -> Path:
    """Persist calibrated thresholds or allowlists into data_dir/config.json."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = data_dir / "config.json"
    existing = load_saved_config(data_dir)
    merged = {**existing, **payload}
    cfg_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    return cfg_path


@dataclass(slots=True)
class TriageSettings:
    """Runtime settings shared across CLI, scorer, burst ranker, and web server."""

    immich_url: str = ""
    api_key: str = ""
    data_dir: Path = default_data_dir()
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    batch_size: int = 32
    concurrency: int = 12
    burst_window_seconds: float = 10.0
    burst_clip_threshold: float = 0.78
    junk_threshold: float = 0.72
    meme_threshold: float = 0.80
    blur_threshold: float = 0.42
    review_album_name: str = "Triage: Review"
    face_model_path: Path | None = None
    onnx_face_model_path: Path | None = None
    face_backend: str = "auto"
    allow_cameras: tuple[str, ...] = ()
    ignore_albums: tuple[str, ...] = ()
    device: str = "auto"
    offline: bool = False
    fullsize_cache_max_bytes: int = 128 * 1024 * 1024
    tier2_score_gap_threshold: float = 8.0
    best_eyes_composite: bool = False
    preserve_metadata: bool = True
    raw_jpeg_preference: str = "auto"
    pair_raw_jpeg: bool = False

    @property
    def db_path(self) -> Path:
        return self.data_dir / "triage.db"

    @property
    def thumbs_dir(self) -> Path:
        return self.data_dir / "thumbs"

    @property
    def fullsize_cache_dir(self) -> Path:
        return self.data_dir / "fullsize_cache"

    @property
    def composites_dir(self) -> Path:
        return self.data_dir / "composites"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def config_path(self) -> Path:
        return self.data_dir / "config.json"

    def _resolve_model_path(self, explicit: Path | None, env_var: str, default_name: str) -> Path:
        if explicit is not None:
            return explicit
        env_path = os.environ.get(env_var)
        if env_path:
            return Path(env_path).expanduser()
        return self.models_dir / default_name

    @property
    def resolved_face_model_path(self) -> Path:
        return self._resolve_model_path(
            self.face_model_path, "IMMICH_FACE_MODEL_PATH", "face_landmarker.task"
        )

    @property
    def resolved_onnx_face_model_path(self) -> Path:
        return self._resolve_model_path(
            self.onnx_face_model_path, "IMMICH_ONNX_FACE_MODEL", "face_detection_yunet_2026may.onnx"
        )

    @property
    def model_key(self) -> str:
        return f"{self.clip_model}:{self.clip_pretrained}:v1"

    @property
    def thresholds_key(self) -> str:
        cams = ",".join(sorted(c.lower() for c in self.allow_cameras))
        return (
            f"m={self.meme_threshold:.3f}:j={self.junk_threshold:.3f}"
            f":b={self.blur_threshold:.3f}:c={cams}"
        )


def resolve_settings(
    *,
    immich_url: str | None = None,
    api_key: str | None = None,
    data_dir: Path | str | None = None,
    clip_model: str | None = None,
    clip_pretrained: str | None = None,
    batch_size: int | None = None,
    concurrency: int | None = None,
    burst_window_seconds: float | None = None,
    burst_clip_threshold: float | None = None,
    junk_threshold: float | None = None,
    meme_threshold: float | None = None,
    blur_threshold: float | None = None,
    review_album_name: str | None = None,
    face_backend: str | None = None,
    allow_cameras: list[str] | tuple[str, ...] | None = None,
    ignore_albums: list[str] | tuple[str, ...] | None = None,
    device: str | None = None,
    offline: bool | None = None,
    fullsize_cache_max_bytes: int | None = None,
    tier2_score_gap_threshold: float | None = None,
    best_eyes_composite: bool | None = None,
    preserve_metadata: bool | None = None,
    raw_jpeg_preference: str | None = None,
    pair_raw_jpeg: bool | None = None,
) -> TriageSettings:
    """Resolve settings from CLI overrides, env vars, data_dir/config.json, then defaults."""
    resolved_dir = Path(data_dir).expanduser() if data_dir else default_data_dir()
    defaults = TriageSettings(data_dir=resolved_dir)
    saved = load_saved_config(resolved_dir)

    def _pick_float(explicit: float | None, env_name: str, key: str, default: float) -> float:
        if explicit is not None:
            return float(explicit)
        env_val = os.environ.get(env_name)
        if env_val:
            try:
                return float(env_val)
            except ValueError:
                pass
        if isinstance(saved.get(key), (int, float)):
            return float(saved[key])
        return default

    def _pick_list(
        explicit: list[str] | tuple[str, ...] | None, env_name: str, key: str
    ) -> tuple[str, ...]:
        if explicit is not None:
            return tuple(x.strip() for x in explicit if x and x.strip())
        env_val = os.environ.get(env_name)
        if env_val:
            return _parse_csv_list(env_val)
        raw = saved.get(key)
        if isinstance(raw, list):
            return tuple(str(x).strip() for x in raw if str(x).strip())
        return ()

    def _pick_bool(explicit: bool | None, env_name: str, key: str, default: bool) -> bool:
        if explicit is not None:
            return bool(explicit)
        env_val = os.environ.get(env_name)
        if env_val is not None and env_val.strip():
            return env_val.strip().lower() in ("1", "true", "yes", "on")
        if isinstance(saved.get(key), bool):
            return bool(saved[key])
        return default

    resolved_fullsize_cap = defaults.fullsize_cache_max_bytes
    if fullsize_cache_max_bytes is not None:
        resolved_fullsize_cap = max(0, int(fullsize_cache_max_bytes))
    else:
        env_mb = os.environ.get("IMMICH_TRIAGE_FULLSIZE_CACHE_MB")
        if env_mb:
            with contextlib.suppress(ValueError, OverflowError):
                parsed_mb = float(env_mb)
                if math.isfinite(parsed_mb):
                    resolved_fullsize_cap = max(0, int(parsed_mb * 1024 * 1024))
        elif isinstance(saved.get("fullsize_cache_mb"), (int, float)) and not isinstance(
            saved.get("fullsize_cache_mb"), bool
        ):
            parsed_mb = float(saved["fullsize_cache_mb"])
            if math.isfinite(parsed_mb):
                resolved_fullsize_cap = max(0, int(parsed_mb * 1024 * 1024))
        elif isinstance(saved.get("fullsize_cache_max_bytes"), int) and not isinstance(
            saved.get("fullsize_cache_max_bytes"), bool
        ):
            resolved_fullsize_cap = max(0, int(saved["fullsize_cache_max_bytes"]))

    return TriageSettings(
        immich_url=(immich_url or os.environ.get("IMMICH_URL") or "").strip(),
        api_key=(api_key or os.environ.get("IMMICH_API_KEY") or "").strip(),
        data_dir=resolved_dir,
        clip_model=clip_model or os.environ.get("IMMICH_TRIAGE_CLIP_MODEL") or defaults.clip_model,
        clip_pretrained=(
            clip_pretrained
            or os.environ.get("IMMICH_TRIAGE_CLIP_PRETRAINED")
            or defaults.clip_pretrained
        ),
        batch_size=batch_size if batch_size is not None else defaults.batch_size,
        concurrency=concurrency if concurrency is not None else defaults.concurrency,
        burst_window_seconds=(
            burst_window_seconds
            if burst_window_seconds is not None
            else defaults.burst_window_seconds
        ),
        burst_clip_threshold=(
            burst_clip_threshold
            if burst_clip_threshold is not None
            else defaults.burst_clip_threshold
        ),
        junk_threshold=_pick_float(
            junk_threshold, "IMMICH_TRIAGE_JUNK_THRESHOLD", "junk_threshold", defaults.junk_threshold
        ),
        meme_threshold=_pick_float(
            meme_threshold, "IMMICH_TRIAGE_MEME_THRESHOLD", "meme_threshold", defaults.meme_threshold
        ),
        blur_threshold=_pick_float(
            blur_threshold, "IMMICH_TRIAGE_BLUR_THRESHOLD", "blur_threshold", defaults.blur_threshold
        ),
        review_album_name=review_album_name or defaults.review_album_name,
        face_backend=(
            face_backend
            or os.environ.get("IMMICH_TRIAGE_FACE_BACKEND")
            or str(saved.get("face_backend") or defaults.face_backend)
        ).strip().lower(),
        allow_cameras=_pick_list(allow_cameras, "IMMICH_TRIAGE_ALLOW_CAMERAS", "allow_cameras"),
        ignore_albums=_pick_list(ignore_albums, "IMMICH_TRIAGE_IGNORE_ALBUMS", "ignore_albums"),
        device=device or os.environ.get("IMMICH_TRIAGE_DEVICE") or defaults.device,
        offline=_pick_bool(offline, "IMMICH_TRIAGE_OFFLINE", "offline", defaults.offline),
        fullsize_cache_max_bytes=resolved_fullsize_cap,
        tier2_score_gap_threshold=max(
            0.0,
            _pick_float(
                tier2_score_gap_threshold,
                "IMMICH_TRIAGE_TIER2_SCORE_GAP",
                "tier2_score_gap_threshold",
                defaults.tier2_score_gap_threshold,
            ),
        ),
        best_eyes_composite=_pick_bool(
            best_eyes_composite,
            "IMMICH_TRIAGE_BEST_EYES_COMPOSITE",
            "best_eyes_composite",
            defaults.best_eyes_composite,
        ),
        preserve_metadata=_pick_bool(
            preserve_metadata,
            "IMMICH_TRIAGE_PRESERVE_METADATA",
            "preserve_metadata",
            defaults.preserve_metadata,
        ),
        raw_jpeg_preference=(
            raw_jpeg_preference
            or os.environ.get("IMMICH_TRIAGE_RAW_JPEG_PREFERENCE")
            or str(saved.get("raw_jpeg_preference") or defaults.raw_jpeg_preference)
        ).strip().lower(),
        pair_raw_jpeg=_pick_bool(
            pair_raw_jpeg,
            "IMMICH_TRIAGE_PAIR_RAW_JPEG",
            "pair_raw_jpeg",
            defaults.pair_raw_jpeg,
        ),
    )
