"""Synthetic image fixture builders for Immich Triage tests."""

from __future__ import annotations

import io
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _encode_jpeg(pil_img: Image.Image, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_portrait_array(
    *,
    width: int = 720,
    height: int = 720,
    eyes_open: bool = True,
    bokeh_bg: bool = False,
) -> np.ndarray:
    """Build a textured human-face-like portrait suitable for sharpness and eye tests."""
    # Textured background vs creamy bokeh background
    rng = np.random.default_rng(42)
    bg = rng.integers(35, 195, size=(height, width, 3), dtype=np.uint8)
    for y in range(0, height, 24):
        cv2.line(bg, (0, y), (width, y), (70, 120, 90), 2)
    for x in range(0, width, 24):
        cv2.line(bg, (x, 0), (x, height), (90, 110, 75), 2)
    if bokeh_bg:
        bg = cv2.GaussianBlur(bg, (61, 61), 22.0)

    img = bg.copy()
    cx, cy = width // 2, height // 2

    # Shoulders & shirt
    cv2.ellipse(img, (cx, int(height * 0.96)), (220, 150), 0, 0, 360, (48, 72, 118), -1)

    # Hair silhouette
    cv2.ellipse(img, (cx, cy - 15), (155, 195), 0, 0, 360, (42, 30, 24), -1)

    # Face oval with subtle skin shading and fine pore/freckle texture for sharpness measurement
    skin = np.zeros_like(img)
    cv2.ellipse(skin, (cx, cy + 5), (125, 165), 0, 0, 360, (226, 184, 154), -1)
    face_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.ellipse(face_mask, (cx, cy + 5), (125, 165), 0, 0, 360, 255, -1)
    skin_noise = rng.integers(-10, 11, size=(height, width, 3), dtype=np.int16)
    face_area = np.clip(skin.astype(np.int16) + skin_noise, 0, 255).astype(np.uint8)
    img[face_mask > 0] = face_area[face_mask > 0]

    # Eyebrows
    cv2.line(img, (cx - 75, cy - 48), (cx - 22, cy - 54), (45, 32, 26), 6)
    cv2.line(img, (cx + 22, cy - 54), (cx + 75, cy - 48), (45, 32, 26), 6)

    # Eyes (open vs closed/blink)
    for ex in (cx - 48, cx + 48):
        ey = cy - 22
        if eyes_open:
            cv2.ellipse(img, (ex, ey), (22, 12), 0, 0, 360, (245, 245, 245), -1)
            cv2.circle(img, (ex, ey), 9, (68, 92, 130), -1)
            cv2.circle(img, (ex, ey), 4, (15, 15, 18), -1)
            cv2.circle(img, (ex - 3, ey - 3), 2, (255, 255, 255), -1)
            cv2.ellipse(img, (ex, ey), (22, 12), 0, 0, 360, (35, 24, 20), 2)
        else:
            cv2.line(img, (ex - 20, ey + 2), (ex + 20, ey + 2), (45, 30, 24), 4)

    # Nose bridge + nostrils + mouth
    cv2.line(img, (cx, cy - 18), (cx - 6, cy + 28), (190, 146, 120), 3)
    cv2.line(img, (cx - 12, cy + 32), (cx + 12, cy + 32), (165, 118, 94), 2)
    cv2.ellipse(img, (cx, cy + 72), (38, 12), 0, 0, 180, (175, 84, 88), 4)
    return img


def make_sharp_portrait_jpeg(*, eyes_open: bool = True, bokeh_bg: bool = False) -> bytes:
    arr = make_portrait_array(eyes_open=eyes_open, bokeh_bg=bokeh_bg)
    return _encode_jpeg(Image.fromarray(arr))


def make_motion_blurred_jpeg(kernel_size: int = 27) -> bytes:
    arr = make_portrait_array(eyes_open=True, bokeh_bg=False)
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0 / kernel_size
    blurred = cv2.filter2D(arr, -1, kernel)
    blurred = cv2.GaussianBlur(blurred, (13, 13), 4.0)
    return _encode_jpeg(Image.fromarray(blurred))


def make_bokeh_flower_jpeg() -> bytes:
    """Non-face shallow-DOF bokeh scene: crisp foreground flower, heavily blurred background."""
    w, h = 800, 600
    rng = np.random.default_rng(7)
    bg = rng.integers(30, 170, size=(h, w, 3), dtype=np.uint8)
    for r in range(0, 800, 40):
        cv2.circle(bg, (int((r * 7) % w), int((r * 3) % h)), 28, (95, 165, 80), -1)
    bg = cv2.GaussianBlur(bg, (65, 65), 24.0)

    # Crisp geometric petals & center texture in foreground
    cx, cy = w // 2, h // 2
    for angle in range(0, 360, 30):
        rad = np.deg2rad(angle)
        px = int(cx + np.cos(rad) * 85)
        py = int(cy + np.sin(rad) * 85)
        cv2.circle(bg, (px, py), 34, (235, 95, 145), -1)
        cv2.circle(bg, (px, py), 34, (150, 30, 75), 2)
    cv2.circle(bg, (cx, cy), 42, (245, 200, 45), -1)
    for dy in range(-28, 29, 8):
        for dx in range(-28, 29, 8):
            if dx * dx + dy * dy <= 28 * 28:
                cv2.circle(bg, (cx + dx, cy + dy), 2, (120, 75, 15), -1)
    return _encode_jpeg(Image.fromarray(bg))


def make_black_pocket_jpeg(width: int = 640, height: int = 480) -> bytes:
    arr = np.full((height, width, 3), 3, dtype=np.uint8)
    return _encode_jpeg(Image.fromarray(arr))


def make_overexposed_jpeg(width: int = 640, height: int = 480) -> bytes:
    arr = np.full((height, width, 3), 252, dtype=np.uint8)
    return _encode_jpeg(Image.fromarray(arr))


def make_meme_jpeg(
    top_text: str = "WHEN THE DEPLOY WORKS",
    bottom_text: str = "ON THE FIRST TRY",
) -> bytes:
    w, h = 720, 720
    img = Image.new("RGB", (w, h), (42, 68, 112))
    draw = ImageDraw.Draw(img)
    # Colorful graphic backdrop
    draw.rectangle([40, 120, 680, 600], fill=(235, 175, 62), outline=(255, 255, 255), width=6)
    draw.ellipse([230, 210, 490, 470], fill=(220, 78, 66), outline=(20, 20, 20), width=5)
    draw.ellipse([295, 295, 335, 335], fill=(255, 255, 255))
    draw.ellipse([385, 295, 425, 335], fill=(255, 255, 255))
    draw.arc([290, 340, 430, 420], start=10, end=170, fill=(20, 20, 20), width=6)

    font = _load_font(48)
    for text, y in ((top_text, 34), (bottom_text, h - 92)):
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        x = max(16, (w - tw) // 2)
        draw.text(
            (x, y),
            text,
            font=font,
            fill=(255, 255, 255),
            stroke_width=4,
            stroke_fill=(0, 0, 0),
        )
    return _encode_jpeg(img)


def make_screenshot_jpeg(width: int = 1080, height: int = 2340) -> bytes:
    """Build a tall mobile chat/settings UI screenshot."""
    img = Image.new("RGB", (width, height), (242, 244, 248))
    draw = ImageDraw.Draw(img)
    font_hdr = _load_font(42)
    font_msg = _load_font(34)

    # Top status + app bar
    draw.rectangle([0, 0, width, 160], fill=(24, 34, 52))
    draw.text((40, 32), "9:41 AM        5G  92%", font=font_msg, fill=(210, 220, 235))
    draw.text((40, 92), "<  Team Chat   (Online)", font=font_hdr, fill=(255, 255, 255))

    # Chat bubbles
    bubbles = [
        (False, 220, "Hey, did you back up the server?"),
        (True, 390, "Yes, Immich snapshot finished."),
        (False, 560, "Awesome, sending the receipt PDF."),
        (True, 730, "Got it! Checking settings now."),
    ]
    for is_me, y, msg in bubbles:
        x1 = 220 if is_me else 40
        x2 = width - 40 if is_me else width - 200
        fill = (212, 240, 255) if is_me else (255, 255, 255)
        draw.rounded_rectangle([x1, y, x2, y + 120], radius=24, fill=fill, outline=(195, 205, 220), width=2)
        draw.text((x1 + 28, y + 36), msg, font=font_msg, fill=(25, 30, 40))

    # Bottom toolbar
    draw.rectangle([0, height - 180, width, height], fill=(255, 255, 255), outline=(210, 215, 225), width=2)
    draw.rounded_rectangle([40, height - 140, width - 220, height - 40], radius=32, fill=(235, 238, 244))
    draw.text((80, height - 110), "Message...", font=font_msg, fill=(115, 125, 140))
    draw.rounded_rectangle([width - 190, height - 140, width - 40, height - 40], radius=24, fill=(15, 98, 254))
    draw.text((width - 155, height - 110), "Send", font=font_msg, fill=(255, 255, 255))
    return _encode_jpeg(img)


def make_receipt_jpeg() -> bytes:
    w, h = 640, 960
    img = Image.new("RGB", (w, h), (250, 249, 245))
    draw = ImageDraw.Draw(img)
    font_title = _load_font(34)
    font_line = _load_font(24)

    draw.rectangle([40, 40, w - 40, h - 40], fill=(255, 255, 255), outline=(210, 210, 210), width=2)
    draw.text((150, 75), "GROCERY MARKET #42", font=font_title, fill=(20, 20, 20))
    draw.text((160, 125), "TAX INVOICE / RECEIPT", font=font_line, fill=(40, 40, 40))
    draw.line([70, 175, w - 70, 175], fill=(50, 50, 50), width=2)

    lines = [
        ("1x COFFEE BEANS 500G", "$14.50"),
        ("2x OAT MILK 1L", "$7.80"),
        ("1x SOURDOUGH LOAF", "$5.25"),
        ("3x BANANAS KG", "$4.20"),
        ("1x OLIVE OIL 750ML", "$12.90"),
    ]
    y = 210
    for name, price in lines:
        draw.text((75, y), name, font=font_line, fill=(30, 30, 30))
        draw.text((w - 170, y), price, font=font_line, fill=(30, 30, 30))
        y += 58

    draw.line([70, y + 20, w - 70, y + 20], fill=(50, 50, 50), width=2)
    draw.text((75, y + 50), "SUBTOTAL", font=font_line, fill=(30, 30, 30))
    draw.text((w - 170, y + 50), "$44.65", font=font_line, fill=(30, 30, 30))
    draw.text((75, y + 100), "TAX (8%)", font=font_line, fill=(30, 30, 30))
    draw.text((w - 170, y + 100), "$3.57", font=font_line, fill=(30, 30, 30))
    draw.text((75, y + 165), "TOTAL PAID VISA", font=font_title, fill=(10, 10, 10))
    draw.text((w - 190, y + 165), "$48.22", font=font_title, fill=(10, 10, 10))
    return _encode_jpeg(img)


def make_immich_asset_dto(
    asset_id: str,
    *,
    asset_type: str = "IMAGE",
    file_name: str = "IMG_0001.jpg",
    original_path: str | None = None,
    file_created_at: str = "2026-10-15T10:00:00.000Z",
    updated_at: str = "2026-10-15T10:01:00.000Z",
    make: str | None = "Apple",
    model: str | None = "iPhone 15 Pro",
    width: int = 720,
    height: int = 720,
    file_size: int = 420_000,
    visibility: str = "timeline",
    is_favorite: bool = False,
    duplicate_id: str | None = None,
    live_photo_video_id: str | None = None,
    stack_id: str | None = None,
    stack_primary_id: str | None = None,
    stack_asset_count: int | None = None,
    description: str | None = None,
    rating: int | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    tags: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": asset_id,
        "type": asset_type,
        "originalFileName": file_name,
        "originalPath": original_path or f"/library/{file_name}",
        "createdAt": file_created_at,
        "fileCreatedAt": file_created_at,
        "updatedAt": updated_at,
        "visibility": visibility,
        "isArchived": visibility == "archive",
        "isFavorite": is_favorite,
        "isTrashed": False,
        "trashedAt": None,
        "duplicateId": duplicate_id,
        "livePhotoVideoId": live_photo_video_id,
        "checksum": f"sha1-{asset_id}",
        "width": width,
        "height": height,
        "tags": list(tags or []),
        "exifInfo": {
            "make": make,
            "model": model,
            "dateTimeOriginal": file_created_at,
            "exifImageWidth": width,
            "exifImageHeight": height,
            "fileSizeInByte": file_size,
            "description": description,
            "rating": rating,
            "latitude": latitude,
            "longitude": longitude,
        },
    }
    if stack_id is not None:
        stack_obj: dict[str, Any] = {
            "id": stack_id,
            "primaryAssetId": stack_primary_id or asset_id,
        }
        if stack_asset_count is not None:
            stack_obj["assetCount"] = stack_asset_count
        payload["stack"] = stack_obj
    return payload
