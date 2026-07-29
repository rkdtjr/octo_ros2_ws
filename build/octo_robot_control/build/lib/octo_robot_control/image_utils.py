"""Camera-role-neutral image preprocessing helpers."""

from __future__ import annotations

import cv2
import numpy as np


def center_crop_with_zoom(image_bgr: np.ndarray, zoom: float) -> np.ndarray:
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Image is empty")
    if zoom <= 0.0:
        raise ValueError("Zoom must be greater than zero")
    height, width = image_bgr.shape[:2]
    crop_size = max(1, min(int(round(min(height, width) / zoom)), height, width))
    start_x = (width - crop_size) // 2
    start_y = (height - crop_size) // 2
    return image_bgr[start_y:start_y + crop_size, start_x:start_x + crop_size]


def encode_model_image(
    image_bgr: np.ndarray,
    size: tuple[int, int],
    zoom: float,
    jpeg_quality: int,
) -> tuple[bytes, np.ndarray]:
    """Return JPEG bytes and the RGB image reconstructed from those bytes."""
    cropped = center_crop_with_zoom(image_bgr, zoom)
    resized = cv2.resize(cropped, size, interpolation=cv2.INTER_AREA)
    success, encoded = cv2.imencode(
        ".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    if not success:
        raise ValueError("JPEG encoding failed")
    jpeg = encoded.tobytes()
    decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("JPEG verification decode failed")
    return jpeg, np.ascontiguousarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB))


def decode_jpeg_rgb(encoded: bytes) -> np.ndarray:
    decoded = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("JPEG decoding failed")
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)

