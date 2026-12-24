"""Reproducible MRI image validation and preprocessing for EfficientNetB0.

Shared identically by training, held-out evaluation, and Flask inference so
there is zero preprocessing drift.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import (
    ALLOWED_EXTENSIONS,
    IMG_SIZE,
    MAX_IMAGE_DIM,
    MIN_IMAGE_DIM,
    USE_ROI_CROP,
)


class InvalidMRIImageError(ValueError):
    """Raised when an uploaded file cannot be accepted as a valid image."""


def validate_filename_extension(filename: str) -> str:
    """Validate uploaded filename extension against backend-supported formats."""
    if not filename or "." not in filename:
        raise InvalidMRIImageError(
            "Unsupported file format. Please upload a PNG, JPG, or JPEG image."
        )
    ext = filename.rsplit(".", 1)[1].lower().strip()
    if ext not in ALLOWED_EXTENSIONS:
        allowed_str = ", ".join(sorted(e.upper() for e in ALLOWED_EXTENSIONS))
        raise InvalidMRIImageError(
            f"Unsupported file format '.{ext}'. Only {allowed_str} images are supported."
        )
    return ext


def load_pil_from_bytes(raw_bytes: bytes, filename: str = "") -> Image.Image:
    """Safely decode image bytes into an EXIF-corrected RGB PIL image."""
    if filename:
        validate_filename_extension(filename)
    if not raw_bytes:
        raise InvalidMRIImageError("The uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            img = ImageOps.exif_transpose(img)
            w, h = img.size
            if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
                raise InvalidMRIImageError(
                    f"Image dimensions ({w}x{h}) are too small. "
                    f"Minimum supported size is {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM} pixels."
                )
            if w > MAX_IMAGE_DIM or h > MAX_IMAGE_DIM:
                raise InvalidMRIImageError(
                    f"Image dimensions ({w}x{h}) exceed the maximum supported "
                    f"limit of {MAX_IMAGE_DIM}x{MAX_IMAGE_DIM} pixels."
                )
            return img.convert("RGB")
    except InvalidMRIImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidMRIImageError(
            "Unable to decode image file. Please upload a valid PNG, JPG, or JPEG image."
        ) from exc


def load_pil_from_path(path: str | Path) -> Image.Image:
    """Load an image file path as RGB PIL image with EXIF orientation fix."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {p}")
    with Image.open(p) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")


def crop_brain_roi(rgb_array: np.ndarray, threshold: int = 10, pad_ratio: float = 0.04) -> np.ndarray:
    """Gently trim empty black borders around the MRI skull/brain region.

    Falls back to the original array if no meaningful foreground is detected
    or if the detected crop is too small (prevents accidental over-cropping).
    """
    h, w = rgb_array.shape[:2]
    gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
    mask = gray > threshold
    coords = np.argwhere(mask)
    if coords.size == 0:
        return rgb_array

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1

    crop_h = y1 - y0
    crop_w = x1 - x0
    if crop_h < h * 0.30 or crop_w < w * 0.30:
        return rgb_array

    pad_y = int(round(crop_h * pad_ratio))
    pad_x = int(round(crop_w * pad_ratio))
    y0 = max(0, y0 - pad_y)
    x0 = max(0, x0 - pad_x)
    y1 = min(h, y1 + pad_y)
    x1 = min(w, x1 + pad_x)
    return rgb_array[y0:y1, x0:x1]


def preprocess_pil_image(
    pil_image: Image.Image,
    target_size: Tuple[int, int] = IMG_SIZE,
    use_roi_crop: bool = USE_ROI_CROP,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert PIL RGB image into EfficientNetB0 input tensor array.

    Note on Keras EfficientNetB0 (TF 2.10+):
    The EfficientNetB0 architecture includes an internal Rescaling(1/255)
    and ImageNet Normalization layer, so it expects float32 RGB values in
    the [0.0, 255.0] range (equivalent to keras.applications.efficientnet.preprocess_input).

    Returns:
        model_input: float32 array of shape (target_h, target_w, 3) in [0, 255]
        display_rgb: uint8 array of shape (target_h, target_w, 3) aligned with Grad-CAM
    """
    rgb = np.array(pil_image.convert("RGB"), dtype=np.uint8)
    if use_roi_crop:
        rgb = crop_brain_roi(rgb)

    resized = cv2.resize(rgb, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)
    model_input = resized.astype(np.float32)
    return model_input, resized


def preprocess_batch(
    paths: list[str | Path],
    target_size: Tuple[int, int] = IMG_SIZE,
    use_roi_crop: bool = USE_ROI_CROP,
) -> np.ndarray:
    """Preprocess a batch of image paths into a float32 numpy array (N, H, W, 3)."""
    items = []
    for p in paths:
        pil_img = load_pil_from_path(p)
        arr, _ = preprocess_pil_image(pil_img, target_size=target_size, use_roi_crop=use_roi_crop)
        items.append(arr)
    return np.stack(items, axis=0)
