"""Real TensorFlow GradientTape Grad-CAM for NeuroVision AI (EfficientNetB0).

Highlights image regions that influenced the model prediction. Does NOT
represent a confirmed lesion boundary, segmentation mask, or tumor measurement.
"""

from __future__ import annotations

import base64
import io
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def compute_gradcam_heatmap(
    model,
    model_input_batch: np.ndarray,
    class_index: int,
    layer_name: str = "top_activation",
) -> Optional[np.ndarray]:
    """Compute normalized [0, 1] Grad-CAM heatmap for the target class index."""
    import tensorflow as tf

    try:
        target_layer = model.get_layer(layer_name)
    except ValueError:
        # Fallback to last 4D conv/activation layer if layer name differs
        target_layer = None
        for layer in reversed(model.layers):
            if len(layer.output_shape) == 4:
                target_layer = layer
                break
        if target_layer is None:
            return None

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[target_layer.output, model.output],
    )

    tensor_input = tf.convert_to_tensor(model_input_batch, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(tensor_input, training=False)
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if float(max_val.numpy()) <= 1e-8:
        return np.zeros((conv_map.shape[0], conv_map.shape[1]), dtype=np.float32)
    heatmap = heatmap / max_val
    return heatmap.numpy().astype(np.float32)


def render_gradcam_overlay(
    display_rgb: np.ndarray,
    heatmap: np.ndarray,
    output_size: Tuple[int, int] = (448, 448),
    alpha: float = 0.42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resize aligned MRI and produce crisp Grad-CAM overlay RGB arrays."""
    orig_up = cv2.resize(
        display_rgb, (output_size[1], output_size[0]), interpolation=cv2.INTER_CUBIC
    )
    heat_up = cv2.resize(
        heatmap, (output_size[1], output_size[0]), interpolation=cv2.INTER_CUBIC
    )
    heat_up = np.clip(heat_up, 0.0, 1.0)
    heat_u8 = np.uint8(np.round(heat_up * 255.0))
    cmap_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    cmap_rgb = cv2.cvtColor(cmap_bgr, cv2.COLOR_BGR2RGB)

    overlay = (
        orig_up.astype(np.float32) * (1.0 - alpha)
        + cmap_rgb.astype(np.float32) * alpha
    )
    overlay_u8 = np.clip(np.round(overlay), 0, 255).astype(np.uint8)
    return orig_up, overlay_u8


def rgb_array_to_png_bytes(rgb_array: np.ndarray) -> bytes:
    """Encode uint8 RGB array to PNG bytes."""
    buf = io.BytesIO()
    Image.fromarray(rgb_array.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def png_bytes_to_data_url(png_bytes: bytes) -> str:
    """Convert PNG bytes to an inline browser data URL."""
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}"
