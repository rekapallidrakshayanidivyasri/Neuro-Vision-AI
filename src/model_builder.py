"""Shared Keras EfficientNetB0 architecture builder for NeuroVision AI.

Using ImageNet-initialized EfficientNetB0 backbone weights plus NumPy-saved
classification head weights completely avoids two known TensorFlow 2.10.1
bugs:
1. EagerTensor JSON serialization error in EfficientNetB0 Normalization (.h5)
2. Normalization mean/variance reset when rebuilding with weights=None

It also preserves exact flat layer names (e.g. 'top_activation') for real
tf.GradientTape Grad-CAM visualizations.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from src.config import CLASS_NAMES, INPUT_SHAPE

DROPOUT_1 = 0.35
DROPOUT_2 = 0.25
HIDDEN_UNITS = 256
L2_REG = 1e-4


def build_efficientnet_b0_model(
    weights: str | None = "imagenet",
    num_classes: int = len(CLASS_NAMES),
) -> tf.keras.Model:
    """Construct the flat end-to-end EfficientNetB0 classification model."""
    base_model = tf.keras.applications.EfficientNetB0(
        weights=weights,
        include_top=False,
        input_shape=INPUT_SHAPE,
    )
    base_model.trainable = False

    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(base_model.output)
    x = tf.keras.layers.Dropout(DROPOUT_1, name="head_drop1")(x)
    x = tf.keras.layers.Dense(
        HIDDEN_UNITS,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(L2_REG),
        name="head_fc1",
    )(x)
    x = tf.keras.layers.Dropout(DROPOUT_2, name="head_drop2")(x)
    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax", name="predictions"
    )(x)

    return tf.keras.Model(
        inputs=base_model.input,
        outputs=outputs,
        name="NeuroVision_EfficientNetB0",
    )


def save_head_weights(model: tf.keras.Model, weights_path: str) -> None:
    """Save trained classification head weights cleanly as NumPy arrays."""
    fc1_w, fc1_b = model.get_layer("head_fc1").get_weights()
    pred_w, pred_b = model.get_layer("predictions").get_weights()
    np.savez_compressed(
        str(weights_path),
        fc1_w=fc1_w,
        fc1_b=fc1_b,
        pred_w=pred_w,
        pred_b=pred_b,
    )


def load_trained_model(weights_path: str) -> tf.keras.Model:
    """Rebuild exact EfficientNetB0 + ImageNet backbone and load trained head."""
    model = build_efficientnet_b0_model(weights="imagenet")
    data = np.load(str(weights_path))
    model.get_layer("head_fc1").set_weights([data["fc1_w"], data["fc1_b"]])
    model.get_layer("predictions").set_weights([data["pred_w"], data["pred_b"]])
    return model
