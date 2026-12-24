"""Train EfficientNetB0 transfer-learning model for NeuroVision AI.

Uses the verified zero-leakage MD5-deduplicated split in dataset/split_manifest.csv:
- train: 4,708 images (with horizontal-flip feature augmentation = 9,416 views)
- val:   1,009 images (used strictly for early stopping & checkpoint selection)
- test:  1,009 images (STRICTLY HELD OUT — never touched during training)

Builds a flat end-to-end Keras EfficientNetB0 graph so top_conv / top_activation
layers are directly accessible for tf.GradientTape Grad-CAM at inference time.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASS_NAMES,
    DATASET_DIR,
    IMG_SIZE,
    INPUT_SHAPE,
    MODEL_METADATA_PATH,
    MODEL_NAME,
    MODEL_PATH,
    MODEL_VERSION,
    MODELS_DIR,
    SPLIT_MANIFEST_PATH,
    TRAINING_CURVES_PATH,
    USE_ROI_CROP,
)
from src.model_builder import (
    DROPOUT_1,
    DROPOUT_2,
    HIDDEN_UNITS,
    L2_REG,
    build_efficientnet_b0_model,
)
from src.preprocess import load_pil_from_path, preprocess_pil_image

SEED = 42
BATCH_SIZE = 32
EPOCHS = 50


def set_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_manifest_split(split_name: str) -> tuple[list[Path], np.ndarray]:
    """Load image paths and canonical integer labels for a split."""
    paths: list[Path] = []
    labels: list[int] = []
    with open(SPLIT_MANIFEST_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["split"] != split_name:
                continue
            rel = row["relative_path"].replace("\\", "/")
            # Strip leading 'Brain Tumor MRI/' if DATASET_DIR already points there
            if rel.startswith("Brain Tumor MRI/"):
                rel = rel[len("Brain Tumor MRI/") :]
            img_path = DATASET_DIR / rel
            if not img_path.exists():
                raise FileNotFoundError(f"Missing image in manifest: {img_path}")
            label_name = row["label"]
            if label_name not in CLASS_NAMES:
                raise ValueError(f"Unexpected class label '{label_name}' in manifest.")
            paths.append(img_path)
            labels.append(CLASS_NAMES.index(label_name))
    return paths, np.array(labels, dtype=np.int32)


def extract_features_batched(
    feature_model: tf.keras.Model,
    paths: list[Path],
    augment_hflip: bool = False,
    batch_size: int = BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Preprocess images and extract EfficientNetB0 1280-D GAP embeddings."""
    total = len(paths)
    feats_list: list[np.ndarray] = []
    aug_feats_list: list[np.ndarray] = []
    keep_indices: list[int] = []

    t0 = time.time()
    for start in range(0, total, batch_size):
        chunk_paths = paths[start : start + batch_size]
        batch_imgs = []
        for idx_offset, p in enumerate(chunk_paths):
            pil_img = load_pil_from_path(p)
            arr, _ = preprocess_pil_image(
                pil_img, target_size=IMG_SIZE, use_roi_crop=USE_ROI_CROP
            )
            batch_imgs.append(arr)
            keep_indices.append(start + idx_offset)

        batch_arr = np.stack(batch_imgs, axis=0)
        preds = feature_model.predict(batch_arr, verbose=0)
        feats_list.append(preds.astype(np.float32))

        if augment_hflip:
            flipped = batch_arr[:, :, ::-1, :]
            preds_flip = feature_model.predict(flipped, verbose=0)
            aug_feats_list.append(preds_flip.astype(np.float32))

        done = min(start + batch_size, total)
        if done % 640 == 0 or done == total:
            elapsed = time.time() - t0
            print(f"  Extracted {done}/{total} images ({elapsed:.1f}s)", flush=True)

    feats = np.concatenate(feats_list, axis=0)
    if augment_hflip:
        aug_feats = np.concatenate(aug_feats_list, axis=0)
        return feats, aug_feats
    return feats, np.empty((0, feats.shape[1]), dtype=np.float32)


def plot_training_curves(history: dict, out_path: Path) -> None:
    """Save clean hospital-styled training vs validation curves."""
    epochs = list(range(1, len(history["loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Loss curve
    axes[0].plot(epochs, history["loss"], color="#0f5cc0", linewidth=2.2, label="Training Loss")
    axes[0].plot(epochs, history["val_loss"], color="#0d9488", linewidth=2.2, linestyle="--", label="Validation Loss")
    axes[0].set_title("Cross-Entropy Loss", fontsize=11, fontweight="bold", color="#0b1f3a")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25, linestyle=":")
    axes[0].legend(frameon=False)

    # Accuracy curve
    train_acc = [v * 100.0 for v in history["accuracy"]]
    val_acc = [v * 100.0 for v in history["val_accuracy"]]
    axes[1].plot(epochs, train_acc, color="#0f5cc0", linewidth=2.2, label="Training Accuracy")
    axes[1].plot(epochs, val_acc, color="#0d9488", linewidth=2.2, linestyle="--", label="Validation Accuracy")
    axes[1].set_title("Classification Accuracy (%)", fontsize=11, fontweight="bold", color="#0b1f3a")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(min(60, min(train_acc + val_acc) - 3), 100.5)
    axes[1].grid(alpha=0.25, linestyle=":")
    axes[1].legend(frameon=False)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    set_seeds(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    print("=== NeuroVision AI — EfficientNetB0 Transfer Learning ===", flush=True)
    print(f"TensorFlow: {tf.__version__} | Classes: {CLASS_NAMES}", flush=True)
    print(f"Image size: {INPUT_SHAPE} | ROI crop: {USE_ROI_CROP}", flush=True)

    train_paths, y_train = load_manifest_split("train")
    val_paths, y_val = load_manifest_split("val")
    print(f"Loaded manifest — train: {len(train_paths)}, val: {len(val_paths)} (test strictly locked)", flush=True)

    # 1. Load pretrained EfficientNetB0 base (ImageNet weights, no top)
    base_model = tf.keras.applications.EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=INPUT_SHAPE,
    )
    base_model.trainable = False

    # Flat feature extractor for fast CPU bottleneck pass
    gap_out = tf.keras.layers.GlobalAveragePooling2D(name="gap")(base_model.output)
    feature_extractor = tf.keras.Model(inputs=base_model.input, outputs=gap_out, name="effb0_features")

    emb_cache = MODELS_DIR / "efficientnetb0_embeddings_cache.npz"
    if emb_cache.exists():
        print(f"Step 1-2/4: Loading cached embeddings from {emb_cache}...", flush=True)
        cache = np.load(str(emb_cache))
        x_train = cache["x_train"]
        y_train_aug = cache["y_train"]
        x_val = cache["x_val"]
        y_val = cache["y_val"]
        y_train = y_train_aug[: len(train_paths)]
    else:
        print("Step 1/4: Extracting training embeddings (with horizontal flip augmentation)...", flush=True)
        x_train_orig, x_train_flip = extract_features_batched(feature_extractor, train_paths, augment_hflip=True)
        x_train = np.concatenate([x_train_orig, x_train_flip], axis=0)
        y_train_aug = np.concatenate([y_train, y_train], axis=0)

        print("Step 2/4: Extracting validation embeddings...", flush=True)
        x_val, _ = extract_features_batched(feature_extractor, val_paths, augment_hflip=False)

        np.savez_compressed(
            str(emb_cache),
            x_train=x_train,
            y_train=y_train_aug,
            x_val=x_val,
            y_val=y_val,
        )
        print(f"Cached embeddings to {emb_cache}", flush=True)

    # Balanced class weights from training labels only
    cls_weights_arr = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CLASS_NAMES)),
        y=y_train,
    )
    class_weight = {i: float(w) for i, w in enumerate(cls_weights_arr)}
    print(f"Class weights: {class_weight}", flush=True)

    # 2. Train classification head
    print("Step 3/4: Training classification head on EfficientNetB0 embeddings...", flush=True)
    feat_dim = x_train.shape[1]
    head_input = tf.keras.Input(shape=(feat_dim,), name="embedding_input")
    h = tf.keras.layers.Dropout(DROPOUT_1, name="head_drop1")(head_input)
    h = tf.keras.layers.Dense(
        HIDDEN_UNITS,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(L2_REG),
        name="head_fc1",
    )(h)
    h = tf.keras.layers.Dropout(DROPOUT_2, name="head_drop2")(h)
    h_out = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax", name="predictions")(h)
    head_model = tf.keras.Model(inputs=head_input, outputs=h_out, name="classification_head")

    head_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True, verbose=1
        ),
    ]

    hist = head_model.fit(
        x_train,
        y_train_aug,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=64,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )

    best_epoch = int(np.argmin(hist.history["val_loss"])) + 1
    best_val_loss = float(hist.history["val_loss"][best_epoch - 1])
    best_val_acc = float(hist.history["val_accuracy"][best_epoch - 1])
    print(f"Best epoch: {best_epoch} | val_loss={best_val_loss:.4f} | val_acc={best_val_acc*100:.2f}%", flush=True)

    # 3. Reassemble flat end-to-end EfficientNetB0 graph for direct Grad-CAM access
    print("Step 4/4: Reassembling end-to-end EfficientNetB0 checkpoint & verifying parity...", flush=True)
    full_model = build_efficientnet_b0_model(weights="imagenet", num_classes=len(CLASS_NAMES))

    full_model.get_layer("head_fc1").set_weights(head_model.get_layer("head_fc1").get_weights())
    full_model.get_layer("predictions").set_weights(head_model.get_layer("predictions").get_weights())

    # Sanity parity check on first 8 validation images
    check_imgs = []
    for p in val_paths[:8]:
        arr, _ = preprocess_pil_image(load_pil_from_path(p), target_size=IMG_SIZE, use_roi_crop=USE_ROI_CROP)
        check_imgs.append(arr)
    check_arr = np.stack(check_imgs, axis=0)
    probs_full = full_model.predict(check_arr, verbose=0)
    probs_head = head_model.predict(x_val[:8], verbose=0)
    max_diff = float(np.max(np.abs(probs_full - probs_head)))
    print(f"End-to-end parity max abs diff: {max_diff:.2e}", flush=True)
    if max_diff > 1e-4:
        raise RuntimeError(f"Parity check failed: max_diff={max_diff}")

    # Confirm Grad-CAM target layer exists directly on full_model
    gradcam_layer = "top_activation"
    _ = full_model.get_layer(gradcam_layer)

    # Save trained head weights as clean NumPy .npz (paired with ImageNet EfficientNetB0)
    from src.model_builder import load_trained_model, save_head_weights
    save_head_weights(full_model, str(MODEL_PATH))

    # Verify save/reload round-trip matches identically (incl. internal Normalization layer)
    reloaded = load_trained_model(str(MODEL_PATH))
    probs_reloaded = reloaded.predict(check_arr, verbose=0)
    reload_diff = float(np.max(np.abs(probs_full - probs_reloaded)))
    print(f"Reload round-trip parity max abs diff: {reload_diff:.2e}", flush=True)
    if reload_diff > 1e-5:
        raise RuntimeError(f"Reload parity check failed: reload_diff={reload_diff}")

    plot_training_curves(hist.history, TRAINING_CURVES_PATH)

    total_params = int(full_model.count_params())
    head_params = int(head_model.count_params())
    metadata = {
        "project": "NeuroVision AI",
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "framework": f"TensorFlow {tf.__version__} / Keras {tf.keras.__version__}",
        "weights_init": "ImageNet (transfer learning, frozen EfficientNetB0 feature extractor)",
        "gradcam_layer": gradcam_layer,
        "input_shape": list(INPUT_SHAPE),
        "preprocessing": {
            "color_mode": "RGB",
            "roi_crop": USE_ROI_CROP,
            "resize_interpolation": "cv2.INTER_AREA",
            "pixel_range": "[0.0, 255.0] float32 (EfficientNetB0 internal Rescaling + Normalization)",
        },
        "class_names": CLASS_NAMES,
        "class_to_index": {c: i for i, c in enumerate(CLASS_NAMES)},
        "dataset": {
            "name": "Brain Tumor MRI Dataset (MD5-deduplicated)",
            "split_manifest": "dataset/split_manifest.csv",
            "train_images": len(train_paths),
            "train_augmented_views": int(len(x_train)),
            "val_images": len(val_paths),
            "patient_ids_available": False,
        },
        "training": {
            "seed": SEED,
            "epochs_run": len(hist.history["loss"]),
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 5),
            "best_val_accuracy": round(best_val_acc, 5),
            "augmentation": "Horizontal flip (training set only)",
            "head_architecture": f"GAP(1280) -> Dropout({DROPOUT_1}) -> Dense({HIDDEN_UNITS}, relu, l2={L2_REG}) -> Dropout({DROPOUT_2}) -> Dense(4, softmax)",
            "optimizer": "Adam (lr=1e-3, ReduceLROnPlateau, EarlyStopping patience=8)",
            "class_weights": class_weight,
            "total_params": total_params,
            "trainable_head_params": head_params,
            "training_seconds": round(time.time() - t_start, 2),
        },
        "history": {
            "loss": [round(float(v), 5) for v in hist.history["loss"]],
            "val_loss": [round(float(v), 5) for v in hist.history["val_loss"]],
            "accuracy": [round(float(v), 5) for v in hist.history["accuracy"]],
            "val_accuracy": [round(float(v), 5) for v in hist.history["val_accuracy"]],
        },
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "model_path": "models/efficientnet_b0_head_weights.npz",
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved model to: {MODEL_PATH} ({MODEL_PATH.stat().st_size / (1024*1024):.1f} MB)", flush=True)
    print(f"Saved metadata to: {MODEL_METADATA_PATH}", flush=True)
    print(f"Total training time: {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
