"""Held-out internal test evaluation for NeuroVision AI (EfficientNetB0).

Evaluates the saved model ONCE on the strictly held-out test split defined in
dataset/split_manifest.csv and saves genuine metrics, confusion matrix image,
and per-class precision/recall/F1/specificity JSON for the web dashboard.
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
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASS_NAMES,
    CONFUSION_MATRIX_PATH,
    DATASET_DIR,
    EVALUATION_RESULTS_PATH,
    IMG_SIZE,
    MODEL_NAME,
    MODEL_PATH,
    MODEL_VERSION,
    SPLIT_MANIFEST_PATH,
    TUMOR_CLASSES,
    USE_ROI_CROP,
)
from src.model_builder import load_trained_model
from src.preprocess import load_pil_from_path, preprocess_pil_image


def load_test_split() -> tuple[list[Path], np.ndarray]:
    paths: list[Path] = []
    labels: list[int] = []
    with open(SPLIT_MANIFEST_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != "test":
                continue
            rel = row["relative_path"].replace("\\", "/")
            if rel.startswith("Brain Tumor MRI/"):
                rel = rel[len("Brain Tumor MRI/") :]
            p = DATASET_DIR / rel
            if not p.exists():
                raise FileNotFoundError(f"Missing test image: {p}")
            paths.append(p)
            labels.append(CLASS_NAMES.index(row["label"]))
    return paths, np.array(labels, dtype=np.int32)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=170)
    fig.patch.set_facecolor("#ffffff")

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, fontsize=9.5, rotation=20, ha="right", color="#0b1f3a")
    ax.set_yticklabels(class_names, fontsize=9.5, color="#0b1f3a")
    ax.set_xlabel("Predicted Label", fontsize=10, fontweight="bold", color="#0b1f3a", labelpad=8)
    ax.set_ylabel("True Label (Ground Truth)", fontsize=10, fontweight="bold", color="#0b1f3a", labelpad=8)
    ax.set_title("Confusion Matrix — Internal Held-Out Test Set", fontsize=11, fontweight="bold", color="#0b1f3a", pad=12)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            row_sum = int(cm[i].sum())
            pct = (val / row_sum * 100.0) if row_sum else 0.0
            color = "#ffffff" if val > thresh else "#0b1f3a"
            ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=8.8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}")

    print("=== NeuroVision AI — Held-Out Test Evaluation ===", flush=True)
    model = load_trained_model(str(MODEL_PATH))
    test_paths, y_true = load_test_split()
    print(f"Evaluating on {len(test_paths)} locked test images...", flush=True)

    probs_list = []
    batch_size = 32
    for start in range(0, len(test_paths), batch_size):
        chunk = test_paths[start : start + batch_size]
        arrs = [
            preprocess_pil_image(load_pil_from_path(p), target_size=IMG_SIZE, use_roi_crop=USE_ROI_CROP)[0]
            for p in chunk
        ]
        batch = np.stack(arrs, axis=0)
        probs_list.append(model.predict(batch, verbose=0))

    probs = np.concatenate(probs_list, axis=0)
    y_pred = np.argmax(probs, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASS_NAMES))), zero_division=0
    )
    macro_precision = float(np.mean(precision))
    macro_recall = float(np.mean(recall))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))

    per_class = {}
    for i, cname in enumerate(CLASS_NAMES):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        spec = (tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        per_class[cname] = {
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "specificity": round(float(spec), 4),
            "f1_score": round(float(f1[i]), 4),
            "support": int(support[i]),
            "true_positives": tp,
            "false_negatives": fn,
            "false_positives": fp,
            "true_negatives": tn,
        }

    # Binary Tumor vs No Tumor screening summary (raw argmax)
    tumor_idx = {i for i, c in enumerate(CLASS_NAMES) if c in TUMOR_CLASSES}
    yt_bin = np.array([1 if y in tumor_idx else 0 for y in y_true])
    yp_bin = np.array([1 if y in tumor_idx else 0 for y in y_pred])
    tp_b = int(np.sum((yt_bin == 1) & (yp_bin == 1)))
    fn_b = int(np.sum((yt_bin == 1) & (yp_bin == 0)))
    fp_b = int(np.sum((yt_bin == 0) & (yp_bin == 1)))
    tn_b = int(np.sum((yt_bin == 0) & (yp_bin == 0)))
    sensitivity = tp_b / (tp_b + fn_b) if (tp_b + fn_b) else 0.0
    specificity = tn_b / (tn_b + fp_b) if (tn_b + fp_b) else 0.0

    plot_confusion_matrix(cm, CLASS_NAMES, CONFUSION_MATRIX_PATH)

    results = {
        "evaluation_label": "Internal Test Evaluation",
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "test_images": int(len(y_true)),
        "split_name": "test (MD5-deduplicated, held out)",
        "patient_independent": False,
        "clinical_validation": False,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "class_names": CLASS_NAMES,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "tumor_vs_no_tumor": {
            "true_positives": tp_b,
            "false_negatives": fn_b,
            "false_positives": fp_b,
            "true_negatives": tn_b,
            "sensitivity": round(float(sensitivity), 4),
            "specificity": round(float(specificity), 4),
            "false_negative_rate": round(float(fn_b / (tp_b + fn_b)) if (tp_b + fn_b) else 0.0, 4),
        },
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "evaluation_seconds": round(time.time() - t0, 2),
        "note": (
            "Internal held-out test metrics from an MD5-deduplicated random split without "
            "patient identifiers. Not clinically validated."
        ),
    }
    EVALUATION_RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Internal Test Accuracy : {acc*100:.2f}%", flush=True)
    print(f"Balanced Accuracy      : {bal_acc*100:.2f}%", flush=True)
    print(f"Macro F1-score         : {macro_f1*100:.2f}%", flush=True)
    print(f"Tumor Sensitivity      : {sensitivity*100:.2f}% (FN={fn_b}/{tp_b+fn_b})", flush=True)
    print(f"No-Tumor Specificity   : {specificity*100:.2f}% (FP={fp_b}/{tn_b+fp_b})", flush=True)
    print(f"Saved: {EVALUATION_RESULTS_PATH}", flush=True)
    print(f"Saved: {CONFUSION_MATRIX_PATH}", flush=True)


if __name__ == "__main__":
    main()
