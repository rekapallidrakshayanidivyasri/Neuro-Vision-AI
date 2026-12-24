"""Fit post-hoc temperature scaling (Guo et al., ICML 2017) on the validation split.

Strictly uses the validation set (x_val, y_val) — the locked held-out test set
is NEVER used to fit temperature T. Preserves 100% of argmax class predictions
while replacing overconfident ~99.99% softmax spikes with calibrated probabilities.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASS_NAMES, MODEL_PATH, MODELS_DIR

CALIBRATION_PATH = MODELS_DIR / "calibration.json"
CACHE_PATH = MODELS_DIR / "efficientnetb0_embeddings_cache.npz"


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confs > lo) & (confs <= hi) if lo > 0 else (confs >= lo) & (confs <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return float(ece)


def compute_nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    ls = log_softmax(logits / temperature, axis=1)
    return float(-np.mean(ls[np.arange(len(labels)), labels]))


def summarize(probs: np.ndarray, labels: np.ndarray, tag: str) -> dict:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = preds == labels
    wrong = ~correct
    ece = compute_ece(probs, labels)
    stats = {
        "accuracy": round(float(np.mean(correct)), 4),
        "ece": round(ece, 4),
        "mean_conf_all": round(float(np.mean(confs)), 4),
        "mean_conf_correct": round(float(np.mean(confs[correct])), 4),
        "mean_conf_wrong": round(float(np.mean(confs[wrong])), 4) if np.any(wrong) else None,
        "pct_ge_99": round(float(np.mean(confs >= 0.99) * 100.0), 2),
        "pct_ge_95": round(float(np.mean(confs >= 0.95) * 100.0), 2),
        "n_wrong": int(np.sum(wrong)),
    }
    print(f"[{tag}] acc={stats['accuracy']*100:.2f}% | ECE={stats['ece']:.4f} | "
          f"mean_conf={stats['mean_conf_all']*100:.2f}% | correct={stats['mean_conf_correct']*100:.2f}% | "
          f"wrong={stats['mean_conf_wrong']*100 if stats['mean_conf_wrong'] is not None else 0:.2f}% | "
          f">=99%: {stats['pct_ge_99']:.1f}% | >=95%: {stats['pct_ge_95']:.1f}%")
    return stats


def main() -> None:
    if not CACHE_PATH.exists() or not MODEL_PATH.exists():
        raise FileNotFoundError("Missing embeddings cache or head weights.")

    cache = np.load(str(CACHE_PATH))
    x_val = cache["x_val"].astype(np.float32)
    y_val = cache["y_val"].astype(np.int32)

    w = np.load(str(MODEL_PATH))
    fc1_w, fc1_b = w["fc1_w"], w["fc1_b"]
    pred_w, pred_b = w["pred_w"], w["pred_b"]

    # Exact forward pass without Dropout (inference mode) -> raw logits
    h = np.maximum(0.0, x_val @ fc1_w + fc1_b)
    logits = h @ pred_w + pred_b

    probs_raw = softmax(logits, axis=1)
    nll_before = compute_nll(logits, y_val, 1.0)
    print(f"=== Validation Calibration Audit (n={len(y_val)}) ===")
    before = summarize(probs_raw, y_val, f"BEFORE (T=1.00, NLL={nll_before:.4f})")

    # Fit optimal scalar T > 0 by minimizing validation NLL
    opt = minimize_scalar(
        lambda t: compute_nll(logits, y_val, t),
        bounds=(0.5, 6.0),
        method="bounded",
    )
    best_t = float(opt.x)
    nll_after = float(opt.fun)
    probs_cal = softmax(logits / best_t, axis=1)
    after = summarize(probs_cal, y_val, f"AFTER  (T={best_t:.3f}, NLL={nll_after:.4f})")

    # Verify 100% identical argmax predictions
    assert np.array_equal(np.argmax(probs_raw, axis=1), np.argmax(probs_cal, axis=1))

    payload = {
        "method": "Post-hoc Temperature Scaling (Guo et al., ICML 2017)",
        "fit_split": f"validation (n={len(y_val)}, locked test set never touched)",
        "temperature": round(best_t, 4),
        "nll_before": round(nll_before, 4),
        "nll_after": round(nll_after, 4),
        "before": before,
        "after": after,
        "class_names": CLASS_NAMES,
        "argmax_preserved": True,
        "fitted_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    CALIBRATION_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved: {CALIBRATION_PATH}")


if __name__ == "__main__":
    main()
