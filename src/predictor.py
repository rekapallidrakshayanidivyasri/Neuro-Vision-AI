"""Prediction, experimental review flagging, and dynamic summary generation."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from src.config import (
    CLASS_NAMES,
    CONFIDENCE_THRESHOLD,
    DISCLAIMER_TEXT,
    EVALUATION_RESULTS_PATH,
    IMG_SIZE,
    MODEL_METADATA_PATH,
    MODEL_NAME,
    MODEL_PATH,
    MODEL_VERSION,
    NO_TUMOR_CLASS,
    THRESHOLD_DISCLAIMER,
    TUMOR_CLASSES,
    USE_ROI_CROP,
)
from src.gradcam import (
    compute_gradcam_heatmap,
    png_bytes_to_data_url,
    render_gradcam_overlay,
    rgb_array_to_png_bytes,
)
from src.preprocess import preprocess_pil_image

_MODEL_LOCK = threading.Lock()
_CACHED_MODEL = None


def load_model_metadata() -> Dict[str, Any]:
    if MODEL_METADATA_PATH.exists():
        return json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    return {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "class_names": CLASS_NAMES,
        "gradcam_layer": "top_activation",
    }


def load_evaluation_results() -> Optional[Dict[str, Any]]:
    if EVALUATION_RESULTS_PATH.exists():
        return json.loads(EVALUATION_RESULTS_PATH.read_text(encoding="utf-8"))
    return None


CALIBRATION_PATH = MODEL_METADATA_PATH.parent / "calibration.json"


def load_calibration_temperature() -> tuple[float, Optional[Dict[str, Any]]]:
    """Load validation-fitted temperature scalar T (defaults to 1.0 if missing)."""
    if CALIBRATION_PATH.exists():
        data = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
        t = float(data.get("temperature", 1.0))
        if np.isfinite(t) and t > 0.1:
            return t, data
    return 1.0, None


def apply_temperature_scaling(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply exact temperature scaling softmax(log(p) / T) preserving argmax."""
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    if temperature <= 0.0 or abs(temperature - 1.0) < 1e-6:
        return p / np.sum(p)
    clipped = np.clip(p, 1e-12, 1.0)
    scaled_logits = np.log(clipped) / temperature
    scaled_logits -= np.max(scaled_logits)
    exp_vals = np.exp(scaled_logits)
    return exp_vals / np.sum(exp_vals)


def get_model():
    """Lazily load the trained Keras EfficientNetB0 model once."""
    global _CACHED_MODEL
    if _CACHED_MODEL is not None:
        return _CACHED_MODEL
    with _MODEL_LOCK:
        if _CACHED_MODEL is None:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Trained model checkpoint not found at {MODEL_PATH}. "
                    "Please run src/train.py first."
                )
            from src.model_builder import load_trained_model

            _CACHED_MODEL = load_trained_model(str(MODEL_PATH))
    return _CACHED_MODEL


def evaluate_experimental_flag(
    predicted_class: str,
    confidence: float,
    threshold: float = CONFIDENCE_THRESHOLD,
) -> Dict[str, Any]:
    """Apply the experimental radiologist review flagging rule.

    Flag when:
    - Predicted class is Glioma, Meningioma, or Pituitary
    - OR maximum confidence is below 70%

    Never returns confirmed-diagnosis or healthy wording.
    """
    reasons: List[str] = []
    if predicted_class in TUMOR_CLASSES:
        reasons.append(f"a tumor class ({predicted_class}) was predicted")
    if confidence < threshold:
        reasons.append(
            f"model confidence ({confidence * 100:.2f}%) is below the experimental "
            f"{threshold * 100:.0f}% threshold"
        )

    flagged = len(reasons) > 0
    if flagged:
        status = "Flagged for Radiologist Review"
        reason_text = "Flagged because " + " and ".join(reasons) + "."
    else:
        status = "Not Flagged by Experimental Rule"
        reason_text = (
            f"Predicted as {NO_TUMOR_CLASS} with confidence ({confidence * 100:.2f}%) "
            f"at or above the experimental {threshold * 100:.0f}% threshold. "
            "This does not confirm absence of abnormality; clinical review is still required."
        )

    return {
        "flagged": flagged,
        "status": status,
        "reason": reason_text,
        "threshold": threshold,
        "threshold_percent": round(threshold * 100, 1),
        "threshold_disclaimer": THRESHOLD_DISCLAIMER,
    }


# General factual category context (NOT a confirmed patient finding or diagnosis)
CLASS_CONTEXT: Dict[str, Dict[str, Any]] = {
    "Glioma": {
        "short_label": "Glioma-like pattern (intra-axial glial category)",
        "what_it_is": (
            "Glioma is a category of tumors arising from glial cells within brain tissue. "
            "On 2D MRI, the model detected visual features associated with this training class."
        ),
        "doctor_checks": [
            "Inspect the original MRI slice alongside the Grad-CAM region for any parenchymal signal change or asymmetry.",
            "Correlate with full multi-sequence MRI (T1, T1+C, T2, FLAIR) to verify whether a true intra-axial abnormality exists.",
            "Evaluate the runner-up class ({second_class}, {second_pct:.2f}%) as a model differential.",
        ],
    },
    "Meningioma": {
        "short_label": "Meningioma-like pattern (extra-axial meningeal category)",
        "what_it_is": (
            "Meningioma is a category of tumors originating from the meninges covering the brain. "
            "On 2D MRI, the model detected visual features associated with this training class."
        ),
        "doctor_checks": [
            "Inspect dural/extra-axial surfaces and the Grad-CAM region on the original MRI slice.",
            "Correlate with complete imaging series and contrast-enhanced sequences if clinically available.",
            "Evaluate the runner-up class ({second_class}, {second_pct:.2f}%) as a model differential.",
        ],
    },
    "Pituitary": {
        "short_label": "Pituitary-region pattern (sellar category)",
        "what_it_is": (
            "Pituitary tumors involve the sellar/pituitary region at the base of the brain. "
            "On 2D MRI, the model detected visual features associated with this training class."
        ),
        "doctor_checks": [
            "Focus inspection on the sellar and suprasellar region alongside the Grad-CAM cue on the original MRI.",
            "Correlate with dedicated pituitary-protocol views across the full MRI series if indicated.",
            "Evaluate the runner-up class ({second_class}, {second_pct:.2f}%) as a model differential.",
        ],
    },
    "No Tumor": {
        "short_label": "No Tumor pattern among the 4 trained classes",
        "what_it_is": (
            "The model did not detect features typical of Glioma, Meningioma, or Pituitary in this single 2D slice. "
            "This does NOT confirm absence of a tumor or other neurological abnormality."
        ),
        "doctor_checks": [
            "Review the complete MRI series rather than relying on this single 2D slice alone.",
            "Check the runner-up probability ({second_class}, {second_pct:.2f}%) for any secondary model concern.",
            "Correlate with clinical history and any other imaging sequences.",
        ],
    },
}


def build_structured_summary(
    predicted_class: str,
    confidence: float,
    second_class: str,
    second_confidence: float,
    flag_info: Dict[str, Any],
    gradcam_available: bool,
) -> Dict[str, Any]:
    """Create a scannable, doctor-friendly review brief strictly from real outputs."""
    pct = confidence * 100.0
    second_pct = second_confidence * 100.0
    margin_pp = max(0.0, pct - second_pct)
    flagged = bool(flag_info.get("flagged", True))

    if predicted_class in TUMOR_CLASSES:
        priority_level = "Priority Review"
        priority_code = "priority"
    elif flagged or margin_pp < 15.0:
        priority_level = "Caution — Closer Review"
        priority_code = "caution"
    else:
        priority_level = "Standard Review"
        priority_code = "standard"

    if margin_pp >= 40.0:
        certainty_note = f"Clear separation (+{margin_pp:.2f} pp over {second_class})."
    elif margin_pp >= 15.0:
        certainty_note = f"Moderate separation (+{margin_pp:.2f} pp over {second_class})."
    else:
        certainty_note = (
            f"Close model margin (+{margin_pp:.2f} pp over {second_class}) — "
            "extra careful visual review advised."
        )

    ctx = CLASS_CONTEXT.get(predicted_class, CLASS_CONTEXT["No Tumor"])
    checks = [
        line.format(second_class=second_class, second_pct=second_pct)
        for line in ctx["doctor_checks"]
    ]
    if margin_pp < 15.0:
        checks.insert(
            0,
            f"Note the narrow {margin_pp:.2f} pp gap between {predicted_class} ({pct:.2f}%) and {second_class} ({second_pct:.2f}%).",
        )
    if gradcam_available:
        checks.append(
            "Compare the Grad-CAM highlighted area with the original MRI; treat it only as a visual cue, not a confirmed lesion boundary."
        )

    headline = (
        f"Model indicates {predicted_class} ({pct:.2f}%) — {ctx['short_label']}."
    )

    return {
        "priority_level": priority_level,
        "priority_code": priority_code,
        "headline": headline,
        "category_label": ctx["short_label"],
        "what_it_is": ctx["what_it_is"],
        "differential_note": certainty_note,
        "margin_pp": round(margin_pp, 2),
        "flag_reason": flag_info["reason"],
        "doctor_checklist": checks,
        "closing_note": (
            "Clinical confirmation by a qualified radiologist is required before any medical decision."
        ),
    }


def generate_analysis_summary(
    predicted_class: str,
    confidence: float,
    second_class: str,
    second_confidence: float,
    flag_info: Dict[str, Any],
    gradcam_available: bool,
) -> str:
    """Build a strictly factual, dynamic AI Analysis Summary.

    Does not invent tumor size, stage, grade, severity, treatment, or diagnosis.
    """
    structured = build_structured_summary(
        predicted_class=predicted_class,
        confidence=confidence,
        second_class=second_class,
        second_confidence=second_confidence,
        flag_info=flag_info,
        gradcam_available=gradcam_available,
    )
    checklist_lines = "\n".join(f"- {item}" for item in structured["doctor_checklist"])
    gradcam_line = (
        "The Grad-CAM visualization highlights regions that influenced the model prediction. "
        "It does not confirm a lesion boundary or actual tumor location."
        if gradcam_available
        else "Grad-CAM visualization was not available for this analysis."
    )
    return (
        f"{structured['headline']} {structured['differential_note']}\n\n"
        f"Category Context: {structured['what_it_is']}\n\n"
        f"Review Status ({structured['priority_level']}): {flag_info['reason']}\n\n"
        f"Suggested Radiologist Review Steps:\n{checklist_lines}\n\n"
        f"{gradcam_line}\n\n"
        f"{structured['closing_note']}"
    )


def build_prediction_result(
    probabilities: np.ndarray,
    filename: str = "uploaded_mri.png",
    image_dimensions: Optional[List[int]] = None,
    gradcam_available: bool = False,
    original_data_url: Optional[str] = None,
    gradcam_data_url: Optional[str] = None,
    original_png_bytes: Optional[bytes] = None,
    gradcam_png_bytes: Optional[bytes] = None,
    include_bytes: bool = False,
) -> Dict[str, Any]:
    """Assemble full structured analysis JSON from raw 4-class probabilities.

    Separated from Keras inference so unit tests can pass synthetic probabilities
    cleanly without modifying model behavior.
    """
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if probs.shape[0] != len(CLASS_NAMES):
        raise ValueError(f"Expected {len(CLASS_NAMES)} probabilities, got {probs.shape[0]}.")
    total = float(probs.sum())
    if total <= 0.0 or not np.isfinite(total):
        raise ValueError("Invalid probability vector from model.")
    probs = probs / total

    # Full-precision sorted distribution
    order = np.argsort(-probs)
    top_idx = int(order[0])
    second_idx = int(order[1])

    predicted_class = CLASS_NAMES[top_idx]
    confidence = float(probs[top_idx])
    second_class = CLASS_NAMES[second_idx]
    second_confidence = float(probs[second_idx])

    prob_dict = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}
    sorted_probs = [
        {
            "class_name": CLASS_NAMES[int(i)],
            "probability": float(probs[int(i)]),
            "percentage": round(float(probs[int(i)]) * 100.0, 2),
            "is_top": int(i) == top_idx,
        }
        for i in order
    ]

    flag_info = evaluate_experimental_flag(predicted_class, confidence)
    structured_summary = build_structured_summary(
        predicted_class=predicted_class,
        confidence=confidence,
        second_class=second_class,
        second_confidence=second_confidence,
        flag_info=flag_info,
        gradcam_available=gradcam_available,
    )
    summary = generate_analysis_summary(
        predicted_class=predicted_class,
        confidence=confidence,
        second_class=second_class,
        second_confidence=second_confidence,
        flag_info=flag_info,
        gradcam_available=gradcam_available,
    )

    meta = load_model_metadata()
    result: Dict[str, Any] = {
        "filename": filename,
        "image_dimensions": image_dimensions,
        "analysis_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "model_name": meta.get("model_name", MODEL_NAME),
        "model_version": meta.get("model_version", MODEL_VERSION),
        "predicted_class": predicted_class,
        "confidence": confidence,
        "confidence_percent": round(confidence * 100.0, 2),
        "second_class": second_class,
        "second_confidence": second_confidence,
        "second_confidence_percent": round(second_confidence * 100.0, 2),
        "probabilities": prob_dict,
        "sorted_probabilities": sorted_probs,
        "review": flag_info,
        "gradcam_available": gradcam_available,
        "original_image_url": original_data_url,
        "gradcam_image_url": gradcam_data_url,
        "structured_summary": structured_summary,
        "summary": summary,
        "disclaimer": DISCLAIMER_TEXT,
    }
    if include_bytes:
        result["_original_png_bytes"] = original_png_bytes
        result["_gradcam_png_bytes"] = gradcam_png_bytes
    return result


def analyze_pil_image(
    pil_image: Image.Image,
    filename: str = "uploaded_mri.png",
    generate_gradcam: bool = True,
    include_bytes: bool = False,
) -> Dict[str, Any]:
    """Run real EfficientNetB0 inference + optional Grad-CAM on a PIL image."""
    orig_w, orig_h = pil_image.size
    model_input, display_rgb = preprocess_pil_image(
        pil_image, target_size=IMG_SIZE, use_roi_crop=USE_ROI_CROP
    )
    batch = np.expand_dims(model_input, axis=0)

    model = get_model()
    raw_probs = model.predict(batch, verbose=0)[0]
    temperature, cal_meta = load_calibration_temperature()
    cal_probs = apply_temperature_scaling(raw_probs, temperature)
    top_idx = int(np.argmax(cal_probs))

    # Build aligned original display PNG
    orig_png = rgb_array_to_png_bytes(
        display_rgb if not generate_gradcam else display_rgb
    )
    gradcam_png = None
    gradcam_available = False
    orig_up_png = orig_png

    if generate_gradcam:
        meta = load_model_metadata()
        layer_name = meta.get("gradcam_layer", "top_activation")
        heatmap = compute_gradcam_heatmap(model, batch, top_idx, layer_name=layer_name)
        if heatmap is not None:
            orig_up, overlay_up = render_gradcam_overlay(display_rgb, heatmap, output_size=(448, 448))
            orig_up_png = rgb_array_to_png_bytes(orig_up)
            gradcam_png = rgb_array_to_png_bytes(overlay_up)
            gradcam_available = True
        else:
            orig_up_png = orig_png

    result = build_prediction_result(
        probabilities=cal_probs,
        filename=filename,
        image_dimensions=[orig_w, orig_h],
        gradcam_available=gradcam_available,
        original_data_url=png_bytes_to_data_url(orig_up_png),
        gradcam_data_url=png_bytes_to_data_url(gradcam_png) if gradcam_png else None,
        original_png_bytes=orig_up_png,
        gradcam_png_bytes=gradcam_png,
        include_bytes=include_bytes,
    )
    result["calibration"] = {
        "method": "temperature_scaling",
        "temperature": round(temperature, 4),
        "raw_confidence": float(np.max(raw_probs)),
        "raw_confidence_percent": round(float(np.max(raw_probs)) * 100.0, 2),
        "ece_after": cal_meta.get("after", {}).get("ece") if cal_meta else None,
    }
    return result
