"""Unit and Flask integration tests for NeuroVision AI.

Uses synthetic probability vectors for unit tests of flagging, summary
generation, and PDF export (never modifies or tunes on the locked test set).
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.app import create_app
from src.config import CLASS_NAMES, MODEL_PATH
from src.predictor import (
    build_prediction_result,
    evaluate_experimental_flag,
)
from src.preprocess import (
    InvalidMRIImageError,
    load_pil_from_bytes,
    preprocess_pil_image,
    validate_filename_extension,
)
from src.report_pdf import generate_pdf_report


def _make_png_bytes(size=(256, 256), color=(90, 90, 90)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_supported_and_unsupported_extensions():
    assert validate_filename_extension("scan.png") == "png"
    assert validate_filename_extension("scan.JPG") == "jpg"
    assert validate_filename_extension("scan.jpeg") == "jpeg"
    with pytest.raises(InvalidMRIImageError):
        validate_filename_extension("scan.dcm")
    with pytest.raises(InvalidMRIImageError):
        validate_filename_extension("notes.pdf")
    with pytest.raises(InvalidMRIImageError):
        validate_filename_extension("noext")


def test_invalid_bytes_and_tiny_image_rejected():
    with pytest.raises(InvalidMRIImageError):
        load_pil_from_bytes(b"not an image", "fake.jpg")
    with pytest.raises(InvalidMRIImageError):
        load_pil_from_bytes(b"", "empty.png")
    tiny = _make_png_bytes(size=(16, 16))
    with pytest.raises(InvalidMRIImageError):
        load_pil_from_bytes(tiny, "tiny.png")


def test_preprocessing_output_contract():
    # Grayscale image with black borders
    img = Image.new("RGB", (320, 320), (0, 0, 0))
    for y in range(60, 260):
        for x in range(80, 240):
            img.putpixel((x, y), (140, 140, 140))

    model_arr, display_rgb = preprocess_pil_image(img, target_size=(224, 224), use_roi_crop=True)
    assert model_arr.shape == (224, 224, 3)
    assert model_arr.dtype == np.float32
    assert 0.0 <= float(model_arr.min()) and float(model_arr.max()) <= 255.0
    assert display_rgb.shape == (224, 224, 3)
    assert display_rgb.dtype == np.uint8


def test_experimental_flagging_rule_all_cases():
    # Tumor classes always flagged even at high confidence
    for tumor in ("Glioma", "Meningioma", "Pituitary"):
        res = evaluate_experimental_flag(tumor, 0.98)
        assert res["flagged"] is True
        assert res["status"] == "Flagged for Radiologist Review"
        assert tumor in res["reason"]

    # No Tumor below 70% flagged
    low = evaluate_experimental_flag("No Tumor", 0.65)
    assert low["flagged"] is True
    assert low["status"] == "Flagged for Radiologist Review"
    assert "70%" in low["reason"]

    # No Tumor >= 70% not flagged by experimental rule (never claims healthy)
    high = evaluate_experimental_flag("No Tumor", 0.85)
    assert high["flagged"] is False
    assert high["status"] == "Not Flagged by Experimental Rule"
    forbidden = ("patient is healthy", "tumor is definitely absent", "confirmed diagnosis")
    for phrase in forbidden:
        assert phrase not in high["reason"].lower()


def test_synthetic_prediction_result_and_summary_wording():
    # Synthetic probabilities: Meningioma highest (index 1)
    probs = np.array([0.02, 0.91, 0.06, 0.01], dtype=np.float32)
    result = build_prediction_result(
        probabilities=probs,
        filename="synthetic_case.png",
        image_dimensions=[512, 512],
        gradcam_available=True,
    )
    assert result["predicted_class"] == "Meningioma"
    assert result["second_class"] == "No Tumor"
    assert abs(result["confidence"] - 0.91) < 1e-4
    assert result["review"]["flagged"] is True
    assert "Meningioma" in result["summary"]
    assert "No Tumor" in result["summary"]
    assert "Grad-CAM" in result["summary"]
    # Never invents staging/size/treatment
    for banned in ("stage ", "grade ", "cm ", "mm ", "surgery", "chemotherapy"):
        assert banned not in result["summary"].lower()
    assert [p["class_name"] for p in result["sorted_probabilities"]] == [
        "Meningioma",
        "No Tumor",
        "Glioma",
        "Pituitary",
    ]


def test_pdf_generation_with_synthetic_result():
    probs = np.array([0.05, 0.88, 0.04, 0.03], dtype=np.float32)
    result = build_prediction_result(probs, filename="unit_test.png", image_dimensions=[256, 256], gradcam_available=True)
    png = _make_png_bytes((224, 224), color=(110, 120, 135))
    pdf = generate_pdf_report(result, original_png_bytes=png, gradcam_png_bytes=png)
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 5000


def test_flask_routes_and_error_handling():
    app = create_app()
    client = app.test_client()

    r_home = client.get("/")
    assert r_home.status_code == 200
    html = r_home.get_data(as_text=True)
    assert "NeuroVision" in html
    assert "AI-Powered Brain MRI Analysis" in html
    assert "Grad-CAM" in html
    assert "id=\"page-home\"" in html
    assert "id=\"page-analysis\"" in html
    assert "id=\"page-performance\"" in html
    assert "id=\"page-about\"" not in html
    assert "id=\"how-it-works\"" not in html
    assert "id=\"faqs\"" not in html
    assert "Frequently Asked Questions" not in html
    assert "DICOM and 3D MRI volumes are not claimed" in html

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.get_json()["classes"] == CLASS_NAMES

    r_perf = client.get("/api/performance")
    assert r_perf.status_code == 200

    # Reject missing file & unsupported file
    assert client.post("/api/analyze").status_code == 400
    r_bad = client.post(
        "/api/analyze",
        data={"file": (io.BytesIO(b"abc"), "bad.dcm")},
        content_type="multipart/form-data",
    )
    assert r_bad.status_code == 400
    assert "Unsupported" in r_bad.get_json()["error"]

    # Direct PDF generation from synthetic result payload
    synth = build_prediction_result(
        np.array([0.01, 0.02, 0.96, 0.01], dtype=np.float32),
        filename="synth_ok.png",
        image_dimensions=[224, 224],
    )
    r_pdf = client.post("/api/report-pdf", json={"result": synth})
    assert r_pdf.status_code == 200
    assert r_pdf.mimetype == "application/pdf"
    assert r_pdf.data.startswith(b"%PDF")


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Trained EfficientNetB0 checkpoint not present yet")
def test_real_model_inference_and_pdf_endpoint():
    app = create_app()
    client = app.test_client()
    png = _make_png_bytes((256, 256), color=(120, 120, 120))
    resp = client.post(
        "/api/analyze",
        data={"file": (io.BytesIO(png), "smoke_test.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["predicted_class"] in CLASS_NAMES
    assert 0.0 <= data["confidence"] <= 1.0
    assert abs(sum(data["probabilities"].values()) - 1.0) < 1e-4
    assert data["gradcam_available"] is True
    assert data["report_token"]

    r_pdf = client.get(f"/api/report-pdf/{data['report_token']}")
    assert r_pdf.status_code == 200
    assert r_pdf.data.startswith(b"%PDF")
