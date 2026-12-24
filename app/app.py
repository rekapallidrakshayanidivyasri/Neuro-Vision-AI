"""Flask backend for NeuroVision AI – Brain MRI Analysis Platform.

Privacy-conscious design:
- Uploaded MRI images are processed strictly in memory and are NOT saved
  permanently to disk.
- Only PNG, JPG, and JPEG images are accepted (matching backend validation).
- Report PDF generation uses the real analysis output passed from the backend
  session store (short-lived in-memory cache capped at 25 entries, no PHI stored).
"""

from __future__ import annotations

import base64
import secrets
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict

from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_file,
)
from werkzeug.exceptions import RequestEntityTooLarge

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ALLOWED_EXTENSIONS,
    CLASS_NAMES,
    CONFIDENCE_THRESHOLD,
    CONFUSION_MATRIX_PATH,
    DISCLAIMER_TEXT,
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    MAX_MULTI_SLICE_FILES,
    MODEL_NAME,
    MODEL_PATH,
    MODEL_VERSION,
    THRESHOLD_DISCLAIMER,
    TRAINING_CURVES_PATH,
)
from src.predictor import (
    analyze_pil_image,
    load_evaluation_results,
    load_model_metadata,
)
from src.preprocess import InvalidMRIImageError, load_pil_from_bytes
from src.report_pdf import generate_pdf_report

# Short-lived in-memory cache for PDF downloads (avoids disk storage of MRI images)
_CACHE_LOCK = threading.Lock()
_REPORT_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_MAX_CACHE_ITEMS = 25


def _extract_patient_info(form) -> Dict[str, str]:
    """Read optional session-only patient/scan metadata (never stored on disk)."""
    name = (form.get("patient_name") or "").strip()[:80]
    phone = (form.get("patient_phone") or "").strip()[:24]
    age = (form.get("patient_age") or "").strip()[:10]
    gender = (form.get("patient_gender") or "").strip()[:30]
    date = (form.get("scan_date") or "").strip()[:20]
    time_str = (form.get("scan_time") or "").strip()[:20]
    return {
        "name": name,
        "phone": phone,
        "age": age,
        "gender": gender,
        "date": date,
        "time": time_str,
    }


def _store_report_payload(payload: Dict[str, Any]) -> str:
    token = secrets.token_urlsafe(16)
    with _CACHE_LOCK:
        _REPORT_CACHE[token] = payload
        _REPORT_CACHE.move_to_end(token)
        while len(_REPORT_CACHE) > _MAX_CACHE_ITEMS:
            _REPORT_CACHE.popitem(last=False)
    return token


def _get_report_payload(token: str) -> Dict[str, Any] | None:
    with _CACHE_LOCK:
        return _REPORT_CACHE.get(token)


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(Path(__file__).parent / "templates"),
        static_folder=str(Path(__file__).parent / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_BYTES * MAX_MULTI_SLICE_FILES

    @app.errorhandler(RequestEntityTooLarge)
    def handle_too_large(_err):
        return (
            jsonify(
                {
                    "error": (
                        f"Upload size exceeds the limit ({MAX_FILE_SIZE_MB} MB per image, "
                        f"up to {MAX_MULTI_SLICE_FILES} slices)."
                    )
                }
            ),
            413,
        )

    @app.route("/")
    def index():
        meta = load_model_metadata()
        eval_results = load_evaluation_results()
        return render_template(
            "index.html",
            model_name=meta.get("model_name", MODEL_NAME),
            model_version=meta.get("model_version", MODEL_VERSION),
            class_names=CLASS_NAMES,
            allowed_extensions=sorted(e.upper() for e in ALLOWED_EXTENSIONS),
            max_file_size_mb=MAX_FILE_SIZE_MB,
            max_multi_slice=MAX_MULTI_SLICE_FILES,
            confidence_threshold_pct=int(round(CONFIDENCE_THRESHOLD * 100)),
            disclaimer_text=DISCLAIMER_TEXT,
            threshold_disclaimer=THRESHOLD_DISCLAIMER,
            eval_results=eval_results,
            metadata=meta,
            has_confusion_matrix=CONFUSION_MATRIX_PATH.exists(),
            has_training_curves=TRAINING_CURVES_PATH.exists(),
        )

    @app.route("/api/health")
    def api_health():
        return jsonify(
            {
                "status": "ok",
                "app": "NeuroVision AI",
                "model_present": MODEL_PATH.exists(),
                "model_name": MODEL_NAME,
                "model_version": MODEL_VERSION,
                "supported_formats": sorted(ALLOWED_EXTENSIONS),
                "classes": CLASS_NAMES,
            }
        )

    @app.route("/api/performance")
    def api_performance():
        eval_results = load_evaluation_results()
        meta = load_model_metadata()
        return jsonify(
            {
                "evaluated": eval_results is not None,
                "evaluation": eval_results,
                "metadata": {
                    k: v
                    for k, v in meta.items()
                    if k in {"model_name", "model_version", "framework", "weights_init", "input_shape", "preprocessing", "dataset", "training", "created_at_utc"}
                },
                "has_confusion_matrix": CONFUSION_MATRIX_PATH.exists(),
                "has_training_curves": TRAINING_CURVES_PATH.exists(),
            }
        )

    @app.route("/assets/confusion-matrix.png")
    def confusion_matrix_asset():
        if not CONFUSION_MATRIX_PATH.exists():
            return jsonify({"error": "Confusion matrix not generated yet."}), 404
        return send_file(CONFUSION_MATRIX_PATH, mimetype="image/png", max_age=60)

    @app.route("/assets/training-curves.png")
    def training_curves_asset():
        if not TRAINING_CURVES_PATH.exists():
            return jsonify({"error": "Training curves not generated yet."}), 404
        return send_file(TRAINING_CURVES_PATH, mimetype="image/png", max_age=60)

    @app.route("/api/analyze", methods=["POST"])
    def api_analyze():
        if "file" not in request.files:
            return jsonify({"error": "No image file provided. Please select a PNG, JPG, or JPEG MRI image."}), 400

        upload = request.files["file"]
        filename = (upload.filename or "").strip()
        if not filename:
            return jsonify({"error": "No file selected. Please choose a valid PNG, JPG, or JPEG image."}), 400

        raw_bytes = upload.read()
        if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
            return jsonify({"error": f"File exceeds the maximum allowed size of {MAX_FILE_SIZE_MB} MB."}), 400

        try:
            pil_img = load_pil_from_bytes(raw_bytes, filename=filename)
        except InvalidMRIImageError as exc:
            return jsonify({"error": str(exc)}), 400

        t0 = time.time()
        try:
            result = analyze_pil_image(
                pil_image=pil_img,
                filename=Path(filename).name,
                generate_gradcam=True,
                include_bytes=True,
            )
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503
        except Exception as exc:
            return jsonify({"error": f"Analysis failed: {exc}"}), 500

        orig_bytes = result.pop("_original_png_bytes", None)
        gradcam_bytes = result.pop("_gradcam_png_bytes", None)
        result["patient_info"] = _extract_patient_info(request.form)
        result["processing_ms"] = int(round((time.time() - t0) * 1000))

        # Store short-lived report payload in memory only (no disk write)
        report_token = _store_report_payload(
            {
                "result": result,
                "original_png_bytes": orig_bytes,
                "gradcam_png_bytes": gradcam_bytes,
            }
        )
        result["report_token"] = report_token
        return jsonify(result)

    @app.route("/api/analyze-multi", methods=["POST"])
    def api_analyze_multi():
        files = request.files.getlist("files")
        if not files:
            return jsonify({"error": "No MRI images uploaded for multi-slice analysis."}), 400
        if len(files) > MAX_MULTI_SLICE_FILES:
            return (
                jsonify(
                    {
                        "error": (
                            f"Too many files ({len(files)}). Maximum supported per batch "
                            f"is {MAX_MULTI_SLICE_FILES} slices."
                        )
                    }
                ),
                400,
            )

        t0 = time.time()
        slices = []
        errors = []
        flagged_count = 0
        unflagged_count = 0

        for idx, upload in enumerate(files, start=1):
            fname = Path((upload.filename or f"slice_{idx}").strip()).name
            raw_bytes = upload.read()
            if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
                errors.append({"slice_number": idx, "filename": fname, "error": f"Exceeds {MAX_FILE_SIZE_MB} MB limit."})
                continue
            try:
                pil_img = load_pil_from_bytes(raw_bytes, filename=fname)
                res = analyze_pil_image(
                    pil_image=pil_img,
                    filename=fname,
                    generate_gradcam=True,
                    include_bytes=True,
                )
            except InvalidMRIImageError as exc:
                errors.append({"slice_number": idx, "filename": fname, "error": str(exc)})
                continue
            except FileNotFoundError as exc:
                return jsonify({"error": str(exc)}), 503
            except Exception as exc:
                errors.append({"slice_number": idx, "filename": fname, "error": f"Processing error: {exc}"})
                continue

            orig_b = res.pop("_original_png_bytes", None)
            cam_b = res.pop("_gradcam_png_bytes", None)
            res["slice_number"] = idx
            res["patient_info"] = _extract_patient_info(request.form)
            res["report_token"] = _store_report_payload(
                {"result": res, "original_png_bytes": orig_b, "gradcam_png_bytes": cam_b}
            )
            if res["review"]["flagged"]:
                flagged_count += 1
            else:
                unflagged_count += 1
            slices.append(res)

        if not slices:
            return (
                jsonify(
                    {
                        "error": "None of the uploaded files could be analyzed as valid PNG/JPG/JPEG images.",
                        "errors": errors,
                    }
                ),
                400,
            )

        return jsonify(
            {
                "total_uploaded": len(files),
                "total_analyzed": len(slices),
                "flagged_count": flagged_count,
                "unflagged_count": unflagged_count,
                "error_count": len(errors),
                "processing_ms": int(round((time.time() - t0) * 1000)),
                "slices": slices,
                "errors": errors,
                "note": (
                    "Each slice is analyzed independently. Individual slice predictions "
                    "do not represent a confirmed patient-level diagnosis."
                ),
                "disclaimer": DISCLAIMER_TEXT,
            }
        )

    @app.route("/api/report-pdf/<token>", methods=["GET"])
    def api_report_pdf_by_token(token: str):
        payload = _get_report_payload(token)
        if payload is None:
            return (
                jsonify(
                    {
                        "error": (
                            "Report session expired or not found. Please run the MRI analysis "
                            "again to generate a fresh PDF report."
                        )
                    }
                ),
                404,
            )
        eval_results = load_evaluation_results()
        pdf_bytes = generate_pdf_report(
            result=payload["result"],
            original_png_bytes=payload.get("original_png_bytes"),
            gradcam_png_bytes=payload.get("gradcam_png_bytes"),
            eval_results=eval_results,
        )
        safe_stem = Path(payload["result"].get("filename", "mri")).stem[:40]
        dl_name = f"NeuroVision_AI_Report_{safe_stem}.pdf"
        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{dl_name}"'},
        )

    @app.route("/api/report-pdf", methods=["POST"])
    def api_report_pdf_direct():
        """Generate PDF from a posted analysis result JSON (also used by unit tests)."""
        data = request.get_json(silent=True) or {}
        result = data.get("result")
        if not isinstance(result, dict) or "predicted_class" not in result:
            return jsonify({"error": "Invalid report payload."}), 400

        def _decode_data_url(url: str | None) -> bytes | None:
            if not url or not isinstance(url, str) or "base64," not in url:
                return None
            try:
                return base64.b64decode(url.split("base64,", 1)[1])
            except Exception:
                return None

        orig_bytes = _decode_data_url(result.get("original_image_url"))
        cam_bytes = _decode_data_url(result.get("gradcam_image_url"))
        eval_results = load_evaluation_results()
        pdf_bytes = generate_pdf_report(
            result=result,
            original_png_bytes=orig_bytes,
            gradcam_png_bytes=cam_bytes,
            eval_results=eval_results,
        )
        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="NeuroVision_AI_Report.pdf"'},
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
