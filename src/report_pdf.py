"""Professional ReportLab PDF report generator for NeuroVision AI."""

from __future__ import annotations

import io
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import DISCLAIMER_TEXT, THRESHOLD_DISCLAIMER

NAVY = colors.HexColor("#0B1F3A")
BLUE = colors.HexColor("#0F5CC0")
TEAL = colors.HexColor("#0D9488")
LIGHT_BG = colors.HexColor("#F4F8FC")
BORDER = colors.HexColor("#D7E2EE")
AMBER_BG = colors.HexColor("#FEF3C7")
AMBER_TEXT = colors.HexColor("#92400E")
GREEN_BG = colors.HexColor("#CCFBF1")
GREEN_TEXT = colors.HexColor("#115E59")
MUTED = colors.HexColor("#4B5B70")


def _safe_text(value: Any) -> str:
    text = str(value if value is not None else "")
    text = (
        text.replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    text = text.encode("latin-1", "replace").decode("latin-1")
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _build_probability_chart_png(sorted_probs: list[dict[str, Any]]) -> bytes:
    labels = [item["class_name"] for item in reversed(sorted_probs)]
    values = [float(item["probability"]) * 100.0 for item in reversed(sorted_probs)]
    bar_colors = [
        "#0F5CC0" if item["is_top"] else "#94A3B8" for item in reversed(sorted_probs)
    ]

    fig, ax = plt.subplots(figsize=(6.4, 2.2), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    bars = ax.barh(labels, values, color=bar_colors, height=0.58, edgecolor="none")
    ax.set_xlim(0, 114)
    ax.set_xlabel("Model Probability (%)", fontsize=8.5, color="#334155")
    ax.set_title("Four-Class Probability Distribution", fontsize=9.5, fontweight="bold", color="#0B1F3A", loc="left", pad=8)
    ax.grid(axis="x", alpha=0.25, linestyle=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=8.5, colors="#0B1F3A")
    ax.tick_params(axis="x", labelsize=8, colors="#475569")

    for bar, val in zip(bars, values):
        ax.text(
            min(val + 1.5, 102),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
            color="#0B1F3A",
        )

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="PNG", bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return buf.getvalue()


def generate_pdf_report(
    result: Dict[str, Any],
    original_png_bytes: Optional[bytes] = None,
    gradcam_png_bytes: Optional[bytes] = None,
    eval_results: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Generate a clean hospital-grade NeuroVision AI PDF analysis report."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=0.45 * inch,
        rightMargin=0.45 * inch,
        topMargin=0.28 * inch,
        bottomMargin=0.28 * inch,
        title="NeuroVision AI — Brain MRI Analysis Report",
    )
    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("NVTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=16, textColor=colors.white, leading=20, alignment=0)
    s_sub = ParagraphStyle("NVSub", parent=styles["Normal"], fontName="Helvetica", fontSize=8.8, textColor=colors.HexColor("#DBEAFE"), leading=12)
    s_h = ParagraphStyle("NVHead", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10, textColor=NAVY, spaceBefore=8, spaceAfter=4)
    s_body = ParagraphStyle("NVBody", parent=styles["Normal"], fontName="Helvetica", fontSize=8.2, textColor=colors.HexColor("#1E293B"), leading=11.4)
    s_small = ParagraphStyle("NVSmall", parent=styles["Normal"], fontName="Helvetica", fontSize=7.4, textColor=MUTED, leading=10.5)
    s_val = ParagraphStyle("NVVal", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=11, textColor=NAVY, leading=14)
    s_lbl = ParagraphStyle("NVLbl", parent=styles["Normal"], fontName="Helvetica", fontSize=7.2, textColor=MUTED, leading=10)

    story = []

    # 1. Header Banner
    header_tbl = Table(
        [
            [
                Paragraph("NeuroVision AI", s_title),
                Paragraph(
                    f"<b>AI-Powered Brain MRI Analysis Report</b><br/>"
                    f"Date: {_safe_text(result.get('analysis_date_utc', 'N/A'))}",
                    ParagraphStyle("NVHdrRight", parent=s_sub, alignment=2),
                ),
            ]
        ],
        colWidths=[2.7 * inch, 4.55 * inch],
    )
    header_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LINEBELOW", (0, 0), (-1, -1), 3, TEAL),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (-1, -1), 12),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
            ]
        )
    )
    story.append(header_tbl)
    story.append(Spacer(1, 5))

    # Optional Patient / Case Details strip (when provided on Home page)
    pi = result.get("patient_info") or {}
    if isinstance(pi, dict) and any((pi.get(k) or "").strip() for k in ("name", "phone", "age", "gender", "date", "time")):
        age_str = f"{pi['age']} yrs" if pi.get("age") else "N/A"
        dt_str = " ".join(v for v in (pi.get("date", ""), pi.get("time", "")) if v).strip() or "N/A"
        patient_tbl = Table(
            [
                [
                    Paragraph(f"<b>PATIENT:</b> {_safe_text(pi.get('name') or 'Not specified')}", s_small),
                    Paragraph(f"<b>PHONE:</b> {_safe_text(pi.get('phone') or 'N/A')}", s_small),
                    Paragraph(f"<b>AGE/GENDER:</b> {_safe_text(age_str)} / {_safe_text(pi.get('gender') or 'N/A')}", s_small),
                    Paragraph(f"<b>DATE / TIME:</b> {_safe_text(dt_str)}", s_small),
                ]
            ],
            colWidths=[1.85 * inch, 1.60 * inch, 1.75 * inch, 2.05 * inch],
        )
        patient_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                    ("LINEBEFORE", (0, 0), (0, -1), 2.5, TEAL),
                    ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(patient_tbl)
        story.append(Spacer(1, 5))

    # 2. Key Prediction Overview Cards
    review = result.get("review", {})
    flagged = bool(review.get("flagged", True))
    status_bg = AMBER_BG if flagged else GREEN_BG
    status_fg = AMBER_TEXT if flagged else GREEN_TEXT
    status_text = review.get("status", "Flagged for Radiologist Review")

    dims = result.get("image_dimensions")
    dims_str = f"{dims[0]} x {dims[1]} px" if dims and len(dims) == 2 else "N/A"
    conf_pct = float(result.get("confidence", 0.0)) * 100.0

    overview_tbl = Table(
        [
            [
                [Paragraph("PREDICTED CLASS", s_lbl), Paragraph(_safe_text(result.get("predicted_class", "")), s_val)],
                [Paragraph("MODEL CONFIDENCE*", s_lbl), Paragraph(f"{conf_pct:.2f}%", s_val)],
                [
                    Paragraph("REVIEW STATUS", s_lbl),
                    Paragraph(
                        _safe_text(status_text),
                        ParagraphStyle("NVStat", parent=s_val, fontSize=8.8, textColor=status_fg, leading=11.5),
                    ),
                ],
                [
                    Paragraph("UPLOADED IMAGE", s_lbl),
                    Paragraph(
                        f"{_safe_text(result.get('filename', 'N/A'))}<br/><font size='7.2' color='#64748B'>{_safe_text(dims_str)}</font>",
                        ParagraphStyle("NVFile", parent=s_body, fontName="Helvetica-Bold", fontSize=8.2, leading=11),
                    ),
                ],
            ]
        ],
        colWidths=[1.65 * inch, 1.45 * inch, 2.25 * inch, 1.9 * inch],
    )
    overview_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (1, 0), LIGHT_BG),
                ("BACKGROUND", (2, 0), (2, 0), status_bg),
                ("BACKGROUND", (3, 0), (3, 0), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.75, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(overview_tbl)
    cal = result.get("calibration") or {}
    cal_note = (
        f"*Temperature-calibrated probability (T={cal['temperature']}, raw {cal['raw_confidence_percent']:.2f}%, "
        f"validation ECE {cal['ece_after']}). Not diagnostic accuracy."
        if cal.get("temperature") and abs(float(cal["temperature"]) - 1.0) > 0.005
        else "*Model confidence is the softmax probability score, not diagnostic accuracy or proof of correctness."
    )
    story.append(Paragraph(_safe_text(cal_note), s_small))
    story.append(Spacer(1, 6))

    # 3. Side-by-side MRI & Grad-CAM images
    if original_png_bytes or gradcam_png_bytes:
        story.append(Paragraph("MRI &amp; Explainable AI (Grad-CAM) Visualization", s_h))
        img_cells = []
        cap_cells = []
        if original_png_bytes:
            img_cells.append(RLImage(io.BytesIO(original_png_bytes), width=1.66 * inch, height=1.66 * inch))
            cap_cells.append(Paragraph("<b>Original MRI (ROI-cropped model input)</b>", s_small))
        if gradcam_png_bytes:
            img_cells.append(RLImage(io.BytesIO(gradcam_png_bytes), width=1.66 * inch, height=1.66 * inch))
            cap_cells.append(
                Paragraph(
                    "<b>Grad-CAM Overlay</b> (warm colors = higher model influence; not confirmed lesion boundary)",
                    s_small,
                )
            )
        if len(img_cells) == 1:
            img_tbl = Table([[img_cells[0]], [cap_cells[0]]], colWidths=[3.2 * inch])
        else:
            img_tbl = Table([img_cells, cap_cells], colWidths=[3.55 * inch, 3.55 * inch])
        img_tbl.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                    ("BOX", (0, 0), (-1, -1), 0.75, BORDER),
                    ("TOPPADDING", (0, 0), (-1, 0), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
                    ("BOTTOMPADDING", (0, 1), (-1, 1), 6),
                ]
            )
        )
        story.append(img_tbl)
        story.append(Spacer(1, 6))

    # 4. Probability Chart
    sorted_probs = result.get("sorted_probabilities", [])
    if sorted_probs:
        story.append(Paragraph("Probability Distribution", s_h))
        chart_png = _build_probability_chart_png(sorted_probs)
        chart_tbl = Table(
            [[RLImage(io.BytesIO(chart_png), width=5.0 * inch, height=1.48 * inch)]],
            colWidths=[7.25 * inch],
        )
        chart_tbl.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("BOX", (0, 0), (-1, -1), 0.75, BORDER),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(chart_tbl)
        story.append(Spacer(1, 6))

    # 5. Review Status & AI Analysis Summary
    story.append(Paragraph("Review Flag &amp; AI Analysis Summary", s_h))
    reason_box = Table(
        [
            [
                Paragraph(
                    f"<b>Flag Reason:</b> {_safe_text(review.get('reason', 'N/A'))}<br/>"
                    f"<font size='7.3' color='#64748B'>{_safe_text(THRESHOLD_DISCLAIMER)}</font>",
                    s_body,
                )
            ]
        ],
        colWidths=[7.25 * inch],
    )
    reason_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), status_bg),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(reason_box)
    story.append(Spacer(1, 5))

    ss = result.get("structured_summary")
    if isinstance(ss, dict) and ss.get("headline"):
        bullets_html = "<br/>".join(f"- {_safe_text(item)}" for item in ss.get("doctor_checklist", []))
        summary_html = (
            f"<b>{_safe_text(ss.get('priority_level', 'Review'))}:</b> {_safe_text(ss.get('headline', ''))}<br/>"
            f"<b>Category Context:</b> {_safe_text(ss.get('what_it_is', ''))} "
            f"<i>({_safe_text(ss.get('differential_note', ''))})</i><br/><br/>"
            f"<b>Suggested Radiologist Review Steps:</b><br/>{bullets_html}<br/><br/>"
            f"<b>Note:</b> {_safe_text(ss.get('closing_note', ''))}"
        )
    else:
        summary_html = _safe_text(result.get("summary", "")).replace("\n\n", "<br/><br/>").replace("\n", "<br/>")
    summary_box = Table([[Paragraph(summary_html, s_body)]], colWidths=[7.25 * inch])
    summary_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("LINEBEFORE", (0, 0), (0, -1), 3, BLUE),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(summary_box)

    # 6. Internal Evaluation Snapshot (only when real saved evaluation exists)
    if eval_results:
        story.append(Spacer(1, 6))
        ev_text = (
            f"<b>Internal Test Evaluation Reference (Not Clinical Validation):</b> "
            f"Accuracy {eval_results.get('accuracy', 0)*100:.2f}% | "
            f"Macro F1 {eval_results.get('macro_f1', 0)*100:.2f}% | "
            f"Balanced Accuracy {eval_results.get('balanced_accuracy', 0)*100:.2f}% | "
            f"Held-out test images: {eval_results.get('test_images', 'N/A')}."
        )
        story.append(Paragraph(ev_text, s_small))

    # 7. Research Disclaimer Footer
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=0.75, color=BORDER))
    story.append(Spacer(1, 4))
    disc_tbl = Table(
        [[Paragraph(f"<b>IMPORTANT RESEARCH DISCLAIMER:</b> {_safe_text(DISCLAIMER_TEXT)}", s_small)]],
        colWidths=[7.25 * inch],
    )
    disc_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(disc_tbl)

    doc.build(story)
    return buf.getvalue()
