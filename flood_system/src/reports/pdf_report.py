"""
Phase 7 — PDF Report Generator
Generates a professional flood assessment report with:
- Event summary and risk level
- Land cover impact table
- Category impact bar chart
- Alert section
- Footer with timestamp

Usage:
    python -m src.reports.pdf_report \\
        --assessment outputs/assessment/event_001_assessment.json \\
        --csv        outputs/overlay/event_001_impact_stats.csv \\
        --output     outputs/reports/
"""

import os
import json
import argparse
import pandas as pd
from pathlib import Path
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether
)
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.graphics import renderPDF
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
import logging

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ─── Colour palette ───────────────────────────────────────────────────────────

DARK_BLUE  = colors.HexColor("#0f3460")
MID_BLUE   = colors.HexColor("#16213e")
ACCENT     = colors.HexColor("#e94560")
LIGHT_GRAY = colors.HexColor("#f0f4f8")
WHITE      = colors.white
BLACK      = colors.black

RISK_COLORS = {
    "Critical": colors.HexColor("#e94560"),
    "High":     colors.HexColor("#e97c10"),
    "Medium":   colors.HexColor("#d4b800"),
    "Low":      colors.HexColor("#2e7d32"),
}

LC_COLORS = {
    "Urban":       colors.HexColor("#E05C2D"),
    "Agriculture": colors.HexColor("#F5C842"),
    "Forest":      colors.HexColor("#2D8A3E"),
    "Water":       colors.HexColor("#2B7DD6"),
    "Barren":      colors.HexColor("#C8A96E"),
    "Unknown":     colors.HexColor("#888888"),
}


# ─── Styles ────────────────────────────────────────────────────────────────────

def get_styles():
    styles = getSampleStyleSheet()
    custom = {
        "Title": ParagraphStyle("Title", fontSize=22, textColor=WHITE,
                                 spaceAfter=4, fontName="Helvetica-Bold",
                                 alignment=TA_CENTER),
        "Subtitle": ParagraphStyle("Subtitle", fontSize=11, textColor=colors.HexColor("#aaaaaa"),
                                    spaceAfter=2, alignment=TA_CENTER),
        "SectionHeader": ParagraphStyle("SectionHeader", fontSize=13,
                                         textColor=ACCENT, spaceBefore=14,
                                         spaceAfter=6, fontName="Helvetica-Bold"),
        "Body": ParagraphStyle("Body", fontSize=10, textColor=BLACK,
                                leading=14, spaceAfter=4),
        "RiskBadge": ParagraphStyle("RiskBadge", fontSize=18,
                                     fontName="Helvetica-Bold", alignment=TA_CENTER),
        "Footer": ParagraphStyle("Footer", fontSize=8,
                                  textColor=colors.gray, alignment=TA_CENTER),
        "TableHeader": ParagraphStyle("TableHeader", fontSize=9,
                                       fontName="Helvetica-Bold", textColor=WHITE),
        "TableCell": ParagraphStyle("TableCell", fontSize=9, textColor=BLACK),
    }
    return {**{k: styles[k] for k in styles.byName}, **custom}


# ─── Bar chart drawing ────────────────────────────────────────────────────────

def make_bar_chart(df: pd.DataFrame, width: float = 400, height: float = 160) -> Drawing:
    d    = Drawing(width, height)
    rows = df[df["flooded_km2"] > 0].head(6)
    if rows.empty:
        return d

    max_val  = rows["flooded_km2"].max()
    bar_w    = (width - 60) / len(rows) * 0.6
    spacing  = (width - 60) / len(rows)
    x_start  = 50

    for i, (_, row) in enumerate(rows.iterrows()):
        bar_h   = (row["flooded_km2"] / max_val) * (height - 40)
        x       = x_start + i * spacing
        y       = 30
        clr     = LC_COLORS.get(row["class_name"], colors.gray)

        # Bar
        d.add(Rect(x, y, bar_w, bar_h, fillColor=clr, strokeColor=None))
        # Value label
        d.add(String(x + bar_w / 2, y + bar_h + 4,
                      f"{row['flooded_km2']:.1f}",
                      fontSize=7, textAnchor="middle",
                      fillColor=colors.HexColor("#333333")))
        # Category label
        label = row["class_name"][:8]
        d.add(String(x + bar_w / 2, 14, label,
                      fontSize=7, textAnchor="middle",
                      fillColor=colors.HexColor("#555555")))

    # Y-axis label
    d.add(String(8, height / 2, "km²", fontSize=7,
                  textAnchor="middle", fillColor=colors.gray))
    return d


# ─── Main report builder ──────────────────────────────────────────────────────

def generate_pdf_report(
    assessment: dict,
    df: pd.DataFrame,
    output_dir: str,
) -> str:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    event_id    = assessment["event_id"]
    report_path = os.path.join(output_dir, f"{event_id}_report.pdf")

    doc  = SimpleDocTemplate(
        report_path,
        pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm,
    )
    S    = get_styles()
    W, _ = A4
    usable_w = W - 4*cm
    story    = []

    # ── Header banner ──────────────────────────────────────────────────────────
    header_data = [[
        Paragraph("🌊  FLOOD IMPACT ASSESSMENT REPORT", S["Title"]),
    ]]
    header_tbl = Table(header_data, colWidths=[usable_w])
    header_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), DARK_BLUE),
        ("TOPPADDING",    (0,0), (-1,-1), 14),
        ("BOTTOMPADDING", (0,0), (-1,-1), 14),
        ("ROUNDEDCORNERS", [6]),
    ]))
    story.append(header_tbl)
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        f"Event ID: {event_id}  |  Date: {assessment['event_date']}  |  "
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        S["Subtitle"]
    ))
    story.append(Spacer(1, 14))
    story.append(HRFlowable(width=usable_w, color=ACCENT, thickness=1.5))
    story.append(Spacer(1, 10))

    # ── Risk summary cards ─────────────────────────────────────────────────────
    risk       = assessment["overall_risk"]
    risk_color = RISK_COLORS.get(risk, colors.gray)

    summary_data = [[
        Paragraph(f"<b>{risk}</b>", S["RiskBadge"]),
        Paragraph(f"<b>{assessment['total_flood_km2']:,.1f} km²</b>", S["RiskBadge"]),
        Paragraph(f"<b>{assessment['overall_flood_pct']}%</b>", S["RiskBadge"]),
        Paragraph(f"<b>{assessment['most_affected_class']}</b>", S["RiskBadge"]),
    ], [
        Paragraph("Overall Risk", S["Footer"]),
        Paragraph("Area Flooded", S["Footer"]),
        Paragraph("% of Region", S["Footer"]),
        Paragraph("Most Affected", S["Footer"]),
    ]]

    summary_tbl = Table(summary_data, colWidths=[usable_w/4]*4)
    summary_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (0,0), risk_color),
        ("BACKGROUND",    (1,0), (-1,0), DARK_BLUE),
        ("BACKGROUND",    (0,1), (-1,1), LIGHT_GRAY),
        ("TEXTCOLOR",     (0,0), (-1,0), WHITE),
        ("ALIGN",         (0,0), (-1,-1), "CENTER"),
        ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING",    (0,0), (-1,0), 14),
        ("BOTTOMPADDING", (0,0), (-1,0), 14),
        ("TOPPADDING",    (0,1), (-1,1), 6),
        ("BOTTOMPADDING", (0,1), (-1,1), 6),
        ("BOX",           (0,0), (-1,-1), 1, colors.HexColor("#cccccc")),
        ("INNERGRID",     (0,0), (-1,-1), 0.5, colors.HexColor("#cccccc")),
    ]))
    story.append(summary_tbl)
    story.append(Spacer(1, 16))

    # ── Alert box ──────────────────────────────────────────────────────────────
    if assessment["alert_required"]:
        alert_data = [[Paragraph(
            f"⚠️  <b>FLOOD ALERT ISSUED</b> — Immediate disaster response recommended. "
            f"Risk level: <b>{risk}</b>. Flooded area: <b>{assessment['total_flood_km2']} km²</b>.",
            ParagraphStyle("Alert", fontSize=10, textColor=WHITE, fontName="Helvetica-Bold")
        )]]
        alert_tbl = Table(alert_data, colWidths=[usable_w])
        alert_tbl.setStyle(TableStyle([
            ("BACKGROUND",  (0,0), (-1,-1), risk_color),
            ("TOPPADDING",  (0,0), (-1,-1), 10),
            ("BOTTOMPADDING",(0,0),(-1,-1), 10),
            ("LEFTPADDING", (0,0), (-1,-1), 12),
        ]))
        story.append(alert_tbl)
        story.append(Spacer(1, 12))

    # ── Synthetic land cover disclosure ──────────────────────────────────────────
    if assessment.get("land_cover_is_synthetic"):
        synth_data = [[Paragraph(
            "⚠️  <b>ESTIMATED LAND COVER</b> — Real ESA WorldCover data was unavailable for this "
            "area (outside the cached/streamed coverage). The category breakdown below uses a "
            "synthetic regional estimate and should be treated as indicative only, not verified.",
            ParagraphStyle("Synthetic", fontSize=9, textColor=BLACK, fontName="Helvetica-Bold")
        )]]
        synth_tbl = Table(synth_data, colWidths=[usable_w])
        synth_tbl.setStyle(TableStyle([
            ("BACKGROUND",   (0,0), (-1,-1), colors.HexColor("#fdecc8")),
            ("BOX",          (0,0), (-1,-1), 1, colors.HexColor("#e97c10")),
            ("TOPPADDING",   (0,0), (-1,-1), 8),
            ("BOTTOMPADDING",(0,0), (-1,-1), 8),
            ("LEFTPADDING",  (0,0), (-1,-1), 12),
        ]))
        story.append(synth_tbl)
        story.append(Spacer(1, 12))

    # ── Impact table ───────────────────────────────────────────────────────────
    story.append(Paragraph("Land Cover Impact Breakdown", S["SectionHeader"]))

    tbl_headers = ["Category", "Total Area (km²)", "Flooded (km²)", "Flood %", "Risk Level"]
    tbl_data    = [tbl_headers]
    for _, row in df.sort_values("flooded_km2", ascending=False).iterrows():
        tbl_data.append([
            row["class_name"],
            f"{row['total_km2']:,.1f}",
            f"{row['flooded_km2']:,.1f}",
            f"{row['flood_pct']}%",
            row.get("risk_level", "—"),
        ])

    impact_tbl = Table(tbl_data, colWidths=[
        usable_w*0.25, usable_w*0.2, usable_w*0.2, usable_w*0.15, usable_w*0.2
    ])
    style = [
        ("BACKGROUND",    (0,0), (-1,0), DARK_BLUE),
        ("TEXTCOLOR",     (0,0), (-1,0), WHITE),
        ("FONTNAME",      (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 9),
        ("ALIGN",         (1,0), (-1,-1), "CENTER"),
        ("ALIGN",         (0,0), (0,-1), "LEFT"),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [WHITE, LIGHT_GRAY]),
        ("BOX",           (0,0), (-1,-1), 1, colors.HexColor("#cccccc")),
        ("INNERGRID",     (0,0), (-1,-1), 0.5, colors.HexColor("#dddddd")),
        ("TOPPADDING",    (0,0), (-1,-1), 6),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ("LEFTPADDING",   (0,0), (-1,-1), 8),
    ]
    impact_tbl.setStyle(TableStyle(style))
    story.append(impact_tbl)
    story.append(Spacer(1, 16))

    # ── Bar chart ──────────────────────────────────────────────────────────────
    story.append(Paragraph("Flooded Area by Category (km²)", S["SectionHeader"]))
    chart = make_bar_chart(df, width=usable_w, height=160)
    story.append(chart)
    story.append(Spacer(1, 16))

    # ── Recommendations ────────────────────────────────────────────────────────
    story.append(Paragraph("Response Recommendations", S["SectionHeader"]))
    recs = {
        "Critical": [
            "• Activate emergency response teams immediately.",
            "• Coordinate with national disaster management authority.",
            "• Issue public evacuation orders for high-risk zones.",
            "• Deploy relief materials and medical aid.",
            "• Assess structural damage to roads and bridges.",
        ],
        "High": [
            "• Alert local disaster management authorities.",
            "• Prepare evacuation plans for vulnerable communities.",
            "• Monitor river levels and issue early warnings.",
            "• Coordinate with agricultural department on crop losses.",
        ],
        "Medium": [
            "• Increase monitoring frequency of affected areas.",
            "• Notify local government bodies.",
            "• Assess agricultural damage and initiate insurance claims.",
        ],
        "Low": [
            "• Continue monitoring via satellite imagery.",
            "• Document affected areas for records.",
        ],
    }.get(risk, ["• Monitor situation and reassess."])

    for rec in recs:
        story.append(Paragraph(rec, S["Body"]))
    story.append(Spacer(1, 16))

    # ── Footer ─────────────────────────────────────────────────────────────────
    story.append(HRFlowable(width=usable_w, color=ACCENT, thickness=1))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f"HydroScan Earth Observation System  |  "
        f"Event ID: {event_id}  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  "
        "Official Disaster Response Dossier",
        S["Footer"]
    ))

    doc.build(story)
    log.info(f"PDF report saved → {report_path}")
    return report_path


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assessment", required=True, help="Assessment JSON path")
    parser.add_argument("--csv",        required=True, help="Impact stats CSV path")
    parser.add_argument("--output",     default="outputs/reports")
    args = parser.parse_args()

    with open(args.assessment) as f:
        assessment = json.load(f)
    df = pd.read_csv(args.csv)

    path = generate_pdf_report(assessment, df, args.output)
    print(f"Report saved → {path}")
