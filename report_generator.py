import os
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    Image,
)

# -------------------------------------------------
# Helper Formatting Functions
# -------------------------------------------------
def _safe(value, default="N/A"):
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def _fmt_num(value, decimals=2, default="N/A"):
    try:
        return f"{float(value):,.{decimals}f}"
    except Exception:
        return default


def _fmt_pct(value, decimals=2, default="N/A"):
    try:
        return f"{float(value):.{decimals}f}%"
    except Exception:
        return default


def _fmt_money(value, default="N/A"):
    try:
        return f"{float(value):,.2f}"
    except Exception:
        return default


# -------------------------------------------------
# Table Builder
# -------------------------------------------------
def _make_table(data, col_widths=None, header_bg="#1F3A5F"):
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("LEADING", (0, 0), (-1, -1), 11),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#EAF0F6")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return table

def _make_strategy_table(data, col_widths=None, header_bg="#1F3A5F"):
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("LEADING", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#EAF0F6")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


# -------------------------------------------------
# Footer
# -------------------------------------------------
def _header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 9)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.3 * cm, "Consumer Behavior Drift Analyzer - Business Intelligence Report")
    canvas.drawRightString(A4[0] - 2 * cm, 1.3 * cm, f"Page {doc.page}")
    canvas.restoreState()


# -------------------------------------------------
# Chart Inserter
# -------------------------------------------------
def _add_chart_if_exists(story, chart_path, width_cm=15.5, height_cm=7.0, spacer_after=0.25):
    if chart_path and os.path.exists(chart_path):
        img = Image(chart_path, width=width_cm * cm, height=height_cm * cm)
        story.append(img)
        story.append(Spacer(1, spacer_after * cm))


# -------------------------------------------------
# Main PDF Generator
# -------------------------------------------------
def generate_business_report_pdf(output_path, report_data):
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.8 * cm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#183153"),
        spaceAfter=10,
    )

    subtitle_style = ParagraphStyle(
        "SubtitleCustom",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#355C7D"),
        spaceAfter=8,
    )

    section_style = ParagraphStyle(
        "SectionCustom",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#1F3A5F"),
        spaceAfter=8,
        spaceBefore=6,
    )

    subheading_style = ParagraphStyle(
        "SubheadingCustom",
        parent=styles["Heading4"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#27496D"),
        spaceAfter=5,
        spaceBefore=4,
    )

    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=10,
        leading=15,
        alignment=TA_JUSTIFY,
        spaceAfter=8,
    )

    small_style = ParagraphStyle(
        "SmallCustom",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        alignment=TA_JUSTIFY,
        textColor=colors.HexColor("#333333"),
        spaceAfter=6,
    )

    note_style = ParagraphStyle(
        "NoteCustom",
        parent=styles["BodyText"],
        fontName="Helvetica-Oblique",
        fontSize=9,
        leading=13,
        alignment=TA_JUSTIFY,
        textColor=colors.HexColor("#444444"),
        spaceAfter=8,
    )

    story = []
    charts = report_data.get("charts", {})

    # -------------------------------------------------
    # PAGE 1 - EXECUTIVE SUMMARY
    # -------------------------------------------------
    story.append(Paragraph("Executive Business Intelligence Report", title_style))
    story.append(Paragraph("Consumer Behavior Drift Analyzer", subtitle_style))
    story.append(Spacer(1, 0.35 * cm))

    dataset_info = [
        ["Dataset ID", _safe(report_data.get("dataset_id"))],
        ["Source File", _safe(report_data.get("filename"))],
        ["Analysis Period", f"{_safe(report_data.get('baseline_month'))} → {_safe(report_data.get('current_month'))}"],
        ["Generated On", _safe(report_data.get("generated_at"))],
    ]
    story.append(Paragraph("1. Executive Summary", section_style))
    story.append(_make_table([["Field", "Value"]] + dataset_info, col_widths=[4.2 * cm, 10.8 * cm]))
    story.append(Spacer(1, 0.35 * cm))

    executive_metrics = [
        ["Overall Drift Score", _fmt_num(report_data.get("drift_score"))],
        ["Drift Severity", _safe(report_data.get("drift_level"))],
        ["Largest Segment Shift", f"{_safe(report_data.get('top_shift_segment'))} ({_fmt_pct(report_data.get('top_shift_value'))})"],
        ["Priority Action Segment", _safe(report_data.get("priority_action_segment"))],
        ["Urgency Level", _safe(report_data.get("priority_urgency_label"))],
        ["Recommended Strategy", Paragraph(_safe(report_data.get("recommended_action")), small_style)]
    ]
    story.append(_make_table([["Key Metric", "Value"]] + executive_metrics, col_widths=[4.2 * cm, 10.8 * cm]))
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("Business Summary", subheading_style))
    story.append(Paragraph(_safe(report_data.get("executive_summary")), body_style))
    story.append(PageBreak())

    # -------------------------------------------------
    # PAGE 2 - BEHAVIORAL DRIFT OVERVIEW
    # -------------------------------------------------
    story.append(Paragraph("2. Behavioral Drift Overview", section_style))
    story.append(Paragraph(
        "This section compares customer segment distribution and RFM behavior between the selected baseline and current periods. "
        "It distinguishes overall redistribution from harmful behavioral deterioration.",
        body_style
    ))

    _add_chart_if_exists(
        story,
        charts.get("baseline_current_chart"),
        width_cm=15.5,
        height_cm=7.0,
        spacer_after=0.25
    )

    drift_rows = report_data.get("drift_rows", [])
    drift_table_data = [[
        "Segment", "Baseline %", "Current %", "% Change", "Recency Δ", "Freq Δ", "Monetary Δ"
    ]]

    for row in drift_rows:
        drift_table_data.append([
            _safe(row.get("segment")),
            _fmt_num(row.get("pct_baseline")),
            _fmt_num(row.get("pct_current")),
            _fmt_num(row.get("pct_change")),
            _fmt_num(row.get("recency_change")),
            _fmt_num(row.get("frequency_change")),
            _fmt_num(row.get("monetary_change")),
        ])

    story.append(_make_table(
        drift_table_data,
        col_widths=[3.8 * cm, 1.8 * cm, 1.8 * cm, 1.7 * cm, 1.9 * cm, 1.7 * cm, 2.3 * cm]
    ))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(_safe(report_data.get("drift_interpretation")), body_style))
    story.append(PageBreak())

    # -------------------------------------------------
    # PAGE 3 - PRIORITY SEGMENT ANALYSIS
    # -------------------------------------------------
    story.append(Paragraph("3. Priority Segment Analysis", section_style))
    story.append(Paragraph(
        "The priority score combines two signals: "
        "the extent of customer redistribution across segments and the severity of negative behavioral change "
        "in Recency, Frequency, and Monetary value. Segments showing both strong redistribution and harmful "
        "behavioral deterioration are ranked as the highest priority for intervention.",
        body_style
    ))

    _add_chart_if_exists(
        story,
        charts.get("priority_chart"),
        width_cm=15.5,
        height_cm=6.5,
        spacer_after=0.25
    )

    priority_rows = report_data.get("priority_rows", [])
    priority_table_data = [[
        "Segment", "% Change", "Redist. Sev.", "Severity R", "Severity F", "Severity M", "Priority", "Urgency"
    ]]

    for r in priority_rows:
        priority_table_data.append([
            _safe(r.get("segment")),
            _fmt_num(r.get("pct_change")),
            _fmt_num(r.get("redistribution_severity"), 4),
            _fmt_num(r.get("severity_r"), 4),
            _fmt_num(r.get("severity_f"), 4),
            _fmt_num(r.get("severity_m"), 4),
            _fmt_num(r.get("priority_score"), 4),
            _safe(r.get("urgency_label")),
        ])

    story.append(_make_table(
        priority_table_data,
        col_widths=[3.5 * cm, 1.7 * cm, 2.0 * cm, 1.7 * cm, 1.7 * cm, 1.7 * cm, 1.8 * cm, 1.8 * cm]
    ))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(_safe(report_data.get("priority_summary_text")), body_style))
    story.append(PageBreak())

    # -------------------------------------------------
    # PAGE 4 - STRATEGY RECOMMENDATION ANALYSIS
    # -------------------------------------------------
    story.append(Paragraph("4. Strategy Recommendation Analysis", section_style))
    story.append(Paragraph(
        f"Top-ranked strategies were evaluated for the priority segment: "
        f"<b>{_safe(report_data.get('priority_action_segment'))}</b>. "
        "Ranking is based on weighted corrective impact and then adjusted for implementation cost and risk.",
        body_style
    ))

    simulation_rows = report_data.get("simulation_rows", [])[:3]

    sim_table_data = [[
        "Strategy", "Objective", "Cost", "Risk", "Impact", "Score", "Fit Note"
    ]]

    for s in simulation_rows:
        sim_table_data.append([
            Paragraph(_safe(s.get("strategy_name")), small_style),
            Paragraph(_safe(s.get("objective")), small_style),
            Paragraph(_safe(s.get("cost_level")).title(), small_style),
            Paragraph(_safe(s.get("risk_level")).title(), small_style),
            Paragraph(_fmt_num(s.get("impact_score"), 4), small_style),
            Paragraph(_fmt_num(s.get("recommendation_score"), 4), small_style),
            Paragraph(_safe(s.get("fit_note")), small_style),
        ])

    story.append(_make_strategy_table(
        sim_table_data,
        col_widths=[3.2 * cm, 2.8 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 4.0 * cm]
    ))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(_safe(report_data.get("strategy_interpretation")), body_style))
    story.append(PageBreak())

    # -------------------------------------------------
    # PAGE 5 - PRODUCT INSIGHT FOR BUSINESS ACTION
    # -------------------------------------------------
    story.append(Paragraph("5. Product Insight for Business Action", section_style))
    story.append(Paragraph(
        "Product insights below support targeted campaign design by identifying which products are most relevant for the priority segment.",
        body_style
    ))

    priority_segment = report_data.get("priority_action_segment")
    product_volume = report_data.get("priority_volume_products", [])
    product_revenue = report_data.get("priority_revenue_products", [])
    product_avg = report_data.get("priority_avg_price_products", [])

    if product_volume:
        story.append(Paragraph(f"Top Products by Purchase Volume - {priority_segment}", subheading_style))
        volume_table = [["Product", "Qty", "Revenue", "Customers"]]
        for p in product_volume:
            volume_table.append([
                _safe(p.get("Description")),
                _fmt_num(p.get("total_quantity"), 0),
                _fmt_money(p.get("total_revenue")),
                _fmt_num(p.get("unique_customers"), 0)
            ])
        story.append(_make_table(volume_table, col_widths=[8.5 * cm, 2.0 * cm, 2.5 * cm, 2.5 * cm]))
        story.append(Spacer(1, 0.2 * cm))

    if product_revenue:
        story.append(Paragraph(f"Top Products by Revenue - {priority_segment}", subheading_style))
        revenue_table = [["Product", "Revenue", "Qty", "Customers", "Avg Price"]]
        for p in product_revenue:
            revenue_table.append([
                _safe(p.get("Description")),
                _fmt_money(p.get("total_revenue")),
                _fmt_num(p.get("total_quantity"), 0),
                _fmt_num(p.get("unique_customers"), 0),
                _fmt_money(p.get("avg_unit_price")),
            ])
        story.append(_make_table(revenue_table, col_widths=[7.4 * cm, 2.2 * cm, 1.7 * cm, 2.0 * cm, 2.2 * cm]))
        story.append(Spacer(1, 0.2 * cm))

    if product_avg:
        story.append(Paragraph(f"Top Products by Average Unit Price - {priority_segment}", subheading_style))
        avg_table = [["Product", "Avg Price", "Revenue", "Qty", "Customers"]]
        for p in product_avg:
            avg_table.append([
                _safe(p.get("Description")),
                _fmt_money(p.get("avg_unit_price")),
                _fmt_money(p.get("total_revenue")),
                _fmt_num(p.get("total_quantity"), 0),
                _fmt_num(p.get("unique_customers"), 0)
            ])
        story.append(_make_table(avg_table, col_widths=[7.4 * cm, 2.2 * cm, 2.2 * cm, 1.7 * cm, 2.0 * cm]))
        story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph(_safe(report_data.get("product_interpretation")), body_style))
    story.append(PageBreak())

    # -------------------------------------------------
    # PAGE 6 - FINAL CONCLUSION
    # -------------------------------------------------
    story.append(Paragraph("6. Final Business Conclusion", section_style))
    story.append(Paragraph(_safe(report_data.get("final_conclusion")), body_style))
    story.append(Spacer(1, 0.2 * cm))

    story.append(Paragraph("Project Positioning Note", subheading_style))
    story.append(Paragraph(_safe(report_data.get("limitation_note")), note_style))

    # -------------------------------------------------
    # BUILD PDF
    # -------------------------------------------------
    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)