from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _bullet_list(items: list[str]) -> str:
    if not items:
        return "None"
    return "<br/>".join(f"- {item}" for item in items)


def build_management_report(
    analysis_df: pd.DataFrame,
    executive_summary: dict[str, Any],
    output_path: str | Path | None = None,
) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title="Customer Feedback Management Report",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SectionTitle", parent=styles["Heading2"], spaceBefore=10, spaceAfter=6))
    story: list[Any] = []

    story.append(Paragraph("Customer Feedback Management Report", styles["Title"]))
    story.append(Paragraph(f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}", styles["Normal"]))
    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph("Executive Summary", styles["SectionTitle"]))
    story.append(Paragraph(executive_summary.get("summary", "No summary generated."), styles["BodyText"]))

    for title, key in [
        ("Top Complaints", "top_complaints"),
        ("Positive Trends", "positive_trends"),
        ("Critical Issues", "critical_issues"),
        ("Business Insights", "business_insights"),
    ]:
        story.append(Paragraph(title, styles["SectionTitle"]))
        story.append(Paragraph(_bullet_list(executive_summary.get(key, [])), styles["BodyText"]))

    story.append(Paragraph("Priority Snapshot", styles["SectionTitle"]))
    if analysis_df.empty or "priority" not in analysis_df.columns:
        story.append(Paragraph("No analyzed records available.", styles["BodyText"]))
    else:
        priority_counts = analysis_df["priority"].fillna("Unassigned").value_counts().reset_index()
        priority_counts.columns = ["Priority", "Count"]
        table_data = [priority_counts.columns.tolist()] + priority_counts.astype(str).values.tolist()
        table = Table(table_data, hAlign="LEFT")
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243447")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(table)

    doc.build(story)
    pdf = buffer.getvalue()
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pdf)
    return pdf
