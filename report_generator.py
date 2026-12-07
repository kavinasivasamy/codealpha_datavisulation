"""
report_generator.py
HTML & PDF Analytical Report Generator for VizStory.

Compiles dataset metadata, statistical summaries, automated storytelling findings,
and selected chart PNGs into downloadable standalone HTML and PDF reports.
"""

from __future__ import annotations

import base64
import html
import io
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from fpdf import FPDF

from data_explorer import compute_categorical_summary, compute_numerical_summary
from data_loader import DatasetMetadata
from storytelling import StoryChapter


def _sanitize_pdf_text(text: str) -> str:
    """Sanitize text for standard core PDF fonts (Helvetica/Latin-1 safe)."""
    replacements = {
        "—": "-",
        "–": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "•": "-",
        "→": "->",
        "€": "EUR ",
        "£": "GBP ",
        "₹": "INR ",
        "¥": "JPY ",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    # Strip markdown bold markers for clean PDF prose
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _md_bold_to_html(text: str) -> str:
    escaped = html.escape(text)
    return re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", escaped)


def generate_html_report(
    df: pd.DataFrame,
    metadata: DatasetMetadata,
    exec_summary: str,
    chapters: List[StoryChapter],
    charts: List[Dict[str, Any]],
    report_title: str = "VizStory Analytical Report",
    author_name: str = "VizStory Studio",
) -> bytes:
    """
    Generate a self-contained, responsive HTML report with embedded base64 chart PNGs.
    `charts` items should have keys: {"title": str, "png_bytes": bytes, "caption": Optional[str]}.
    """
    num_summary = compute_numerical_summary(df)
    cat_summary = compute_categorical_summary(df)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    num_table_html = (
        num_summary.to_html(index=False, classes="data-table", border=0)
        if not num_summary.empty
        else "<p class='muted'>No numerical columns detected.</p>"
    )
    cat_table_html = (
        cat_summary.to_html(index=False, classes="data-table", border=0)
        if not cat_summary.empty
        else "<p class='muted'>No categorical columns detected.</p>"
    )

    chapters_html_parts: List[str] = []
    for idx, ch in enumerate(chapters, start=1):
        chapters_html_parts.append(
            f"""
            <div class="story-card">
                <div class="story-q">Insight {idx} · {html.escape(ch.question)}</div>
                <h3>{html.escape(ch.headline)}</h3>
                <p>{_md_bold_to_html(ch.narrative)}</p>
                <div class="story-meta">
                    <span class="pill">{html.escape(ch.key_metric_label)}: <strong>{html.escape(ch.key_metric_value)}</strong></span>
                    <span class="muted">{html.escape(ch.confidence_note)}</span>
                </div>
            </div>
            """
        )
    chapters_html = "\n".join(chapters_html_parts) if chapters_html_parts else "<p class='muted'>No narrative chapters generated.</p>"

    charts_html_parts: List[str] = []
    for item in charts:
        png_b64 = base64.b64encode(item["png_bytes"]).decode("ascii")
        caption_html = f"<p class='caption'>{html.escape(item.get('caption', ''))}</p>" if item.get("caption") else ""
        charts_html_parts.append(
            f"""
            <div class="chart-card">
                <h4>{html.escape(item.get('title', 'Chart'))}</h4>
                <img src="data:image/png;base64,{png_b64}" alt="{html.escape(item.get('title', 'Chart'))}" />
                {caption_html}
            </div>
            """
        )
    charts_html = "\n".join(charts_html_parts) if charts_html_parts else "<p class='muted'>No charts were attached to this report.</p>"

    exec_html = "<br/>".join(_md_bold_to_html(line) for line in exec_summary.splitlines() if line.strip())

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html.escape(report_title)}</title>
<style>
    body {{
        margin: 0;
        font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
        background: #0b1120;
        color: #e2e8f0;
        line-height: 1.6;
    }}
    .container {{
        max-width: 1080px;
        margin: 0 auto;
        padding: 36px 24px 64px;
    }}
    .hero {{
        background: linear-gradient(135deg, #1e1b4b 0%, #0f172a 55%, #172554 100%);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 32px;
        margin-bottom: 28px;
    }}
    .brand {{
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 0.14em;
        color: #818cf8;
        font-weight: 700;
    }}
    h1 {{
        margin: 8px 0 6px;
        font-size: 28px;
        color: #f8fafc;
    }}
    .tagline {{
        color: #94a3b8;
        font-size: 14px;
        margin: 0;
    }}
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
        gap: 14px;
        margin: 24px 0;
    }}
    .kpi {{
        background: #111827;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 16px;
    }}
    .kpi-label {{
        font-size: 12px;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}
    .kpi-val {{
        font-size: 22px;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 4px;
    }}
    section {{
        margin-top: 32px;
    }}
    h2 {{
        font-size: 19px;
        color: #f1f5f9;
        border-left: 4px solid #6366f1;
        padding-left: 12px;
        margin-bottom: 16px;
    }}
    .summary-box, .story-card, .chart-card {{
        background: #111827;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
    }}
    .story-q {{
        font-size: 12px;
        color: #38bdf8;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}
    .story-card h3 {{
        margin: 6px 0 10px;
        color: #f8fafc;
        font-size: 17px;
    }}
    .story-meta {{
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
        align-items: center;
        margin-top: 12px;
        font-size: 13px;
    }}
    .pill {{
        background: rgba(99, 102, 241, 0.16);
        border: 1px solid rgba(129, 140, 248, 0.4);
        color: #c7d2fe;
        padding: 4px 10px;
        border-radius: 999px;
    }}
    .muted {{
        color: #94a3b8;
        font-size: 13px;
    }}
    .chart-card img {{
        width: 100%;
        border-radius: 8px;
        margin-top: 8px;
        border: 1px solid #1e293b;
    }}
    .caption {{
        font-size: 13px;
        color: #94a3b8;
        margin-top: 8px;
    }}
    .table-wrap {{
        overflow-x: auto;
        background: #111827;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 12px;
    }}
    table.data-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 13px;
    }}
    table.data-table th {{
        text-align: left;
        padding: 10px 8px;
        border-bottom: 1px solid #334155;
        color: #93c5fd;
        font-weight: 600;
    }}
    table.data-table td {{
        padding: 8px;
        border-bottom: 1px solid #1e293b;
        color: #e2e8f0;
    }}
    footer {{
        margin-top: 48px;
        text-align: center;
        color: #64748b;
        font-size: 12px;
    }}
</style>
</head>
<body>
<div class="container">
    <div class="hero">
        <div class="brand">VIZSTORY · DATA VISUALIZATION &amp; STORYTELLING STUDIO</div>
        <h1>{html.escape(report_title)}</h1>
        <p class="tagline">Dataset: <strong>{html.escape(metadata.name)}</strong> ({html.escape(metadata.file_format)}) · Prepared by {html.escape(author_name)} · Generated {generated_at}</p>
    </div>

    <div class="kpi-grid">
        <div class="kpi"><div class="kpi-label">Total Rows</div><div class="kpi-val">{metadata.rows:,}</div></div>
        <div class="kpi"><div class="kpi-label">Columns</div><div class="kpi-val">{metadata.columns:,}</div></div>
        <div class="kpi"><div class="kpi-label">Missing Cells</div><div class="kpi-val">{metadata.missing_cells:,} ({metadata.missing_pct:.1f}%)</div></div>
        <div class="kpi"><div class="kpi-label">Duplicate Rows</div><div class="kpi-val">{metadata.duplicate_rows:,}</div></div>
        <div class="kpi"><div class="kpi-label">Memory Footprint</div><div class="kpi-val">{metadata.memory_usage_mb:.2f} MB</div></div>
    </div>

    <section>
        <h2>Executive Summary</h2>
        <div class="summary-box">{exec_html}</div>
    </section>

    <section>
        <h2>Data Storytelling &amp; Key Analytical Findings</h2>
        {chapters_html}
    </section>

    <section>
        <h2>Visualizations</h2>
        {charts_html}
    </section>

    <section>
        <h2>Numerical Statistical Summary</h2>
        <div class="table-wrap">{num_table_html}</div>
    </section>

    <section>
        <h2>Categorical Feature Summary</h2>
        <div class="table-wrap">{cat_table_html}</div>
    </section>

    <footer>
        Generated by VizStory — "See the Data. Discover the Story. Make Better Decisions."
    </footer>
</div>
</body>
</html>"""
    return html_doc.encode("utf-8")


class _VizStoryPDF(FPDF):
    """Custom FPDF subclass with branded header and page-numbered footer."""

    def __init__(self, report_title: str) -> None:
        super().__init__()
        self.report_title = _sanitize_pdf_text(report_title)

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(99, 102, 241)
        self.cell(self.epw, 7, f"VIZSTORY  |  {self.report_title}", align="L", new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(120, 130, 150)
        self.cell(self.epw, 10, f"VizStory Analytical Studio  |  Page {self.page_no()}", align="C")


def generate_pdf_report(
    df: pd.DataFrame,
    metadata: DatasetMetadata,
    exec_summary: str,
    chapters: List[StoryChapter],
    charts: List[Dict[str, Any]],
    report_title: str = "VizStory Analytical Report",
    author_name: str = "VizStory Studio",
) -> bytes:
    """Compile a multi-section PDF analytical report using fpdf2."""
    pdf = _VizStoryPDF(report_title=report_title)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    # Hero banner
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(10, 10, 190, 34, style="F")
    pdf.set_xy(16, 15)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(129, 140, 248)
    pdf.cell(178, 5, "VIZSTORY - DATA VISUALIZATION & STORYTELLING STUDIO", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(16)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(248, 250, 252)
    pdf.cell(178, 9, _sanitize_pdf_text(report_title)[:65], new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(16)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(148, 163, 184)
    meta_line = f"Dataset: {metadata.name} | Prepared by: {author_name} | {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    pdf.cell(178, 6, _sanitize_pdf_text(meta_line)[:95], new_x="LMARGIN", new_y="NEXT")

    pdf.set_xy(pdf.l_margin, 50)

    # Dataset Overview Box
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(pdf.epw, 8, "1. Dataset Overview", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(51, 65, 85)
    overview_lines = [
        f"- Rows: {metadata.rows:,}   |   Columns: {metadata.columns:,}   |   Format: {metadata.file_format}",
        f"- Missing Values: {metadata.missing_cells:,} cells ({metadata.missing_pct:.2f}%)   |   Duplicate Rows: {metadata.duplicate_rows:,}",
        f"- Memory Usage: {metadata.memory_usage_mb:.3f} MB",
    ]
    for line in overview_lines:
        pdf.set_x(pdf.l_margin)
        pdf.cell(pdf.epw, 6, _sanitize_pdf_text(line), new_x="LMARGIN", new_y="NEXT")

    pdf.ln(3)
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(pdf.epw, 8, "2. Executive Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(51, 65, 85)
    pdf.multi_cell(pdf.epw, 5.5, _sanitize_pdf_text(exec_summary), new_x="LMARGIN", new_y="NEXT")

    # Storytelling Findings
    if chapters:
        pdf.ln(4)
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(30, 41, 59)
        pdf.cell(pdf.epw, 8, "3. Key Analytical Observations", new_x="LMARGIN", new_y="NEXT")
        for idx, ch in enumerate(chapters, start=1):
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 10.5)
            pdf.set_text_color(79, 70, 229)
            pdf.multi_cell(pdf.epw, 6, _sanitize_pdf_text(f"{idx}. {ch.headline} ({ch.question})"), new_x="LMARGIN", new_y="NEXT")
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(51, 65, 85)
            pdf.multi_cell(pdf.epw, 5.2, _sanitize_pdf_text(ch.narrative), new_x="LMARGIN", new_y="NEXT")
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "I", 8.5)
            pdf.set_text_color(100, 116, 139)
            pdf.cell(pdf.epw, 5, _sanitize_pdf_text(f"{ch.key_metric_label}: {ch.key_metric_value} | {ch.confidence_note}"), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)

    # Numerical Summary Table (Top 15 numerical columns)
    num_summary = compute_numerical_summary(df)
    if not num_summary.empty:
        pdf.ln(3)
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(30, 41, 59)
        pdf.cell(pdf.epw, 8, "4. Numerical Statistical Findings", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_fill_color(241, 245, 249)
        headers = ["Column", "Mean", "Median", "Min", "Max", "Outliers"]
        widths = [54, 27, 27, 27, 27, 24]
        pdf.set_x(pdf.l_margin)
        for h, w in zip(headers, widths):
            pdf.cell(w, 7, h, border=1, fill=True)
        pdf.ln()
        pdf.set_font("Helvetica", "", 8.5)
        for _, row in num_summary.head(15).iterrows():
            pdf.set_x(pdf.l_margin)
            vals = [
                _sanitize_pdf_text(str(row["Column"])[:24]),
                f"{row['Mean']:.2f}" if pd.notna(row["Mean"]) else "-",
                f"{row['Median']:.2f}" if pd.notna(row["Median"]) else "-",
                f"{row['Min']:.2f}" if pd.notna(row["Min"]) else "-",
                f"{row['Max']:.2f}" if pd.notna(row["Max"]) else "-",
                str(int(row["IQR Outliers"])),
            ]
            for v, w in zip(vals, widths):
                pdf.cell(w, 6.5, v, border=1)
            pdf.ln()

    # Visualizations
    if charts:
        pdf.add_page()
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(30, 41, 59)
        pdf.cell(pdf.epw, 8, "5. Visual Charts & Figures", new_x="LMARGIN", new_y="NEXT")
        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, item in enumerate(charts):
                if idx > 0 and idx % 2 == 0:
                    pdf.add_page()
                img_path = Path(tmpdir) / f"chart_{idx}.png"
                img_path.write_bytes(item["png_bytes"])
                pdf.set_x(pdf.l_margin)
                pdf.set_font("Helvetica", "B", 10.5)
                pdf.set_text_color(30, 41, 59)
                pdf.cell(pdf.epw, 7, _sanitize_pdf_text(item.get("title", f"Chart {idx + 1}")), new_x="LMARGIN", new_y="NEXT")
                pdf.image(str(img_path), x=14, w=180)
                if item.get("caption"):
                    pdf.set_x(pdf.l_margin)
                    pdf.set_font("Helvetica", "I", 8.5)
                    pdf.set_text_color(100, 116, 139)
                    pdf.multi_cell(pdf.epw, 5, _sanitize_pdf_text(item["caption"]), new_x="LMARGIN", new_y="NEXT")
                pdf.ln(4)

    out = pdf.output()
    return bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode("latin-1")
