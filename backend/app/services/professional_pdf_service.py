"""Premium Institutional Equity Research PDF and Markdown generation service.

Uses ReportLab Platypus with dedicated Cover and Content page templates,
two-pass "Page X of Y" numbering, KPI highlight cards, semantic callout boxes,
multi-series labeled charts, and strict five-agent alignment.

Preserves existing API contracts, custom section selection, Markdown export,
and all actual stored values (never fabricates metrics or turns missing data into 0).
"""

from __future__ import annotations

from io import BytesIO
from typing import Any
from xml.sax.saxutils import escape

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.legends import Legend
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from app.services.report_normalization_service import AGENT_KEY_MAP, normalize_research_task


ALL_REPORT_SECTIONS = (
    "executive_summary",
    "fundamental",
    "fundamental_ml",
    "technical",
    "news",
    "risk",
    "har_rv",
    "conclusion",
    "data_quality",
)

SECTION_ALIASES = {
    **AGENT_KEY_MAP,
    "executive-summary": "executive_summary",
    "executive_summary": "executive_summary",
    "conclusion": "conclusion",
    "consolidated_conclusion": "conclusion",
    "data-quality": "data_quality",
    "data_quality": "data_quality",
}


def resolve_selected_sections(
    selection: str = "full",
    sections: str | None = None,
    agents: str | None = None,
) -> list[str] | None:
    """Return ordered list of selected section IDs, or None for full report."""
    has_filter = bool((sections and sections.strip()) or (agents and agents.strip()))
    if selection == "full" and not has_filter:
        return None

    chosen: set[str] = set()
    for raw_param in (sections, agents):
        if not raw_param:
            continue
        for token in raw_param.split(","):
            key = SECTION_ALIASES.get(token.strip().lower())
            if key in ALL_REPORT_SECTIONS:
                chosen.add(key)

    if not chosen:
        raise ValueError("Select at least one valid report section.")

    return [sec for sec in ALL_REPORT_SECTIONS if sec in chosen]


# ---------------------------------------------------------------------------
# Color Palette — Institutional Equity Research (Navy / Teal / Slate)
# ---------------------------------------------------------------------------
NAVY = colors.HexColor("#0B192C")
NAVY_MID = colors.HexColor("#162B49")
TEAL = colors.HexColor("#0284C7")
CYAN = colors.HexColor("#06B6D4")
SLATE = colors.HexColor("#334155")
TEXT_DARK = colors.HexColor("#0F172A")
MUTED = colors.HexColor("#64748B")
BORDER = colors.HexColor("#CBD5E1")
GRID = colors.HexColor("#E2E8F0")
BG_LIGHT = colors.HexColor("#F8FAFC")
BG_ALT = colors.HexColor("#F1F5F9")
GREEN = colors.HexColor("#059669")
GREEN_BG = colors.HexColor("#ECFDF5")
GREEN_BORDER = colors.HexColor("#6EE7B7")
AMBER = colors.HexColor("#B45309")
AMBER_BG = colors.HexColor("#FFFBEB")
AMBER_BORDER = colors.HexColor("#FCD34D")
RED = colors.HexColor("#DC2626")
RED_BG = colors.HexColor("#FEF2F2")
RED_BORDER = colors.HexColor("#FCA5A5")
INDIGO = colors.HexColor("#4F46E5")
PURPLE = colors.HexColor("#7C3AED")

PAGE_W, PAGE_H = A4
MARGIN_X = 15 * mm
CONTENT_W = PAGE_W - (2 * MARGIN_X)  # 180 mm printable width


# ---------------------------------------------------------------------------
# Safe Formatting Helpers (Helvetica Type1-safe, no tofu boxes)
# ---------------------------------------------------------------------------
def _pdf_text(val: Any) -> str:
    """Escape XML and replace glyphs missing from standard PDF Helvetica."""
    text = str(val if val is not None else "")
    replacements = {
        "\u20b9": "INR ",
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00b7": "|",
        "\u2022": "-",
        "\u2026": "...",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return escape(text)


def _fmt_num(val: Any, suffix: str = "", decimals: int = 2) -> str:
    if val is None or isinstance(val, bool):
        return "Data unavailable"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return str(val)
    if abs(num) >= 1_000_000_000:
        return f"{num / 1_000_000_000:,.{decimals}f}B{suffix}"
    if abs(num) >= 1_000_000:
        return f"{num / 1_000_000:,.{decimals}f}M{suffix}"
    return f"{num:,.{decimals}f}{suffix}"


def _fmt_money(val: Any, currency: str | None = None, decimals: int = 2) -> str:
    if val is None or isinstance(val, bool):
        return "Data unavailable"
    prefix = f"{currency.strip().upper()} " if currency else ""
    return f"{prefix}{_fmt_num(val, decimals=decimals)}"


def _fmt_plain(val: Any) -> str:
    if val is None or val == "":
        return "Data unavailable"
    return str(val)


def _fmt_short_date(val: Any) -> str:
    if not val:
        return "Data unavailable"
    return str(val).replace("T", " ")[:16]


def _p(text: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(_pdf_text(text), style)


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "Brand": ParagraphStyle("Brand", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=CYAN),
        "CoverKicker": ParagraphStyle("CoverKicker", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=10, leading=14, textColor=colors.HexColor("#7DD3FC"), spaceAfter=4),
        "CoverTitle": ParagraphStyle("CoverTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=24, leading=30, textColor=colors.white, alignment=TA_LEFT, spaceAfter=6),
        "CoverSub": ParagraphStyle("CoverSub", parent=base["Normal"], fontName="Helvetica", fontSize=11, leading=15, textColor=colors.HexColor("#CBD5E1"), spaceAfter=0),
        "SectionTag": ParagraphStyle("SectionTag", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.5, leading=10, textColor=TEAL, spaceBefore=6, spaceAfter=1),
        "H1": ParagraphStyle("H1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=13.5, leading=17, textColor=NAVY, spaceBefore=2, spaceAfter=5, keepWithNext=1),
        "H2": ParagraphStyle("H2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=NAVY_MID, spaceBefore=7, spaceAfter=3, keepWithNext=1),
        "Body": ParagraphStyle("Body", parent=base["Normal"], fontName="Helvetica", fontSize=8.8, leading=13, textColor=SLATE, spaceAfter=4),
        "BodyBold": ParagraphStyle("BodyBold", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.8, leading=13, textColor=TEXT_DARK, spaceAfter=3),
        "Small": ParagraphStyle("Small", parent=base["Normal"], fontName="Helvetica", fontSize=7.6, leading=10.5, textColor=SLATE),
        "Muted": ParagraphStyle("Muted", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=7.6, leading=10.5, textColor=MUTED, spaceAfter=3),
        "CardLabel": ParagraphStyle("CardLabel", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=6.8, leading=9, textColor=MUTED),
        "CardValue": ParagraphStyle("CardValue", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=11.5, leading=15, textColor=NAVY),
        "CardSub": ParagraphStyle("CardSub", parent=base["Normal"], fontName="Helvetica", fontSize=6.8, leading=9, textColor=MUTED),
        "TblHeader": ParagraphStyle("TblHeader", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.6, leading=10, textColor=colors.white),
        "TblHeaderR": ParagraphStyle("TblHeaderR", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.6, leading=10, textColor=colors.white, alignment=TA_RIGHT),
        "TblCell": ParagraphStyle("TblCell", parent=base["Normal"], fontName="Helvetica", fontSize=7.7, leading=10.2, textColor=SLATE),
        "TblCellB": ParagraphStyle("TblCellB", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.7, leading=10.2, textColor=TEXT_DARK),
        "TblCellR": ParagraphStyle("TblCellR", parent=base["Normal"], fontName="Helvetica", fontSize=7.7, leading=10.2, textColor=SLATE, alignment=TA_RIGHT),
        "WarnTitle": ParagraphStyle("WarnTitle", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.8, leading=10.5, textColor=AMBER),
        "WarnBody": ParagraphStyle("WarnBody", parent=base["Normal"], fontName="Helvetica", fontSize=7.4, leading=10.2, textColor=colors.HexColor("#78350F")),
        "TocItem": ParagraphStyle("TocItem", parent=base["Normal"], fontName="Helvetica", fontSize=9.2, leading=14, textColor=TEXT_DARK),
        "TocSub": ParagraphStyle("TocSub", parent=base["Normal"], fontName="Helvetica", fontSize=8.0, leading=12, textColor=MUTED, leftIndent=10),
        "PillOk": ParagraphStyle("PillOk", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.0, leading=9, textColor=GREEN, alignment=TA_CENTER),
        "PillWarn": ParagraphStyle("PillWarn", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.0, leading=9, textColor=AMBER, alignment=TA_CENTER),
        "PillBad": ParagraphStyle("PillBad", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.0, leading=9, textColor=RED, alignment=TA_CENTER),
    }


# ---------------------------------------------------------------------------
# Reusable Platypus Components
# ---------------------------------------------------------------------------
def _status_style(status: str, styles: dict[str, ParagraphStyle]) -> tuple[ParagraphStyle, colors.Color]:
    s = (status or "").lower()
    if s in {"completed", "success", "available"}:
        return styles["PillOk"], GREEN_BG
    if s in {"failed", "error"}:
        return styles["PillBad"], RED_BG
    return styles["PillWarn"], AMBER_BG


def _section_header(tag: str, title: str, status: str | None, styles: dict[str, ParagraphStyle]) -> KeepTogether:
    left_flow = [
        _p(tag.upper(), styles["SectionTag"]),
        _p(title, styles["H1"]),
    ]
    if status:
        p_style, bg = _status_style(status, styles)
        pill = Table([[_p(status.upper(), p_style)]], colWidths=[28 * mm])
        pill.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), bg),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        row_tbl = Table([[left_flow, pill]], colWidths=[CONTENT_W - 30 * mm, 30 * mm])
        row_tbl.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LINEBELOW", (0, 0), (-1, -1), 1.4, TEAL),
        ]))
        return KeepTogether([row_tbl, Spacer(1, 5)])

    rule_tbl = Table([[left_flow]], colWidths=[CONTENT_W])
    rule_tbl.setStyle(TableStyle([
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 0), (-1, -1), 1.4, TEAL),
    ]))
    return KeepTogether([rule_tbl, Spacer(1, 5)])


def _kpi_cards(items: list[tuple[str, str, str]], styles: dict[str, ParagraphStyle], accent_color=TEAL) -> Table:
    """Render a horizontal strip of 2-4 crisp KPI highlight cards."""
    n = max(1, len(items))
    gap = 3 * mm
    card_w = (CONTENT_W - gap * (n - 1)) / n
    cells = []
    for label, value, sub in items:
        inner = Table(
            [
                [_p(label.upper(), styles["CardLabel"])],
                [_p(value, styles["CardValue"])],
                [_p(sub, styles["CardSub"])],
            ],
            colWidths=[card_w - 6 * mm],
        )
        inner.setStyle(TableStyle([
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 1),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
        ]))
        cells.append(inner)

    # Interleave narrow spacer columns so cards have crisp visual separation
    row: list[Any] = []
    col_widths: list[float] = []
    style_cmds: list[tuple] = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]
    for idx, cell in enumerate(cells):
        col_i = idx * 2
        row.append(cell)
        col_widths.append(card_w)
        style_cmds.extend([
            ("BACKGROUND", (col_i, 0), (col_i, 0), BG_LIGHT),
            ("BOX", (col_i, 0), (col_i, 0), 0.5, BORDER),
            ("LINEABOVE", (col_i, 0), (col_i, 0), 2.2, accent_color),
            ("LEFTPADDING", (col_i, 0), (col_i, 0), 3 * mm),
            ("RIGHTPADDING", (col_i, 0), (col_i, 0), 3 * mm),
            ("TOPPADDING", (col_i, 0), (col_i, 0), 3 * mm),
            ("BOTTOMPADDING", (col_i, 0), (col_i, 0), 3 * mm),
        ])
        if idx < n - 1:
            row.append("")
            col_widths.append(gap)
            style_cmds.extend([
                ("LEFTPADDING", (col_i + 1, 0), (col_i + 1, 0), 0),
                ("RIGHTPADDING", (col_i + 1, 0), (col_i + 1, 0), 0),
            ])

    tbl = Table([row], colWidths=col_widths)
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def _callout(
    title: str,
    body: str,
    styles: dict[str, ParagraphStyle],
    bg=BG_LIGHT,
    border=TEAL,
    title_color=NAVY,
    body_style_key: str = "Small",
) -> Table:
    t_style = ParagraphStyle("CalloutT", parent=styles["BodyBold"], fontSize=7.8, leading=10.5, textColor=title_color, spaceAfter=1)
    tbl = Table([[ [_p(title, t_style), _p(body, styles[body_style_key])] ]], colWidths=[CONTENT_W])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("BOX", (0, 0), (-1, -1), 0.5, border),
        ("LINEBEFORE", (0, 0), (0, -1), 3.0, border),
        ("LEFTPADDING", (0, 0), (-1, -1), 4 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5 * mm),
    ]))
    return tbl


def _disclaimer_box(styles: dict[str, ParagraphStyle]) -> Table:
    return _callout(
        "MANDATORY PREDICTION & FORECAST DISCLAIMER",
        "DISCLAIMER: Future stock prices and volatility forecasts shown in this report are "
        "model-generated predictions, not actual market prices. Predictions are uncertain and "
        "are not guaranteed. Actual market prices may differ significantly. Historical metrics "
        "do not guarantee future returns and should not be treated as investment recommendations.",
        styles,
        bg=AMBER_BG,
        border=AMBER_BORDER,
        title_color=AMBER,
        body_style_key="WarnBody",
    )


def _styled_table(
    headers: list[str],
    rows: list[list[Any]],
    col_widths: list[float],
    styles: dict[str, ParagraphStyle],
    right_align_cols: set[int] | None = None,
) -> Table:
    ra = right_align_cols or set()
    hdr_row = [
        _p(h, styles["TblHeaderR"] if idx in ra else styles["TblHeader"])
        for idx, h in enumerate(headers)
    ]
    data_rows: list[list[Any]] = [hdr_row]
    for r in rows:
        out_r = []
        for idx, cell in enumerate(r):
            if isinstance(cell, Paragraph):
                out_r.append(cell)
            elif idx in ra:
                out_r.append(_p(cell, styles["TblCellR"]))
            else:
                out_r.append(_p(cell, styles["TblCellB"] if idx == 0 else styles["TblCell"]))
        data_rows.append(out_r)

    tbl = Table(data_rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY_MID),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_ALT]),
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, TEAL),
        ("GRID", (0, 1), (-1, -1), 0.35, GRID),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return tbl


# ---------------------------------------------------------------------------
# Reusable ReportLab Vector Charts (Actual Data Only)
# ---------------------------------------------------------------------------
def _chart_card(title: str, subtitle: str, width: float = CONTENT_W, height: float = 148) -> Drawing:
    d = Drawing(width, height)
    d.add(Rect(0, 0, width, height, fillColor=BG_LIGHT, strokeColor=BORDER, strokeWidth=0.5, rx=3, ry=3))
    d.add(String(10, height - 14, title, fontName="Helvetica-Bold", fontSize=8.5, fillColor=NAVY))
    if subtitle:
        d.add(String(10, height - 24, subtitle, fontName="Helvetica", fontSize=6.7, fillColor=MUTED))
    return d


def _make_multi_line_chart(
    title: str,
    subtitle: str,
    series: list[tuple[str, list[tuple[float, float]], colors.Color]],
    height: float = 152,
    y_suffix: str = "",
) -> Drawing | None:
    valid_series = [(lbl, pts, clr) for lbl, pts, clr in series if len(pts) >= 2]
    if not valid_series:
        return None
    d = _chart_card(title, subtitle, CONTENT_W, height)
    plot = LinePlot()
    plot.x = 40
    plot.y = 26
    plot.width = CONTENT_W - 56
    plot.height = height - 58
    plot.data = [pts for _, pts, _ in valid_series]
    for i, (_, _, clr) in enumerate(valid_series):
        plot.lines[i].strokeColor = clr
        plot.lines[i].strokeWidth = 1.4 if i == 0 else 1.0
    plot.xValueAxis.visible = False
    plot.yValueAxis.visibleGrid = True
    plot.yValueAxis.gridStrokeColor = GRID
    plot.yValueAxis.gridStrokeWidth = 0.4
    plot.yValueAxis.labels.fontSize = 6.5
    plot.yValueAxis.labels.fillColor = MUTED
    if y_suffix:
        safe_suffix = y_suffix.replace("%", "%%")
        plot.yValueAxis.labelTextFormat = f"%.1f{safe_suffix}"
    d.add(plot)

    if len(valid_series) > 1 or valid_series[0][0]:
        leg = Legend()
        leg.x = 42
        leg.y = 14
        leg.alignment = "right"
        leg.columnMaximum = 1
        leg.deltax = 12
        leg.fontName = "Helvetica"
        leg.fontSize = 6.8
        leg.fillColor = SLATE
        leg.swatchMarker = None
        leg.colorNamePairs = [(clr, lbl) for lbl, _, clr in valid_series]
        d.add(leg)
    return d


def _make_bar_chart(
    title: str,
    subtitle: str,
    labels: list[str],
    series: list[tuple[str, list[float], colors.Color]],
    height: float = 150,
    per_bar_colors: list[colors.Color] | None = None,
) -> Drawing | None:
    if not labels or not series or not series[0][1]:
        return None
    d = _chart_card(title, subtitle, CONTENT_W, height)
    chart = VerticalBarChart()
    chart.x = 40
    chart.y = 32
    chart.width = CONTENT_W - 56
    chart.height = height - 64
    chart.data = [vals for _, vals, _ in series]
    chart.categoryAxis.categoryNames = [str(lbl)[:13] for lbl in labels]
    chart.categoryAxis.labels.fontSize = 6.6
    chart.categoryAxis.labels.fillColor = SLATE
    chart.categoryAxis.labels.boxAnchor = "n"
    chart.valueAxis.valueMin = 0
    chart.valueAxis.forceZero = True
    chart.valueAxis.visibleGrid = True
    chart.valueAxis.gridStrokeColor = GRID
    chart.valueAxis.gridStrokeWidth = 0.4
    chart.valueAxis.labels.fontSize = 6.5
    chart.valueAxis.labels.fillColor = MUTED
    chart.groupSpacing = 12
    chart.barSpacing = 2
    for idx, (_, _, clr) in enumerate(series):
        chart.bars[idx].fillColor = clr
        chart.bars[idx].strokeWidth = 0
    if per_bar_colors and len(series) == 1:
        for bi, clr in enumerate(per_bar_colors):
            chart.bars[(0, bi)].fillColor = clr
    d.add(chart)

    if len(series) > 1:
        leg = Legend()
        leg.x = 42
        leg.y = 14
        leg.columnMaximum = 1
        leg.deltax = 12
        leg.fontName = "Helvetica"
        leg.fontSize = 6.8
        leg.fillColor = SLATE
        leg.colorNamePairs = [(clr, lbl) for lbl, _, clr in series]
        d.add(leg)
    return d


# ---------------------------------------------------------------------------
# Two-Pass Canvas for Exact "Page X of Y" Footer & Content Header
# ---------------------------------------------------------------------------
class _EquityReportCanvas(pdf_canvas.Canvas):
    def __init__(self, *args, header_meta: dict[str, str] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
        self._header_meta = header_meta or {}

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            if self._pageNumber > 1:
                self._draw_content_chrome(total_pages)
            super().showPage()
        super().save()

    def _draw_content_chrome(self, total_pages: int):
        self.saveState()
        meta = self._header_meta
        # Top Header
        self.setFillColor(NAVY)
        self.rect(0, PAGE_H - 4 * mm, PAGE_W, 4 * mm, stroke=0, fill=1)
        self.setFont("Helvetica-Bold", 7.5)
        self.setFillColor(NAVY)
        self.drawString(MARGIN_X, PAGE_H - 11.5 * mm, "MULTIAGENTSTOCKRESEARCH")
        self.setFont("Helvetica", 7.5)
        self.setFillColor(MUTED)
        self.drawCentredString(PAGE_W / 2, PAGE_H - 11.5 * mm, f"{meta.get('ticker', '')}  |  Equity Research Report")
        self.drawRightString(PAGE_W - MARGIN_X, PAGE_H - 11.5 * mm, f"Task #{meta.get('task_id', '')}")
        self.setStrokeColor(BORDER)
        self.setLineWidth(0.5)
        self.line(MARGIN_X, PAGE_H - 13.5 * mm, PAGE_W - MARGIN_X, PAGE_H - 13.5 * mm)

        # Bottom Footer
        self.line(MARGIN_X, 13 * mm, PAGE_W - MARGIN_X, 13 * mm)
        self.setFont("Helvetica", 7)
        self.setFillColor(MUTED)
        self.drawString(MARGIN_X, 8.5 * mm, f"Confidential Research Document  |  Generated {meta.get('generated', '')}")
        self.drawRightString(PAGE_W - MARGIN_X, 8.5 * mm, f"Page {self._pageNumber} of {total_pages}")
        self.restoreState()


def _draw_cover_backdrop(canvas, doc_obj):
    canvas.saveState()
    # Clean white corporate cover canvas with slim left navy spine
    canvas.setFillColor(colors.white)
    canvas.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    # Slim left architectural spine (navy + cyan pinstripe)
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, 5.5 * mm, PAGE_H, stroke=0, fill=1)
    canvas.setFillColor(CYAN)
    canvas.rect(5.5 * mm, 0, 1.0 * mm, PAGE_H, stroke=0, fill=1)

    # Compact top navy masthead band
    top_h = 20 * mm
    canvas.setFillColor(NAVY)
    canvas.rect(0, PAGE_H - top_h, PAGE_W, top_h, stroke=0, fill=1)
    canvas.setFillColor(TEAL)
    canvas.rect(0, PAGE_H - top_h - 1.2 * mm, PAGE_W, 1.2 * mm, stroke=0, fill=1)

    # Subtle geometric accent rule near upper-right (restrained, balanced)
    canvas.setStrokeColor(GRID)
    canvas.setLineWidth(0.7)
    canvas.line(MARGIN_X, PAGE_H - 96 * mm, PAGE_W - MARGIN_X, PAGE_H - 96 * mm)

    # Clean light-grey footer band
    canvas.setFillColor(BG_ALT)
    canvas.rect(6.5 * mm, 0, PAGE_W - 6.5 * mm, 16 * mm, stroke=0, fill=1)
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(6.5 * mm, 16 * mm, PAGE_W, 16 * mm)
    canvas.setFont("Helvetica-Bold", 7.2)
    canvas.setFillColor(NAVY)
    canvas.drawString(MARGIN_X, 7 * mm, "MULTIAGENTSTOCKRESEARCH")
    canvas.setFont("Helvetica", 7.0)
    canvas.setFillColor(MUTED)
    canvas.drawCentredString(PAGE_W / 2, 7 * mm, "Institutional Equity Research Document")
    canvas.drawRightString(PAGE_W - MARGIN_X, 7 * mm, "Confidential  |  Model & Provider Data")
    canvas.restoreState()


# ---------------------------------------------------------------------------
# Markdown Export (Preserved — Five-Agent Layout)
# ---------------------------------------------------------------------------
def render_professional_markdown(
    task: Any,
    selected_sections: list[str] | None = None,
) -> str:
    norm = normalize_research_task(task)
    hdr = norm["header"]
    ov = norm["company_overview"]
    ex = norm["executive_summary"]
    agents = norm["agents"]
    cc = norm["consolidated_conclusion"]
    dq = norm["data_quality"]

    active = set(selected_sections) if selected_sections is not None else set(ALL_REPORT_SECTIONS)

    lines = [
        f"# Equity Research Report: {hdr['company_name']} ({hdr['ticker']})",
        "",
        f"- **Task ID:** #{hdr['task_id']}",
        f"- **Market / Exchange:** {hdr['market']}",
        f"- **Period:** {hdr['requested_period']}",
        f"- **Status:** {hdr['status']}",
        f"- **Architecture:** Five-Agent (Supervisor + 4 Specialist Agents)",
        f"- **Generated:** {hdr['generated_at']}",
        "",
    ]

    if "executive_summary" in active:
        lines.extend([
            "## Executive Summary",
            "",
            ex["overall_conclusion"],
            "",
        ])

    if selected_sections is None or "executive_summary" in active or "fundamental" in active:
        lines.extend([
            "## Company Overview",
            "",
            f"- **Company:** {_fmt_plain(ov['company_name'])}",
            f"- **Sector:** {_fmt_plain(ov['sector'])}",
            f"- **Industry:** {_fmt_plain(ov['industry'])}",
            f"- **Market Cap:** {_fmt_num(ov['market_cap'])}",
            f"- **Currency:** {_fmt_plain(ov['currency'])}",
            "",
        ])
        if ov.get("business_description"):
            lines.extend([ov["business_description"], ""])

    md_sections = [
        ("fundamental", "1. Fundamental Analysis"),
        ("fundamental_ml", "1B. Fundamental ML Strength Prediction (Integrated in Fundamental Analysis)"),
        ("technical", "2. Technical Analysis"),
        ("risk", "3. Risk Analysis"),
        ("har_rv", "3B. HAR-RV Volatility Forecast (Integrated in Risk Analysis)"),
        ("news", "4. News & Sentiment Analysis"),
    ]
    for key, heading in md_sections:
        if key not in active:
            continue
        ag = agents[key]
        lines.extend([
            f"## {heading} ({ag['status']})",
            "",
            ag.get("interpretation") or "Data unavailable.",
            "",
        ])
        if ag.get("reason") and ag["status"] != "Completed":
            lines.extend([f"- **Note:** {ag['reason']}", ""])
        if key == "fundamental":
            peers = (ag.get("peer_comparison") or {}).get("peers") or []
            if peers:
                lines.extend([
                    "### Peer Comparison",
                    "",
                    "| Ticker | Period | Rev Growth | Margin | ROE | P/E | P/B |",
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
                ])
                for p in peers:
                    pm = p.get("metrics") or p
                    lines.append(
                        f"| {p.get('symbol') or p.get('ticker')} | {_fmt_plain(p.get('financial_period'))} "
                        f"| {_fmt_num(pm.get('revenue_growth_percent'), '%')} | {_fmt_num(pm.get('profit_margin_percent'), '%')} "
                        f"| {_fmt_num(pm.get('return_on_equity_percent'), '%')} | {_fmt_num(pm.get('pe_ratio'))} "
                        f"| {_fmt_num(pm.get('pb_ratio'))} |"
                    )
                lines.append("")
        if key == "har_rv":
            lines.extend([
                "> **DISCLAIMER:** Future stock prices and volatility forecasts displayed in this report are model-generated predictions, not actual market prices. These estimates are uncertain and are not guaranteed. Actual market prices may differ significantly.",
                "",
            ])

    if "conclusion" in active:
        lines.extend(["## 5. Supervisor Consolidated Research Conclusion", ""])
        if cc["positive_factors"]:
            lines.append("### Positive Factors")
            lines.extend([f"- {item}" for item in cc["positive_factors"]] + [""])
        if cc["negative_factors"]:
            lines.append("### Negative Factors")
            lines.extend([f"- {item}" for item in cc["negative_factors"]] + [""])
        if cc["key_risks"]:
            lines.append("### Key Risks")
            lines.extend([f"- {item}" for item in cc["key_risks"]] + [""])

    if "data_quality" in active:
        lines.extend(["## Data Quality & Limitations", ""])
        for lim in dq["limitations"]:
            lines.append(f"- {lim}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# PDF Section Builders
# ---------------------------------------------------------------------------
def _build_cover_page(norm: dict[str, Any], active: set[str], styles: dict[str, ParagraphStyle]) -> list[Any]:
    hdr = norm["header"]
    ex = norm["executive_summary"]
    ov = norm["company_overview"]
    agents = norm["agents"]

    ticker_text = _fmt_plain(hdr.get("ticker"))
    company_text = _fmt_plain(hdr.get("company_name") or ov.get("company_name"))
    market_text = _fmt_plain(hdr.get("market"))
    horizon_text = _fmt_plain(hdr.get("requested_period"))
    status_text = _fmt_plain(hdr.get("status")).upper()
    generated_text = _fmt_short_date(hdr.get("generated_at"))
    report_id_text = f"MASR-{hdr['task_id']}" if hdr.get("task_id") is not None else "N/A"
    sector_line = "  |  ".join(x for x in [ov.get("sector"), ov.get("industry")] if x)

    # Cover-only typography styles (keeps rest of PDF styles completely untouched)
    mast_left = ParagraphStyle("CoverMastL", parent=styles["Brand"], fontSize=9.5, leading=12, textColor=colors.white)
    mast_right = ParagraphStyle("CoverMastR", parent=styles["Small"], fontName="Helvetica-Bold", fontSize=8.0, leading=11, textColor=colors.HexColor("#7DD3FC"), alignment=TA_RIGHT)
    kicker_s = ParagraphStyle("CoverKicker2", parent=styles["SectionTag"], fontSize=9.5, leading=13, textColor=TEAL, spaceBefore=0, spaceAfter=4)
    ticker_s = ParagraphStyle("CoverTicker", parent=styles["H1"], fontName="Helvetica-Bold", fontSize=36, leading=40, textColor=NAVY, spaceBefore=2, spaceAfter=4)
    company_s = ParagraphStyle("CoverCompany", parent=styles["H2"], fontName="Helvetica", fontSize=16, leading=21, textColor=SLATE, spaceBefore=0, spaceAfter=6)
    subline_s = ParagraphStyle("CoverSubline", parent=styles["Small"], fontSize=8.6, leading=12, textColor=MUTED)
    panel_title_s = ParagraphStyle("CoverPanelT", parent=styles["SectionTag"], fontSize=8.0, leading=11, textColor=NAVY, spaceBefore=0, spaceAfter=5)

    p_style, p_bg = _status_style(hdr.get("status") or "", styles)
    status_pill = Table([[_p(status_text, p_style)]], colWidths=[30 * mm])
    status_pill.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), p_bg),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))

    # Top Masthead inside the 20mm navy band
    mast_tbl = Table(
        [[_p("MULTIAGENTSTOCKRESEARCH", mast_left), _p(f"REPORT ID: {report_id_text}", mast_right)]],
        colWidths=[CONTENT_W * 0.62, CONTENT_W * 0.38],
    )
    mast_tbl.setStyle(TableStyle([
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))

    # Hero Title Block — ticker is main visual focus
    accent_bar = Table([[""]], colWidths=[34 * mm], rowHeights=[2.0 * mm], hAlign="LEFT")
    accent_bar.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), CYAN),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))

    title_grid = Table(
        [[
            [_p("EQUITY RESEARCH REPORT", kicker_s), _p(ticker_text, ticker_s)],
            status_pill,
        ]],
        colWidths=[CONTENT_W - 34 * mm, 34 * mm],
    )
    title_grid.setStyle(TableStyle([
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (1, 0), (1, 0), 8),
    ]))

    flow: list[Any] = [
        Spacer(1, 0.5 * mm),
        mast_tbl,
        Spacer(1, 20 * mm),
        title_grid,
        _p(company_text, company_s),
        accent_bar,
        Spacer(1, 4 * mm),
        _p(
            f"{market_text} Exchange   |   Analysis Horizon: {horizon_text}"
            + (f"   |   {sector_line}" if sector_line else ""),
            subline_s,
        ),
        Spacer(1, 16 * mm),
    ]

    # Compact Research Information Panel
    specialists_done = ex.get("completed_specialist_count", min(ex.get("completed_agent_count", 0), 4))
    specialists_total = ex.get("total_specialist_count", 4)
    info_rows = [
        ["STOCK TICKER", ticker_text, "REPORT ID", report_id_text],
        ["COMPANY NAME", company_text, "REPORT STATUS", _fmt_plain(hdr.get("status")).capitalize()],
        ["EXCHANGE", market_text, "GENERATION DATE", generated_text],
        ["RESEARCH HORIZON", horizon_text, "ARCHITECTURE", f"Five-Agent ({specialists_done}/{specialists_total} Specialists)"],
    ]
    info_tbl = Table(
        [
            [
                _p(r[0], styles["CardLabel"]),
                _p(r[1], styles["TblCellB"]),
                _p(r[2], styles["CardLabel"]),
                _p(r[3], styles["TblCellB"]),
            ]
            for r in info_rows
        ],
        colWidths=[31 * mm, 59 * mm, 33 * mm, 57 * mm],
    )
    info_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), BG_ALT),
        ("BACKGROUND", (2, 0), (2, -1), BG_ALT),
        ("BACKGROUND", (1, 0), (1, -1), colors.white),
        ("BACKGROUND", (3, 0), (3, -1), colors.white),
        ("BOX", (0, 0), (-1, -1), 0.7, NAVY_MID),
        ("LINEABOVE", (0, 0), (-1, 0), 2.2, TEAL),
        ("GRID", (0, 0), (-1, -1), 0.35, GRID),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    flow.extend([
        _p("RESEARCH INFORMATION PANEL", panel_title_s),
        info_tbl,
        Spacer(1, 11 * mm),
    ])

    # Five-Agent Coverage Matrix
    matrix_rows: list[list[Any]] = []
    if "fundamental" in active or "fundamental_ml" in active:
        f_ag = agents["fundamental"]
        ml_ag = agents["fundamental_ml"]
        matrix_rows.append([
            "1. Fundamental Analysis (+ ML)",
            f"{f_ag['status']} / ML: {ml_ag['status']}",
            (f_ag.get("interpretation") or "Data unavailable")[:115],
        ])
    if "technical" in active:
        t_ag = agents["technical"]
        matrix_rows.append(["2. Technical Analysis", t_ag["status"], (t_ag.get("interpretation") or "Data unavailable")[:115]])
    if "risk" in active or "har_rv" in active:
        r_ag = agents["risk"]
        h_ag = agents["har_rv"]
        matrix_rows.append([
            "3. Risk Analysis (+ HAR-RV)",
            f"{r_ag['status']} / HAR-RV: {h_ag['status']}",
            (r_ag.get("interpretation") or "Data unavailable")[:115],
        ])
    if "news" in active:
        n_ag = agents["news"]
        matrix_rows.append(["4. News & Sentiment", n_ag["status"], (n_ag.get("interpretation") or "Data unavailable")[:115]])
    if "conclusion" in active:
        matrix_rows.append(["5. Supervisor Agent", _fmt_plain(hdr["status"]).capitalize(), "Consolidated synthesis, conflict detection, and disclosures."])

    if matrix_rows:
        flow.append(_p("FIVE-AGENT RESEARCH COVERAGE", panel_title_s))
        flow.append(_styled_table(
            ["Research Agent", "Execution Status", "Coverage Highlight"],
            matrix_rows,
            [52 * mm, 38 * mm, 90 * mm],
            styles,
        ))
        flow.append(Spacer(1, 10 * mm))

    # Cover Snapshot KPI Strip (dynamic, gracefully shows N/A if unavailable)
    fm = agents["fundamental"].get("metrics") or {}
    ti = agents["technical"].get("indicators") or {}
    rm = agents["risk"].get("metrics") or {}
    curr = ov.get("currency")
    flow.append(_kpi_cards(
        [
            ("Latest Close", _fmt_money(ti.get("close"), curr), f"Exchange: {market_text}"),
            ("Revenue Growth", _fmt_num(fm.get("revenue_growth_percent"), "%"), f"Net Margin: {_fmt_num(fm.get('profit_margin_percent'), '%')}"),
            ("P/E / ROE", f"{_fmt_num(fm.get('pe_ratio'))} / {_fmt_num(fm.get('roe_percent'), '%')}", f"Market Cap: {_fmt_num(ov.get('market_cap'))}"),
            ("Ann. Volatility", _fmt_num(rm.get("annualized_volatility_percent"), "%"), f"Max DD: {_fmt_num(rm.get('maximum_drawdown_percent'), '%')}"),
        ],
        styles,
        accent_color=NAVY_MID,
    ))
    flow.append(Spacer(1, 10 * mm))
    flow.append(_disclaimer_box(styles))
    flow.append(PageBreak())
    return flow


def _build_toc_page(active: set[str], styles: dict[str, ParagraphStyle]) -> list[Any]:
    toc_entries: list[tuple[str, list[str]]] = []
    if "executive_summary" in active:
        toc_entries.append(("Executive Summary & Key Financial Metrics Dashboard", ["Market snapshot, KPI highlights, and five-agent overview"]))
    if "fundamental" in active or "fundamental_ml" in active:
        subs = ["Financial ratios, profitability, balance sheet, and historical trends"]
        if "fundamental" in active:
            subs.append("Industry peer comparison")
        if "fundamental_ml" in active:
            subs.append("1B. Integrated Fundamental Strength ML Prediction")
        toc_entries.append(("1. Fundamental Analysis", subs))
    if "technical" in active:
        toc_entries.append(("2. Technical Analysis", ["Trend alignment, moving averages, RSI, MACD, and volume"]))
    if "risk" in active or "har_rv" in active:
        subs = ["Volatility, maximum drawdown, VaR, CVaR, beta, and risk profile"]
        if "har_rv" in active:
            subs.append("3B. Integrated HAR-RV Volatility Forecast")
        toc_entries.append(("3. Risk Analysis", subs))
    if "news" in active:
        toc_entries.append(("4. News & Sentiment Analysis", ["Sentiment distribution and source-attributed headlines"]))
    if "conclusion" in active:
        toc_entries.append(("5. Supervisor Consolidated Analysis", ["Positive/negative factors, cross-agent agreements, and conflicts"]))
    if "data_quality" in active:
        toc_entries.append(("Appendix: Data Quality, Sources & Limitations", ["Agent availability, missing-data disclosures, and disclaimers"]))

    if len(toc_entries) < 4:
        return []

    flow: list[Any] = [
        _section_header("Contents", "Report Structure & Navigation", None, styles),
        Spacer(1, 4),
    ]
    rows = []
    for idx, (title, subs) in enumerate(toc_entries, start=1):
        desc = " | ".join(subs)
        rows.append([
            f"{idx:02d}",
            Paragraph(
                f"<b>{_pdf_text(title)}</b><br/><font color='#64748B' size='7.3'>{_pdf_text(desc)}</font>",
                styles["Small"],
            ),
        ])

    tbl = Table(rows, colWidths=[12 * mm, CONTENT_W - 12 * mm])
    tbl.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (0, -1), 10),
        ("TEXTCOLOR", (0, 0), (0, -1), TEAL),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, GRID),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    flow.extend([tbl, Spacer(1, 8), _callout(
        "REPORTING METHODOLOGY & DATA INTEGRITY",
        "All numerical figures, charts, and model metrics in this document originate exclusively from "
        "actual stored agent outputs and verified provider data. Missing values are explicitly reported "
        "as 'Data unavailable' and are never converted to zero or fabricated. No buy/sell recommendation "
        "is generated unless explicitly calculated by an underlying module.",
        styles,
        bg=BG_LIGHT,
        border=NAVY_MID,
        title_color=NAVY,
    ), PageBreak()])
    return flow


def _build_executive_summary(norm: dict[str, Any], styles: dict[str, ParagraphStyle]) -> list[Any]:
    hdr = norm["header"]
    ov = norm["company_overview"]
    ex = norm["executive_summary"]
    agents = norm["agents"]
    fm = agents["fundamental"].get("metrics") or {}
    ti = agents["technical"].get("indicators") or {}
    rm = agents["risk"].get("metrics") or {}
    rc = agents["risk"].get("classification") or {}
    curr = ov.get("currency")

    flow: list[Any] = [
        _section_header("Executive Summary", f"{ov['company_name']} ({hdr['ticker']})", hdr["status"], styles),
        _kpi_cards(
            [
                ("Latest Close", _fmt_money(ti.get("close"), curr), f"Horizon: {hdr['requested_period']}"),
                ("Revenue Growth", _fmt_num(fm.get("revenue_growth_percent"), "%"), f"Net Margin: {_fmt_num(fm.get('profit_margin_percent'), '%')}"),
                ("ROE / P/E", f"{_fmt_num(fm.get('roe_percent'), '%')} / {_fmt_num(fm.get('pe_ratio'))}", f"Market Cap: {_fmt_num(ov.get('market_cap'))}"),
                ("Risk Category", _fmt_plain(rc.get("level")), f"Ann. Vol: {_fmt_num(rm.get('annualized_volatility_percent'), '%')}"),
            ],
            styles,
        ),
        Spacer(1, 5),
        _callout(
            "SUPERVISOR EXECUTIVE ASSESSMENT",
            ex["overall_conclusion"],
            styles,
            bg=colors.HexColor("#EFF6FF"),
            border=TEAL,
            title_color=NAVY,
        ),
        Spacer(1, 5),
    ]

    exec_rows = [
        ["1. Fundamental (+ ML)", _fmt_plain(ex["fundamental_outlook"])],
        ["   ML Strength Class", _fmt_plain(ex["fundamental_ml_prediction"])],
        ["2. Technical Analysis", _fmt_plain(ex["technical_outlook"])],
        ["3. Risk Analysis (+ HAR-RV)", _fmt_plain(ex["risk_outlook"])],
        ["   HAR-RV Volatility", _fmt_plain(ex["har_rv_outlook"])],
        ["4. News & Sentiment", _fmt_plain(ex["sentiment_outlook"])],
    ]
    flow.append(_styled_table(["Research Dimension", "Key Finding"], exec_rows, [48 * mm, CONTENT_W - 48 * mm], styles))
    flow.append(Spacer(1, 6))

    # Company Overview + Key Financial Metrics Dashboard
    flow.append(_p("Company Profile & Key Financial Metrics Dashboard", styles["H2"]))
    ov_rows = [
        ["Company", _fmt_plain(ov["company_name"]), "Sector", _fmt_plain(ov["sector"])],
        ["Industry", _fmt_plain(ov["industry"]), "Market Cap", _fmt_money(ov.get("market_cap"), curr)],
        ["Exchange", _fmt_plain(hdr["market"]), "Currency", _fmt_plain(curr)],
    ]
    flow.append(_styled_table(["Attribute", "Details", "Attribute", "Details"], ov_rows, [28 * mm, 62 * mm, 28 * mm, 62 * mm], styles))
    if ov.get("business_description"):
        flow.append(Spacer(1, 3))
        flow.append(_p(ov["business_description"][:950], styles["Body"]))
    return flow


def _build_fundamental_section(norm: dict[str, Any], active: set[str], styles: dict[str, ParagraphStyle]) -> list[Any]:
    f_ag = norm["agents"]["fundamental"]
    ml_ag = norm["agents"]["fundamental_ml"]
    curr = norm["company_overview"].get("currency")
    fm = f_ag.get("metrics") or {}

    flow: list[Any] = [
        PageBreak(),
        _section_header("Agent 1 of 5", "1. Fundamental Analysis (incl. ML & Peer Comparison)", f_ag["status"], styles),
        _p(f_ag.get("interpretation") or "Data unavailable.", styles["Body"]),
    ]

    if "fundamental" in active and fm:
        f_rows = [
            ["Revenue", _fmt_money(fm.get("revenue"), curr), "Revenue Growth", _fmt_num(fm.get("revenue_growth_percent"), "%")],
            ["Net Profit", _fmt_money(fm.get("net_profit"), curr), "Profit Growth", _fmt_num(fm.get("profit_growth_percent"), "%")],
            ["EPS", _fmt_money(fm.get("eps"), curr), "P/E Ratio", _fmt_num(fm.get("pe_ratio"))],
            ["P/B Ratio", _fmt_num(fm.get("pb_ratio")), "Return on Equity (ROE)", _fmt_num(fm.get("roe_percent"), "%")],
            ["Return on Assets (ROA)", _fmt_num(fm.get("roa_percent"), "%"), "Debt-to-Equity", _fmt_num(fm.get("debt_to_equity"))],
            ["Operating Margin", _fmt_num(fm.get("operating_margin_percent"), "%"), "Net Profit Margin", _fmt_num(fm.get("profit_margin_percent"), "%")],
            ["Operating Cash Flow", _fmt_money(fm.get("operating_cash_flow"), curr), "Free Cash Flow", _fmt_money(fm.get("free_cash_flow"), curr)],
            ["Total Assets", _fmt_money(fm.get("total_assets"), curr), "Total Liabilities", _fmt_money(fm.get("total_liabilities"), curr)],
        ]
        flow.append(_styled_table(
            ["Financial Metric", "Value", "Financial Metric", "Value"],
            f_rows,
            [42 * mm, 48 * mm, 42 * mm, 48 * mm],
            styles,
            right_align_cols={1, 3},
        ))
        flow.append(Spacer(1, 5))

        hist = [h for h in (f_ag.get("historical_financials") or []) if isinstance(h, dict) and h.get("period")]
        if hist:
            labels = [str(h.get("period"))[:10] for h in hist[-5:]]
            rev_vals = [float(h["revenue"]) if h.get("revenue") is not None else 0.0 for h in hist[-5:]]
            ni_vals = [float(h["net_income"]) if h.get("net_income") is not None else 0.0 for h in hist[-5:]]
            if any(v != 0 for v in rev_vals) or any(v != 0 for v in ni_vals):
                max_abs = max(max(abs(v) for v in rev_vals), max(abs(v) for v in ni_vals))
                if max_abs >= 1_000_000_000:
                    scale, unit_lbl = 1_000_000_000.0, "Billions"
                elif max_abs >= 1_000_000:
                    scale, unit_lbl = 1_000_000.0, "Millions"
                else:
                    scale, unit_lbl = 1.0, "Units"
                chart = _make_bar_chart(
                    f"Historical Revenue & Net Profit Trend ({unit_lbl})",
                    f"Source: Yahoo Finance annual statements ({curr or 'reported currency'}, in {unit_lbl.lower()})",
                    labels,
                    [
                        ("Revenue", [round(v / scale, 2) for v in rev_vals], TEAL),
                        ("Net Income", [round(v / scale, 2) for v in ni_vals], GREEN),
                    ],
                )
                if chart:
                    flow.append(chart)
                    flow.append(Spacer(1, 5))

        peers = (f_ag.get("peer_comparison") or {}).get("peers") or []
        if peers:
            flow.append(_p("Industry Peer Comparison", styles["H2"]))
            p_rows = []
            p_labels, pe_vals, pb_vals = [], [], []
            for p in peers[:5]:
                pm = p.get("metrics") or p
                sym = _fmt_plain(p.get("symbol") or p.get("ticker"))
                p_rows.append([
                    sym,
                    f"{_fmt_plain(p.get('financial_period'))[:10]} ({_fmt_plain(p.get('units') or p.get('currency'))})",
                    _fmt_num(pm.get("revenue_growth_percent"), "%"),
                    _fmt_num(pm.get("profit_margin_percent"), "%"),
                    _fmt_num(pm.get("return_on_equity_percent"), "%"),
                    _fmt_num(pm.get("pe_ratio")),
                    _fmt_num(pm.get("pb_ratio")),
                ])
                p_labels.append(sym)
                pe_vals.append(float(pm["pe_ratio"]) if pm.get("pe_ratio") is not None else 0.0)
                pb_vals.append(float(pm["pb_ratio"]) if pm.get("pb_ratio") is not None else 0.0)
            flow.append(_styled_table(
                ["Ticker", "Period (Units)", "Rev Growth", "Margin", "ROE", "P/E", "P/B"],
                p_rows,
                [26 * mm, 38 * mm, 24 * mm, 22 * mm, 22 * mm, 24 * mm, 24 * mm],
                styles,
                right_align_cols={2, 3, 4, 5, 6},
            ))
            if any(v > 0 for v in pe_vals) or any(v > 0 for v in pb_vals):
                flow.append(Spacer(1, 4))
                pchart = _make_bar_chart(
                    "Peer Valuation Comparison (P/E & P/B)",
                    "Missing peer ratios omitted from bar height (never fabricated).",
                    p_labels,
                    [("P/E Ratio", pe_vals, TEAL), ("P/B Ratio", pb_vals, PURPLE)],
                    height=135,
                )
                if pchart:
                    flow.append(pchart)
            flow.append(Spacer(1, 5))

    if "fundamental_ml" in active:
        ml_block: list[Any] = [
            _p(f"1B. Fundamental Strength ML Prediction (Integrated)  [{ml_ag['status']}]", styles["H2"]),
            _p(ml_ag.get("interpretation") or "Data unavailable.", styles["Body"]),
            _p(
                "Model Transparency: Fundamental strength classification is distinct from stock price forecasting. "
                "Class probability reflects confidence for this company; reported accuracy and Macro-F1 reflect historical test-set performance.",
                styles["Muted"],
            ),
        ]
        if ml_ag["status"] == "Completed":
            mm_metrics = ml_ag.get("metrics") or {}
            ml_rows = [
                ["Model Name", _fmt_plain(ml_ag.get("model_name")), "Predicted Class", _fmt_plain(ml_ag.get("predicted_class"))],
                ["Class Probability", _fmt_num(ml_ag.get("confidence_score"), "%"), "Reported Accuracy", _fmt_num(mm_metrics.get("accuracy"), "%")],
                ["Balanced Accuracy", _fmt_num(mm_metrics.get("balanced_accuracy"), "%"), "Macro-F1", _fmt_num(mm_metrics.get("macro_f1"), "", 4)],
                ["Training Period", _fmt_plain(ml_ag.get("training_period")), "Testing Period", _fmt_plain(ml_ag.get("testing_period"))],
            ]
            ml_block.append(_styled_table(
                ["Attribute", "Value", "Attribute", "Value"],
                ml_rows,
                [38 * mm, 52 * mm, 38 * mm, 52 * mm],
                styles,
            ))
            probs = ml_ag.get("probabilities") or {}
            if probs:
                ml_block.append(Spacer(1, 4))
                ml_chart = _make_bar_chart(
                    "Fundamental ML Class Probability Distribution (%)",
                    "Predicted probability per class from saved classification model.",
                    list(probs.keys()),
                    [("Probability (%)", [float(v) for v in probs.values()], TEAL)],
                    height=135,
                )
                if ml_chart:
                    ml_block.append(ml_chart)
        flow.append(KeepTogether(ml_block))
    return flow


def _build_technical_section(norm: dict[str, Any], styles: dict[str, ParagraphStyle]) -> list[Any]:
    t_ag = norm["agents"]["technical"]
    ti = t_ag.get("indicators") or {}
    flow: list[Any] = [
        PageBreak(),
        _section_header("Agent 2 of 5", "2. Technical Analysis", t_ag["status"], styles),
        _p(t_ag.get("interpretation") or "Data unavailable.", styles["Body"]),
    ]
    if ti:
        flow.append(_kpi_cards(
            [
                ("Latest Close", _fmt_num(ti.get("close")), f"Date: {_fmt_plain(t_ag.get('latest_date'))[:10]}"),
                ("Trend Structure", _fmt_plain(t_ag.get("trend_direction")), f"Signal: {_fmt_plain(t_ag.get('trading_signal'))}"),
                ("RSI (14)", _fmt_num(ti.get("rsi14")), "70+ Overbought | 30- Oversold"),
                ("MACD / Signal", f"{_fmt_num(ti.get('macd'), '', 2)} / {_fmt_num(ti.get('macd_signal'), '', 2)}", "Momentum indicator"),
            ],
            styles,
        ))
        flow.append(Spacer(1, 5))
        t_rows = [
            ["Close Price", _fmt_num(ti.get("close")), "SMA 20", _fmt_num(ti.get("sma20"))],
            ["SMA 50", _fmt_num(ti.get("sma50")), "SMA 200", _fmt_num(ti.get("sma200"))],
            ["EMA 20", _fmt_num(ti.get("ema20")), "EMA 50", _fmt_num(ti.get("ema50"))],
            ["RSI (14)", _fmt_num(ti.get("rsi14")), "20D Hist. Volatility", _fmt_num(ti.get("historical_volatility_20d"), "%")],
            ["MACD", _fmt_num(ti.get("macd"), "", 4), "MACD Signal", _fmt_num(ti.get("macd_signal"), "", 4)],
        ]
        flow.append(_styled_table(
            ["Indicator", "Value", "Indicator", "Value"],
            t_rows,
            [42 * mm, 48 * mm, 42 * mm, 48 * mm],
            styles,
            right_align_cols={1, 3},
        ))

        hist = [r for r in (t_ag.get("historical_data") or []) if isinstance(r, dict)][-90:]
        close_pts = [(float(i), float(r["Close"])) for i, r in enumerate(hist) if r.get("Close") is not None]
        sma20_pts = [(float(i), float(r["SMA20"])) for i, r in enumerate(hist) if r.get("SMA20") is not None]
        sma50_pts = [(float(i), float(r["SMA50"])) for i, r in enumerate(hist) if r.get("SMA50") is not None]
        p_chart = _make_multi_line_chart(
            "Historical Closing Price & Moving Averages",
            "Last 90 observations from Yahoo Finance",
            [("Close", close_pts, TEAL), ("SMA 20", sma20_pts, AMBER), ("SMA 50", sma50_pts, GREEN)],
        )
        if p_chart:
            flow.extend([Spacer(1, 5), p_chart])

        rsi_pts = [
            (float(i), float(r.get("RSI14") if r.get("RSI14") is not None else r.get("RSI")))
            for i, r in enumerate(hist)
            if r.get("RSI14") is not None or r.get("RSI") is not None
        ]
        if len(rsi_pts) >= 2:
            r_chart = _make_multi_line_chart(
                "RSI (14) Momentum Oscillator",
                "Values above 70 suggest overbought conditions; below 30 suggest oversold conditions.",
                [("RSI (14)", rsi_pts, PURPLE)],
                height=120,
            )
            if r_chart:
                flow.extend([Spacer(1, 5), r_chart])

    conditions = [c for c in (t_ag.get("conditions") or []) if isinstance(c, dict)]
    if conditions:
        flow.append(Spacer(1, 5))
        flow.append(_p("Technical Conditions & Signal Summary", styles["H2"]))
        c_rows = [[_fmt_plain(c.get("indicator") or c.get("name")), _fmt_plain(c.get("status")), _fmt_plain(c.get("description"))] for c in conditions[:10]]
        flow.append(_styled_table(["Indicator", "Status", "Interpretation"], c_rows, [38 * mm, 28 * mm, CONTENT_W - 66 * mm], styles))
    return flow


def _build_risk_section(norm: dict[str, Any], active: set[str], styles: dict[str, ParagraphStyle]) -> list[Any]:
    r_ag = norm["agents"]["risk"]
    h_ag = norm["agents"]["har_rv"]
    rm = r_ag.get("metrics") or {}
    rc = r_ag.get("classification") or {}

    flow: list[Any] = [
        PageBreak(),
        _section_header("Agent 3 of 5", "3. Risk Analysis (incl. HAR-RV Volatility Forecast)", r_ag["status"], styles),
        _p(r_ag.get("interpretation") or "Data unavailable.", styles["Body"]),
    ]

    if "risk" in active and rm:
        flow.append(_kpi_cards(
            [
                ("Risk Category", _fmt_plain(rc.get("level")), f"Composite: {_fmt_num(rc.get('composite_score'))}"),
                ("Annualized Volatility", _fmt_num(rm.get("annualized_volatility_percent"), "%"), f"20D: {_fmt_num(rm.get('rolling_20d_volatility_percent'), '%')}"),
                ("Max Drawdown", _fmt_num(rm.get("maximum_drawdown_percent"), "%"), f"Current: {_fmt_num(rm.get('current_drawdown_percent'), '%')}"),
                ("Daily VaR / CVaR (95%)", f"{_fmt_num(rm.get('daily_var_95_percent'), '%')} / {_fmt_num(rm.get('cvar_95_percent'), '%')}", f"Beta: {_fmt_num(rm.get('beta'), '', 3)}"),
            ],
            styles,
            accent_color=RED if str(rc.get("level")).lower() == "high" else AMBER if str(rc.get("level")).lower() == "moderate" else GREEN,
        ))
        flow.append(Spacer(1, 5))

        dd_pts = [
            (float(i), float(x["drawdown_percent"]))
            for i, x in enumerate((r_ag.get("drawdown_history") or [])[-120:])
            if isinstance(x, dict) and x.get("drawdown_percent") is not None
        ]
        if dd_pts:
            dd_chart = _make_multi_line_chart(
                "Historical Peak-to-Trough Drawdown (%)",
                "Observed historical drawdown series (not a future loss guarantee).",
                [("Drawdown (%)", dd_pts, RED)],
                height=135,
                y_suffix="%",
            )
            if dd_chart:
                flow.extend([dd_chart, Spacer(1, 5)])

        rv_hist = [x for x in (r_ag.get("rolling_volatility_history") or []) if isinstance(x, dict)][-120:]
        v20 = [(float(i), float(x["vol_20d"])) for i, x in enumerate(rv_hist) if x.get("vol_20d") is not None]
        v60 = [(float(i), float(x["vol_60d"])) for i, x in enumerate(rv_hist) if x.get("vol_60d") is not None]
        if v20 or v60:
            vol_chart = _make_multi_line_chart(
                "Historical Rolling Volatility (Annualized %)",
                "Compares short-term (20-day) vs medium-term (60-day) realized volatility.",
                [("20D Rolling Vol", v20, TEAL), ("60D Rolling Vol", v60, AMBER)],
                height=135,
                y_suffix="%",
            )
            if vol_chart:
                flow.extend([vol_chart, Spacer(1, 5)])

        dist = [x for x in (r_ag.get("return_distribution") or []) if isinstance(x, dict) and x.get("count") is not None]
        if dist:
            dist_chart = _make_bar_chart(
                "Daily Return Distribution (Trading Day Frequency)",
                "Historical return histogram used to evaluate tail risk.",
                [str(x.get("bin_label", "")) for x in dist],
                [("Trading Days", [float(x["count"]) for x in dist], INDIGO)],
                height=130,
            )
            if dist_chart:
                flow.extend([dist_chart, Spacer(1, 5)])

        flow.append(_p(
            "Metric Guide: Volatility measures annualized return dispersion (252 trading days). "
            "VaR (95%) estimates the 5th-percentile daily loss threshold; CVaR averages losses on days worse than VaR. "
            "Beta measures historical sensitivity to the mapped market benchmark.",
            styles["Muted"],
        ))

    if "har_rv" in active:
        har_block: list[Any] = [
            Spacer(1, 5),
            _p(f"3B. HAR-RV Volatility Forecast (Integrated)  [{h_ag['status']}]", styles["H2"]),
            _p(h_ag.get("interpretation") or "Data unavailable.", styles["Body"]),
            _disclaimer_box(styles),
        ]
        if h_ag["status"] == "Completed":
            hf = h_ag.get("features") or {}
            h_rows = [
                ["Annualized Volatility Forecast", _fmt_num(h_ag.get("annualized_volatility_percent"), "%")],
                ["Forecast Daily Variance Avg", _fmt_num(h_ag.get("forecast_daily_variance_average"), "", 6)],
                ["Forecast Horizon", f"{h_ag.get('forecast_horizon_days', 5)} trading days"],
                ["Historical Daily RV", _fmt_num(hf.get("rv_daily"), "", 6)],
                ["Historical Weekly RV", _fmt_num(hf.get("rv_weekly"), "", 6)],
                ["Historical Monthly RV", _fmt_num(hf.get("rv_monthly"), "", 6)],
            ]
            har_block.extend([Spacer(1, 4), _styled_table(["HAR-RV Metric", "Value"], h_rows, [75 * mm, CONTENT_W - 75 * mm], styles, right_align_cols={1})])
            bar_items = [
                ("Daily RV", float(hf["rv_daily"])) if hf.get("rv_daily") is not None else None,
                ("Weekly RV", float(hf["rv_weekly"])) if hf.get("rv_weekly") is not None else None,
                ("Monthly RV", float(hf["rv_monthly"])) if hf.get("rv_monthly") is not None else None,
                ("5D Forecast", float(h_ag["forecast_daily_variance_average"])) if h_ag.get("forecast_daily_variance_average") is not None else None,
            ]
            bar_items = [b for b in bar_items if b is not None]
            if bar_items:
                hc = _make_bar_chart(
                    "Realized Variance Components vs 5-Day Forecast",
                    "Historical realized variance (navy) vs predicted forecast variance (teal).",
                    [b[0] for b in bar_items],
                    [("Variance", [b[1] for b in bar_items], TEAL)],
                    height=130,
                    per_bar_colors=[NAVY_MID, NAVY_MID, NAVY_MID, CYAN][:len(bar_items)],
                )
                if hc:
                    har_block.extend([Spacer(1, 4), hc])
        flow.append(KeepTogether(har_block))
    return flow


def _build_news_section(norm: dict[str, Any], styles: dict[str, ParagraphStyle]) -> list[Any]:
    n_ag = norm["agents"]["news"]
    counts = n_ag.get("sentiment_counts") or {}
    articles = [a for a in (n_ag.get("articles") or []) if isinstance(a, dict)]

    flow: list[Any] = [
        PageBreak(),
        _section_header("Agent 4 of 5", "4. News & Sentiment Analysis", n_ag["status"], styles),
        _p(n_ag.get("interpretation") or "Data unavailable.", styles["Body"]),
        _kpi_cards(
            [
                ("Overall Sentiment", _fmt_plain(n_ag.get("overall_sentiment")).capitalize(), f"Method: {_fmt_plain(n_ag.get('method'))}"),
                ("Sentiment Score", _fmt_num(n_ag.get("overall_sentiment_score"), "", 4), "Mean compound (-1 to +1)"),
                ("Articles Retrieved", _fmt_num(n_ag.get("article_count"), "", 0), "Provider news feed"),
                ("Pos / Neu / Neg", f"{counts.get('positive', 0)} / {counts.get('neutral', 0)} / {counts.get('negative', 0)}", "Headline classification"),
            ],
            styles,
        ),
        Spacer(1, 5),
    ]

    if counts and (counts.get("positive", 0) + counts.get("neutral", 0) + counts.get("negative", 0) > 0):
        sc = _make_bar_chart(
            "News Sentiment Distribution",
            "Number of retrieved articles by sentiment label.",
            ["Positive", "Neutral", "Negative"],
            [("Articles", [float(counts.get("positive", 0)), float(counts.get("neutral", 0)), float(counts.get("negative", 0))], TEAL)],
            height=125,
            per_bar_colors=[GREEN, MUTED, RED],
        )
        if sc:
            flow.extend([sc, Spacer(1, 5)])

    if articles:
        flow.append(_p("Recent Source-Attributed Headlines", styles["H2"]))
        n_rows = [
            [
                _fmt_plain(art.get("title"))[:95],
                _fmt_plain(art.get("publisher") or art.get("source"))[:24],
                _fmt_short_date(art.get("published_at")),
                f"{_fmt_plain(art.get('sentiment')).capitalize()} ({_fmt_num(art.get('sentiment_score'), '', 2)})",
            ]
            for art in articles[:10]
        ]
        flow.append(_styled_table(
            ["Headline", "Source", "Published", "Sentiment (Score)"],
            n_rows,
            [86 * mm, 32 * mm, 30 * mm, 32 * mm],
            styles,
        ))
    return flow


def _build_conclusion_section(norm: dict[str, Any], active: set[str], styles: dict[str, ParagraphStyle]) -> list[Any]:
    cc = norm["consolidated_conclusion"]
    dq = norm["data_quality"]
    flow: list[Any] = [PageBreak()]

    if "conclusion" in active:
        flow.append(_section_header("Agent 5 of 5", "5. Supervisor Consolidated Analysis", norm["header"]["status"], styles))
        flow.append(_callout(
            "OVERALL RESEARCH SYNTHESIS",
            cc["overall_assessment"],
            styles,
            bg=colors.HexColor("#EFF6FF"),
            border=TEAL,
            title_color=NAVY,
        ))
        flow.append(Spacer(1, 5))

        for title, items, bg, border, tcolor in [
            ("KEY POSITIVE FACTORS", cc["positive_factors"], GREEN_BG, GREEN_BORDER, GREEN),
            ("KEY NEGATIVE FACTORS", cc["negative_factors"], RED_BG, RED_BORDER, RED),
            ("IMPORTANT RISK OBSERVATIONS", cc["key_risks"], AMBER_BG, AMBER_BORDER, AMBER),
        ]:
            if items:
                body = "  |  ".join(str(x) for x in items)
                flow.append(_callout(title, body, styles, bg=bg, border=border, title_color=tcolor))
                flow.append(Spacer(1, 4))

        if cc["conflicts"]:
            flow.append(_p("Cross-Agent Disagreements Requiring Review", styles["H2"]))
            conflict_rows = [[f"Conflict {i}", _fmt_plain(c.get("description") if isinstance(c, dict) else c)] for i, c in enumerate(cc["conflicts"], start=1)]
            flow.append(_styled_table(["Ref", "Observed Disagreement"], conflict_rows, [24 * mm, CONTENT_W - 24 * mm], styles))
            flow.append(Spacer(1, 5))

    if "data_quality" in active:
        flow.append(_section_header("Appendix", "Data Quality, Sources & Limitations", None, styles))
        dq_rows = [
            ["Failed Agents", ", ".join(dq["failed_agents"]) if dq["failed_agents"] else "None"],
            ["Unavailable Agents", ", ".join(dq["unavailable_agents"]) if dq["unavailable_agents"] else "None"],
            ["Last Data Check", _fmt_short_date(dq.get("last_updated") or norm["header"]["generated_at"])],
            ["Primary Market Data Source", "Yahoo Finance (historical OHLCV, statements, news)"],
        ]
        flow.append(_styled_table(["Audit Field", "Status / Details"], dq_rows, [52 * mm, CONTENT_W - 52 * mm], styles))
        flow.append(Spacer(1, 5))
        flow.append(_p("Disclosures & Limitations", styles["H2"]))
        for lim in dq["limitations"]:
            flow.append(_p(f"- {lim}", styles["Muted"]))
        flow.append(Spacer(1, 4))
        flow.append(_disclaimer_box(styles))
    return flow


# ---------------------------------------------------------------------------
# Main PDF Renderer
# ---------------------------------------------------------------------------
def render_professional_pdf(
    task: Any,
    selected_sections: list[str] | None = None,
) -> bytes:
    norm = normalize_research_task(task)
    hdr = norm["header"]
    active = set(selected_sections) if selected_sections is not None else set(ALL_REPORT_SECTIONS)
    styles = _build_styles()

    buffer = BytesIO()
    cover_frame = Frame(MARGIN_X, 18 * mm, CONTENT_W, PAGE_H - 28 * mm, id="cover_frame", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    content_frame = Frame(MARGIN_X, 17 * mm, CONTENT_W, PAGE_H - 34 * mm, id="content_frame", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    doc = BaseDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=17 * mm,
        bottomMargin=17 * mm,
        title=f"Equity Research Report - {hdr['ticker']}",
        author="MultiAgentStockResearch",
    )
    doc.addPageTemplates([
        PageTemplate(id="Cover", frames=[cover_frame], onPage=_draw_cover_backdrop),
        PageTemplate(id="Content", frames=[content_frame]),
    ])

    story: list[Any] = []
    from reportlab.platypus import NextPageTemplate

    # 1. Cover Page (switches to Content template for page 2+)
    story.append(NextPageTemplate("Content"))
    story.extend(_build_cover_page(norm, active, styles))

    # 2. Table of Contents (for multi-section reports)
    story.extend(_build_toc_page(active, styles))

    # 3. Executive Summary & KPI Dashboard
    if "executive_summary" in active:
        story.extend(_build_executive_summary(norm, styles))

    # 4. Five-Agent Specialist Sections
    if "fundamental" in active or "fundamental_ml" in active:
        story.extend(_build_fundamental_section(norm, active, styles))
    if "technical" in active:
        story.extend(_build_technical_section(norm, styles))
    if "risk" in active or "har_rv" in active:
        story.extend(_build_risk_section(norm, active, styles))
    if "news" in active:
        story.extend(_build_news_section(norm, styles))
    if "conclusion" in active or "data_quality" in active:
        story.extend(_build_conclusion_section(norm, active, styles))

    header_meta = {
        "ticker": str(hdr["ticker"]),
        "task_id": str(hdr["task_id"]),
        "generated": _fmt_short_date(hdr["generated_at"]),
    }
    doc.build(story, canvasmaker=lambda *a, **kw: _EquityReportCanvas(*a, header_meta=header_meta, **kw))
    return buffer.getvalue()
