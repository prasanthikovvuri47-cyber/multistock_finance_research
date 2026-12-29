"""Institutional Equity Research PDF and Markdown generation service.

Produces formatted equity research documents from normalized research task
data with zero raw JSON dumps.
"""

from __future__ import annotations

from io import BytesIO
from typing import Any
from xml.sax.saxutils import escape

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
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


NAVY = colors.HexColor("#0F172A")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
CYAN = colors.HexColor("#0284C7")
BORDER = colors.HexColor("#CBD5E1")
BG_LIGHT = colors.HexColor("#F8FAFC")
BG_HEADER = colors.HexColor("#1E293B")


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


def _fmt_plain(val: Any) -> str:
    if val is None or val == "":
        return "Data unavailable"
    return str(val)


def _styled_table(rows: list[list[str]], col_widths: list[float]) -> Table:
    table = Table(rows, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), BG_HEADER),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
            ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ])
    )
    return table


def _make_line_chart(title: str, values: list[float], stroke_color=CYAN) -> Drawing | None:
    if len(values) < 2:
        return None
    drawing = Drawing(460, 150)
    drawing.add(String(10, 136, title, fontName="Helvetica-Bold", fontSize=9, fillColor=NAVY))
    plot = LinePlot()
    plot.x = 40
    plot.y = 20
    plot.width = 400
    plot.height = 105
    plot.data = [[(idx, val) for idx, val in enumerate(values)]]
    plot.lines[0].strokeColor = stroke_color
    plot.lines[0].strokeWidth = 1.6
    plot.xValueAxis.visible = False
    plot.yValueAxis.labels.fontSize = 7
    plot.yValueAxis.labels.fillColor = MUTED
    drawing.add(plot)
    return drawing


def _make_bar_chart(title: str, labels: list[str], values: list[float], bar_color=CYAN) -> Drawing | None:
    if not values or len(labels) != len(values):
        return None
    drawing = Drawing(460, 150)
    drawing.add(String(10, 136, title, fontName="Helvetica-Bold", fontSize=9, fillColor=NAVY))
    chart = VerticalBarChart()
    chart.x = 40
    chart.y = 26
    chart.width = 400
    chart.height = 100
    chart.data = [values]
    chart.categoryAxis.categoryNames = [str(lbl)[:14] for lbl in labels]
    chart.categoryAxis.labels.fontSize = 7
    chart.categoryAxis.labels.fillColor = SLATE
    chart.valueAxis.labels.fontSize = 7
    chart.valueAxis.labels.fillColor = MUTED
    chart.bars[0].fillColor = bar_color
    drawing.add(chart)
    return drawing


def _p(text: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(str(text)), style)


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


def render_professional_pdf(
    task: Any,
    selected_sections: list[str] | None = None,
) -> bytes:
    norm = normalize_research_task(task)
    hdr = norm["header"]
    ov = norm["company_overview"]
    ex = norm["executive_summary"]
    agents = norm["agents"]
    cc = norm["consolidated_conclusion"]
    dq = norm["data_quality"]

    active = set(selected_sections) if selected_sections is not None else set(ALL_REPORT_SECTIONS)

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
        title=f"Equity Research Report - {hdr['ticker']}",
    )

    base = getSampleStyleSheet()
    styles = {
        "CoverTitle": ParagraphStyle("CoverTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=22, leading=28, textColor=NAVY, alignment=TA_LEFT, spaceAfter=6),
        "CoverSub": ParagraphStyle("CoverSub", parent=base["Normal"], fontName="Helvetica", fontSize=11, leading=16, textColor=CYAN, spaceAfter=14),
        "H1": ParagraphStyle("H1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=NAVY, spaceBefore=10, spaceAfter=6),
        "H2": ParagraphStyle("H2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11, leading=15, textColor=SLATE, spaceBefore=8, spaceAfter=4),
        "Body": ParagraphStyle("Body", parent=base["Normal"], fontName="Helvetica", fontSize=9.5, leading=14, textColor=SLATE, spaceAfter=6),
        "Muted": ParagraphStyle("Muted", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=8.5, leading=12, textColor=MUTED, spaceAfter=6),
    }

    def draw_chrome(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(16 * mm, A4[1] - 12 * mm, f"Multi-Agent Equity Research · {hdr['company_name']} ({hdr['ticker']})")
        canvas.drawRightString(A4[0] - 16 * mm, A4[1] - 12 * mm, f"Task #{hdr['task_id']} · {hdr['market']}")
        canvas.setStrokeColor(BORDER)
        canvas.line(16 * mm, A4[1] - 14 * mm, A4[0] - 16 * mm, A4[1] - 14 * mm)
        canvas.line(16 * mm, 13 * mm, A4[0] - 16 * mm, 13 * mm)
        canvas.drawString(16 * mm, 8 * mm, "Institutional Research Output — Provider & Model-Derived Data Only")
        canvas.drawRightString(A4[0] - 16 * mm, 8 * mm, f"Page {doc_obj.page}")
        canvas.restoreState()

    story: list[Any] = []

    # A. COVER PAGE
    story.append(Spacer(1, 18))
    story.append(_p("INSTITUTIONAL EQUITY RESEARCH REPORT", styles["CoverSub"]))
    story.append(_p(f"{hdr['company_name']} ({hdr['ticker']})", styles["CoverTitle"]))
    story.append(_p(f"Exchange / Market: {hdr['market']}  |  Horizon: {hdr['requested_period']}  |  Status: {hdr['status']}", styles["Body"]))
    story.append(Spacer(1, 10))

    meta_rows = [
        ["Report Field", "Value"],
        ["Research Task ID", f"#{hdr['task_id']}"],
        ["Stock Ticker", _fmt_plain(hdr["ticker"])],
        ["Company Name", _fmt_plain(hdr["company_name"])],
        ["Exchange / Market", _fmt_plain(hdr["market"])],
        ["Report Generated", _fmt_plain(hdr["generated_at"])],
        ["Workflow Engine", _fmt_plain(hdr["workflow"])],
        ["Completed Agents", f"{ex['completed_agent_count']} of {ex['total_agent_count']}"],
    ]
    story.append(_styled_table(meta_rows, [55 * mm, 120 * mm]))
    story.append(Spacer(1, 14))

    # Agent Status Matrix on Cover (only selected agents, or all 6 for full)
    selected_agent_keys = [
        k for k in ("fundamental", "fundamental_ml", "technical", "news", "risk", "har_rv")
        if k in active
    ]
    if selected_agent_keys:
        story.append(_p("Selected Agent Coverage Matrix", styles["H1"]))
        status_rows = [["Research Agent", "Execution Status", "Key Highlight"]]
        for key in selected_agent_keys:
            ag = agents[key]
            status_rows.append([
                ag["title"],
                ag["status"],
                (ag.get("interpretation") or "Data unavailable")[:110],
            ])
        story.append(_styled_table(status_rows, [48 * mm, 30 * mm, 97 * mm]))
    story.append(PageBreak())

    # B. EXECUTIVE SUMMARY & C. COMPANY OVERVIEW
    if "executive_summary" in active:
        story.append(_p("Executive Summary", styles["H1"]))
        story.append(_p(ex["overall_conclusion"], styles["Body"]))
        exec_rows = [
            ["Dimension", "Summary"],
            ["Fundamental Outlook", _fmt_plain(ex["fundamental_outlook"])],
            ["Fundamental ML Prediction", _fmt_plain(ex["fundamental_ml_prediction"])],
            ["Technical Outlook", _fmt_plain(ex["technical_outlook"])],
            ["News & Sentiment Outlook", _fmt_plain(ex["sentiment_outlook"])],
            ["Risk Outlook", _fmt_plain(ex["risk_outlook"])],
            ["HAR-RV Volatility Outlook", _fmt_plain(ex["har_rv_outlook"])],
        ]
        story.append(_styled_table(exec_rows, [50 * mm, 125 * mm]))
        story.append(Spacer(1, 10))

    if selected_sections is None or "executive_summary" in active or "fundamental" in active:
        story.append(_p("Company Overview", styles["H1"]))
        ov_rows = [
            ["Attribute", "Details"],
            ["Company Name", _fmt_plain(ov["company_name"])],
            ["Sector", _fmt_plain(ov["sector"])],
            ["Industry", _fmt_plain(ov["industry"])],
            ["Market Capitalization", _fmt_num(ov["market_cap"])],
            ["Reporting Currency", _fmt_plain(ov["currency"])],
        ]
        story.append(_styled_table(ov_rows, [50 * mm, 125 * mm]))
        if ov.get("business_description"):
            story.append(Spacer(1, 6))
            story.append(_p(ov["business_description"][:1400], styles["Body"]))

    # D. FUNDAMENTAL ANALYSIS
    if "fundamental" in active:
        story.append(PageBreak())
        f_ag = agents["fundamental"]
        story.append(_p(f"1. {f_ag['title']}  [{f_ag['status']}]", styles["H1"]))
        story.append(_p(f_ag.get("interpretation") or "Data unavailable.", styles["Body"]))
        fm = f_ag.get("metrics") or {}
        if fm:
            f_rows = [
                ["Metric", "Value", "Metric", "Value"],
                ["Revenue", _fmt_num(fm.get("revenue")), "Revenue Growth", _fmt_num(fm.get("revenue_growth_percent"), "%")],
                ["Net Profit", _fmt_num(fm.get("net_profit")), "Profit Growth", _fmt_num(fm.get("profit_growth_percent"), "%")],
                ["EPS", _fmt_num(fm.get("eps")), "P/E Ratio", _fmt_num(fm.get("pe_ratio"))],
                ["P/B Ratio", _fmt_num(fm.get("pb_ratio")), "ROE", _fmt_num(fm.get("roe_percent"), "%")],
                ["ROA", _fmt_num(fm.get("roa_percent"), "%"), "Debt-to-Equity", _fmt_num(fm.get("debt_to_equity"))],
                ["Operating Margin", _fmt_num(fm.get("operating_margin_percent"), "%"), "Profit Margin", _fmt_num(fm.get("profit_margin_percent"), "%")],
                ["Operating Cash Flow", _fmt_num(fm.get("operating_cash_flow")), "Free Cash Flow", _fmt_num(fm.get("free_cash_flow"))],
            ]
            story.append(_styled_table(f_rows, [40 * mm, 47 * mm, 40 * mm, 48 * mm]))

        peers = (f_ag.get("peer_comparison") or {}).get("peers") or []
        if peers:
            story.append(Spacer(1, 8))
            story.append(_p("Peer Comparison (Yahoo Finance)", styles["H2"]))
            p_rows = [["Ticker", "Period / Units", "Rev Growth", "Margin", "ROE", "P/E", "P/B"]]
            for p in peers[:5]:
                pm = p.get("metrics") or p
                p_rows.append([
                    _fmt_plain(p.get("symbol") or p.get("ticker")),
                    f"{_fmt_plain(p.get('financial_period'))[:10]} ({_fmt_plain(p.get('units') or p.get('currency'))})",
                    _fmt_num(pm.get("revenue_growth_percent"), "%"),
                    _fmt_num(pm.get("profit_margin_percent"), "%"),
                    _fmt_num(pm.get("return_on_equity_percent"), "%"),
                    _fmt_num(pm.get("pe_ratio")),
                    _fmt_num(pm.get("pb_ratio")),
                ])
            story.append(_styled_table(p_rows, [24 * mm, 35 * mm, 24 * mm, 22 * mm, 22 * mm, 24 * mm, 24 * mm]))

    # E. FUNDAMENTAL ML
    if "fundamental_ml" in active:
        story.append(Spacer(1, 10))
        ml_ag = agents["fundamental_ml"]
        story.append(_p(f"1B. {ml_ag['title']} (Integrated in Fundamental Analysis)  [{ml_ag['status']}]", styles["H2"]))
        story.append(_p(ml_ag.get("interpretation") or "Data unavailable.", styles["Body"]))
        story.append(_p(
            "Note: Class probability reflects model confidence for this company; reported accuracy and Macro-F1 reflect historical test-set performance.",
            styles["Muted"],
        ))
        if ml_ag["status"] == "Completed":
            mm_metrics = ml_ag.get("metrics") or {}
            ml_rows = [
                ["Model Attribute", "Value"],
                ["Model Name", _fmt_plain(ml_ag.get("model_name"))],
                ["Training Period", _fmt_plain(ml_ag.get("training_period"))],
                ["Testing Period", _fmt_plain(ml_ag.get("testing_period"))],
                ["Predicted Class", _fmt_plain(ml_ag.get("predicted_class"))],
                ["Class Probability", _fmt_num(ml_ag.get("confidence_score"), "%")],
                ["Reported Accuracy", _fmt_num(mm_metrics.get("accuracy"), "%")],
                ["Macro-F1", _fmt_num(mm_metrics.get("macro_f1"))],
            ]
            story.append(_styled_table(ml_rows, [55 * mm, 120 * mm]))
            probs = ml_ag.get("probabilities") or {}
            if probs:
                chart = _make_bar_chart("Fundamental ML Class Probabilities (%)", list(probs.keys()), [float(v) for v in probs.values()])
                if chart:
                    story.append(Spacer(1, 8))
                    story.append(chart)

    # F. TECHNICAL ANALYSIS
    if "technical" in active:
        story.append(PageBreak())
        t_ag = agents["technical"]
        story.append(_p(f"2. {t_ag['title']}  [{t_ag['status']}]", styles["H1"]))
        story.append(_p(t_ag.get("interpretation") or "Data unavailable.", styles["Body"]))
        ti = t_ag.get("indicators") or {}
        if ti:
            t_rows = [
                ["Indicator", "Value", "Indicator", "Value"],
                ["Close Price", _fmt_num(ti.get("close")), "Trend Direction", _fmt_plain(t_ag.get("trend_direction"))],
                ["SMA 20", _fmt_num(ti.get("sma20")), "SMA 50", _fmt_num(ti.get("sma50"))],
                ["SMA 200", _fmt_num(ti.get("sma200")), "EMA 20", _fmt_num(ti.get("ema20"))],
                ["RSI (14)", _fmt_num(ti.get("rsi14")), "Trading Signal", _fmt_plain(t_ag.get("trading_signal"))],
                ["MACD", _fmt_num(ti.get("macd"), "", 4), "MACD Signal", _fmt_num(ti.get("macd_signal"), "", 4)],
            ]
            story.append(_styled_table(t_rows, [40 * mm, 47 * mm, 40 * mm, 48 * mm]))
            closes = [float(r["Close"]) for r in (t_ag.get("historical_data") or []) if isinstance(r, dict) and r.get("Close") is not None]
            chart = _make_line_chart("Recent Closing Price History", closes[-90:])
            if chart:
                story.append(Spacer(1, 8))
                story.append(chart)

    # H. RISK & I. HAR-RV (Integrated under 3. Risk Analysis)
    if "risk" in active:
        story.append(PageBreak())
        r_ag = agents["risk"]
        story.append(_p(f"3. {r_ag['title']}  [{r_ag['status']}]", styles["H1"]))
        story.append(_p(r_ag.get("interpretation") or "Data unavailable.", styles["Body"]))
        rm = r_ag.get("metrics") or {}
        rc = r_ag.get("classification") or {}
        if rm:
            r_rows = [
                ["Risk Metric", "Value", "Risk Metric", "Value"],
                ["Annualized Volatility", _fmt_num(rm.get("annualized_volatility_percent"), "%"), "Max Drawdown", _fmt_num(rm.get("maximum_drawdown_percent"), "%")],
                ["Daily VaR (95%)", _fmt_num(rm.get("daily_var_95_percent"), "%"), "CVaR (95%)", _fmt_num(rm.get("cvar_95_percent"), "%")],
                ["Beta", _fmt_num(rm.get("beta")), "Risk Category", _fmt_plain(rc.get("level"))],
            ]
            story.append(_styled_table(r_rows, [42 * mm, 45 * mm, 42 * mm, 46 * mm]))
            dd_vals = [float(x["drawdown_percent"]) for x in (r_ag.get("drawdown_history") or []) if isinstance(x, dict) and x.get("drawdown_percent") is not None]
            chart = _make_line_chart("Historical Drawdown (%)", dd_vals[-120:], colors.HexColor("#EF4444"))
            if chart:
                story.append(Spacer(1, 8))
                story.append(chart)

    if "har_rv" in active:
        story.append(Spacer(1, 10))
        h_ag = agents["har_rv"]
        story.append(_p(f"3B. {h_ag['title']} (Integrated Volatility Forecast)  [{h_ag['status']}]", styles["H2"]))
        story.append(_p(h_ag.get("interpretation") or "Data unavailable.", styles["Body"]))
        story.append(_p(
            "DISCLAIMER: Future stock prices and volatility forecasts displayed in this report are model-generated "
            "predictions, not actual market prices. These estimates are uncertain and are not guaranteed. "
            "Actual market prices may differ significantly.",
            styles["Muted"],
        ))
        if h_ag["status"] == "Completed":
            hf = h_ag.get("features") or {}
            h_rows = [
                ["HAR-RV Metric", "Value"],
                ["Annualized Volatility Forecast", _fmt_num(h_ag.get("annualized_volatility_percent"), "%")],
                ["Forecast Daily Variance Avg", _fmt_num(h_ag.get("forecast_daily_variance_average"), "", 6)],
                ["Daily RV Feature", _fmt_num(hf.get("rv_daily"), "", 6)],
                ["Weekly RV Feature", _fmt_num(hf.get("rv_weekly"), "", 6)],
                ["Monthly RV Feature", _fmt_num(hf.get("rv_monthly"), "", 6)],
            ]
            story.append(_styled_table(h_rows, [65 * mm, 110 * mm]))

    # G. NEWS & SENTIMENT
    if "news" in active:
        story.append(PageBreak())
        n_ag = agents["news"]
        story.append(_p(f"4. {n_ag['title']}  [{n_ag['status']}]", styles["H1"]))
        story.append(_p(n_ag.get("interpretation") or "Data unavailable.", styles["Body"]))
        articles = n_ag.get("articles") or []
        if articles:
            n_rows = [["Headline", "Source", "Date", "Sentiment"]]
            for art in articles[:8]:
                if not isinstance(art, dict):
                    continue
                n_rows.append([
                    _fmt_plain(art.get("title"))[:75],
                    _fmt_plain(art.get("publisher") or art.get("source"))[:22],
                    _fmt_plain(art.get("published_at"))[:16],
                    _fmt_plain(art.get("sentiment")),
                ])
            if len(n_rows) > 1:
                story.append(_styled_table(n_rows, [85 * mm, 32 * mm, 34 * mm, 24 * mm]))

    # J. CONSOLIDATED CONCLUSION & K. DATA QUALITY
    if "conclusion" in active or "data_quality" in active:
        story.append(PageBreak())

    if "conclusion" in active:
        story.append(_p("5. Supervisor Consolidated Research Conclusion", styles["H1"]))
        story.append(_p(cc["overall_assessment"], styles["Body"]))

        for heading, items in [
            ("Key Positive Factors", cc["positive_factors"]),
            ("Key Negative Factors", cc["negative_factors"]),
            ("Key Risks", cc["key_risks"]),
        ]:
            if items:
                story.append(_p(heading, styles["H2"]))
                for item in items:
                    story.append(_p(f"• {item}", styles["Body"]))

        if cc["conflicts"]:
            story.append(_p("Cross-Agent Disagreements", styles["H2"]))
            for c in cc["conflicts"]:
                desc = c.get("description") if isinstance(c, dict) else str(c)
                story.append(_p(f"• {desc}", styles["Body"]))

    if "data_quality" in active:
        story.append(Spacer(1, 10))
        story.append(_p("Data Quality & Limitations", styles["H1"]))
        if dq["failed_agents"]:
            story.append(_p(f"Failed Agents: {', '.join(dq['failed_agents'])}", styles["Body"]))
        if dq["unavailable_agents"]:
            story.append(_p(f"Unavailable Agents: {', '.join(dq['unavailable_agents'])}", styles["Body"]))
        for lim in dq["limitations"]:
            story.append(_p(f"• {lim}", styles["Muted"]))

    doc.build(story, onFirstPage=draw_chrome, onLaterPages=draw_chrome)
    return buffer.getvalue()
