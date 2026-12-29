"""Report selection, Markdown generation and PDF visualizations."""

from datetime import datetime, timezone
from typing import Any


AGENTS = {
    "fundamental": (
        "Fundamental Analysis",
        ("fundamental_analysis", "fundamental_result"),
    ),
    "fundamental_ml": (
        "Fundamental ML Analysis",
        ("fundamental_ml_analysis", "fundamental_ml_result"),
    ),
    "technical": (
        "Technical Analysis",
        ("technical_analysis", "technical_result"),
    ),
    "news": (
        "News & Sentiment",
        ("news_sentiment_analysis", "news_sentiment_result"),
    ),
    "risk": (
        "Risk Analysis",
        ("risk_analysis", "risk_result"),
    ),
    "har_rv": (
        "HAR-RV Volatility",
        (
            "har_rv_volatility_analysis",
            "har_rv_analysis",
            "har_rv_result",
        ),
    ),
}

ALIASES = {
    "news_sentiment": "news",
    "har_rv_volatility": "har_rv",
}


# ==========================================================
# COMMON HELPERS
# ==========================================================

def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]

    if hasattr(value, "isoformat"):
        return value.isoformat()

    return str(value)


def _first(report, keys):
    for key in keys:
        if report.get(key) is not None:
            return report[key]

    return None


def _status(report, agent, result):
    statuses = (
        report.get("agent_statuses")
        or report.get("statuses")
        or {}
    )

    raw = statuses.get(agent)

    if raw is None:
        for alias, canonical in ALIASES.items():
            if canonical == agent and alias in statuses:
                raw = statuses[alias]
                break

    if isinstance(raw, dict):
        raw = raw.get("status")

    if raw:
        return str(raw)

    if isinstance(result, dict) and result.get("status"):
        return str(result["status"])

    return "available" if result not in (None, {}, []) else "not_available"


def _number(value):
    """Return a finite number or None."""
    import math

    try:
        result = float(value)

        if math.isfinite(result):
            return result

    except (TypeError, ValueError):
        pass

    return None


def _pretty(value):
    import json

    if value is None:
        return "Not available in stored research output."

    if isinstance(value, str):
        return value

    return json.dumps(
        _json_safe(value),
        indent=2,
        ensure_ascii=False,
        default=str,
    )


# ==========================================================
# REPORT SELECTION
# ==========================================================



def _filter_conflicts(conflicts, chosen, selection):
    """Filter conflicts so partial reports contain only selected-agent conflicts.

    For partial reports, string conflicts must explicitly name at least two
    known agents. Structured conflicts must identify the involved agents in
    ``agents``, ``involved_agents`` or ``agent_keys``.
    """
    if not isinstance(conflicts, (list, tuple)):
        return []

    if selection == "full":
        return _json_safe(list(conflicts))

    chosen_set = set(chosen)
    name_to_key = {
        name.lower(): key
        for key, (name, _) in AGENTS.items()
    }
    filtered = []

    for conflict in conflicts:
        if isinstance(conflict, dict):
            involved = (
                conflict.get("agents")
                or conflict.get("involved_agents")
                or conflict.get("agent_keys")
            )
            if not isinstance(involved, (list, tuple, set)) or not involved:
                continue

            normalized = set()
            for item in involved:
                token = str(item).strip().lower().replace("-", "_").replace(" ", "_")
                token = ALIASES.get(token, token)
                if token in AGENTS:
                    normalized.add(token)
                else:
                    key = name_to_key.get(str(item).strip().lower())
                    if key:
                        normalized.add(key)

            if len(normalized) >= 2 and normalized.issubset(chosen_set):
                filtered.append(_json_safe(conflict))
            continue

        if isinstance(conflict, str):
            lowered = conflict.lower()
            mentioned = set()
            for key, (name, _) in AGENTS.items():
                if key.replace("_", " ") in lowered or name.lower() in lowered:
                    mentioned.add(key)

            if len(mentioned) >= 2 and mentioned.issubset(chosen_set):
                filtered.append(conflict)

    return filtered


def build_selected_report(
    source: dict,
    selection: str = "full",
    selected_agents: list[str] | None = None,
) -> dict:

    if not isinstance(source, dict):
        raise ValueError(
            "Stored research report is missing or invalid."
        )

    if selection not in {"full", "single", "custom"}:
        raise ValueError("Invalid report selection.")

    if selection == "full":
        chosen = list(AGENTS)

    else:
        chosen = []

        for item in selected_agents or []:
            key = ALIASES.get(item, item)

            if key not in AGENTS:
                raise ValueError(f"Unknown agent: {item}")

            if key not in chosen:
                chosen.append(key)

        if not chosen:
            raise ValueError("Select at least one agent.")

        if selection == "single" and len(chosen) != 1:
            raise ValueError(
                "Single-agent reports require exactly one agent."
            )

    sections = {}
    checklist = []

    for key in chosen:
        name, aliases = AGENTS[key]

        result = _first(source, aliases)
        status = _status(source, key, result)

        sections[key] = {
            "name": name,
            "status": status,
            "result": _json_safe(result),
        }

        checklist.append({
            "agent": key,
            "name": name,
            "status": status,
            "included": result is not None,
        })

    output = {
        "symbol": source.get("symbol") or source.get("ticker"),
        "period": source.get("period"),
        "interval": source.get("interval"),
        "generated_at": (
            source.get("generated_at")
            or datetime.now(timezone.utc).isoformat()
        ),
        "status": source.get("status"),
        "selection": selection,
        "selected_agents": chosen,
        "agent_sections": sections,
        "checklist": checklist,
        "sources": _json_safe(source.get("sources") or {}),
        "limitations": _json_safe(
            source.get("limitations") or []
        ),
        "agent_errors": _json_safe(
            source.get("agent_errors") or {}
        ),
    }

    raw_conflicts = (
        source.get("conflicting_findings")
        or source.get("conflicts")
        or []
    )
    output["conflicting_findings"] = _filter_conflicts(
        raw_conflicts,
        chosen,
        selection,
    )

    # Cross-agent validation is not applicable to a single-agent report.
    output["validation"] = (
        _json_safe(source.get("validation") or {})
        if selection != "single"
        else {}
    )

    return output


# ==========================================================
# MARKDOWN REPORT
# ==========================================================

def render_markdown(report: dict) -> str:

    lines = [
        f"# Stock Research Report — {report.get('symbol') or 'Unknown'}",
        "",
        f"- Report type: {report.get('selection')}",
        f"- Period: {report.get('period') or 'Not specified'}",
        f"- Generated: {report.get('generated_at')}",
        "",
        "## Agent checklist",
        "",
        "| Agent | Status | Result included |",
        "|---|---|---|",
    ]

    for item in report.get("checklist", []):
        included = "Yes" if item["included"] else "No"

        lines.append(
            f"| {item['name']} | {item['status']} | {included} |"
        )

    for section in report.get("agent_sections", {}).values():
        lines.extend([
            "",
            f"## {section['name']}",
            "",
            f"**Status:** {section['status']}",
            "",
            "```json",
            _pretty(section["result"]),
            "```",
        ])

    for heading, key in [
        ("Conflicting findings", "conflicting_findings"),
        ("Validation", "validation"),
        ("Sources", "sources"),
        ("Limitations", "limitations"),
        ("Agent errors", "agent_errors"),
    ]:
        lines.extend([
            "",
            f"## {heading}",
            "",
            _pretty(report.get(key)),
        ])

    lines.extend([
        "",
        "---",
        "Research information only. Future performance is not guaranteed.",
    ])

    return "\n".join(lines)


# ==========================================================
# PDF CHART HELPER
# ==========================================================

def _make_line_chart(
    title,
    records,
    series,
    width=470,
    height=230,
):
    """Create a line chart from actual stored records."""

    from reportlab.graphics.shapes import (
        Drawing,
        String,
        Line,
        PolyLine,
    )
    from reportlab.lib import colors

    if not isinstance(records, list) or not records:
        return None

    prepared = []

    for label, key, color in series:
        points = []

        for index, record in enumerate(records):
            if not isinstance(record, dict):
                continue

            value = _number(record.get(key))

            if value is not None:
                points.append((index, value))

        if points:
            prepared.append((label, points, color))

    if not prepared:
        return None

    all_values = [
        value
        for _, points, _ in prepared
        for _, value in points
    ]

    minimum = min(all_values)
    maximum = max(all_values)

    if minimum == maximum:
        minimum -= 1
        maximum += 1

    left = 48
    right = width - 18
    bottom = 38
    top = height - 42

    drawing = Drawing(width, height)

    drawing.add(String(
        8,
        height - 17,
        str(title),
        fontSize=11,
        fontName="Helvetica-Bold",
    ))

    drawing.add(Line(
        left,
        bottom,
        left,
        top,
        strokeColor=colors.grey,
    ))

    drawing.add(Line(
        left,
        bottom,
        right,
        bottom,
        strokeColor=colors.grey,
    ))

    drawing.add(String(
        2,
        top - 3,
        f"{maximum:.2f}",
        fontSize=7,
    ))

    drawing.add(String(
        2,
        bottom - 3,
        f"{minimum:.2f}",
        fontSize=7,
    ))

    # Plot each series.
    for label, points, color in prepared:

        if len(points) >= 2:
            coordinates = []

            for index, value in points:
                x = left + (
                    index / max(len(records) - 1, 1)
                ) * (right - left)

                y = bottom + (
                    (value - minimum) / (maximum - minimum)
                ) * (top - bottom)

                coordinates.extend([x, y])

            drawing.add(PolyLine(
                coordinates,
                strokeColor=color,
                strokeWidth=1.5,
            ))

    # Legend.
    legend_x = 48
    legend_y = 15

    for label, _, color in prepared:
        drawing.add(Line(
            legend_x,
            legend_y + 3,
            legend_x + 12,
            legend_y + 3,
            strokeColor=color,
            strokeWidth=2,
        ))

        drawing.add(String(
            legend_x + 15,
            legend_y,
            str(label),
            fontSize=7,
        ))

        legend_x += max(
            75,
            len(str(label)) * 4.5 + 35,
        )

    return drawing


def _make_bar_chart(
    title,
    values,
    width=470,
    height=210,
):
    """Create a bar chart from actual numeric values."""

    from reportlab.graphics.shapes import (
        Drawing,
        String,
        Rect,
    )
    from reportlab.lib import colors

    valid = []

    for label, value in values:
        number = _number(value)

        if number is not None:
            valid.append((str(label), number))

    if not valid:
        return None

    drawing = Drawing(width, height)

    drawing.add(String(
        8,
        height - 17,
        str(title),
        fontSize=11,
        fontName="Helvetica-Bold",
    ))

    maximum = max(abs(value) for _, value in valid) or 1

    bar_width = min(65, 300 / len(valid))
    start_x = 65

    for index, (label, value) in enumerate(valid):
        bar_height = abs(value) / maximum * 110

        x = start_x + index * (bar_width + 20)

        drawing.add(Rect(
            x,
            45,
            bar_width,
            bar_height,
            fillColor=colors.HexColor("#4472A5"),
            strokeColor=None,
        ))

        drawing.add(String(
            x,
            30,
            label[:13],
            fontSize=7,
        ))

        drawing.add(String(
            x,
            45 + bar_height + 4,
            f"{value:.2f}",
            fontSize=7,
        ))

    return drawing


# ==========================================================
# AGENT VISUALIZATIONS
# ==========================================================

def _add_agent_charts(story, agent, result, styles):

    from reportlab.platypus import (
        Paragraph,
        Spacer,
    )
    from reportlab.lib import colors

    if not isinstance(result, dict):
        return

    # ------------------------------------------------------
    # FUNDAMENTAL ANALYSIS
    # ------------------------------------------------------

    if agent == "fundamental":

        history = result.get("historical_financials") or {}

        chart_definitions = [
            (
                "Revenue history",
                "revenue",
                "Revenue",
            ),
            (
                "Net income history",
                "net_income",
                "Net income",
            ),
            (
                "Revenue growth",
                "revenue_growth_percent",
                "Growth %",
            ),
            (
                "Earnings growth",
                "earnings_growth_percent",
                "Growth %",
            ),
            (
                "Net profit margin",
                "net_profit_margin_percent",
                "Margin %",
            ),
            (
                "Return on equity",
                "return_on_equity_percent",
                "ROE %",
            ),
        ]

        for title, key, label in chart_definitions:

            records = history.get(key) or []

            chart = _make_line_chart(
                title,
                records,
                [
                    (
                        label,
                        "value",
                        colors.HexColor("#2874A6"),
                    )
                ],
            )

            if chart:
                story.extend([
                    chart,
                    Spacer(1, 10),
                ])

        story.append(Paragraph(
            "Interpretation: Historical financial charts show "
            "reported company performance over available financial "
            "periods. Amounts use the provider-reported currency "
            "and units.",
            styles["Normal"],
        ))

    # ------------------------------------------------------
    # TECHNICAL ANALYSIS
    # ------------------------------------------------------

    elif agent == "technical":

        records = result.get("chart_data") or []

        chart = _make_line_chart(
            "Historical stock price and moving averages",
            records,
            [
                (
                    "Close",
                    "Close",
                    colors.HexColor("#263B5A"),
                ),
                (
                    "SMA20",
                    "SMA20",
                    colors.HexColor("#E67E22"),
                ),
                (
                    "SMA50",
                    "SMA50",
                    colors.HexColor("#228B22"),
                ),
                (
                    "SMA200",
                    "SMA200",
                    colors.HexColor("#8E44AD"),
                ),
            ],
        )

        if chart:
            story.extend([
                Paragraph(
                    "Technical price trend",
                    styles["Heading3"],
                ),
                chart,
                Paragraph(
                    "Interpretation: The chart compares historical "
                    "closing prices with available moving averages. "
                    "Moving averages describe historical trends and "
                    "do not guarantee future price movement.",
                    styles["Normal"],
                ),
                Spacer(1, 10),
            ])

        chart = _make_line_chart(
            "Relative Strength Index (RSI)",
            records,
            [
                (
                    "RSI",
                    "RSI",
                    colors.HexColor("#2874A6"),
                ),
            ],
        )

        if chart:
            story.extend([
                chart,
                Paragraph(
                    "Interpretation: RSI is a momentum indicator. "
                    "Values around or above 70 are commonly considered "
                    "overbought, while values around or below 30 are "
                    "commonly considered oversold.",
                    styles["Normal"],
                ),
                Spacer(1, 10),
            ])

        chart = _make_line_chart(
            "Historical volatility",
            records,
            [
                (
                    "20-day volatility %",
                    "Historical_Volatility_20D",
                    colors.HexColor("#C0392B"),
                ),
            ],
        )

        if chart:
            story.extend([
                chart,
                Spacer(1, 10),
            ])

        ml = result.get("ml_analysis") or {}

        if isinstance(ml, dict):
            story.append(Paragraph(
                "Technical ML prediction",
                styles["Heading3"],
            ))

            for label, key in [
                ("Prediction", "prediction"),
                ("Prediction horizon", "prediction_horizon"),
                ("Model", "model"),
                ("Model status", "model_status"),
                ("Test accuracy", "test_accuracy"),
                ("Test macro-F1", "test_macro_f1"),
            ]:
                value = ml.get(key)

                if value is not None:
                    story.append(Paragraph(
                        f"{label}: {value}",
                        styles["Normal"],
                    ))

            if ml.get("score_note"):
                story.append(Paragraph(
                    str(ml["score_note"]),
                    styles["Normal"],
                ))

    # ------------------------------------------------------
    # NEWS AND SENTIMENT
    # ------------------------------------------------------

    elif agent == "news":

        articles = (
            result.get("articles")
            or result.get("news")
            or []
        )

        counts = {
            "Positive": 0,
            "Neutral": 0,
            "Negative": 0,
        }

        for article in articles:

            if not isinstance(article, dict):
                continue

            if article.get("relevance") != "company_specific":
                continue

            label = str(
                article.get("sentiment") or ""
            ).lower()

            if label == "positive":
                counts["Positive"] += 1

            elif label == "neutral":
                counts["Neutral"] += 1

            elif label == "negative":
                counts["Negative"] += 1

        chart = _make_bar_chart(
            "Company-specific news sentiment distribution",
            list(counts.items()),
        )

        if chart:
            story.extend([
                chart,
                Paragraph(
                    "Interpretation: This chart counts classified "
                    "company-specific articles by sentiment. "
                    "Articles that are not company-specific are "
                    "excluded from this distribution.",
                    styles["Normal"],
                ),
                Spacer(1, 10),
            ])

        story.append(Paragraph(
            f"Overall sentiment: "
            f"{result.get('overall_sentiment', 'Unavailable')}",
            styles["Normal"],
        ))

        score = _number(result.get("sentiment_score"))

        story.append(Paragraph(
            f"Overall sentiment score: "
            f"{score:.4f}" if score is not None
            else "Overall sentiment score: Unavailable",
            styles["Normal"],
        ))

        story.append(Paragraph(
            "News event summary",
            styles["Heading3"],
        ))

        event_summary = result.get("event_summary") or []

        if event_summary:

            for event in event_summary:

                if isinstance(event, dict):
                    story.append(Paragraph(
                        f"{event.get('event_type', 'Event')}: "
                        f"{event.get('article_count', 0)} article(s)",
                        styles["Normal"],
                    ))

        else:
            story.append(Paragraph(
                "No event summary is available.",
                styles["Normal"],
            ))

    # ------------------------------------------------------
    # RISK ANALYSIS
    # ------------------------------------------------------

    elif agent == "risk":

        records = result.get("chart_data") or []

        chart_definitions = [
            (
                "Historical closing price",
                "close",
                "Close",
            ),
            (
                "20-day rolling volatility",
                "rolling_volatility_20d_percent",
                "Volatility %",
            ),
            (
                "60-day rolling volatility",
                "rolling_volatility_60d_percent",
                "Volatility %",
            ),
            (
                "Historical drawdown",
                "drawdown_percent",
                "Drawdown %",
            ),
        ]

        for title, key, label in chart_definitions:

            chart = _make_line_chart(
                title,
                records,
                [
                    (
                        label,
                        key,
                        colors.HexColor("#2874A6"),
                    )
                ],
            )

            if chart:
                story.extend([
                    chart,
                    Spacer(1, 10),
                ])

        metrics = result.get("risk_metrics") or {}

        if isinstance(metrics, dict):

            story.append(Paragraph(
                "Risk metrics",
                styles["Heading3"],
            ))

            for key, value in metrics.items():

                if value is not None:
                    story.append(Paragraph(
                        f"{key.replace('_', ' ').title()}: {value}",
                        styles["Normal"],
                    ))

        story.append(Paragraph(
            "Interpretation: Historical volatility and drawdown "
            "describe observed market risk. They are not forecasts "
            "of future losses.",
            styles["Normal"],
        ))

    # ------------------------------------------------------
    # HAR-RV VOLATILITY
    # ------------------------------------------------------

    elif agent == "har_rv":

        features = result.get("features") or {}

        if isinstance(features, dict):

            chart = _make_bar_chart(
                "HAR-RV realized variance input features",
                list(features.items()),
            )

            if chart:
                story.extend([
                    chart,
                    Spacer(1, 10),
                ])

        story.append(Paragraph(
            "HAR-RV forecast summary",
            styles["Heading3"],
        ))

        forecast = _number(
            result.get("forecast_daily_variance_average")
        )

        annualized = _number(
            result.get("annualized_volatility_percent")
        )

        story.append(Paragraph(
            "Next 5-day average daily realized variance: "
            f"{forecast}"
            if forecast is not None
            else "Next 5-day average daily realized variance: Unavailable",
            styles["Normal"],
        ))

        story.append(Paragraph(
            f"Annualized volatility forecast: {annualized:.2f}%"
            if annualized is not None
            else "Annualized volatility forecast: Unavailable",
            styles["Normal"],
        ))

        story.append(Paragraph(
            "Interpretation: HAR-RV estimates volatility, not "
            "whether the stock price will rise or fall.",
            styles["Normal"],
        ))

    # ------------------------------------------------------
    # FUNDAMENTAL ML
    # ------------------------------------------------------

    elif agent == "fundamental_ml":

        story.append(Paragraph(
            "Fundamental ML Analysis",
            styles["Heading3"],
        ))

        story.append(Paragraph(
            "The complete stored model output is provided below. "
            "Additional charts will be added when the exact "
            "evaluation and prediction fields are available.",
            styles["Normal"],
        ))


# ==========================================================
# PDF REPORT
# ==========================================================

def render_pdf(report: dict) -> bytes:
    """Render a PDF report with agent-specific visualizations."""

    import io
    import json

    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import (
        getSampleStyleSheet,
        ParagraphStyle,
    )
    from reportlab.lib.units import mm

    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
        Preformatted,
        PageBreak,
    )

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontSize=17,
        spaceAfter=14,
    ))

    story = [
        Paragraph(
            "Stock Research Report - "
            + escape(str(report.get("symbol") or "Unknown")),
            styles["ReportTitle"],
        ),
        Paragraph(
            f"Report type: "
            f"{escape(str(report.get('selection')))}",
            styles["Normal"],
        ),
        Paragraph(
            f"Period: "
            f"{escape(str(report.get('period') or 'Not specified'))}",
            styles["Normal"],
        ),
        Paragraph(
            f"Generated: "
            f"{escape(str(report.get('generated_at')))}",
            styles["Normal"],
        ),
        Spacer(1, 12),
        Paragraph(
            "Agent Checklist",
            styles["Heading2"],
        ),
    ]

    checklist_data = [
        ["Agent", "Status", "Result included"]
    ]

    for item in report.get("checklist", []):

        checklist_data.append([
            str(item["name"]),
            str(item["status"]),
            "Yes" if item["included"] else "No",
        ])

    table = Table(
        checklist_data,
        repeatRows=1,
        colWidths=[
            75 * mm,
            45 * mm,
            45 * mm,
        ],
    )

    table.setStyle(TableStyle([
        (
            "BACKGROUND",
            (0, 0),
            (-1, 0),
            colors.HexColor("#263B5A"),
        ),
        (
            "TEXTCOLOR",
            (0, 0),
            (-1, 0),
            colors.white,
        ),
        (
            "GRID",
            (0, 0),
            (-1, -1),
            0.4,
            colors.grey,
        ),
        (
            "PADDING",
            (0, 0),
            (-1, -1),
            6,
        ),
        (
            "VALIGN",
            (0, 0),
            (-1, -1),
            "TOP",
        ),
    ]))

    story.extend([
        table,
        Spacer(1, 14),
    ])

    # ------------------------------------------------------
    # AGENT SECTIONS
    # ------------------------------------------------------

    for agent, section in report.get(
        "agent_sections", {}
    ).items():

        story.append(PageBreak())

        story.append(Paragraph(
            escape(str(section["name"])),
            styles["Heading1"],
        ))

        story.append(Paragraph(
            f"Status: {escape(str(section['status']))}",
            styles["Normal"],
        ))

        result = section.get("result")

        if not isinstance(result, dict):

            story.append(Paragraph(
                "Result data is not available for this agent.",
                styles["Normal"],
            ))

            continue

        # Add actual data visualizations.
        _add_agent_charts(
            story,
            agent,
            result,
            styles,
        )

        # Preserve complete agent output.
        story.append(Paragraph(
            "Detailed agent output",
            styles["Heading3"],
        ))

        content = json.dumps(
            _json_safe(result),
            indent=2,
            ensure_ascii=False,
            default=str,
        )

        story.append(Preformatted(
            content,
            styles["Code"],
        ))

        story.append(Spacer(1, 10))

    # ------------------------------------------------------
    # VALIDATION AND SOURCES
    # ------------------------------------------------------

    for heading, key in [
        ("Conflicting Findings", "conflicting_findings"),
        ("Validation", "validation"),
        ("Sources", "sources"),
        ("Limitations", "limitations"),
        ("Agent Errors", "agent_errors"),
    ]:

        story.append(PageBreak())

        story.append(Paragraph(
            heading,
            styles["Heading2"],
        ))

        content = json.dumps(
            _json_safe(report.get(key)),
            indent=2,
            ensure_ascii=False,
            default=str,
        )

        story.append(Preformatted(
            content,
            styles["Code"],
        ))

        story.append(Spacer(1, 10))

    story.append(Spacer(1, 12))

    story.append(Paragraph(
        "Research information only. Future performance is not guaranteed.",
        styles["Italic"],
    ))

    document.build(story)

    return buffer.getvalue()
