
"""LangGraph supervisor for the multi-agent stock research workflow."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from app.services.fundamental_analysis_service import run_fundamental_analysis
from app.services.fundamental_ml_service import run_fundamental_ml_analysis
from app.services.technical_analysis_service import run_technical_analysis
from app.services.news_sentiment_service import analyze_news_sentiment
from app.services.risk_analysis_service import run_risk_analysis
from app.services.har_rv_service import run_har_rv_analysis


MAX_AGENT_RETRIES = 2
NEWS_LIMIT = 10

AGENT_NAMES = (
    "fundamental",
    "technical",
    "news_sentiment",
    "risk",
    "har_rv_volatility",
)


class ResearchState(TypedDict, total=False):
    symbol: str
    period: str
    interval: str

    fundamental_result: dict[str, Any] | None
    fundamental_ml_result: dict[str, Any] | None
    technical_result: dict[str, Any] | None
    news_sentiment_result: dict[str, Any] | None
    risk_result: dict[str, Any] | None
    har_rv_result: dict[str, Any] | None

    # Per-agent execution statuses for dashboard visibility.
    agent_statuses: dict[str, Any]
    errors: dict[str, str]
    retries: dict[str, int]
    validation: dict[str, Any]
    conflicts: list[dict[str, str]]
    final_report: dict[str, Any]
    execution_status: str


# =========================================================
# JSON-SAFE CONVERSION
# =========================================================

def _json_safe(value: Any) -> Any:
    """Convert pandas/numpy values and non-finite floats to JSON-safe data."""

    if isinstance(value, pd.DataFrame):
        return [
            {str(k): _json_safe(v) for k, v in row.items()}
            for row in value.reset_index().to_dict(orient="records")
        ]

    if isinstance(value, pd.Series):
        return [_json_safe(v) for v in value.tolist()]

    if isinstance(value, dict):
        return {
            str(k): _json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]

    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass

    if isinstance(value, float) and not math.isfinite(value):
        return None

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


# =========================================================
# AGENT RETRY HANDLER
# =========================================================

def _run_with_retries(
    agent_name: str,
    function: Any,
    *args: Any,
    **kwargs: Any,
):
    """Run an agent with at most MAX_AGENT_RETRIES additional attempts."""

    last_error = None

    for attempt in range(MAX_AGENT_RETRIES + 1):
        try:
            result = function(*args, **kwargs)

            if not isinstance(result, dict):
                raise TypeError(
                    f"{agent_name} agent returned "
                    f"{type(result).__name__}; expected dict."
                )

            return _json_safe(result), attempt, None

        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"

    return None, MAX_AGENT_RETRIES, last_error


# =========================================================
# NEWS RESULT VALIDATION
# =========================================================

def _get_news_articles(news_result: Any) -> list:
    """Return the article list using the supported response fields."""

    if not isinstance(news_result, dict):
        return []

    articles = news_result.get("articles")

    if not isinstance(articles, list):
        articles = news_result.get("news")

    if not isinstance(articles, list):
        return []

    return articles


def _is_news_result_available(news_result: Any) -> bool:
    """Check whether the News Agent returned usable articles."""

    if not isinstance(news_result, dict):
        return False

    articles = _get_news_articles(news_result)

    article_count = news_result.get("article_count")

    if not isinstance(article_count, int):
        article_count = len(articles)

    return article_count > 0 and len(articles) > 0


# =========================================================
# SUPERVISOR NODE
# =========================================================

def supervisor_node(state: ResearchState) -> dict[str, Any]:
    """Initialize workflow state."""

    return {
        "retries": state.get("retries") or {
            name: 0 for name in AGENT_NAMES
        },
        "errors": state.get("errors") or {},
        "execution_status": "running",
    }


# =========================================================
# FUNDAMENTAL ANALYSIS AGENT
# =========================================================

def fundamental_agent_node(state: ResearchState) -> dict[str, Any]:
    """Run fundamental analysis and supplemental ML analysis."""

    symbol = state["symbol"]

    result, attempts, error = _run_with_retries(
        "fundamental",
        run_fundamental_analysis,
        symbol,
    )

    errors = dict(state.get("errors", {}))

    if error:
        errors["fundamental"] = error
    else:
        errors.pop("fundamental", None)

    # ML is supplemental. Its failure must not invalidate
    # normal fundamental analysis.
    try:
        ml_result = _json_safe(
            run_fundamental_ml_analysis(symbol)
        )
    except Exception as exc:
        ml_result = {
            "status": "unavailable",
            "reason": f"{type(exc).__name__}: {exc}",
        }

    retries = dict(state.get("retries", {}))
    retries["fundamental"] = attempts

    return {
        "fundamental_result": result,
        "fundamental_ml_result": ml_result,
        "errors": errors,
        "retries": retries,
    }


# =========================================================
# TECHNICAL ANALYSIS AGENT
# =========================================================

def technical_agent_node(state: ResearchState) -> dict[str, Any]:
    """Run technical analysis."""

    result, attempts, error = _run_with_retries(
        "technical",
        run_technical_analysis,
        symbol=state["symbol"],
        period=state.get("period", "1y"),
        interval=state.get("interval", "1d"),
    )

    errors = dict(state.get("errors", {}))

    if error:
        errors["technical"] = error
    else:
        errors.pop("technical", None)

    retries = dict(state.get("retries", {}))
    retries["technical"] = attempts

    return {
        "technical_result": result,
        "errors": errors,
        "retries": retries,
    }


# =========================================================
# NEWS SENTIMENT AGENT
# =========================================================

def news_sentiment_agent_node(
    state: ResearchState,
) -> dict[str, Any]:
    """Fetch stock news and calculate categorized sentiment."""

    result, attempts, error = _run_with_retries(
        "news_sentiment",
        analyze_news_sentiment,
        symbol=state["symbol"],
        limit=NEWS_LIMIT,
    )

    errors = dict(state.get("errors", {}))

    if error:
        errors["news_sentiment"] = error
    else:
        errors.pop("news_sentiment", None)

    retries = dict(state.get("retries", {}))
    retries["news_sentiment"] = attempts

    return {
        "news_sentiment_result": result,
        "errors": errors,
        "retries": retries,
    }


# =========================================================
# RISK ANALYSIS AGENT
# =========================================================

def risk_agent_node(state: ResearchState) -> dict[str, Any]:
    """Run risk analysis."""

    result, attempts, error = _run_with_retries(
        "risk",
        run_risk_analysis,
        symbol=state["symbol"],
        period=state.get("period", "1y"),
        interval=state.get("interval", "1d"),
    )

    errors = dict(state.get("errors", {}))

    if error:
        errors["risk"] = error
    else:
        errors.pop("risk", None)

    retries = dict(state.get("retries", {}))
    retries["risk"] = attempts

    return {
        "risk_result": result,
        "errors": errors,
        "retries": retries,
    }


# =========================================================
# HAR-RV VOLATILITY ANALYSIS AGENT
# =========================================================

def har_rv_agent_node(state: ResearchState) -> dict[str, Any]:
    """Run HAR-RV realized volatility analysis."""

    try:
        result = _json_safe(
            run_har_rv_analysis(
                symbol=state["symbol"],
                period=state.get("period", "1y"),
                interval=state.get("interval", "1d"),
            )
        )
        error = result.get("reason") if isinstance(result, dict) and result.get("status") in {"error", "failed"} else None
    except Exception as exc:
        result = {
            "symbol": state["symbol"],
            "model": "HAR-RV",
            "status": "error",
            "reason": f"{type(exc).__name__}: {exc}",
        }
        error = result["reason"]

    errors = dict(state.get("errors", {}))
    if error:
        errors["har_rv_volatility"] = error
    else:
        errors.pop("har_rv_volatility", None)

    return {
        "har_rv_result": result,
        "errors": errors,
    }


# =========================================================
# VALIDATE AGENT RESULTS
# =========================================================

def validate_results_node(
    state: ResearchState,
) -> dict[str, Any]:
    """Validate agent outputs and summarize available data."""

    fundamental_ok = isinstance(
        state.get("fundamental_result"), dict
    )

    technical_ok = isinstance(
        state.get("technical_result"), dict
    )

    risk_ok = isinstance(
        state.get("risk_result"), dict
    )

    news_result = state.get("news_sentiment_result")

    news_ok = _is_news_result_available(news_result)

    news_articles = _get_news_articles(news_result)

    news_count = 0
    company_specific_count = 0
    company_specific_available = False

    if isinstance(news_result, dict):
        news_count = news_result.get(
            "article_count",
            len(news_articles),
        )

        if not isinstance(news_count, int):
            news_count = len(news_articles)

        company_specific_count = news_result.get(
            "company_specific_article_count",
            0,
        )

        if not isinstance(company_specific_count, int):
            company_specific_count = 0

        company_specific_available = (
            news_result.get("company_specific_news_available")
            is True
        )

    # Support the count as well as the explicit availability flag.
    company_specific_available = (
        company_specific_available
        or company_specific_count > 0
    )

    availability = {
        "fundamental": fundamental_ok,
        "technical": technical_ok,
        "news_sentiment": news_ok,
        "risk": risk_ok,
    }

    ml_result = state.get("fundamental_ml_result")
    fundamental_ml_ok = (
        isinstance(ml_result, dict)
        and ml_result.get("status") != "unavailable"
        and "reason" not in ml_result
    )

    har_rv_result = state.get("har_rv_result")
    har_rv_raw_status = (
        str(har_rv_result.get("status", "")).lower()
        if isinstance(har_rv_result, dict)
        else "unavailable"
    )
    har_rv_ok = har_rv_raw_status == "success"
    har_rv_status = (
        "success"
        if har_rv_ok
        else "failed"
        if har_rv_raw_status in {"error", "failed"}
        else "unavailable"
    )

    agent_statuses = {
        "fundamental": {
            "status": "success" if fundamental_ok else "failed",
            "has_result": fundamental_ok,
        },
        "fundamental_ml": {
            "status": "success" if fundamental_ml_ok else "unavailable",
            "has_result": fundamental_ml_ok,
        },
        "technical": {
            "status": "success" if technical_ok else "failed",
            "has_result": technical_ok,
        },
        "news_sentiment": {
            "status": (
                "success" if news_ok
                else "no_data" if isinstance(news_result, dict)
                else "failed"
            ),
            "has_result": news_ok,
            "article_count": news_count,
        },
        "risk": {
            "status": "success" if risk_ok else "failed",
            "has_result": risk_ok,
        },
        "har_rv_volatility": {
            "status": har_rv_status,
            "has_result": har_rv_ok,
            "reason": (
                har_rv_result.get("reason")
                if isinstance(har_rv_result, dict) and not har_rv_ok
                else None
            ),
        },
    }

    available_count = sum(availability.values())
    specialist_available_count = sum(
        bool(availability.get(k))
        for k in ("fundamental", "technical", "risk", "news_sentiment")
    )

    all_available = all(availability.values())

    return {
        "validation": {
            "agent_availability": availability,
            "agent_statuses": agent_statuses,
            "architecture": "five_agent",
            "fundamental_ml_available": fundamental_ml_ok,
            "available_agent_count": available_count,
            "total_agent_count": len(AGENT_NAMES),
            "available_specialist_count": specialist_available_count,
            "total_specialist_count": 4,

            "fundamental_available": fundamental_ok,
            "technical_available": technical_ok,
            "risk_available": risk_ok,

            "news_sentiment_available": news_ok,
            "news_article_count": news_count,

            "company_specific_article_count": (
                company_specific_count
            ),

            "company_specific_news_available": (
                company_specific_available
            ),

            "all_required_analyses_available": all_available,
            "at_least_one_analysis_available": (
                available_count > 0
            ),

            "checked_at": datetime.now(
                timezone.utc
            ).isoformat(),
        }
    }


# =========================================================
# CONFLICT DETECTION
# =========================================================

def _detect_conflicts(
    fundamental: Any,
    technical: Any,
    news: Any,
    risk: Any,
) -> list[dict[str, str]]:

    conflicts: list[dict[str, str]] = []

    # Fundamental versus technical disagreement
    if isinstance(fundamental, dict) and isinstance(technical, dict):

        profitability = fundamental.get("profitability") or {}

        margin = (
            profitability.get("profit_margin_percent")
            if isinstance(profitability, dict)
            else None
        )

        conditions = technical.get("technical_conditions") or []

        text = " ".join(
            f"{item.get('status', '')} "
            f"{item.get('description', '')}"
            for item in conditions
            if isinstance(item, dict)
        ).lower()

        if isinstance(margin, (int, float)):

            positive = any(
                word in text
                for word in ("bullish", "upward", "positive")
            )

            negative = any(
                word in text
                for word in ("bearish", "downward", "negative")
            )

            if margin < 0 and positive:
                conflicts.append({
                    "type": "fundamental_technical_disagreement",
                    "description": (
                        "Profit margin is negative while one or more "
                        "technical conditions appear positive. "
                        "Review both findings."
                    ),
                })

            elif margin > 0 and negative:
                conflicts.append({
                    "type": "fundamental_technical_disagreement",
                    "description": (
                        "Profit margin is positive while one or more "
                        "technical conditions appear negative. "
                        "Review both findings."
                    ),
                })

    # News sentiment versus risk context
    if isinstance(news, dict) and isinstance(risk, dict):

        sentiment = str(
            news.get("overall_sentiment", "")
        ).lower()

        classification = risk.get("risk_classification") or {}

        level = (
            str(classification.get("level", "")).lower()
            if isinstance(classification, dict)
            else ""
        )

        if sentiment in {"positive", "negative"} and level == "high":
            conflicts.append({
                "type": "news_and_risk_context",
                "description": (
                    f"News sentiment is {sentiment} while historical "
                    "risk is classified as high. These measure "
                    "different things and should be considered separately."
                ),
            })

    return conflicts


# =========================================================
# GENERATE FINAL RESEARCH REPORT
# =========================================================

def generate_report_node(
    state: ResearchState,
) -> dict[str, Any]:

    fundamental = state.get("fundamental_result")
    technical = state.get("technical_result")
    news = state.get("news_sentiment_result")
    risk = state.get("risk_result")
    har_rv = state.get("har_rv_result")

    validation = state.get("validation", {})
    errors = state.get("errors", {})

    conflicts = _detect_conflicts(
        fundamental,
        technical,
        news,
        risk,
    )

    if validation.get("all_required_analyses_available"):
        status = "completed"

    elif validation.get("at_least_one_analysis_available"):
        status = "partial"

    else:
        status = "failed"

    report = {
        "symbol": state["symbol"],
        "period": state.get("period", "1y"),
        "interval": state.get("interval", "1d"),

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "workflow": "LangGraph Supervisor",
        "architecture": "five_agent",
        "status": status,

        # Preserve report keys consumed by the existing API/UI.
        "fundamental_analysis": fundamental,
        "fundamental_ml_analysis": state.get(
            "fundamental_ml_result"
        ),
        "technical_analysis": technical,
        "news_sentiment_analysis": news,
        "risk_analysis": risk,
        "har_rv_volatility_analysis": har_rv,

        # Individual statuses let the dashboard show each agent
        # independently, including unavailable/not-integrated agents.
        "agent_statuses": validation.get("agent_statuses", {}),

        "validation": validation,

        "conflicting_findings": conflicts,
        "conflicts": conflicts,

        "agent_errors": errors,
        "retry_counts": state.get("retries", {}),

        "sources": {
            "fundamental": (
                (fundamental or {}).get("metadata", {})
            ),
            "technical": (
                (technical or {}).get("metadata", {})
            ),
            "news_sentiment": (
                (news or {}).get("metadata", {})
            ),
            "risk": (
                (risk or {}).get("metadata", {})
            ),
        },

        "limitations": [
            "Agent outputs depend on the availability, coverage, "
            "and freshness of external data providers.",

            "Historical technical and risk metrics do not "
            "guarantee future performance.",

            "ML outputs are model estimates, not guaranteed forecasts.",

            "DISCLAIMER: Future stock prices and volatility forecasts displayed in reports are "
            "model-generated predictions, not actual market prices. These estimates are uncertain "
            "and are not guaranteed. Actual market prices may differ significantly.",

            "Automated news sentiment may misinterpret context.",

            "Missing agent outputs are reported as unavailable; "
            "no findings are fabricated.",

            (
                har_rv.get("reason")
                if isinstance(har_rv, dict) and har_rv.get("reason")
                else "HAR-RV volatility analysis depends on a compatible trained HAR-RV model artifact."
            ),
        ],
    }

    return {
        "final_report": _json_safe(report),
        "execution_status": status,
        "conflicts": conflicts,
    }


# =========================================================
# BUILD LANGGRAPH WORKFLOW
# =========================================================

def build_research_graph():

    graph = StateGraph(ResearchState)

    graph.add_node("supervisor", supervisor_node)

    graph.add_node(
        "fundamental_agent",
        fundamental_agent_node,
    )

    graph.add_node(
        "technical_agent",
        technical_agent_node,
    )

    graph.add_node(
        "news_sentiment_agent",
        news_sentiment_agent_node,
    )

    graph.add_node(
        "risk_agent",
        risk_agent_node,
    )

    graph.add_node(
        "har_rv_agent",
        har_rv_agent_node,
    )

    graph.add_node(
        "validate_results",
        validate_results_node,
    )

    graph.add_node(
        "generate_report",
        generate_report_node,
    )

    graph.add_edge(START, "supervisor")

    graph.add_edge(
        "supervisor",
        "fundamental_agent",
    )

    graph.add_edge(
        "fundamental_agent",
        "technical_agent",
    )

    graph.add_edge(
        "technical_agent",
        "news_sentiment_agent",
    )

    graph.add_edge(
        "news_sentiment_agent",
        "risk_agent",
    )

    graph.add_edge(
        "risk_agent",
        "har_rv_agent",
    )

    graph.add_edge(
        "har_rv_agent",
        "validate_results",
    )

    graph.add_edge(
        "validate_results",
        "generate_report",
    )

    graph.add_edge(
        "generate_report",
        END,
    )

    return graph.compile()


# Compile the graph once when the module is imported.
research_graph = build_research_graph()


# =========================================================
# PUBLIC RESEARCH EXECUTION FUNCTION
# =========================================================

def run_supervised_research(
    symbol: str,
    period: str = "1y",
    interval: str = "1d",
) -> dict[str, Any]:
    """Execute the complete research workflow."""

    normalized_symbol = symbol.strip().upper()

    initial_state: ResearchState = {
        "symbol": normalized_symbol,
        "period": period,
        "interval": interval,

        "fundamental_result": None,
        "fundamental_ml_result": None,
        "technical_result": None,
        "news_sentiment_result": None,
        "risk_result": None,
        "har_rv_result": None,

        "agent_statuses": {},

        "errors": {},

        "retries": {
            name: 0
            for name in AGENT_NAMES
        },
    }

    result = research_graph.invoke(initial_state)

    return result.get(
        "final_report",
        {
            "symbol": normalized_symbol,
            "status": "failed",
            "agent_errors": result.get("errors", {}),
            "workflow": "LangGraph Supervisor",
        },
    
    )