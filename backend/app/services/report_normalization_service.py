"""Normalization layer for stored research task reports.

Converts raw, nested, serialized, or legacy task reports into a single
consistent institutional schema consumed by:
- Main Research Report API & UI
- Six Independent Agent Pages
- Institutional PDF & Markdown Exports
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any


AGENT_DEFINITIONS = [
    ("fundamental", "Fundamental Analysis", ("fundamental_analysis", "fundamental_result")),
    ("fundamental_ml", "Fundamental ML Analysis", ("fundamental_ml_analysis", "fundamental_ml_result")),
    ("technical", "Technical Analysis", ("technical_analysis", "technical_result")),
    ("news", "News & Sentiment Analysis", ("news_sentiment_analysis", "news_sentiment_result", "news_analysis")),
    ("risk", "Risk Analysis", ("risk_analysis", "risk_result")),
    ("har_rv", "HAR-RV Volatility Analysis", ("har_rv_volatility_analysis", "har_rv_analysis", "har_rv_result")),
]

AGENT_KEY_MAP = {
    "fundamental": "fundamental",
    "fundamental-ml": "fundamental_ml",
    "fundamental_ml": "fundamental_ml",
    "technical": "technical",
    "news": "news",
    "news-sentiment": "news",
    "news_sentiment": "news",
    "risk": "risk",
    "har-rv": "har_rv",
    "har_rv": "har_rv",
    "har_rv_volatility": "har_rv",
}

STATUS_ALIASES = {
    "fundamental": ("fundamental",),
    "fundamental_ml": ("fundamental_ml", "fundamental-ml"),
    "technical": ("technical",),
    "news": ("news_sentiment", "news"),
    "risk": ("risk",),
    "har_rv": ("har_rv_volatility", "har_rv"),
}


def _parse_maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        if (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            try:
                return json.loads(stripped)
            except Exception:
                return value
    return value


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _as_dict(value: Any) -> dict[str, Any]:
    parsed = _parse_maybe_json(value)
    return parsed if isinstance(parsed, dict) else {}


def _as_list(value: Any) -> list[Any]:
    parsed = _parse_maybe_json(value)
    return parsed if isinstance(parsed, list) else []


def _first_non_null(source: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in source and source[key] is not None:
            return _parse_maybe_json(source[key])
    return None


def _normalize_status(
    raw_status: Any,
    result: Any,
    task_status: str | None = None,
) -> tuple[str, str | None]:
    """Return canonical status in {Pending, Running, Completed, Failed, Unavailable}."""
    task_lower = (task_status or "").strip().lower()
    if task_lower == "pending" and result is None:
        return "Pending", None
    if task_lower in {"processing", "running"} and result is None:
        return "Running", None

    if isinstance(raw_status, dict):
        reason = raw_status.get("reason") or raw_status.get("error")
        s = str(raw_status.get("status") or "").strip().lower()
    else:
        reason = None
        s = str(raw_status or "").strip().lower()

    if isinstance(result, dict):
        if not reason:
            reason = result.get("reason") or result.get("error")
        if not s and result.get("status"):
            s = str(result.get("status")).strip().lower()

    if s in {"success", "completed", "available"}:
        return "Completed", None
    if s in {"running", "processing"}:
        return "Running", reason
    if s in {"pending"}:
        return "Pending", reason
    if s in {"error", "failed"}:
        return "Failed", reason or "Agent execution failed."
    if s in {"unavailable", "not_integrated", "no_data", "not_available"}:
        return "Unavailable", reason or "Agent data is unavailable."

    if isinstance(result, dict) and result:
        if result.get("error"):
            return "Failed", str(result.get("error"))
        if result.get("reason") and len(result) <= 5:
            return "Unavailable", str(result.get("reason"))
        return "Completed", None

    if task_lower == "failed":
        return "Failed", reason or "Research task failed before agent output was produced."
    return "Unavailable", reason or "No output was recorded for this agent."


def _normalize_fundamental(raw: Any, status: str, reason: str | None) -> dict[str, Any]:
    d = _as_dict(raw)
    if not d or status in {"Failed", "Unavailable", "Pending", "Running"} and not d.get("revenue_earnings"):
        return {
            "key": "fundamental",
            "title": "Fundamental Analysis",
            "status": status,
            "reason": reason,
            "company_name": d.get("company_name"),
            "sector": d.get("sector"),
            "industry": d.get("industry"),
            "market_cap": _num(d.get("market_cap")),
            "currency": d.get("currency"),
            "business_description": d.get("business_description"),
            "metrics": {},
            "historical_financials": [],
            "peer_comparison": {},
            "data_quality": d.get("data_quality") or {},
            "interpretation": reason or "Fundamental analysis data is unavailable.",
        }

    rev = _as_dict(d.get("revenue_earnings"))
    prof = _as_dict(d.get("profitability"))
    stab = _as_dict(d.get("financial_stability"))
    cf = _as_dict(d.get("cash_flow"))
    val = _as_dict(d.get("valuation"))
    dq = _as_dict(d.get("data_quality"))

    metrics = {
        "revenue": _num(rev.get("revenue") or rev.get("latest_revenue")),
        "revenue_growth_percent": _num(rev.get("revenue_growth_percent")),
        "net_profit": _num(rev.get("net_income") or rev.get("net_profit") or rev.get("latest_net_income")),
        "profit_growth_percent": _num(rev.get("net_income_growth_percent") or rev.get("profit_growth_percent")),
        "eps": _num(val.get("eps") or rev.get("eps")),
        "pe_ratio": _num(val.get("pe_ratio")),
        "pb_ratio": _num(val.get("pb_ratio")),
        "roe_percent": _num(prof.get("return_on_equity_percent") or prof.get("roe_percent")),
        "roa_percent": _num(prof.get("return_on_assets_percent") or prof.get("roa_percent")),
        "debt_to_equity": _num(stab.get("debt_to_equity_ratio") or stab.get("debt_to_equity")),
        "current_ratio": _num(stab.get("current_ratio")),
        "operating_margin_percent": _num(prof.get("operating_margin_percent")),
        "profit_margin_percent": _num(prof.get("profit_margin_percent")),
        "operating_cash_flow": _num(cf.get("operating_cash_flow")),
        "free_cash_flow": _num(cf.get("free_cash_flow")),
        "total_assets": _num(stab.get("total_assets")),
        "total_liabilities": _num(stab.get("total_liabilities")),
        "shareholders_equity": _num(stab.get("shareholders_equity") or stab.get("stockholders_equity")),
    }

    # Build factual interpretation from observed numbers only
    notes = []
    if metrics["revenue_growth_percent"] is not None:
        notes.append(f"Revenue growth is {metrics['revenue_growth_percent']:.2f}%.")
    if metrics["profit_margin_percent"] is not None:
        notes.append(f"Net profit margin is {metrics['profit_margin_percent']:.2f}%.")
    if metrics["roe_percent"] is not None:
        notes.append(f"Return on equity (ROE) stands at {metrics['roe_percent']:.2f}%.")
    if metrics["debt_to_equity"] is not None:
        notes.append(f"Debt-to-equity ratio is {metrics['debt_to_equity']:.2f}.")
    if metrics["pe_ratio"] is not None:
        notes.append(f"Trailing P/E ratio is {metrics['pe_ratio']:.2f}.")

    return {
        "key": "fundamental",
        "title": "Fundamental Analysis",
        "status": status,
        "reason": reason,
        "company_name": d.get("company_name"),
        "sector": d.get("sector"),
        "industry": d.get("industry"),
        "market_cap": _num(d.get("market_cap")),
        "currency": d.get("currency") or val.get("currency"),
        "business_description": d.get("business_description"),
        "metrics": metrics,
        "historical_financials": _as_list(d.get("historical_financials")),
        "peer_comparison": _as_dict(d.get("peer_comparison")),
        "data_quality": dq,
        "metadata": _as_dict(d.get("metadata")),
        "interpretation": " ".join(notes) if notes else "Fundamental metrics retrieved with limited narrative summary.",
    }


def _normalize_fundamental_ml(raw: Any, status: str, reason: str | None) -> dict[str, Any]:
    d = _as_dict(raw)
    if not d or (status != "Completed" and not d.get("prediction")):
        return {
            "key": "fundamental_ml",
            "title": "Fundamental ML Analysis",
            "status": status,
            "reason": reason,
            "model_name": None,
            "training_period": None,
            "testing_period": None,
            "prediction_date": None,
            "predicted_class": None,
            "probabilities": {},
            "confidence_score": None,
            "metrics": {},
            "normalized_features": {},
            "limitations": [
                "Model predictions are statistical estimates from historical financial ratios, not guaranteed outcomes."
            ],
            "interpretation": reason or "Fundamental ML model output is unavailable.",
        }

    pred = _as_dict(d.get("prediction"))
    probs = _as_dict(pred.get("probabilities"))
    info = _as_dict(d.get("model_information"))
    meta = _as_dict(d.get("metadata"))

    predicted_class = pred.get("category") or pred.get("class")
    confidence = None
    if probs and predicted_class in probs:
        confidence = _num(probs.get(predicted_class))
    elif probs:
        numeric_probs = [v for v in (_num(x) for x in probs.values()) if v is not None]
        if numeric_probs:
            confidence = max(numeric_probs)

    acc = _num(info.get("accuracy"))
    macro_f1 = _num(info.get("macro_f1"))
    bal_acc = _num(info.get("balanced_accuracy"))

    interp_parts = []
    if predicted_class:
        interp_parts.append(f"Model classifies fundamental profile as '{predicted_class}'.")
    if confidence is not None:
        interp_parts.append(f"Class probability is {confidence:.2f}%.")
    if acc is not None:
        interp_parts.append(f"Reported model accuracy is {acc:.2f}%.")

    return {
        "key": "fundamental_ml",
        "title": "Fundamental ML Analysis",
        "status": status,
        "reason": reason,
        "model_name": info.get("model_name"),
        "model_version": info.get("version"),
        "training_period": info.get("training_period"),
        "testing_period": info.get("testing_period"),
        "reporting_period": d.get("reporting_period"),
        "prediction_date": meta.get("retrieved_at"),
        "predicted_class": predicted_class,
        "probabilities": probs,
        "confidence_score": confidence,
        "metrics": {
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "macro_f1": macro_f1,
            "per_class_metrics": info.get("per_class_metrics"),
            "baseline_comparison": info.get("baseline_comparison"),
        },
        "normalized_features": _as_dict(d.get("normalized_features")),
        "financial_data": _as_dict(d.get("financial_data")),
        "limitations": [
            "Model predictions depend on Yahoo Finance annual statement coverage and mapping.",
            "Historical classification performance does not guarantee future equity returns.",
        ],
        "interpretation": " ".join(interp_parts) if interp_parts else "Fundamental ML prediction generated.",
    }


def _normalize_technical(raw: Any, status: str, reason: str | None) -> dict[str, Any]:
    d = _as_dict(raw)
    ind = _as_dict(d.get("indicators"))
    if not d or (status != "Completed" and not ind):
        return {
            "key": "technical",
            "title": "Technical Analysis",
            "status": status,
            "reason": reason,
            "latest_date": None,
            "indicators": {},
            "conditions": [],
            "ml_analysis": {},
            "historical_data": [],
            "trend_direction": None,
            "trading_signal": None,
            "interpretation": reason or "Technical analysis data is unavailable.",
        }

    conditions = _as_list(d.get("technical_conditions"))
    ml_tech = _as_dict(d.get("ml_analysis"))
    hist = _as_list(d.get("historical_data"))

    close = _num(ind.get("close"))
    sma20 = _num(ind.get("sma20"))
    sma50 = _num(ind.get("sma50"))
    sma200 = _num(ind.get("sma200"))
    rsi = _num(ind.get("rsi14"))
    macd = _num(ind.get("macd"))
    macd_signal = _num(ind.get("macd_signal"))

    trend = None
    if close is not None and sma50 is not None and sma200 is not None:
        if close > sma50 > sma200:
            trend = "Bullish"
        elif close < sma50 < sma200:
            trend = "Bearish"
        else:
            trend = "Mixed / Consolidating"
    elif close is not None and sma20 is not None:
        trend = "Above 20-Day SMA" if close > sma20 else "Below 20-Day SMA"

    signal = None
    if rsi is not None and macd is not None and macd_signal is not None:
        if rsi > 70:
            signal = "Overbought Watch"
        elif rsi < 30:
            signal = "Oversold Watch"
        elif macd > macd_signal and (trend == "Bullish" or (sma20 and close and close > sma20)):
            signal = "Constructive Momentum"
        elif macd < macd_signal and trend == "Bearish":
            signal = "Weak Momentum"
        else:
            signal = "Neutral"

    notes = []
    if close is not None:
        notes.append(f"Latest close is {close:.2f}.")
    if trend:
        notes.append(f"Trend structure is {trend}.")
    if rsi is not None:
        notes.append(f"RSI(14) is {rsi:.2f}.")
    if macd is not None and macd_signal is not None:
        notes.append(f"MACD ({macd:.4f}) is {'above' if macd >= macd_signal else 'below'} signal ({macd_signal:.4f}).")

    return {
        "key": "technical",
        "title": "Technical Analysis",
        "status": status,
        "reason": reason,
        "latest_date": d.get("latest_date"),
        "period": d.get("period"),
        "interval": d.get("interval"),
        "indicators": {
            "close": close,
            "sma20": sma20,
            "sma50": sma50,
            "sma200": sma200,
            "ema20": _num(ind.get("ema20")),
            "ema50": _num(ind.get("ema50")),
            "rsi14": rsi,
            "macd": macd,
            "macd_signal": macd_signal,
            "macd_histogram": _num(ind.get("macd_histogram")),
            "historical_volatility_20d": _num(ind.get("historical_volatility_20d")),
        },
        "conditions": conditions,
        "ml_analysis": ml_tech,
        "historical_data": hist[-120:] if hist else [],
        "trend_direction": trend,
        "trading_signal": signal,
        "metadata": _as_dict(d.get("metadata")),
        "interpretation": " ".join(notes) if notes else "Technical indicators computed.",
    }


def _normalize_news(raw: Any, status: str, reason: str | None) -> dict[str, Any]:
    d = _as_dict(raw)
    articles = _as_list(d.get("news") or d.get("articles"))
    if not d or (status != "Completed" and not articles):
        return {
            "key": "news",
            "title": "News & Sentiment Analysis",
            "status": status,
            "reason": reason,
            "articles": [],
            "article_count": 0,
            "sentiment_counts": {"positive": 0, "neutral": 0, "negative": 0},
            "overall_sentiment": None,
            "overall_sentiment_score": None,
            "method": d.get("method"),
            "interpretation": reason or "No news articles were available from the provider.",
        }

    counts = _as_dict(d.get("sentiment_counts"))
    if not counts and articles:
        counts = {
            "positive": sum(1 for a in articles if isinstance(a, dict) and a.get("sentiment") == "positive"),
            "neutral": sum(1 for a in articles if isinstance(a, dict) and a.get("sentiment") == "neutral"),
            "negative": sum(1 for a in articles if isinstance(a, dict) and a.get("sentiment") == "negative"),
        }

    overall = d.get("overall_sentiment")
    score = _num(d.get("overall_sentiment_score"))
    count = d.get("news_count") or d.get("article_count") or len(articles)

    interp = (
        f"Analyzed {count} retrieved articles using {d.get('method') or 'VADER'}. "
        f"Overall sentiment is {overall or 'unavailable'}"
        + (f" (mean compound score {score:.4f})." if score is not None else ".")
    )

    return {
        "key": "news",
        "title": "News & Sentiment Analysis",
        "status": status,
        "reason": reason,
        "articles": articles,
        "article_count": count,
        "sentiment_counts": counts,
        "overall_sentiment": overall,
        "overall_sentiment_score": score,
        "method": d.get("method") or "VADER",
        "note": d.get("note"),
        "interpretation": interp,
    }


def _normalize_risk(raw: Any, status: str, reason: str | None) -> dict[str, Any]:
    d = _as_dict(raw)
    rm = _as_dict(d.get("risk_metrics"))
    rc = _as_dict(d.get("risk_classification"))
    if not d or (status != "Completed" and not rm):
        return {
            "key": "risk",
            "title": "Risk Analysis",
            "status": status,
            "reason": reason,
            "metrics": {},
            "classification": {},
            "value_at_risk": {},
            "beta_analysis": {},
            "financial_risks": {},
            "sector_risks": {},
            "drawdown_history": [],
            "risk_summary": [],
            "limitations": [],
            "interpretation": reason or "Risk analysis data is unavailable.",
        }

    summary_lines = [str(x) for x in _as_list(d.get("risk_summary"))]
    return {
        "key": "risk",
        "title": "Risk Analysis",
        "status": status,
        "reason": reason,
        "latest_date": d.get("latest_date"),
        "metrics": {
            "annualized_volatility_percent": _num(rm.get("annualized_volatility_percent")),
            "maximum_drawdown_percent": _num(rm.get("maximum_drawdown_percent")),
            "current_drawdown_percent": _num(rm.get("current_drawdown_percent")),
            "daily_var_95_percent": _num(rm.get("daily_var_95_percent")),
            "cvar_95_percent": _num(rm.get("cvar_95_percent")) or _num(_as_dict(d.get("value_at_risk")).get("cvar_95_percent")),
            "beta": _num(rm.get("beta")),
            "rolling_20d_volatility_percent": _num(rm.get("rolling_20_day_volatility_percent")),
            "rolling_60d_volatility_percent": _num(rm.get("rolling_60_day_volatility_percent")),
        },
        "classification": {
            "level": rc.get("level"),
            "composite_score": _num(rc.get("composite_score")),
            "composite_level": rc.get("composite_level"),
            "method": rc.get("method"),
        },
        "risk_components": _as_dict(d.get("risk_components")),
        "value_at_risk": _as_dict(d.get("value_at_risk")),
        "beta_analysis": _as_dict(d.get("beta_analysis")),
        "financial_risks": _as_dict(d.get("financial_risks")),
        "sector_risks": _as_dict(d.get("sector_risks")),
        "alternative_scenarios": _as_dict(d.get("alternative_scenarios")),
        "drawdown_history": _as_list(d.get("drawdown_history"))[-180:],
        "rolling_volatility_history": _as_list(d.get("rolling_volatility_history"))[-180:],
        "returns_history": _as_list(d.get("returns_history"))[-180:],
        "return_distribution": _as_list(d.get("return_distribution")),
        "benchmark_comparison": _as_list(d.get("benchmark_comparison"))[-180:],
        "risk_summary": summary_lines,
        "data_quality": _as_dict(d.get("data_quality")),
        "limitations": [str(x) for x in _as_list(d.get("uncertainty_and_limitations"))],
        "interpretation": " ".join(summary_lines) if summary_lines else "Historical risk profile evaluated.",
    }


def _normalize_har_rv(raw: Any, status: str, reason: str | None) -> dict[str, Any]:
    d = _as_dict(raw)
    if not d or status != "Completed":
        return {
            "key": "har_rv",
            "title": "HAR-RV Volatility Analysis",
            "status": status,
            "reason": reason or d.get("reason"),
            "model": d.get("model") or "HAR-RV",
            "forecast_horizon_days": d.get("forecast_horizon_days"),
            "forecast_daily_variance_average": None,
            "annualized_volatility_percent": None,
            "latest_data_date": d.get("latest_data_date"),
            "features": _as_dict(d.get("features")),
            "note": d.get("note"),
            "interpretation": reason or d.get("reason") or "HAR-RV volatility forecast is unavailable.",
        }

    ann_vol = _num(d.get("annualized_volatility_percent"))
    pred_var = _num(d.get("forecast_daily_variance_average"))
    features = _as_dict(d.get("features"))
    interp = (
        f"HAR-RV forecasts {d.get('forecast_horizon_days', 5)}-day average annualized volatility of "
        f"{ann_vol:.2f}%." if ann_vol is not None else "HAR-RV volatility forecast generated."
    )
    return {
        "key": "har_rv",
        "title": "HAR-RV Volatility Analysis",
        "status": status,
        "reason": reason,
        "model": d.get("model") or "HAR-RV",
        "forecast_horizon_days": d.get("forecast_horizon_days"),
        "forecast_type": d.get("forecast_type"),
        "forecast_daily_variance_average": pred_var,
        "annualized_volatility_percent": ann_vol,
        "latest_data_date": d.get("latest_data_date"),
        "features": {
            "rv_daily": _num(features.get("RV_Daily")),
            "rv_weekly": _num(features.get("RV_Weekly")),
            "rv_monthly": _num(features.get("RV_Monthly")),
        },
        "data_source": d.get("data_source"),
        "note": d.get("note"),
        "interpretation": interp,
    }


def normalize_research_task(task: Any) -> dict[str, Any]:
    """Normalize a ResearchTask ORM object or dict into a canonical report dict."""
    if isinstance(task, dict):
        task_id = task.get("task_id")
        ticker = task.get("ticker")
        market = task.get("market")
        requested_period = task.get("requested_period")
        task_status = task.get("status")
        created_at = task.get("created_at")
        completed_at = task.get("completed_at")
        raw_report = task.get("report") if task.get("report") is not None else task.get("result")
    else:
        task_id = getattr(task, "task_id", None)
        ticker = getattr(task, "ticker", None)
        market = getattr(task, "market", None)
        requested_period = getattr(task, "requested_period", None)
        task_status = getattr(task, "status", None)
        created_at = getattr(task, "created_at", None)
        completed_at = getattr(task, "completed_at", None)
        raw_report = getattr(task, "report", None)
        if raw_report is None:
            raw_report = getattr(task, "result", None)

    report = _as_dict(raw_report)
    agent_statuses_raw = _as_dict(report.get("agent_statuses") or report.get("statuses"))

    # Handle legacy tasks that only stored {"symbol": ..., "period": ..., "summary": ...}
    legacy_summary = _as_dict(report.get("summary")) if "summary" in report and not any(
        k in report for k in ("fundamental_analysis", "technical_analysis", "risk_analysis")
    ) else {}

    normalized_agents: dict[str, dict[str, Any]] = {}
    for key, _title, aliases in AGENT_DEFINITIONS:
        raw_agent = _first_non_null(report, aliases)
        raw_status = None
        for s_key in STATUS_ALIASES.get(key, (key,)):
            if s_key in agent_statuses_raw:
                raw_status = agent_statuses_raw[s_key]
                break

        status, reason = _normalize_status(raw_status, raw_agent, task_status)

        if key == "fundamental":
            normalized_agents[key] = _normalize_fundamental(raw_agent, status, reason)
        elif key == "fundamental_ml":
            normalized_agents[key] = _normalize_fundamental_ml(raw_agent, status, reason)
        elif key == "technical":
            normalized_agents[key] = _normalize_technical(raw_agent, status, reason)
        elif key == "news":
            normalized_agents[key] = _normalize_news(raw_agent, status, reason)
        elif key == "risk":
            normalized_agents[key] = _normalize_risk(raw_agent, status, reason)
        elif key == "har_rv":
            normalized_agents[key] = _normalize_har_rv(raw_agent, status, reason)

    fund = normalized_agents["fundamental"]
    tech = normalized_agents["technical"]
    news = normalized_agents["news"]
    risk = normalized_agents["risk"]
    ml = normalized_agents["fundamental_ml"]
    har = normalized_agents["har_rv"]

    company_overview = _as_dict(report.get("company_overview"))
    company_name = (
        company_overview.get("company_name")
        or fund.get("company_name")
        or ticker
    )
    sector = company_overview.get("sector") or fund.get("sector")
    industry = company_overview.get("industry") or fund.get("industry")
    market_cap = _num(company_overview.get("market_cap")) or fund.get("market_cap")
    currency = company_overview.get("currency") or fund.get("currency")
    business_desc = company_overview.get("business_description") or fund.get("business_description")

    conflicts = _as_list(report.get("conflicts") or report.get("conflicting_findings"))
    validation = _as_dict(report.get("validation"))
    limitations = [str(x) for x in _as_list(report.get("limitations"))]
    sources = _as_dict(report.get("sources"))
    agent_errors = _as_dict(report.get("agent_errors"))

    completed_count = sum(1 for a in normalized_agents.values() if a["status"] == "Completed")
    failed_agents = [a["title"] for a in normalized_agents.values() if a["status"] == "Failed"]
    unavailable_agents = [a["title"] for a in normalized_agents.values() if a["status"] == "Unavailable"]

    # Build positive / negative / risk bullets strictly from observed data
    positive_factors = []
    negative_factors = []
    key_risks = []

    fm = fund.get("metrics") or {}
    if fm.get("revenue_growth_percent") is not None:
        if fm["revenue_growth_percent"] > 0:
            positive_factors.append(f"Positive revenue growth ({fm['revenue_growth_percent']:.2f}%).")
        else:
            negative_factors.append(f"Negative revenue growth ({fm['revenue_growth_percent']:.2f}%).")
    if fm.get("profit_margin_percent") is not None:
        if fm["profit_margin_percent"] > 0:
            positive_factors.append(f"Positive net profit margin ({fm['profit_margin_percent']:.2f}%).")
        else:
            negative_factors.append(f"Negative net profit margin ({fm['profit_margin_percent']:.2f}%).")
    if tech.get("trend_direction") == "Bullish":
        positive_factors.append("Technical price structure is in a bullish alignment (Close > SMA50 > SMA200).")
    elif tech.get("trend_direction") == "Bearish":
        negative_factors.append("Technical price structure is in a bearish alignment (Close < SMA50 < SMA200).")
    if news.get("overall_sentiment") == "positive":
        positive_factors.append("Retrieved news sentiment is overall positive.")
    elif news.get("overall_sentiment") == "negative":
        negative_factors.append("Retrieved news sentiment is overall negative.")

    rm = risk.get("metrics") or {}
    if rm.get("annualized_volatility_percent") is not None:
        key_risks.append(f"Annualized historical volatility: {rm['annualized_volatility_percent']:.2f}%.")
    if rm.get("maximum_drawdown_percent") is not None:
        key_risks.append(f"Maximum historical drawdown: {rm['maximum_drawdown_percent']:.2f}%.")
    if (risk.get("classification") or {}).get("level"):
        key_risks.append(f"Historical risk classification: {risk['classification']['level']}.")

    # Embed Fundamental ML inside Fundamental and HAR-RV inside Risk for the 5-agent architecture
    # while preserving top-level keys for legacy 6-agent compatibility.
    fund["ml_prediction"] = ml
    risk["har_rv_volatility"] = har

    specialist_keys = ("fundamental", "technical", "risk", "news")
    completed_specialists = sum(
        1 for k in specialist_keys if normalized_agents[k]["status"] == "Completed"
    )

    if legacy_summary and completed_count == 0:
        overall_conclusion = (
            f"This is a legacy research record for {ticker}. Detailed structured outputs were not "
            "stored in this record; re-run research to populate full multi-agent analytics."
        )
    else:
        overall_conclusion = (
            f"Supervisor consolidated {completed_specialists} of 4 specialist agents (5-agent architecture) for {company_name} ({ticker}). "
            f"Fundamental outlook: {fund['status']}; Technical trend: {tech.get('trend_direction') or tech['status']}; "
            f"News sentiment: {news.get('overall_sentiment') or news['status']}; "
            f"Risk level: {(risk.get('classification') or {}).get('level') or risk['status']}."
        )

    created_iso = created_at.isoformat() if hasattr(created_at, "isoformat") else created_at
    completed_iso = completed_at.isoformat() if hasattr(completed_at, "isoformat") else completed_at
    generated_at = report.get("generated_at") or completed_iso or created_iso or datetime.now(timezone.utc).isoformat()

    return {
        "header": {
            "task_id": task_id,
            "ticker": ticker,
            "symbol": report.get("symbol") or ticker,
            "company_name": company_name,
            "market": market,
            "requested_period": requested_period,
            "status": task_status or report.get("status") or "Unknown",
            "generated_at": generated_at,
            "created_at": created_iso,
            "completed_at": completed_iso,
            "workflow": report.get("workflow") or "LangGraph Supervisor",
        },
        "company_overview": {
            "company_name": company_name,
            "ticker": ticker,
            "market": market,
            "sector": sector,
            "industry": industry,
            "market_cap": market_cap,
            "currency": currency,
            "business_description": business_desc,
        },
        "executive_summary": {
            "overall_conclusion": overall_conclusion,
            "fundamental_outlook": fund.get("interpretation"),
            "fundamental_ml_prediction": ml.get("predicted_class") or ml.get("status"),
            "technical_outlook": tech.get("interpretation"),
            "sentiment_outlook": news.get("interpretation"),
            "risk_outlook": risk.get("interpretation"),
            "har_rv_outlook": har.get("interpretation"),
            "completed_agent_count": completed_count,
            "total_agent_count": 6,
            "completed_specialist_count": completed_specialists,
            "total_specialist_count": 4,
            "architecture": "five_agent",
            "legacy_summary": legacy_summary if legacy_summary else None,
        },
        "agents": normalized_agents,
        "consolidated_conclusion": {
            "conflicts": conflicts,
            "positive_factors": positive_factors,
            "negative_factors": negative_factors,
            "key_risks": key_risks,
            "overall_assessment": overall_conclusion,
        },
        "data_quality": {
            "validation": validation,
            "failed_agents": failed_agents,
            "unavailable_agents": unavailable_agents,
            "agent_errors": agent_errors,
            "limitations": limitations or [
                "Missing or unavailable agent outputs are never fabricated.",
                "Historical performance and model estimates do not guarantee future returns.",
            ],
            "sources": sources,
            "last_updated": generated_at,
        },
        "raw_report": report,
    }
