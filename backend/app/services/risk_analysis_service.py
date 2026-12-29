"""Risk analysis service for the multi-agent stock research workflow.

Calculates historical market risk and, when upstream agent data is supplied,
adds evidence-based financial, sector and cross-agent risk observations.
Unavailable inputs remain explicitly unavailable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.stock_data_service import fetch_stock_data, validate_symbol


BENCHMARKS = {"NSE": "^NSEI", "BSE": "^BSESN", "US": "^GSPC"}
TRADING_DAYS = 252
INDIAN_STOCKS = {
    "INFY", "TCS", "WIPRO", "HCLTECH", "TECHM", "RELIANCE",
    "ICICIBANK", "HDFCBANK", "SBIN", "LT", "ITC", "BHARTIARTL",
    "AXISBANK", "KOTAKBANK", "MARUTI", "TATAMOTORS", "TATASTEEL",
    "SUNPHARMA", "BAJFINANCE", "ASIANPAINT", "NTPC", "POWERGRID",
    "ONGC", "ULTRACEMCO", "TITAN", "ADANIENT", "ADANIPORTS",
}


def get_benchmark(symbol):
    symbol = symbol.upper().strip()
    if symbol.endswith(".NS") or symbol in INDIAN_STOCKS:
        return BENCHMARKS["NSE"]
    if symbol.endswith(".BO"):
        return BENCHMARKS["BSE"]
    if symbol.endswith((".NASDAQ", ".NYSE")):
        return BENCHMARKS["US"]
    return None


def get_close_prices(data):
    if data is None or data.empty:
        raise ValueError("Historical price data is unavailable.")
    col = next((c for c in data.columns if str(c).lower() == "close"), None)
    if col is None:
        raise ValueError("Close price column is missing.")
    close = pd.to_numeric(data[col], errors="coerce")
    close = close.replace([np.inf, -np.inf], np.nan).dropna()
    close = close[close > 0]
    if len(close) < 30:
        raise ValueError("At least 30 valid trading days are required for risk analysis.")
    return close


def calculate_returns(close):
    returns = close.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    if len(returns) < 20:
        raise ValueError("Insufficient return data for risk calculations.")
    return returns


def calculate_maximum_drawdown(close):
    running_peak = close.cummax()
    drawdown = (close / running_peak) - 1
    return {
        "maximum_drawdown_percent": round(abs(float(drawdown.min())) * 100, 2),
        "current_drawdown_percent": round(float(drawdown.iloc[-1]) * 100, 2),
        "series": drawdown,
    }


def calculate_var(returns):
    historical_var = float(returns.quantile(0.05))
    tail_returns = returns[returns <= historical_var]
    cvar = float(tail_returns.mean()) if not tail_returns.empty else historical_var
    return {
        "confidence_level": "95%",
        "daily_var_percent": round(abs(historical_var) * 100, 2),
        "var_threshold_percent": round(historical_var * 100, 3),
        "cvar_95_percent": round(abs(cvar) * 100, 2),
        "method": "Historical Simulation",
        "interpretation": (
            "Historical daily loss threshold estimated from the worst 5% "
            "of observed daily returns. This is not a guaranteed loss limit."
        ),
    }


def calculate_beta(stock_returns, benchmark_returns):
    aligned = pd.concat(
        [stock_returns.rename("stock"), benchmark_returns.rename("benchmark")],
        axis=1, join="inner",
    ).dropna()
    if len(aligned) < 30:
        return {"beta": None, "status": "Unavailable",
                "reason": "Insufficient overlapping stock and benchmark returns."}
    variance = aligned["benchmark"].var()
    if not np.isfinite(variance) or variance == 0:
        return {"beta": None, "status": "Unavailable",
                "reason": "Benchmark return variance is zero or unavailable."}
    beta = float(aligned["stock"].cov(aligned["benchmark"]) / variance)
    if not np.isfinite(beta):
        return {"beta": None, "status": "Unavailable",
                "reason": "Beta calculation returned an invalid value."}
    return {
        "beta": round(beta, 3), "status": "Available",
        "observations": int(len(aligned)),
        "interpretation": "Historical benchmark sensitivity; not a prediction.",
    }


def classify_risk(volatility, maximum_drawdown):
    if volatility is None or maximum_drawdown is None:
        return "Unavailable"
    if volatility >= 40 or maximum_drawdown >= 30:
        return "High"
    if volatility >= 20 or maximum_drawdown >= 15:
        return "Moderate"
    return "Low"


def _number(value):
    try:
        result = float(value)
        return result if np.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _find_number(data, paths):
    for path in paths:
        current = data
        for key in path:
            if not isinstance(current, dict) or key not in current:
                current = None
                break
            current = current[key]
        result = _number(current)
        if result is not None:
            return result
    return None


def _financial_risks(fundamental):
    if not isinstance(fundamental, dict) or not fundamental:
        return {
            "status": "Unavailable",
            "observations": [],
            "reason": "Fundamental analysis was not supplied.",
        }

    observations = []
    margin = _find_number(fundamental, [
        ("profitability", "profit_margin_percent"),
        ("profitability", "operating_margin_percent"),
    ])
    debt_equity = _find_number(fundamental, [
        ("financial_stability", "debt_to_equity"),
        ("financial_stability", "debt_to_equity_ratio"),
        ("financial_stability", "debt_to_equity_percent"),
        ("balance_sheet", "debt_to_equity"),
    ])
    current_ratio = _find_number(fundamental, [
        ("financial_stability", "current_ratio"),
        ("liquidity", "current_ratio"),
    ])

    if margin is not None and margin < 0:
        observations.append({"risk": "Negative profitability margin",
                             "evidence": {"margin_percent": margin}})
    if debt_equity is not None and debt_equity > 2:
        observations.append({"risk": "Elevated debt-to-equity ratio",
                             "evidence": {"debt_to_equity": debt_equity}})
    if current_ratio is not None and current_ratio < 1:
        observations.append({"risk": "Current ratio below 1",
                             "evidence": {"current_ratio": current_ratio}})

    available = any(x is not None for x in (margin, debt_equity, current_ratio))
    return {
        "status": "Available" if available else "Partially available",
        "observations": observations,
        "metrics": {
            "profit_margin_percent": margin,
            "debt_to_equity": debt_equity,
            "current_ratio": current_ratio,
        },
        "note": "Only metrics present in the supplied fundamental result are evaluated.",
    }


def _sector_risks(fundamental, news):
    profile = fundamental.get("company_profile", {}) if isinstance(fundamental, dict) else {}
    sector = (fundamental.get("sector") if isinstance(fundamental, dict) else None)
    industry = (fundamental.get("industry") if isinstance(fundamental, dict) else None)
    if isinstance(profile, dict):
        sector = sector or profile.get("sector")
        industry = industry or profile.get("industry")
    news_events = []
    if isinstance(news, dict):
        for article in news.get("news", news.get("articles", [])) or []:
            if not isinstance(article, dict):
                continue
            events = article.get("events") or []
            if events:
                news_events.append({
                    "title": article.get("title"),
                    "events": events,
                    "link": article.get("link") or article.get("url"),
                    "date": article.get("date") or article.get("published"),
                })
    return {
        "status": "Available" if sector or industry or news_events else "Unavailable",
        "sector": sector,
        "industry": industry,
        "evidence_based_news_events": news_events,
        "note": (
            "No sector-specific regulatory, legal or M&A risk is asserted "
            "without supporting company or news evidence."
        ),
    }


def _cross_agent_findings(fundamental, technical, news):
    findings = []
    if not isinstance(technical, dict):
        return findings
    conditions = technical.get("technical_conditions") or []
    tech_text = " ".join(
        f"{item.get('status', '')} {item.get('description', '')}"
        for item in conditions if isinstance(item, dict)
    ).lower()
    sentiment = str((news or {}).get("overall_sentiment", "")).lower()
    profitability = (fundamental or {}).get("profitability", {})
    margin = _number(profitability.get("profit_margin_percent")) if isinstance(profitability, dict) else None

    bullish = any(word in tech_text for word in ("bullish", "upward", "positive"))
    bearish = any(word in tech_text for word in ("bearish", "downward", "negative"))
    if margin is not None and margin < 0 and bullish:
        findings.append({
            "type": "fundamental_technical_disagreement",
            "severity": "Review",
            "description": "Negative profit margin contrasts with positive technical signals.",
            "evidence": {"profit_margin_percent": margin, "technical_conditions": conditions},
        })
    elif margin is not None and margin > 0 and bearish:
        findings.append({
            "type": "fundamental_technical_disagreement",
            "severity": "Review",
            "description": "Positive profit margin contrasts with negative technical signals.",
            "evidence": {"profit_margin_percent": margin, "technical_conditions": conditions},
        })
    if (bullish and sentiment == "negative") or (bearish and sentiment == "positive"):
        findings.append({
            "type": "technical_news_disagreement",
            "severity": "Review",
            "description": "Technical signals and news sentiment indicate different directions.",
            "evidence": {"technical_conditions": conditions, "news_sentiment": sentiment},
        })
    return findings


def _scenario_analysis(last_price, annualized_volatility):
    if last_price is None or annualized_volatility is None:
        return {"status": "Unavailable", "reason": "Price or volatility data is missing."}
    # One-month sensitivity range using 21 trading days and a one-standard-
    # deviation move. Scenarios are illustrative, not probability forecasts.
    monthly_sigma = (annualized_volatility / 100) * np.sqrt(21 / TRADING_DAYS)
    move = float(last_price) * monthly_sigma
    return {
        "status": "Illustrative sensitivity analysis",
        "horizon": "1 month (21 trading days)",
        "baseline_price": round(float(last_price), 2),
        "scenarios": [
            {"name": "Downside sensitivity", "price": round(float(last_price) - move, 2),
             "change_percent": round(-monthly_sigma * 100, 2)},
            {"name": "Range-bound reference", "price": round(float(last_price), 2),
             "change_percent": 0.0},
            {"name": "Upside sensitivity", "price": round(float(last_price) + move, 2),
             "change_percent": round(monthly_sigma * 100, 2)},
        ],
        "assumption": "Symmetric one-standard-deviation move from annualized historical volatility.",
        "probabilities": None,
        "warning": "These are not ML forecasts or assigned-probability outcomes.",
    }


def _composite_risk(volatility, max_drawdown, financial, conflicts, missing_fields):
    components = {}

    if volatility is not None and max_drawdown is not None:
        market_score = min(100.0, (min(volatility, 60) / 60 * 50)
                           + (min(max_drawdown, 60) / 60 * 50))
        components["market_volatility_drawdown"] = {
            "weight_percent": 35, "score": round(market_score, 1), "status": "Available"
        }
    else:
        components["market_volatility_drawdown"] = {
            "weight_percent": 35, "score": None, "status": "Unavailable"
        }

    financial_observations = financial.get("observations", [])
    financial_status = financial.get("status")
    if financial_status == "Available":
        financial_score = min(100.0, len(financial_observations) * 30.0)
        components["financial_sector"] = {
            "weight_percent": 25, "score": round(financial_score, 1),
            "status": "Available",
        }
    else:
        components["financial_sector"] = {
            "weight_percent": 25, "score": None, "status": "Unavailable"
        }

    conflict_score = min(100.0, len(conflicts) * 35.0)
    components["cross_agent_conflicts"] = {
        "weight_percent": 20, "score": round(conflict_score, 1),
        "status": "Available" if conflicts is not None else "Unavailable",
    }

    data_score = min(100.0, len(missing_fields) * 20.0)
    components["data_gaps_staleness"] = {
        "weight_percent": 20, "score": round(data_score, 1),
        "status": "Available",
    }

    available = [(v["weight_percent"], v["score"]) for v in components.values()
                 if v["score"] is not None]
    if not available:
        return {"score": None, "level": "Unavailable", "components": components}
    weighted = sum(weight * score for weight, score in available) / sum(
        weight for weight, _ in available
    )
    level = "High" if weighted >= 65 else "Moderate" if weighted >= 35 else "Low"
    return {
        "score": round(weighted, 1),
        "level": level,
        "components": components,
        "method": "Weighted available components; weights renormalized when evidence is unavailable.",
    }


def run_risk_analysis(
    symbol,
    period="1y",
    interval="1d",
    fundamental_result=None,
    technical_result=None,
    news_result=None,
):
    symbol = validate_symbol(symbol)
    stock_data = fetch_stock_data(symbol=symbol, period=period, interval=interval)
    close = get_close_prices(stock_data)
    returns = calculate_returns(close)

    annualized_volatility = float(returns.std() * np.sqrt(TRADING_DAYS) * 100)
    if not np.isfinite(annualized_volatility):
        raise ValueError("Unable to calculate historical volatility.")

    drawdown = calculate_maximum_drawdown(close)
    drawdown_series = drawdown.pop("series")
    var_result = calculate_var(returns)

    rolling_20 = returns.rolling(20).std() * np.sqrt(TRADING_DAYS) * 100
    rolling_60 = returns.rolling(60).std() * np.sqrt(TRADING_DAYS) * 100

    benchmark_symbol = get_benchmark(symbol)
    beta_result = {"beta": None, "status": "Unavailable",
                   "reason": "No benchmark mapping is available for this symbol."}
    benchmark_comparison = []
    if benchmark_symbol:
        try:
            benchmark_data = fetch_stock_data(
                symbol=benchmark_symbol, period=period, interval=interval
            )
            benchmark_returns = calculate_returns(get_close_prices(benchmark_data))
            beta_result = calculate_beta(returns, benchmark_returns)
            aligned = pd.concat(
                [returns.rename("stock"), benchmark_returns.rename("benchmark")],
                axis=1, join="inner",
            ).dropna().tail(180)
            if not aligned.empty:
                stock_cum = ((1 + aligned["stock"]).cumprod() - 1) * 100
                bench_cum = ((1 + aligned["benchmark"]).cumprod() - 1) * 100
                for idx in aligned.index:
                    benchmark_comparison.append({
                        "date": str(idx)[:10],
                        "stock_return_percent": round(float(aligned.loc[idx, "stock"]) * 100, 3),
                        "benchmark_return_percent": round(float(aligned.loc[idx, "benchmark"]) * 100, 3),
                        "stock_cumulative_percent": round(float(stock_cum.loc[idx]), 2),
                        "benchmark_cumulative_percent": round(float(bench_cum.loc[idx]), 2),
                    })
        except Exception as exc:
            beta_result = {"beta": None, "status": "Unavailable", "reason": str(exc)}

    max_drawdown = drawdown["maximum_drawdown_percent"]
    historical_level = classify_risk(annualized_volatility, max_drawdown)
    financial = _financial_risks(fundamental_result)
    sector = _sector_risks(fundamental_result or {}, news_result or {})
    conflicts = _cross_agent_findings(
        fundamental_result or {}, technical_result or {}, news_result or {}
    )

    missing_fields = []
    if fundamental_result is None:
        missing_fields.append("Fundamental analysis not supplied")
    if technical_result is None:
        missing_fields.append("Technical analysis not supplied")
    if news_result is None:
        missing_fields.append("News sentiment analysis not supplied")
    if financial.get("status") != "Available":
        missing_fields.append("Financial risk metrics incomplete")

    composite = _composite_risk(
        annualized_volatility, max_drawdown, financial, conflicts, missing_fields
    )

    last_price = _number(close.iloc[-1])
    risk_summary = [
        f"Annualized historical volatility: {annualized_volatility:.2f}%.",
        f"Maximum historical drawdown: {max_drawdown:.2f}%.",
        f"Historical risk category: {historical_level}.",
    ]
    if conflicts:
        risk_summary.append(f"{len(conflicts)} cross-agent disagreement(s) require review.")

    data_quality = {
        "status": "Complete" if not missing_fields else "Partial",
        "last_market_data_date": str(close.index[-1]),
        "price_observations": int(len(close)),
        "return_observations": int(len(returns)),
        "missing_information": missing_fields,
        "warnings": (
            ["Financial or upstream agent data is incomplete."]
            if missing_fields else []
        ),
    }

    rolling_df = pd.DataFrame({
        "vol_20d": rolling_20,
        "vol_60d": rolling_60,
    }).dropna(how="all").tail(252)
    rolling_volatility_history = [
        {
            "date": str(idx)[:10],
            "vol_20d": round(float(row["vol_20d"]), 2) if pd.notna(row["vol_20d"]) else None,
            "vol_60d": round(float(row["vol_60d"]), 2) if pd.notna(row["vol_60d"]) else None,
        }
        for idx, row in rolling_df.iterrows()
    ]

    returns_pct = returns * 100
    returns_history = [
        {"date": str(idx)[:10], "return_percent": round(float(val), 3)}
        for idx, val in returns_pct.tail(252).items()
    ]

    counts, bin_edges = np.histogram(returns_pct.values, bins=20)
    return_distribution = [
        {
            "bin_label": f"{bin_edges[i]:.1f}%",
            "bin_start": round(float(bin_edges[i]), 2),
            "bin_end": round(float(bin_edges[i + 1]), 2),
            "count": int(counts[i]),
        }
        for i in range(len(counts))
    ]

    return {
        "symbol": symbol,
        "analysis_type": "Risk Analysis",
        "period": period,
        "interval": interval,
        "latest_date": str(close.index[-1]),
        "risk_metrics": {
            "annualized_volatility_percent": round(annualized_volatility, 2),
            "maximum_drawdown_percent": max_drawdown,
            "current_drawdown_percent": drawdown["current_drawdown_percent"],
            "daily_var_95_percent": var_result["daily_var_percent"],
            "cvar_95_percent": var_result["cvar_95_percent"],
            "beta": beta_result.get("beta"),
            "rolling_20_day_volatility_percent": (
                round(float(rolling_20.dropna().iloc[-1]), 2)
                if not rolling_20.dropna().empty else None
            ),
            "rolling_60_day_volatility_percent": (
                round(float(rolling_60.dropna().iloc[-1]), 2)
                if not rolling_60.dropna().empty else None
            ),
        },
        "drawdown_history": [
            {"date": str(index), "drawdown_percent": round(float(value) * 100, 3)}
            for index, value in drawdown_series.items()
        ],
        "rolling_volatility_history": rolling_volatility_history,
        "returns_history": returns_history,
        "return_distribution": return_distribution,
        "benchmark_comparison": benchmark_comparison,
        "value_at_risk": var_result,
        "beta_analysis": {"benchmark": benchmark_symbol, **beta_result},
        "risk_classification": {
            "level": historical_level,
            "composite_score": composite["score"],
            "composite_level": composite["level"],
            "method": "Historical thresholds plus separately disclosed weighted evidence components.",
        },
        "risk_components": composite["components"],
        "financial_risks": financial,
        "sector_risks": sector,
        "conflicting_findings": conflicts,
        "alternative_scenarios": _scenario_analysis(last_price, annualized_volatility),
        "data_quality": data_quality,
        "risk_summary": risk_summary,
        "metadata": {
            "source": "Yahoo Finance",
            "observations": int(len(returns)),
            "trading_days_per_year": TRADING_DAYS,
        },
        "uncertainty_and_limitations": [
            "Risk metrics are based on historical market data and do not guarantee future risk.",
            "VaR is an estimate, not a maximum possible loss.",
            "One-month scenarios are symmetric volatility sensitivities, not forecasts or probabilities.",
            "Financial and sector observations depend on fields actually supplied by upstream agents.",
            "No unsupported regulatory, legal, M&A or sector event is inferred.",
            "Reliability and composite risk scores are evidence-based summaries, not investment ratings.",
        ],
    }
