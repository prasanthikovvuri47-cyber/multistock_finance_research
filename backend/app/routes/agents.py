from __future__ import annotations
from fastapi import APIRouter, HTTPException, Query
from app.services.fundamental_analysis_service import run_fundamental_analysis
from app.services.fundamental_ml_service import run_fundamental_ml_analysis
from app.services.technical_analysis_service import run_technical_analysis
from app.services.risk_analysis_service import run_risk_analysis
from app.services.news_sentiment_service import analyze_news_sentiment
from app.services.har_rv_service import run_har_rv_analysis
from app.services.supervisor_graph import run_supervised_research

router = APIRouter(prefix="/agents", tags=["Individual Research Agents"])

@router.get("/{symbol}/fundamental")
def fundamental(symbol: str):
    try: return run_fundamental_analysis(symbol.upper())
    except Exception as exc: raise HTTPException(502, f"Fundamental analysis failed: {exc}")

@router.get("/{symbol}/fundamental-ml")
def fundamental_ml(symbol: str):
    try: return run_fundamental_ml_analysis(symbol.upper())
    except Exception as exc: raise HTTPException(502, f"Fundamental ML unavailable: {exc}")

@router.get("/{symbol}/technical")
def technical(symbol: str, period: str = Query("1y"), interval: str = Query("1d")):
    try:
        result = run_technical_analysis(symbol.upper(), period, interval)
        data = result.get("historical_data")
        if hasattr(data, "reset_index"):
            result["historical_data"] = data.reset_index().replace({float("nan"): None}).to_dict("records")
        return result
    except Exception as exc: raise HTTPException(502, f"Technical analysis failed: {exc}")

@router.get("/{symbol}/news")
def news(symbol: str, limit: int = Query(10, ge=1, le=50)):
    try: return analyze_news_sentiment(symbol.upper(), limit)
    except Exception as exc: raise HTTPException(502, f"News retrieval failed: {exc}")

@router.get("/{symbol}/risk")
def risk(symbol: str, period: str = Query("1y"), interval: str = Query("1d")):
    try: return run_risk_analysis(symbol.upper(), period, interval)
    except Exception as exc: raise HTTPException(502, f"Risk analysis failed: {exc}")

@router.get("/{symbol}/har-rv")
def har_rv(symbol: str, period: str = Query("1y"), interval: str = Query("1d")):
    return run_har_rv_analysis(symbol.upper(), period, interval)

@router.get("/{symbol}/supervisor")
def supervisor(symbol: str, period: str = Query("1y"), interval: str = Query("1d")):
    try: return run_supervised_research(symbol=symbol.upper(), period=period, interval=interval)
    except Exception as exc: raise HTTPException(502, f"Supervisor workflow failed: {exc}")
