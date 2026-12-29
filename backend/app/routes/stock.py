
import math
import pandas as pd

from datetime import date, datetime, timezone

from fastapi import APIRouter, HTTPException, Query

from app.services.stock_data_service import (
    get_stock_analysis,
    search_companies,
    get_company_profile,
    get_financial_statements
)

from app.services.fundamental_analysis_service import (
    run_fundamental_analysis
)

from app.services.fundamental_ml_service import (
    run_fundamental_ml_analysis
)

from app.services.technical_analysis_service import (
    run_technical_analysis
)

from app.services.risk_analysis_service import (
    run_risk_analysis
)
from app.services.price_forecast_ml_service import (
    run_ml_price_forecast
)


router = APIRouter(
    prefix="/stocks",
    tags=["Stock Market"]
)


# ==========================================================
# HELPER: CONVERT PANDAS DATAFRAME INTO JSON RECORDS
# ==========================================================

def dataframe_to_records(data: pd.DataFrame) -> list:

    if data is None or data.empty:
        return []

    dataframe = data.copy()

    dataframe.index.name = dataframe.index.name or "Date"
    dataframe = dataframe.reset_index()

    records = []

    for record in dataframe.to_dict(orient="records"):

        clean_record = {}

        for key, value in record.items():

            if pd.isna(value):
                clean_record[key] = None

            elif isinstance(value, (pd.Timestamp, datetime, date)):
                clean_record[key] = value.isoformat()

            elif hasattr(value, "item"):
                clean_record[key] = value.item()

            else:
                clean_record[key] = value

        records.append(clean_record)

    return records


# ==========================================================
# 1. SEARCH COMPANIES
# ==========================================================

@router.get("/search")
def search_stock_companies(
    query: str = Query(min_length=1),
    market: str = Query(default="NSE"),
    max_results: int = Query(default=10, ge=1, le=25)
):

    try:

        results = search_companies(
            query=query,
            market=market,
            max_results=max_results
        )

        return {
            "query": query,
            "market": market.upper(),
            "source": "Yahoo Finance",
            "results_count": len(results),
            "results": results
        }

    except ValueError as error:

        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Company search failed: {str(error)}"
        )


# ==========================================================
# 2. FUNDAMENTAL ANALYSIS
# ==========================================================

@router.get("/{symbol}/fundamental-analysis")
def get_fundamental_analysis(symbol: str):

    try:
        return run_fundamental_analysis(symbol)

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Fundamental analysis failed: {str(error)}"
        )


# ==========================================================
# 3. FUNDAMENTAL ML PREDICTION
# ==========================================================

@router.get("/{symbol}/fundamental-ml-analysis")
def get_fundamental_ml_prediction(symbol: str):

    try:
        return run_fundamental_ml_analysis(symbol)

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=500,
            detail=f"ML model file not found: {str(error)}"
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Fundamental ML prediction failed: {str(error)}"
        )


# ==========================================================
# 4. TECHNICAL ANALYSIS AGENT + ML
# ==========================================================

@router.get("/{symbol}/technical-analysis")
def get_technical_analysis(
    symbol: str,
    period: str = Query(default="1y"),
    interval: str = Query(default="1d")
):

    try:

        result = run_technical_analysis(
            symbol=symbol,
            period=period,
            interval=interval
        )

        result["historical_data"] = dataframe_to_records(
            result["historical_data"]
        )

        return result

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=500,
            detail=f"Technical ML model file not found: {str(error)}"
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Technical analysis failed: {str(error)}"
        )


# ==========================================================
# 5. RISK ANALYSIS
# ==========================================================

@router.get("/{symbol}/risk-analysis")
def get_risk_analysis(
    symbol: str,
    period: str = Query(default="1y"),
    interval: str = Query(default="1d")
):

    try:

        return run_risk_analysis(
            symbol=symbol,
            period=period,
            interval=interval
        )

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Risk analysis failed: {str(error)}"
        )


# ==========================================================
# 6. HISTORICAL STOCK ANALYSIS
# ==========================================================

@router.get("/{symbol}/analysis")
def get_analysis(
    symbol: str,
    period: str = Query(default="1y"),
    interval: str = Query(default="1d")
):

    try:

        result = get_stock_analysis(
            symbol=symbol,
            period=period,
            interval=interval
        )

        return {
            "symbol": result["symbol"],
            "period": result["period"],
            "interval": result["interval"],
            "summary": result["summary"],
            "historical_data": dataframe_to_records(
                result["historical_data"]
            ),
            "metadata": result.get("metadata", {})
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Stock analysis failed: {str(error)}"
        )


# ==========================================================
# 7. PRICE FORECAST
# ==========================================================

@router.get("/{symbol}/forecast")
def get_stock_forecast(
    symbol: str,
    horizon: str = Query(
        default="week",
        pattern="^(week|month)$"
    ),
    period: str = Query(default="1y")
):

    try:

        result = get_stock_analysis(
            symbol=symbol,
            period=period,
            interval="1d"
        )

        data = result["historical_data"].copy()

        if data is None or data.empty:
            raise ValueError("Historical prices are unavailable.")

        close = pd.to_numeric(
            data["Close"],
            errors="coerce"
        ).dropna()

        if len(close) < 30:
            raise ValueError(
                "At least 30 historical trading records are required."
            )

        current_price = float(close.iloc[-1])

        log_returns = (
            (close / close.shift(1))
            .apply(math.log)
            .dropna()
        )

        daily_drift = float(log_returns.mean())
        daily_volatility = float(log_returns.std())

        forecast_days = 5 if horizon == "week" else 21

        future_dates = pd.bdate_range(
            start=pd.Timestamp(data.index[-1]) + pd.offsets.BDay(1),
            periods=forecast_days
        )

        forecast_records = []

        for day_number, forecast_date in enumerate(
            future_dates,
            start=1
        ):

            expected_price = current_price * math.exp(
                daily_drift * day_number
            )

            uncertainty = (
                daily_volatility * math.sqrt(day_number)
            )

            lower_price = current_price * math.exp(
                daily_drift * day_number - 1.96 * uncertainty
            )

            upper_price = current_price * math.exp(
                daily_drift * day_number + 1.96 * uncertainty
            )

            forecast_records.append({
                "date": forecast_date.date().isoformat(),
                "predicted_price": round(expected_price, 2),
                "lower_bound": round(lower_price, 2),
                "upper_bound": round(upper_price, 2)
            })

        predicted_price = forecast_records[-1]["predicted_price"]

        expected_growth = (
            (predicted_price - current_price) / current_price
        ) * 100

        historical_records = []

        for index, row in data.tail(120).iterrows():

            historical_records.append({
                "date": pd.Timestamp(index).date().isoformat(),
                "price": round(float(row["Close"]), 2)
            })

        return {
            "symbol": result["symbol"],
            "horizon": horizon,
            "forecast_trading_days": forecast_days,
            "current_price": round(current_price, 2),
            "predicted_price": predicted_price,
            "expected_growth_percent": round(expected_growth, 2),
            "historical_data": historical_records,
            "forecast_data": forecast_records,
            "historical_range": {
                "start_date": historical_records[0]["date"] if historical_records else None,
                "end_date": historical_records[-1]["date"] if historical_records else None,
                "observations": len(close),
            },
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "forecast_method": "Historical log-return drift and volatility",
            "confidence_level": "95% statistical interval",
            "disclaimer": (
                "Forecasts are statistical estimates based on historical "
                "prices and volatility. They are not guaranteed future "
                "prices or investment recommendations."
            ),
            "metadata": result.get("metadata", {})
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Stock forecast failed: {str(error)}"
        )


# ==========================================================
# 7B. ML STOCK PRICE FORECAST (7, 10, 15 TRADING DAYS)
# ==========================================================

@router.get("/{symbol}/ml-price-forecast")
def get_ml_stock_price_forecast(
    symbol: str,
    horizon: int = Query(default=7),
    period: str = Query(default="2y")
):
    try:
        return run_ml_price_forecast(
            symbol=symbol,
            horizon=horizon,
            period=period,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"ML price forecast failed: {str(error)}"
        )


# ==========================================================
# 8. COMPANY PROFILE
# ==========================================================

@router.get("/{symbol}/profile")
def get_stock_profile(symbol: str):

    try:
        return get_company_profile(symbol)

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Company profile retrieval failed: {str(error)}"
        )


# ==========================================================
# 9. FINANCIAL STATEMENTS
# ==========================================================

@router.get("/{symbol}/financials")
def get_stock_financials(symbol: str):

    try:

        result = get_financial_statements(symbol)

        return {
            "symbol": result["symbol"],
            "income_statement": dataframe_to_records(
                result["income_statement"]
            ),
            "balance_sheet": dataframe_to_records(
                result["balance_sheet"]
            ),
            "cash_flow": dataframe_to_records(
                result["cash_flow"]
            ),
            "metadata": result["metadata"]
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Financial statement retrieval failed: {str(error)}"
        )
