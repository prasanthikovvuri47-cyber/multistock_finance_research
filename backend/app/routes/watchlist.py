
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
import yfinance as yf

from app.database.session import get_db
from app.models.saved_stock import SavedStock
from app.core.dependencies import get_current_user
from app.models.user import User

from app.services.stock_data_service import (
    validate_symbol,
    fetch_stock_data
)


router = APIRouter(
    prefix="/watchlist",
    tags=["Watchlist"]
)


# Add stock to watchlist
@router.post("/add")
def add_stock(
    ticker: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    # Step 1: Validate ticker format
    try:
        ticker = validate_symbol(ticker)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    # Step 2: Check whether actual stock data exists
    try:
        stock_data = fetch_stock_data(
            ticker,
            period="1mo",
            interval="1d"
        )

        if stock_data is None or stock_data.empty:
            raise HTTPException(
                status_code=400,
                detail=f"No stock data available for {ticker}."
            )

    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid ticker or no stock data found for {ticker}."
        )

    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="Stock data provider is temporarily unavailable. Please try again."
        )

    # Step 3: Save valid stock to watchlist
    stock = SavedStock(
        user_id=current_user.user_id,
        ticker=ticker
    )

    try:
        db.add(stock)
        db.commit()
        db.refresh(stock)

        return {
            "message": "Stock added successfully",
            "ticker": stock.ticker
        }

    except IntegrityError:
        db.rollback()

        raise HTTPException(
            status_code=409,
            detail="Stock already exists in your watchlist"
        )


# View logged-in user's watchlist
@router.get("/")
def get_watchlist(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    stocks = db.query(SavedStock).filter(
        SavedStock.user_id == current_user.user_id
    ).all()

    return stocks


# View logged-in user's watchlist enriched with latest market data
@router.get("/enriched")
def get_enriched_watchlist(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    stocks = (
        db.query(SavedStock)
        .filter(SavedStock.user_id == current_user.user_id)
        .order_by(SavedStock.created_at.desc())
        .all()
    )

    enriched = []
    for stock in stocks:
        item = {
            "saved_stock_id": stock.saved_stock_id,
            "user_id": stock.user_id,
            "ticker": stock.ticker,
            "created_at": stock.created_at.isoformat() if stock.created_at else None,
            "company_name": None,
            "exchange": None,
            "currency": None,
            "latest_price": None,
            "previous_close": None,
            "price_change": None,
            "percent_change": None,
            "market_state": None,
            "last_updated": None,
        }
        try:
            yf_ticker = yf.Ticker(stock.ticker)
            hist = yf_ticker.history(period="5d", interval="1d", auto_adjust=False)
            if hist is not None and not hist.empty and "Close" in hist.columns:
                closes = hist["Close"].dropna()
                if len(closes) >= 1:
                    latest = float(closes.iloc[-1])
                    item["latest_price"] = round(latest, 2)
                    item["last_updated"] = str(closes.index[-1])[:10]
                    if len(closes) >= 2:
                        prev = float(closes.iloc[-2])
                        if prev != 0:
                            change = latest - prev
                            item["previous_close"] = round(prev, 2)
                            item["price_change"] = round(change, 2)
                            item["percent_change"] = round((change / prev) * 100, 2)
            info = getattr(yf_ticker, "fast_info", None)
            if info:
                item["exchange"] = getattr(info, "exchange", None) or (info.get("exchange") if isinstance(info, dict) else None)
                item["currency"] = getattr(info, "currency", None) or (info.get("currency") if isinstance(info, dict) else None)
            meta = getattr(yf_ticker, "info", None) or {}
            if isinstance(meta, dict):
                item["company_name"] = meta.get("shortName") or meta.get("longName") or item["company_name"]
                item["exchange"] = item["exchange"] or meta.get("exchange") or meta.get("fullExchangeName")
                item["currency"] = item["currency"] or meta.get("currency")
                item["market_state"] = meta.get("marketState")
        except Exception:
            pass
        enriched.append(item)

    return enriched


# Remove stock from watchlist
@router.delete("/{saved_stock_id}")
def remove_stock(
    saved_stock_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    stock = db.query(SavedStock).filter(
        SavedStock.saved_stock_id == saved_stock_id,
        SavedStock.user_id == current_user.user_id
    ).first()

    if stock is None:
        raise HTTPException(
            status_code=404,
            detail="Stock not found in your watchlist"
        )

    db.delete(stock)
    db.commit()

    return {
        "message": "Stock removed successfully"
    }
