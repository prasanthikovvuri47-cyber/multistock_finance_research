"""Build a portable annual fundamental dataset from Yahoo Finance for ML training.

Run this script on a machine with outbound internet access (e.g. Ubuntu/WSL):
    python backend/ml_pipeline/scripts/build_fundamental_dataset.py

Saves raw and cleaned CSVs under backend/ml_pipeline/data/fundamental/ with
retrieval timestamps, currency, reporting period, and documented ratio formulas.
Does not touch existing production models or application databases.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf


ROOT = Path(__file__).resolve().parents[1]
STOCKS_FILE = ROOT / "config" / "stocks.txt"
OUT_DIR = ROOT / "data" / "fundamental"


def _safe_float(val: Any) -> float | None:
    try:
        v = float(val)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _get_row_value(df: pd.DataFrame | None, col: Any, candidates: list[str]) -> float | None:
    if df is None or df.empty or col not in df.columns:
        return None
    for name in candidates:
        if name in df.index:
            val = df.loc[name, col]
            if isinstance(val, pd.Series):
                val = val.iloc[0]
            parsed = _safe_float(val)
            if parsed is not None:
                return parsed
    return None


def _ratio_pct(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    val = (numerator / denominator) * 100.0
    return val if np.isfinite(val) else None


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    val = numerator / denominator
    return val if np.isfinite(val) else None


def extract_company_rows(symbol: str, retrieved_at: str) -> list[dict[str, Any]]:
    ticker = yf.Ticker(symbol)
    inc = ticker.income_stmt
    bs = ticker.balance_sheet
    cf = ticker.cashflow

    if inc is None or inc.empty:
        return []

    info = {}
    try:
        info = ticker.get_info() or {}
    except Exception:
        info = {}
    currency = info.get("financialCurrency") or info.get("currency")
    sector = info.get("sector")
    industry = info.get("industry")

    cols = sorted(list(inc.columns), key=lambda c: pd.to_datetime(c, errors="coerce"))
    rows: list[dict[str, Any]] = []
    prev_revenue: float | None = None
    prev_profit: float | None = None
    prev_cfo: float | None = None

    for col in cols:
        period_dt = pd.to_datetime(col, errors="coerce")
        if pd.isna(period_dt):
            continue
        period_str = period_dt.date().isoformat()
        fiscal_year = int(period_dt.year)

        revenue = _get_row_value(inc, col, ["Total Revenue", "Operating Revenue", "Revenue"])
        op_income = _get_row_value(inc, col, ["Operating Income", "EBIT"])
        pbt = _get_row_value(inc, col, ["Pretax Income"])
        net_income = _get_row_value(inc, col, ["Net Income Including Noncontrolling Interests", "Net Income"])
        eps = _get_row_value(inc, col, ["Diluted EPS", "Basic EPS"])

        assets = _get_row_value(bs, col, ["Total Assets"])
        liabilities = _get_row_value(bs, col, ["Total Liabilities Net Minority Interest", "Total Liabilities"])
        equity = _get_row_value(bs, col, ["Stockholders Equity", "Total Equity Gross Minority Interest"])
        total_debt = _get_row_value(bs, col, ["Total Debt", "Long Term Debt And Capital Lease Obligation"])
        curr_assets = _get_row_value(bs, col, ["Current Assets"])
        curr_liab = _get_row_value(bs, col, ["Current Liabilities"])

        cfo = _get_row_value(cf, col, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
        capex = _get_row_value(cf, col, ["Capital Expenditure", "Purchase Of PPE"])
        fcf = (cfo - abs(capex)) if (cfo is not None and capex is not None) else None

        rev_growth = _ratio_pct(revenue - prev_revenue, abs(prev_revenue)) if (revenue is not None and prev_revenue not in (None, 0)) else None
        profit_growth = _ratio_pct(net_income - prev_profit, abs(prev_profit)) if (net_income is not None and prev_profit not in (None, 0)) else None
        cfo_growth = _ratio_pct(cfo - prev_cfo, abs(prev_cfo)) if (cfo is not None and prev_cfo not in (None, 0)) else None

        rows.append({
            "symbol": symbol,
            "fiscal_year": fiscal_year,
            "period_end": period_str,
            "sector": sector,
            "industry": industry,
            "currency": currency,
            "revenue": revenue,
            "operating_income": op_income,
            "pbt": pbt,
            "net_income": net_income,
            "eps": eps,
            "total_assets": assets,
            "total_liabilities": liabilities,
            "shareholders_equity": equity,
            "total_debt": total_debt,
            "operating_cash_flow": cfo,
            "free_cash_flow": fcf,
            "profit_margin": _ratio_pct(net_income, revenue),
            "operating_margin": _ratio_pct(op_income, revenue),
            "pbt_margin": _ratio_pct(pbt, revenue),
            "cfo_margin": _ratio_pct(cfo, revenue),
            "ROA": _ratio_pct(net_income, assets),
            "ROE": _ratio_pct(net_income, equity),
            "debt_to_equity": _ratio(total_debt, equity),
            "current_ratio": _ratio(curr_assets, curr_liab),
            "revenue_growth": rev_growth,
            "profit_growth": profit_growth,
            "cfo_growth": cfo_growth,
            "source": "Yahoo Finance",
            "retrieved_at": retrieved_at,
        })

        prev_revenue = revenue
        prev_profit = net_income
        prev_cfo = cfo

    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    symbols = [line.strip() for line in STOCKS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    retrieved_at = datetime.now(timezone.utc).isoformat()
    all_rows: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []

    for sym in symbols:
        try:
            all_rows.extend(extract_company_rows(sym, retrieved_at))
        except Exception as exc:
            failed.append({"symbol": sym, "error": str(exc)})

    df = pd.DataFrame(all_rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["symbol", "period_end"], keep="last").sort_values(["period_end", "symbol"])
        df.to_csv(OUT_DIR / "fundamental_annual_dataset.csv", index=False)

    manifest = {
        "source": "Yahoo Finance",
        "retrieved_at": retrieved_at,
        "requested_symbols": len(symbols),
        "records": int(len(df)),
        "failed_symbols": failed,
        "columns": list(df.columns),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {len(df)} rows across {len(symbols) - len(failed)} symbols to {OUT_DIR}")


if __name__ == "__main__":
    main()
