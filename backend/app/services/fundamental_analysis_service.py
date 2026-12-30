
import math
import re
import pandas as pd
import yfinance as yf

from datetime import datetime, timezone

from app.services.stock_data_service import (
    validate_symbol,
    get_financial_statements,
    get_company_profile,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

DATA_SOURCE = "Yahoo Finance"
MAX_PEERS = 3

INDUSTRY_PEER_MAP = {
    "information technology services": {
        ".NS": [
            "INFY.NS",
            "TCS.NS",
            "HCLTECH.NS",
            "WIPRO.NS",
            "TECHM.NS",
        ],
        ".BO": [
            "500209.BO",
            "532540.BO",
            "532281.BO",
            "507685.BO",
            "532755.BO",
        ],
    }
}

PEER_METRIC_NAMES = [
    "revenue",
    "revenue_growth_percent",
    "net_profit",
    "profit_margin_percent",
    "eps",
    "return_on_equity_percent",
    "return_on_assets_percent",
    "debt_to_equity_ratio",
    "pe_ratio",
    "pb_ratio",
    "operating_cash_flow",
    "free_cash_flow",
]


# ==========================================================
# GENERAL HELPERS
# ==========================================================

def is_valid_number(value):
    """Return True only for finite numeric values."""

    if value is None:
        return False

    try:
        number = float(value)
        return math.isfinite(number)
    except (TypeError, ValueError, OverflowError):
        return False


def safe_number(value):
    """Convert a value to float, otherwise return None."""

    if not is_valid_number(value):
        return None

    return float(value)


def normalize_industry(industry):
    """Normalize industry text for reliable comparison."""

    if not industry:
        return ""

    return re.sub(
        r"[^a-z0-9]+",
        " ",
        str(industry).lower()
    ).strip()


def get_market_suffix(symbol):
    symbol = str(symbol).upper().strip()

    if symbol.endswith(".NS"):
        return ".NS"

    if symbol.endswith(".BO"):
        return ".BO"

    return ""


def get_latest_period(data):
    """Return the latest available financial statement period."""

    if data is None or not isinstance(data, pd.DataFrame):
        return None

    if data.empty or len(data.columns) == 0:
        return None

    return str(data.columns[0])


def get_period_year(period):
    """Extract a year from a financial period label."""

    if not period:
        return None

    match = re.search(r"(19|20)\d{2}", str(period))

    if match:
        return int(match.group())

    return None


def is_missing_value(value):
    if value is None:
        return True

    if isinstance(value, (list, tuple, dict, pd.Series)):
        return len(value) == 0

    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


# ==========================================================
# FINANCIAL ROW HELPERS
# ==========================================================

def find_financial_value(data, possible_names):
    """
    Find the latest valid value for a financial statement row.
    Yahoo Finance generally returns the newest period first.
    """

    if data is None or not isinstance(data, pd.DataFrame):
        return None

    if data.empty:
        return None

    for name in possible_names:

        if name not in data.index:
            continue

        values = data.loc[name]

        if isinstance(values, pd.Series):

            for value in values.tolist():

                number = safe_number(value)

                if number is not None:
                    return number

        else:

            number = safe_number(values)

            if number is not None:
                return number

    return None


def get_historical_values(data, possible_names):
    """Return valid historical values with their reporting periods."""

    if data is None or not isinstance(data, pd.DataFrame):
        return []

    if data.empty:
        return []

    for name in possible_names:

        if name not in data.index:
            continue

        values = data.loc[name]

        if not isinstance(values, pd.Series):
            continue

        result = []

        for period, value in values.items():

            number = safe_number(value)

            if number is not None:

                result.append({
                    "period": str(period),
                    "value": number
                })

        return result

    return []


# ==========================================================
# REVENUE AND EARNINGS ANALYSIS
# ==========================================================

def analyze_revenue_and_earnings(income_statement):
    """Calculate period-over-period growth without hiding sign changes."""
    revenue_names = ["Total Revenue", "Operating Revenue", "Revenue"]
    earnings_names = ["Net Income", "Net Income Common Stockholders", "Net Income From Continuing Operation Net Minority Interest"]
    eps_names = ["Diluted EPS", "Basic EPS", "Diluted Earnings Per Share", "Basic Earnings Per Share"]
    revenue_history = get_historical_values(income_statement, revenue_names)
    earnings_history = get_historical_values(income_statement, earnings_names)
    latest_revenue = revenue_history[0]["value"] if revenue_history else None
    latest_net_income = earnings_history[0]["value"] if earnings_history else None
    eps = find_financial_value(income_statement, eps_names)
    revenue_growth = None
    earnings_growth = None
    earnings_growth_status = "insufficient_history"

    if len(revenue_history) >= 2:
        latest, previous = revenue_history[0]["value"], revenue_history[1]["value"]
        if previous != 0:
            revenue_growth = round(((latest - previous) / abs(previous)) * 100, 2)

    if len(earnings_history) >= 2:
        latest, previous = earnings_history[0]["value"], earnings_history[1]["value"]
        if previous == 0:
            earnings_growth_status = "previous_period_zero"
        elif previous < 0 <= latest:
            earnings_growth_status = "loss_to_profit"
        elif previous >= 0 > latest:
            earnings_growth_status = "profit_to_loss"
        elif previous < 0 and latest < 0:
            earnings_growth_status = "loss_narrowed" if latest > previous else "loss_widened"
        else:
            earnings_growth = round(((latest - previous) / abs(previous)) * 100, 2)
            earnings_growth_status = "calculated"

    return {
        "latest_revenue": latest_revenue,
        "latest_net_income": latest_net_income,
        "eps": eps,
        "revenue_history": revenue_history,
        "earnings_history": earnings_history,
        "revenue_growth_percent": revenue_growth,
        "earnings_growth_percent": earnings_growth,
        "earnings_growth_status": earnings_growth_status
    }


def analyze_profitability(income_statement, balance_sheet):
    """Calculate margins and return ratios from reported statements."""
    revenue_names = ["Total Revenue", "Operating Revenue", "Revenue"]
    gross_names = ["Gross Profit"]
    operating_names = ["Operating Income", "Operating Income Loss", "Operating Profit"]
    net_names = ["Net Income", "Net Income Common Stockholders", "Net Income From Continuing Operation Net Minority Interest"]
    equity_names = ["Stockholders Equity", "Total Stockholder Equity", "Total Equity Gross Minority Interest"]
    asset_names = ["Total Assets"]

    revenue = find_financial_value(income_statement, revenue_names)
    gross_profit = find_financial_value(income_statement, gross_names)
    operating_income = find_financial_value(income_statement, operating_names)
    net_income = find_financial_value(income_statement, net_names)
    equity = find_financial_value(balance_sheet, equity_names)
    total_assets = find_financial_value(balance_sheet, asset_names)

    gross_margin = round(gross_profit / revenue * 100, 2) if revenue not in (None, 0) and gross_profit is not None else None
    operating_margin = round(operating_income / revenue * 100, 2) if revenue not in (None, 0) and operating_income is not None else None
    net_margin = round(net_income / revenue * 100, 2) if revenue not in (None, 0) and net_income is not None else None

    equity_history = get_historical_values(balance_sheet, equity_names)
    asset_history = get_historical_values(balance_sheet, asset_names)
    average_equity = ((equity_history[0]["value"] + equity_history[1]["value"]) / 2) if len(equity_history) >= 2 else None
    average_assets = ((asset_history[0]["value"] + asset_history[1]["value"]) / 2) if len(asset_history) >= 2 else None
    roe = round(net_income / average_equity * 100, 2) if net_income is not None and average_equity is not None and average_equity > 0 else None
    roa = round(net_income / average_assets * 100, 2) if net_income is not None and average_assets is not None and average_assets > 0 else None

    return {
        "revenue": revenue, "gross_profit": gross_profit,
        "operating_income": operating_income, "net_income": net_income,
        "gross_profit_margin_percent": gross_margin,
        "operating_profit_margin_percent": operating_margin,
        "profit_margin_percent": net_margin,
        "return_on_equity_percent": roe,
        "return_on_assets_percent": roa,
        "average_shareholders_equity": round(average_equity, 2) if average_equity is not None else None,
        "average_total_assets": round(average_assets, 2) if average_assets is not None else None
    }


def analyze_financial_stability(balance_sheet):
    """Calculate leverage and liquidity ratios from the balance sheet."""
    total_debt = find_financial_value(balance_sheet, ["Total Debt", "Long Term Debt And Capital Lease Obligation"])
    equity = find_financial_value(balance_sheet, ["Stockholders Equity", "Total Stockholder Equity", "Total Equity Gross Minority Interest"])
    total_assets = find_financial_value(balance_sheet, ["Total Assets"])
    total_liabilities = find_financial_value(balance_sheet, ["Total Liabilities Net Minority Interest", "Total Liabilities"])
    current_assets = find_financial_value(balance_sheet, ["Current Assets", "Total Current Assets"])
    current_liabilities = find_financial_value(balance_sheet, ["Current Liabilities", "Total Current Liabilities"])
    debt_to_equity = round(total_debt / equity, 2) if total_debt is not None and total_debt >= 0 and equity is not None and equity > 0 else None
    current_ratio = round(current_assets / current_liabilities, 2) if current_assets is not None and current_liabilities is not None and current_liabilities > 0 else None
    return {
        "total_debt": total_debt, "total_assets": total_assets,
        "total_liabilities": total_liabilities, "shareholders_equity": equity,
        "current_assets": current_assets, "current_liabilities": current_liabilities,
        "current_ratio": current_ratio, "debt_to_equity_ratio": debt_to_equity,
        # Backward compatibility: this legacy key contains a ratio, not a percent.
        "debt_to_equity_percent": debt_to_equity
    }


def _enrich_profile_fallback(symbol, profile):
    """Fill missing sector/industry only from known mapped peers or Yahoo Search."""
    result = dict(profile) if isinstance(profile, dict) else {}
    upper_symbol = str(symbol or "").upper().strip()

    if not (result.get("longName") and result.get("sector") and result.get("industry")):
        try:
            search = yf.Search(upper_symbol, max_results=5)
            quotes = getattr(search, "quotes", []) or []
            match = next(
                (q for q in quotes if str(q.get("symbol", "")).upper() == upper_symbol),
                None,
            )
            if match:
                result["longName"] = result.get("longName") or match.get("longname") or match.get("shortname")
                result["shortName"] = result.get("shortName") or match.get("shortname")
                result["sector"] = result.get("sector") or match.get("sector")
                result["industry"] = result.get("industry") or match.get("industry")
                result["exchange"] = result.get("exchange") or match.get("exchange")
        except Exception:
            pass

    if not result.get("industry"):
        it_map = INDUSTRY_PEER_MAP.get("information technology services", {})
        mapped_symbols = {s.upper() for syms in it_map.values() for s in syms}
        if upper_symbol in mapped_symbols:
            result["industry"] = "Information Technology Services"
            result["sector"] = result.get("sector") or "Technology"

    return result


def calculate_valuation_ratios(
    symbol,
    income_statement=None,
    balance_sheet=None,
    profile=None,
):
    """Retrieve valuation ratios and EPS; compute fallbacks from real market/statement data when get_info() is incomplete."""
    info = {}
    try:
        info = yf.Ticker(symbol).get_info() or {}
    except Exception as error:
        print(f"Valuation info unavailable for {symbol}: {error}")
        info = {}

    pe = safe_number(info.get("trailingPE"))
    pb = safe_number(info.get("priceToBook"))
    eps = safe_number(info.get("trailingEps"))
    currency = info.get("currency") or (profile or {}).get("currency")
    financial_currency = info.get("financialCurrency") or (profile or {}).get("financialCurrency")

    if eps is None and income_statement is not None:
        eps = find_financial_value(
            income_statement,
            ["Diluted EPS", "Basic EPS", "Diluted Earnings Per Share", "Basic Earnings Per Share"],
        )

    if pe is None or pb is None or not currency:
        current_price = None
        shares = None
        market_cap = safe_number(info.get("marketCap")) or safe_number((profile or {}).get("marketCap"))
        try:
            ticker = yf.Ticker(symbol)
            fast_info = ticker.fast_info
            if fast_info is not None:
                current_price = safe_number(fast_info.get("lastPrice"))
                shares = safe_number(fast_info.get("shares"))
                if market_cap is None:
                    market_cap = safe_number(fast_info.get("marketCap"))
                if not currency:
                    currency = fast_info.get("currency")
            if current_price is None:
                hist = ticker.history(period="5d")
                if hist is not None and not hist.empty and "Close" in hist.columns:
                    current_price = safe_number(hist["Close"].dropna().iloc[-1])
        except Exception as error:
            print(f"Valuation fallback market data unavailable for {symbol}: {error}")

        same_currency = (
            not financial_currency
            or not currency
            or str(financial_currency).upper() == str(currency).upper()
        )

        if same_currency:
            net_income = None
            if income_statement is not None:
                net_income = find_financial_value(
                    income_statement,
                    ["Net Income", "Net Income Common Stockholders", "Net Income From Continuing Operation Net Minority Interest"],
                )

            if eps is None and net_income is not None and shares is not None and shares > 0:
                eps = net_income / shares

            effective_mcap = market_cap
            if effective_mcap is None and current_price is not None and shares is not None:
                effective_mcap = current_price * shares

            if pe is None:
                if current_price is not None and current_price > 0 and eps is not None and eps > 0:
                    pe = current_price / eps
                elif effective_mcap is not None and effective_mcap > 0 and net_income is not None and net_income > 0:
                    pe = effective_mcap / net_income

            if pb is None and balance_sheet is not None:
                equity = find_financial_value(
                    balance_sheet,
                    ["Stockholders Equity", "Total Stockholder Equity", "Total Equity Gross Minority Interest"],
                )
                if effective_mcap is not None and effective_mcap > 0 and equity is not None and equity > 0:
                    pb = effective_mcap / equity

    return {
        "pe_ratio": round(pe, 2) if pe is not None else None,
        "pb_ratio": round(pb, 2) if pb is not None else None,
        "eps": round(eps, 4) if eps is not None else None,
        "currency": currency,
    }


def analyze_cash_flow(cash_flow, income_statement=None):
    """Calculate cash-flow metrics. Capex is normalized as positive spend."""
    ocf_names = ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities", "Total Cash From Operating Activities"]
    capex_names = ["Capital Expenditure", "Capital Expenditures", "Purchase Of PPE"]
    operating_cash_flow = find_financial_value(cash_flow, ocf_names)
    raw_capex = find_financial_value(cash_flow, capex_names)
    capex_spend = abs(raw_capex) if raw_capex is not None else None
    revenue = find_financial_value(income_statement, ["Total Revenue", "Operating Revenue", "Revenue"])
    free_cash_flow = operating_cash_flow - capex_spend if operating_cash_flow is not None and capex_spend is not None else None
    ocf_margin = round(operating_cash_flow / revenue * 100, 2) if operating_cash_flow is not None and revenue not in (None, 0) else None
    return {
        "operating_cash_flow": operating_cash_flow,
        "capital_expenditure": capex_spend,
        "free_cash_flow": free_cash_flow,
        "operating_cash_flow_margin_percent": ocf_margin,
        "operating_cash_flow_history": get_historical_values(cash_flow, ocf_names),
        "capital_expenditure_history": [
            {"period": item["period"], "value": abs(item["value"])}
            for item in get_historical_values(cash_flow, capex_names)
        ]
    }


def get_company_metrics(symbol, profile=None):
    statements = get_financial_statements(symbol)
    income_statement = statements.get("income_statement")
    balance_sheet = statements.get("balance_sheet")
    cash_flow = statements.get("cash_flow")
    profitability = analyze_profitability(income_statement, balance_sheet)
    stability = analyze_financial_stability(balance_sheet)
    growth = analyze_revenue_and_earnings(income_statement)
    valuation = calculate_valuation_ratios(
        symbol,
        income_statement=income_statement,
        balance_sheet=balance_sheet,
        profile=profile,
    )
    cash_flow_analysis = analyze_cash_flow(cash_flow, income_statement)
    return {
        "revenue": growth["latest_revenue"],
        "revenue_growth_percent": growth["revenue_growth_percent"],
        "net_profit": growth["latest_net_income"],
        "profit_margin_percent": profitability["profit_margin_percent"],
        "eps": growth["eps"] if growth["eps"] is not None else valuation.get("eps"),
        "return_on_equity_percent": profitability["return_on_equity_percent"],
        "return_on_assets_percent": profitability["return_on_assets_percent"],
        "debt_to_equity_ratio": stability["debt_to_equity_ratio"],
        "debt_to_equity_percent": stability["debt_to_equity_ratio"],
        "pe_ratio": valuation["pe_ratio"],
        "pb_ratio": valuation["pb_ratio"],
        "operating_cash_flow": cash_flow_analysis["operating_cash_flow"],
        "free_cash_flow": cash_flow_analysis["free_cash_flow"],
        "currency": valuation.get("currency"),
        "financial_period": get_latest_period(income_statement),
    }


def get_peer_candidates(symbol, industry):

    market_suffix = get_market_suffix(symbol)

    if not market_suffix:
        return []

    industry_key = normalize_industry(industry)

    candidates = []

    # Predefined peers for the supported IT industry.
    if (
        "information technology" in industry_key
        or industry_key == "it services"
    ):

        industry_mapping = INDUSTRY_PEER_MAP.get(
            "information technology services",
            {}
        )

        candidates.extend(
            industry_mapping.get(market_suffix, [])
        )

    # Yahoo Search fallback when predefined peers are unavailable.
    if not candidates:

        try:

            search_results = yf.Search(
                industry,
                max_results=20
            )

            quotes = getattr(
                search_results,
                "quotes",
                []
            ) or []

            for item in quotes:

                peer_symbol = item.get("symbol")

                if not peer_symbol:
                    continue

                peer_symbol = peer_symbol.upper()

                if get_market_suffix(peer_symbol) == market_suffix:
                    candidates.append(peer_symbol)

        except Exception as error:

            print(
                f"Peer search failed for {industry}: {error}"
            )

    # Remove duplicates while preserving order.
    unique_candidates = []

    for candidate in candidates:

        if candidate not in unique_candidates:
            unique_candidates.append(candidate)

    return unique_candidates


# ==========================================================
# PEER INDUSTRY VALIDATION
# ==========================================================

def industries_are_comparable(company_industry, peer_industry):

    company_key = normalize_industry(company_industry)
    peer_key = normalize_industry(peer_industry)

    if not company_key or not peer_key:
        return False

    if company_key == peer_key:
        return True

    # Yahoo may return slightly different IT industry labels.
    company_is_it = (
        "information technology" in company_key
        or company_key == "it services"
    )

    peer_is_it = (
        "information technology" in peer_key
        or peer_key == "it services"
    )

    return company_is_it and peer_is_it


# ==========================================================
# PEER AVERAGES AND COUNTS
# ==========================================================

def calculate_peer_averages(peers):

    averages = {}
    counts = {}

    for metric in PEER_METRIC_NAMES:

        values = []

        for peer in peers:

            value = peer["metrics"].get(metric)
            number = safe_number(value)

            if number is not None:
                values.append(number)

        counts[metric] = len(values)

        if values:

            averages[metric] = round(
                sum(values) / len(values),
                2
            )

        else:

            averages[metric] = None

    return averages, counts


# ==========================================================
# PEER COMPARISON
# ==========================================================

def analyze_peer_comparison(symbol, profile, company_metrics):

    industry = profile.get("industry")

    if not industry:

        return {
            "status": "unavailable",
            "message": "Industry information is unavailable.",
            "peer_count": 0,
            "peers": [],
            "peer_average_metrics": {},
            "peer_metric_counts": {}
        }

    candidates = get_peer_candidates(
        symbol,
        industry
    )

    peers = []
    skipped_peers = []

    company_period = company_metrics.get("financial_period")
    company_year = get_period_year(company_period)

    for peer_symbol in candidates:

        peer_symbol = peer_symbol.upper()

        if peer_symbol == symbol.upper():
            continue

        try:

            try:
                peer_profile = get_company_profile(peer_symbol)
            except Exception:
                peer_profile = {}
            peer_profile = _enrich_profile_fallback(peer_symbol, peer_profile)

            peer_industry = peer_profile.get("industry")

            if not industries_are_comparable(
                industry,
                peer_industry
            ):

                skipped_peers.append({
                    "symbol": peer_symbol,
                    "reason": "Industry does not match"
                })

                continue

            peer_metrics = get_company_metrics(peer_symbol, profile=peer_profile)

            if not any(
                is_valid_number(peer_metrics.get(metric))
                for metric in PEER_METRIC_NAMES
            ):

                skipped_peers.append({
                    "symbol": peer_symbol,
                    "reason": "Financial metrics unavailable"
                })

                continue

            peer_period = peer_metrics.get("financial_period")
            peer_year = get_period_year(peer_period)

            period_note = None
            if (
                company_year is not None
                and peer_year is not None
                and company_year != peer_year
            ):
                period_note = f"Reporting year {peer_year} (vs {company_year})"

            peer_currency = peer_metrics.get("currency") or peer_profile.get("financialCurrency") or peer_profile.get("currency")
            peers.append({
                "symbol": peer_symbol,

                "company_name": (
                    peer_profile.get("longName")
                    or peer_profile.get("shortName")
                    or peer_symbol
                ),

                "industry": peer_industry,

                "financial_period": peer_period,
                "period_note": period_note,
                "currency": peer_currency,
                "units": peer_currency or "Reported",
                "data_source": DATA_SOURCE,

                "metrics": {
                    **{metric: peer_metrics.get(metric) for metric in PEER_METRIC_NAMES},
                    "debt_to_equity_percent": peer_metrics.get("debt_to_equity_ratio")
                }
            })

            if len(peers) >= MAX_PEERS:
                break

        except Exception as error:

            print(
                f"Skipping peer {peer_symbol}: {error}"
            )

            skipped_peers.append({
                "symbol": peer_symbol,
                "reason": "Data retrieval failed"
            })

    if not peers:

        return {
            "status": "unavailable",
            "message": (
                "No comparable companies with matching "
                "industry, reporting year, and sufficient "
                "financial data were found."
            ),
            "peer_count": 0,
            "peers": [],
            "peer_average_metrics": {},
            "peer_metric_counts": {},
            "skipped_peers": skipped_peers
        }

    peer_averages, metric_counts = calculate_peer_averages(peers)

    return {
        "status": "available",

        "comparison_basis": (
            "Companies with comparable industry, "
            "stock exchange, and reporting year where available"
        ),

        "financial_period": company_period,

        "peer_count": len(peers),

        "company_metrics": {
            **{metric: company_metrics.get(metric) for metric in PEER_METRIC_NAMES},
            "debt_to_equity_percent": company_metrics.get("debt_to_equity_ratio")
        },

        "peer_average_metrics": peer_averages,

        "peer_metric_counts": metric_counts,

        "peers": peers,

        "skipped_peers": skipped_peers
    }


# ==========================================================
# DATA QUALITY CHECKS
# ==========================================================

def build_historical_financials(income_statement, balance_sheet, cash_flow):
    """Build period-labelled historical series from reported statement rows."""
    income_rows = {
        "revenue": ["Total Revenue", "Operating Revenue", "Revenue"],
        "gross_profit": ["Gross Profit"],
        "operating_income": ["Operating Income", "Operating Income Loss", "Operating Profit"],
        "net_income": ["Net Income", "Net Income Common Stockholders", "Net Income From Continuing Operation Net Minority Interest"],
        "eps": ["Diluted EPS", "Basic EPS", "Diluted Earnings Per Share", "Basic Earnings Per Share"]
    }
    balance_rows = {
        "total_assets": ["Total Assets"],
        "total_liabilities": ["Total Liabilities Net Minority Interest", "Total Liabilities"],
        "total_debt": ["Total Debt", "Long Term Debt And Capital Lease Obligation"],
        "shareholders_equity": ["Stockholders Equity", "Total Stockholder Equity", "Total Equity Gross Minority Interest"]
    }
    cash_rows = {
        "operating_cash_flow": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities", "Total Cash From Operating Activities"],
        "capital_expenditure": ["Capital Expenditure", "Capital Expenditures", "Purchase Of PPE"]
    }
    result = {}
    for key, names in income_rows.items():
        result[key] = get_historical_values(income_statement, names)
    for key, names in balance_rows.items():
        result[key] = get_historical_values(balance_sheet, names)
    for key, names in cash_rows.items():
        result[key] = get_historical_values(cash_flow, names)
    result["capital_expenditure"] = [
        {"period": item["period"], "value": abs(item["value"])}
        for item in result["capital_expenditure"]
    ]

    ocf_by_period = {x["period"]: x["value"] for x in result["operating_cash_flow"]}
    capex_by_period = {x["period"]: x["value"] for x in result["capital_expenditure"]}
    result["free_cash_flow"] = [
        {"period": period, "value": ocf_by_period[period] - capex_by_period[period]}
        for period in ocf_by_period.keys() & capex_by_period.keys()
    ]
    result["free_cash_flow"].sort(key=lambda x: x["period"], reverse=True)

    gross = {x["period"]: x["value"] for x in result["gross_profit"]}
    operating = {x["period"]: x["value"] for x in result["operating_income"]}
    net = {x["period"]: x["value"] for x in result["net_income"]}
    revenue = {x["period"]: x["value"] for x in result["revenue"]}
    result["gross_profit_margin_percent"] = [
        {"period": period, "value": round(gross[period] / value * 100, 2)}
        for period, value in revenue.items() if value != 0 and period in gross
    ]
    result["operating_profit_margin_percent"] = [
        {"period": period, "value": round(operating[period] / value * 100, 2)}
        for period, value in revenue.items() if value != 0 and period in operating
    ]
    result["net_profit_margin_percent"] = [
        {"period": period, "value": round(net[period] / value * 100, 2)}
        for period, value in revenue.items() if value != 0 and period in net
    ]
    for key in ("gross_profit_margin_percent", "operating_profit_margin_percent", "net_profit_margin_percent"):
        result[key].sort(key=lambda x: x["period"], reverse=True)
    return result


def identify_missing_information(
    analysis,
    income_statement=None,
    balance_sheet=None,
    cash_flow=None
):
    """
    Identify missing and potentially unreliable financial data.
    This checks availability and selected consistency conditions.
    """

    missing = []
    inconsistent = []
    warnings = []

    revenue_history = analysis["revenue_earnings"]["revenue_history"]
    earnings_history = analysis["revenue_earnings"]["earnings_history"]

    checks = {
        "Revenue": revenue_history,
        "Earnings": earnings_history,
        "Gross Profit Margin": analysis["profitability"].get("gross_profit_margin_percent"),
        "Operating Profit Margin": analysis["profitability"].get("operating_profit_margin_percent"),
        "Profit Margin": analysis["profitability"]["profit_margin_percent"],
        "ROE": analysis["profitability"]["return_on_equity_percent"],
        "Debt to Equity": analysis["financial_stability"].get("debt_to_equity_ratio"),
        "Current Ratio": analysis["financial_stability"].get("current_ratio"),
        "Operating Cash Flow": analysis.get("cash_flow", {}).get("operating_cash_flow"),
        "Free Cash Flow": analysis.get("cash_flow", {}).get("free_cash_flow"),
        "P/E Ratio": analysis["valuation"]["pe_ratio"],
        "P/B Ratio": analysis["valuation"]["pb_ratio"]
    }

    for name, value in checks.items():

        if is_missing_value(value):

            missing.append(
                f"{name} data is unavailable"
            )

    # Validate financial values.
    revenue = analysis["profitability"].get("revenue")
    net_income = analysis["profitability"].get("net_income")
    equity = analysis["financial_stability"].get("shareholders_equity")
    debt = analysis["financial_stability"].get("total_debt")

    if revenue is not None and revenue < 0:

        inconsistent.append(
            "Revenue is negative; verify the reported statement data."
        )

    if equity is not None and equity < 0:

        warnings.append(
            "Shareholders' equity is negative. ROE and debt-to-equity "
            "may not be meaningful."
        )

    if debt is not None and debt < 0:

        inconsistent.append(
            "Total debt is negative; verify the balance sheet data."
        )

    if (
        revenue is not None
        and revenue == 0
        and net_income is not None
    ):

        warnings.append(
            "Revenue is zero, so profit margin cannot be calculated."
        )

    if (
        equity is not None
        and equity == 0
        and net_income is not None
    ):

        warnings.append(
            "Equity is zero, so ROE cannot be calculated."
        )

    # Check whether revenue and earnings history contain
    # matching reporting periods.
    revenue_periods = {
        item["period"] for item in revenue_history
    }

    earnings_periods = {
        item["period"] for item in earnings_history
    }

    if (
        revenue_periods
        and earnings_periods
        and not revenue_periods.intersection(earnings_periods)
    ):

        inconsistent.append(
            "Revenue and earnings histories have no matching "
            "reporting periods."
        )

    # Check statement period availability.
    income_period = get_latest_period(income_statement)
    balance_period = get_latest_period(balance_sheet)

    if income_period and balance_period:

        income_year = get_period_year(income_period)
        balance_year = get_period_year(balance_period)

        if (
            income_year is not None
            and balance_year is not None
            and income_year != balance_year
        ):

            warnings.append(
                "Income statement and balance sheet latest reporting "
                "years differ. Ratios may use different periods."
            )

    # Check a basic balance sheet relationship when the
    # required Yahoo Finance rows are available.
    total_assets = find_financial_value(
        balance_sheet,
        [
            "Total Assets"
        ]
    )

    total_liabilities = find_financial_value(
        balance_sheet,
        [
            "Total Liabilities Net Minority Interest",
            "Total Liabilities"
        ]
    )

    if (
        total_assets is not None
        and total_liabilities is not None
        and equity is not None
    ):

        calculated_total = total_liabilities + equity

        difference = abs(total_assets - calculated_total)

        tolerance = max(abs(total_assets) * 0.05, 1)

        if difference > tolerance:

            warnings.append(
                "Total assets differ from total liabilities plus "
                "shareholders' equity by more than 5%. Verify the "
                "reported balance sheet rows and definitions."
            )

    return {
        "missing_information": missing,
        "inconsistent_information": inconsistent,
        "warnings": warnings,
        "has_missing_data": len(missing) > 0,
        "has_inconsistencies": len(inconsistent) > 0
    }


# ==========================================================
# MAIN FUNDAMENTAL ANALYSIS AGENT
# ==========================================================

def run_fundamental_analysis(symbol):
    """Run fundamental analysis using annual statements from the data service."""
    symbol = validate_symbol(symbol)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    statements = get_financial_statements(symbol)
    try:
        profile = get_company_profile(symbol)
    except Exception:
        profile = {}
    profile = _enrich_profile_fallback(symbol, profile)
    income_statement = statements.get("income_statement")
    balance_sheet = statements.get("balance_sheet")
    cash_flow = statements.get("cash_flow")

    revenue_earnings = analyze_revenue_and_earnings(income_statement)
    profitability = analyze_profitability(income_statement, balance_sheet)
    financial_stability = analyze_financial_stability(balance_sheet)
    cash_flow_analysis = analyze_cash_flow(cash_flow, income_statement)
    valuation = calculate_valuation_ratios(
        symbol,
        income_statement=income_statement,
        balance_sheet=balance_sheet,
        profile=profile,
    )
    company_metrics = {
        "revenue": revenue_earnings["latest_revenue"],
        "revenue_growth_percent": revenue_earnings["revenue_growth_percent"],
        "net_profit": revenue_earnings["latest_net_income"],
        "profit_margin_percent": profitability["profit_margin_percent"],
        "eps": revenue_earnings["eps"] if revenue_earnings["eps"] is not None else valuation.get("eps"),
        "return_on_equity_percent": profitability["return_on_equity_percent"],
        "return_on_assets_percent": profitability["return_on_assets_percent"],
        "debt_to_equity_ratio": financial_stability["debt_to_equity_ratio"],
        "debt_to_equity_percent": financial_stability["debt_to_equity_ratio"],
        "pe_ratio": valuation["pe_ratio"],
        "pb_ratio": valuation["pb_ratio"],
        "operating_cash_flow": cash_flow_analysis["operating_cash_flow"],
        "free_cash_flow": cash_flow_analysis["free_cash_flow"],
        "currency": profile.get("currency") or valuation.get("currency"),
        "financial_period": get_latest_period(income_statement)
    }
    analysis = {
        "symbol": symbol,
        "company_name": profile.get("longName") or profile.get("shortName") or symbol,
        "business_description": profile.get("longBusinessSummary"),
        "sector": profile.get("sector"), "industry": profile.get("industry"),
        "market_cap": safe_number(profile.get("marketCap")),
        "currency": profile.get("currency") or valuation.get("currency"),
        "revenue_earnings": revenue_earnings,
        "profitability": profitability,
        "financial_stability": financial_stability,
        "cash_flow": cash_flow_analysis,
        "historical_financials": build_historical_financials(
            income_statement, balance_sheet, cash_flow
        ),
        "valuation": valuation
    }
    analysis["peer_comparison"] = analyze_peer_comparison(symbol, profile, company_metrics)
    analysis["data_quality"] = identify_missing_information(
        analysis, income_statement, balance_sheet, cash_flow
    )
    analysis["metadata"] = {
        "source": DATA_SOURCE, "retrieved_at": retrieved_at,
        "currency": analysis["currency"],
        "income_statement_period": get_latest_period(income_statement),
        "balance_sheet_period": get_latest_period(balance_sheet),
        "cash_flow_period": get_latest_period(cash_flow),
        "statement_basis": "Annual statements returned by yfinance",
        "notes": [
            "Missing values are represented as null, not zero.",
            "Debt-to-equity is expressed as a ratio, not a percentage.",
            "Free cash flow is operating cash flow less absolute capital expenditure."
        ]
    }
    return analysis


