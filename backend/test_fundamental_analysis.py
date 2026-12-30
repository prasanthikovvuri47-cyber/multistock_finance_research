
import pandas as pd
from unittest.mock import patch

from app.services.fundamental_analysis_service import (
    run_fundamental_analysis
)


def test_fundamental_analysis():

    # Sample income statement
    income_statement = pd.DataFrame(
        {
            "2025": [1000000, 200000, 10.5],
            "2024": [800000, 160000, 8.0],
        },
        index=[
            "Total Revenue",
            "Net Income",
            "Diluted EPS",
        ]
    )

    # Sample balance sheet (two years for average equity / ROE)
    balance_sheet = pd.DataFrame(
        {
            "2025": [300000, 500000],
            "2024": [250000, 500000],
        },
        index=[
            "Total Debt",
            "Stockholders Equity"
        ]
    )

    # Mock external Yahoo Finance data
    with patch(
        "app.services.fundamental_analysis_service.get_financial_statements"
    ) as mock_statements, patch(
        "app.services.fundamental_analysis_service.get_company_profile"
    ) as mock_profile, patch(
        "app.services.fundamental_analysis_service.calculate_valuation_ratios"
    ) as mock_valuation:

        mock_statements.return_value = {
            "income_statement": income_statement,
            "balance_sheet": balance_sheet,
            "cash_flow": pd.DataFrame()
        }

        mock_profile.return_value = {
            "longName": "Test Company",
            "sector": "Technology",
            "industry": "Software"
        }

        mock_valuation.return_value = {
            "pe_ratio": 25.0,
            "pb_ratio": 4.0
        }

        result = run_fundamental_analysis("INFY")

    # Verify company details
    assert result["symbol"] == "INFY"
    assert result["company_name"] == "Test Company"

    # Verify latest revenue, earnings, and EPS
    assert result["revenue_earnings"]["latest_revenue"] == 1000000.0
    assert result["revenue_earnings"]["latest_net_income"] == 200000.0
    assert result["revenue_earnings"]["eps"] == 10.5

    # Verify revenue growth
    assert result["revenue_earnings"]["revenue_growth_percent"] == 25.0

    # Verify earnings growth
    assert result["revenue_earnings"]["earnings_growth_percent"] == 25.0

    # Verify profit margin
    assert result["profitability"]["profit_margin_percent"] == 20.0

    # Verify ROE (using 2-year average equity)
    assert result["profitability"]["return_on_equity_percent"] == 40.0

    # Verify debt-to-equity (stored as ratio, not percentage)
    assert result["financial_stability"]["debt_to_equity_ratio"] == 0.6
    assert result["financial_stability"]["debt_to_equity_percent"] == 0.6

    # Verify valuation ratios
    assert result["valuation"]["pe_ratio"] == 25.0
    assert result["valuation"]["pb_ratio"] == 4.0

    # Verify metadata
    assert result["metadata"]["source"] == "Yahoo Finance"

    print("PASS: Company details")
    print("PASS: Revenue growth")
    print("PASS: Earnings growth")
    print("PASS: Profit margin")
    print("PASS: Return on Equity")
    print("PASS: Debt-to-equity")
    print("PASS: P/E and P/B ratios")
    print("PASS: Data source metadata")

    print("\nAll Fundamental Analysis tests passed!")


if __name__ == "__main__":
    test_fundamental_analysis()
