
import yfinance as yf
import pandas as pd

companies = {
    "INFY": "INFY.NS",
    "TCS": "TCS.NS",
    "RELIANCE": "RELIANCE.NS"
}

fields = [
    "Net Income",
    "Net Income Including Noncontrolling Interests",
    "Net Income Continuous Operations",
    "Net Income From Continuing Operation Net Minority Interest"
]

for company, symbol in companies.items():

    print("\n" + "=" * 65)
    print("COMPANY:", company)
    print("=" * 65)

    stock = yf.Ticker(symbol)
    income = stock.income_stmt

    print("Financial Currency:", stock.get_info().get("financialCurrency"))

    for field in fields:

        if field not in income.index:
            print(f"\n{field}: NOT AVAILABLE")
            continue

        print(f"\n{field} (₹ crore if INR):")

        values = income.loc[field]

        if stock.get_info().get("financialCurrency") == "INR":
            values = values / 10000000

        print(values.loc[
            values.index.year.isin([2023, 2024, 2025, 2026])
        ].round(2))
