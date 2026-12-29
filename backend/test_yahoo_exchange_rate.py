
import yfinance as yf
import pandas as pd

fx = yf.Ticker("USDINR=X")

periods = [
    "2026-03-31",
    "2025-03-31",
    "2024-03-31",
    "2023-03-31",
    "2022-03-31"
]

for period in periods:
    end_date = pd.Timestamp(period)
    start_date = end_date - pd.DateOffset(days=365)

    data = fx.history(
        start=start_date.strftime("%Y-%m-%d"),
        end=(end_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    )

    print("\nFinancial year:", period)

    if data.empty:
        print("Exchange rate unavailable")
        continue

    print("Average USD/INR:", round(data["Close"].mean(), 4))
    print("Year-end USD/INR:", round(data["Close"].iloc[-1], 4))
