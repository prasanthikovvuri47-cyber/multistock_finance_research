
import json
import yfinance as yf

# Load Phddata
file_path = (
    r"C:\Users\PRASANTHI\Downloads"
    r"\Phddata-main\Phddata-main\data\f\INFY.json"
)

with open(file_path, "r") as file:
    data = json.load(file)

years = data["years"]
financials = data["b"]["consolidated"]["k"]

phd_cfo = dict(zip(years, financials["cfo"]))

# Yahoo Finance
stock = yf.Ticker("INFY.NS")
cashflow = stock.cashflow

currency = stock.get_info().get("financialCurrency")
print("Financial Currency:", currency)

# USD to INR exchange rates
fx_stock = yf.Ticker("USDINR=X")

print("\nINFOSYS CFO COMPARISON (INR CRORE)\n")

for date in cashflow.columns:

    year = date.year

    if year not in [2024, 2025, 2026]:
        continue

    yahoo_raw = cashflow.loc["Operating Cash Flow", date]

    if currency == "USD":

        start = f"{year - 1}-04-01"
        end = f"{year}-04-01"

        fx_history = fx_stock.history(
            start=start,
            end=end
        )

        if fx_history.empty:
            print(year, "Exchange rate unavailable")
            continue

        average_rate = fx_history["Close"].mean()

        yahoo_inr_crore = (
            yahoo_raw / 10000000
        ) * average_rate

    elif currency == "INR":
        yahoo_inr_crore = yahoo_raw / 10000000

    else:
        print("Unsupported currency:", currency)
        continue

    phd_value = phd_cfo.get(year)

    if phd_value is None or phd_value == 0:
        print(year, "Phddata value unavailable")
        continue

    difference = (
        (yahoo_inr_crore - phd_value) / phd_value
    ) * 100

    print("Financial Year:", year)
    print("Phddata CFO:", round(phd_value, 2))
    print("Yahoo CFO:", round(yahoo_inr_crore, 2))
    print("Difference:", round(difference, 2), "%")
    print("-" * 40)
