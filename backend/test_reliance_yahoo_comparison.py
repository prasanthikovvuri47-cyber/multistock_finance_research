
import json
import yfinance as yf
import pandas as pd

# Load Phddata
file_path = r"C:\Users\PRASANTHI\Downloads\Phddata-main\Phddata-main\data\f\RELIANCE.json"

with open(file_path, "r") as file:
    data = json.load(file)

phd = data["b"]["consolidated"]["k"]

phd_df = pd.DataFrame({
    "Year": data["years"],
    "Revenue": phd["revenue"],
    "Profit": phd["profit"],
    "PBT": phd["pbt"],
    "Assets": phd["assets"],
    "CFO": phd["cfo"]
}).set_index("Year")

# Yahoo Finance
stock = yf.Ticker("RELIANCE.NS")
info = stock.get_info()

print("Company:", info.get("longName"))
print("Trading Currency:", info.get("currency"))
print("Financial Currency:", info.get("financialCurrency"))

income = stock.income_stmt
balance = stock.balance_sheet
cashflow = stock.cashflow

print("\nYahoo reporting periods:")
print(income.columns)

conversion = 10000000

def get_value(statement, field, date):
    if field not in statement.index:
        return None

    value = statement.loc[field, date]

    if pd.isna(value):
        return None

    return value / conversion

records = []

for date in income.columns:
    year = date.year

    if year not in [2023, 2024, 2025, 2026]:
        continue

    records.append({
        "Year": year,
        "Revenue": get_value(income, "Total Revenue", date),
        "Profit": get_value(income, "Net Income", date),
        "PBT": get_value(income, "Pretax Income", date),
        "Assets": get_value(balance, "Total Assets", date),
        "CFO": get_value(cashflow, "Operating Cash Flow", date)
    })

yahoo_df = pd.DataFrame(records).set_index("Year")

print("\n========== RELIANCE COMPARISON ==========")

for feature in ["Revenue", "Profit", "PBT", "Assets", "CFO"]:
    print(f"\n{feature.upper()}")

    comparison = pd.DataFrame({
        "Phddata": phd_df[feature],
        "Yahoo": yahoo_df[feature]
    })

    comparison["Difference_Percent"] = (
        (comparison["Yahoo"] - comparison["Phddata"])
        / comparison["Phddata"].abs()
    ) * 100

    print(comparison.loc[[2023, 2024, 2025, 2026]].round(2))
