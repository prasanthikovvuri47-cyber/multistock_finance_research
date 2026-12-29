
import json
import yfinance as yf
import pandas as pd

# Load Phddata
file_path = r"C:\Users\PRASANTHI\Downloads\Phddata-main\Phddata-main\data\f\TCS.json"

with open(file_path, "r") as file:
    data = json.load(file)

phd = data["b"]["consolidated"]["k"]
years = data["years"]

phd_df = pd.DataFrame({
    "Year": years,
    "Revenue": phd["revenue"],
    "Profit": phd["profit"],
    "PBT": phd["pbt"],
    "Assets": phd["assets"],
    "CFO": phd["cfo"]
}).set_index("Year")

# Fetch Yahoo Finance data
stock = yf.Ticker("TCS.NS")

income = stock.income_stmt
balance = stock.balance_sheet
cashflow = stock.cashflow

# Convert Yahoo INR to INR crore
conversion = 10000000

yahoo_records = []

for date in income.columns:
    year = date.year

    if year not in [2023, 2024, 2025, 2026]:
        continue

    def get_value(statement, field):
        if field in statement.index:
            value = statement.loc[field, date]
            return value / conversion if pd.notna(value) else None
        return None

    yahoo_records.append({
        "Year": year,
        "Revenue": get_value(income, "Total Revenue"),
        "Profit": get_value(income, "Net Income"),
        "PBT": get_value(income, "Pretax Income"),
        "Assets": get_value(balance, "Total Assets"),
        "CFO": get_value(cashflow, "Operating Cash Flow")
    })

yahoo_df = pd.DataFrame(yahoo_records).set_index("Year")

print("\n========== PHYDATA VS YAHOO ==========")

for feature in ["Revenue", "Profit", "PBT", "Assets", "CFO"]:
    print(f"\n{feature.upper()}")

    comparison = pd.DataFrame({
        "Phddata": phd_df[feature],
        "Yahoo": yahoo_df[feature]
    })

    comparison["Difference"] = comparison["Yahoo"] - comparison["Phddata"]

    comparison["Difference_Percent"] = (
        comparison["Difference"] / comparison["Phddata"].abs()
    ) * 100

    print(comparison.loc[[2023, 2024, 2025, 2026]].round(2))
