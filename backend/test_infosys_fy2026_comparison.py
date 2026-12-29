
import json
from pathlib import Path

import pandas as pd


# -----------------------------------------
# 1. LOAD PHYDATA
# -----------------------------------------

file_path = Path(
    r"C:\Users\PRASANTHI\Downloads"
    r"\Phddata-main\Phddata-main\data\f\INFY.json"
)

with open(file_path, "r", encoding="utf-8") as file:
    data = json.load(file)

years = data["years"]
financials = data["b"]["consolidated"]["k"]

year_index = years.index(2026)

features = [
    "revenue",
    "profit",
    "pbt",
    "assets",
    "cfo"
]

phd_values = {}

for feature in features:
    values = financials.get(feature, [])
    phd_values[feature] = values[year_index]


# -----------------------------------------
# 2. YAHOO VALUES FROM OUR PREDICTION
# -----------------------------------------

yahoo_values = {
    "revenue": 178107.181616,
    "profit": 29298.710896,
    "pbt": 39813.02512,
    "assets": 155177.719102,
    "cfo": 35686.819454
}


# -----------------------------------------
# 3. COMPARE BOTH DATASETS
# -----------------------------------------

rows = []

print("\nINFOSYS FY2026 DATA COMPARISON")
print("=" * 65)

for feature in features:

    phd = phd_values[feature]
    yahoo = yahoo_values[feature]

    if phd is None or pd.isna(phd):
        difference = None
        status = "Phddata missing"

    elif phd == 0:
        difference = None
        status = "Zero Phddata value"

    else:
        difference = ((yahoo - phd) / phd) * 100
        status = "Compared"

    rows.append({
        "Feature": feature,
        "Phddata_INR_Crore": phd,
        "Yahoo_INR_Crore": yahoo,
        "Difference_Percent": difference,
        "Status": status
    })

    print("\nFeature:", feature)
    print("Phddata:", phd)
    print("Yahoo:", round(yahoo, 2))
    print(
        "Difference:",
        round(difference, 2) if difference is not None else "N/A",
        "%"
    )
    print("Status:", status)


# -----------------------------------------
# 4. SAVE COMPARISON REPORT
# -----------------------------------------

report = pd.DataFrame(rows)

output_file = "infosys_fy2026_comparison.csv"

report.to_csv(output_file, index=False)

print("\n" + "=" * 65)
print("Comparison report saved:", output_file)
print("=" * 65)
