from pathlib import Path
import json

import pandas as pd


BASE = Path(__file__).resolve().parents[1]

MARKET_DIR = BASE / "data" / "processed" / "market"
SPLIT_DIR = BASE / "data" / "processed" / "splits"
REPORT_DIR = BASE / "data" / "reports"

HORIZONS = [5, 10, 20]
SPLITS = ["train", "validation", "test"]


def stock_filename(symbol):
    return symbol.replace("^", "").replace(".", "_") + ".csv"


def load_stock_dates(symbol, cache):
    if symbol in cache:
        return cache[symbol]

    path = MARKET_DIR / stock_filename(symbol)

    if not path.exists():
        cache[symbol] = None
        return None

    df = pd.read_csv(path, usecols=["Date"])
    dates = pd.to_datetime(df["Date"], errors="coerce").dropna()

    dates = pd.DatetimeIndex(
        dates.dt.normalize().drop_duplicates().sort_values()
    )

    cache[symbol] = dates
    return dates


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    all_reports = []
    stock_cache = {}

    print("=" * 70)
    print("ACTUAL TARGET-ENDPOINT PURGE AUDIT")
    print("=" * 70)

    for horizon in HORIZONS:
        print(f"\n{'=' * 60}")
        print(f"HORIZON: {horizon} TRADING OBSERVATIONS")
        print("=" * 60)

        split_data = {}

        for split in SPLITS:
            path = SPLIT_DIR / f"{split}_{horizon}d.csv"

            if not path.exists():
                raise FileNotFoundError(path)

            df = pd.read_csv(path, parse_dates=["Date"])

            df["Date"] = df["Date"].dt.normalize()
            split_data[split] = df

        validation_start = split_data["validation"]["Date"].min()
        test_start = split_data["test"]["Date"].min()

        horizon_report = {
            "horizon": horizon,
            "validation_start": str(validation_start.date()),
            "test_start": str(test_start.date()),
            "splits": {},
        }

        for split in SPLITS:
            df = split_data[split]

            crossing_count = 0
            missing_symbols = set()
            missing_endpoints = 0
            checked = 0
            maximum_endpoint = None

            for symbol, group in df.groupby("Symbol"):
                stock_dates = load_stock_dates(
                    symbol,
                    stock_cache,
                )

                if stock_dates is None:
                    missing_symbols.add(symbol)
                    continue

                positions = {
                    date: index
                    for index, date in enumerate(stock_dates)
                }

                for date in group["Date"]:
                    position = positions.get(date)

                    if position is None:
                        missing_endpoints += 1
                        continue

                    endpoint_position = position + horizon

                    if endpoint_position >= len(stock_dates):
                        missing_endpoints += 1
                        continue

                    endpoint = stock_dates[endpoint_position]
                    checked += 1

                    if (
                        maximum_endpoint is None
                        or endpoint > maximum_endpoint
                    ):
                        maximum_endpoint = endpoint

                    if split == "train" and endpoint >= validation_start:
                        crossing_count += 1

                    elif (
                        split == "validation"
                        and endpoint >= test_start
                    ):
                        crossing_count += 1

            result = {
                "rows": len(df),
                "checked": checked,
                "crossing_targets": crossing_count,
                "missing_endpoint_rows": missing_endpoints,
                "missing_symbols": sorted(missing_symbols),
                "maximum_target_endpoint": (
                    str(maximum_endpoint.date())
                    if maximum_endpoint is not None
                    else None
                ),
            }

            horizon_report["splits"][split] = result

            print(f"\n{split.upper()}")
            print("Rows:", len(df))
            print("Checked:", checked)
            print("Crossing targets:", crossing_count)
            print("Missing endpoints:", missing_endpoints)
            print("Missing symbols:", sorted(missing_symbols))
            print("Maximum target endpoint:", result["maximum_target_endpoint"])

        train_crossings = horizon_report["splits"]["train"]["crossing_targets"]
        validation_crossings = horizon_report["splits"]["validation"]["crossing_targets"]

        horizon_report["status"] = (
            "PASSED"
            if train_crossings == 0 and validation_crossings == 0
            else "REVIEW_REQUIRED"
        )

        print("\nHORIZON STATUS:", horizon_report["status"])

        all_reports.append(horizon_report)

    output = REPORT_DIR / "purge_boundary_audit.json"

    with open(output, "w") as file:
        json.dump(all_reports, file, indent=4)

    print("\n" + "=" * 70)
    print("AUDIT COMPLETED")
    print("Report:", output)
    print("=" * 70)


if __name__ == "__main__":
    main()