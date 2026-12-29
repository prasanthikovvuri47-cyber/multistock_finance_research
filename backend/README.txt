Yahoo Finance CSV pipeline

1) Install in your backend virtual environment:
   pip install yfinance pandas numpy scikit-learn joblib

2) Download raw adjusted OHLCV CSV:
   python download_yahoo_csv.py

   Output: data/raw/yahoo/*.csv
   Data-quality report: data/reports/yahoo_csv_data_quality_report.json

3) Train from CSV:
   python train_technical_model.py

The patched training script calculates the existing 13 features and five-session
classification labels from the CSV data. It saves a candidate model and candidate
metadata under new filenames, so the existing production model and historical
evaluation reports are not overwritten.

The downloader requests up to 10 years of daily history; actual availability may
vary by ticker. auto_adjust=True adjusts OHLC prices for corporate actions.
