[Live Demo](https://voltage-analysis.onrender.com/) 


# Voltage Analysis API

A Flask API that analyzes voltage time-series data (CSV/Excel) and returns:
- Local peaks & local lows (slope-change detection)
- Downward-acceleration points within each downward cycle (peak → next low)
- All timestamps where Voltage < 20
- Optional Excel report with all results as separate sheets

## Endpoints

- `POST /analyze` — form-data with file under key `file`; returns JSON results.
- `POST /report` — form-data with file under key `file`; returns an Excel report.
- `GET /health` — health check.

## Expected input format

- Columns: `Timestamp` and either `Values` or `Voltage`
- Timestamp format examples supported:
  - `26-06-2024 06:17` (dd-mm-YYYY HH:MM)
  - Any format parsable by `pandas.to_datetime`

## Local run

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
# App runs on http://127.0.0.1:5000
```

Test quickly with curl:
```bash
curl -X POST -F "file=@Sample_Data.csv" http://127.0.0.1:5000/analyze
curl -X POST -F "file=@Sample_Data.csv" http://127.0.0.1:5000/report --output Voltage_Analysis_Report.xlsx
```
