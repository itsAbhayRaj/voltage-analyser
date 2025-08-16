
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

## Deploy on Render (free tier)

1. Push these files to a GitHub repository:
   - `app.py`
   - `requirements.txt`
   - `Procfile`
   - `README.md`
2. Go to Render → New → Web Service → Connect your repo.
3. Environment: Python 3.11 (or latest)
4. Build Command: `pip install -r requirements.txt`
5. Start Command: `gunicorn app:app`
6. After deploy, your API will be available at `https://<your-app>.onrender.com`

## Deploy on Railway (free tier)

1. Push to GitHub (same files as above).
2. Create a new Railway service from the repo.
3. Set Start Command: `gunicorn app:app`
4. Deploy and use the provided public URL.

## Notes

- No Streamlit or GUI frameworks are used.
- Logic is pure pandas/numpy with Excel export via XlsxWriter.
- If your CSV uses different column names, edit `prepare_dataframe`.
